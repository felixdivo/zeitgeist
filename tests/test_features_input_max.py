"""``zeitgeist features input-max``: the skip guard that keeps a bare re-run from redoing hours of GPU work.

Tested in *both* directions: a re-run at the stored settings does nothing, and one whose parameters (or
seeds) changed optimizes what is missing. The second half is asserted by letting the stage reach work that
cannot succeed on these fixtures (loading the SAE) and catching a sentinel -- a guard that wrongly fired
would return cleanly instead.
"""

import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from conftest import ReachedTheWork, parse_cli, write_cfg

from zeitgeist.cli.features import input_max
from zeitgeist.features import input_max as input_max_library
from zeitgeist.io import INPUT_MAX_GROUP, read_group_attrs, save_input_max_patches
from zeitgeist.io.feature_analysis import file_sha256

D_SAE = 8


def _input_max_fixture(sae: Path, argv: list[str], *, with_identity: bool = False) -> None:
    """An SAE with a finished ``/input_max`` for every (feature, seed) at ``argv``'s settings.

    ``with_identity`` also records which checkpoint it was optimized through, as a current run
    does; without it the group looks like one written before that was recorded.
    """
    write_cfg(sae)
    cfg = parse_cli(input_max.command, "--sae-path", str(sae), *argv)
    save_input_max_patches(
        sae,
        feature_ids=np.arange(D_SAE, dtype=np.int64),
        seeds=np.zeros(D_SAE, dtype=np.int32),
        token_ids=np.zeros(D_SAE, dtype=np.int16),
        patches=np.zeros((D_SAE, 16), dtype=np.float32),
        best_objective=np.ones(D_SAE, dtype=np.float32),
        attrs={
            "patch_size": 16,
            "context_length": cfg.context_length,
            "requested_context_length": cfg.context_length,
            "steps": cfg.steps,
            "lr": cfg.lr,
            "l2_weight": cfg.l2_weight,
            "model_id": "amazon/chronos-2",
            "block": "encoder_block_9",
            **(input_max_library._sae_identity(sae) if with_identity else {}),
        },
    )


def _run_input_max(sae: Path, argv: list[str]) -> bool:
    """``input_max.main`` with the first expensive step replaced by a sentinel raise."""
    with mock.patch("zeitgeist.features.input_max.load_inference_sae", side_effect=ReachedTheWork):
        return input_max.main(["--sae-path", str(sae), *argv])


def test_input_max_skips_what_it_already_optimized(tmp_sae: Path) -> None:
    """Hours of GPU per re-run was the cost of having no guard here at all."""
    _input_max_fixture(tmp_sae, [])

    assert _run_input_max(tmp_sae, []) is False


@pytest.mark.parametrize(
    "changed",
    [["--steps", "7"], ["--lr", "0.5"], ["--l2-weight", "0.5"], ["--context-length", "256"], ["--force"]],
    ids=lambda flags: flags[0].lstrip("-"),
)
def test_input_max_reoptimizes_when_a_parameter_changes(tmp_sae: Path, changed: list[str]) -> None:
    _input_max_fixture(tmp_sae, [])

    with pytest.raises(ReachedTheWork):
        _run_input_max(tmp_sae, changed)


def test_input_max_optimizes_only_the_pairs_it_is_missing(tmp_sae: Path) -> None:
    """A stored run covering seed 0 must leave a second seed to do, not the whole sweep again."""
    _input_max_fixture(tmp_sae, [])

    with pytest.raises(ReachedTheWork):
        _run_input_max(tmp_sae, ["--seeds", "0", "--seeds", "1"])


def test_input_max_reoptimizes_for_a_different_checkpoint(tmp_sae: Path) -> None:
    """Regression: the reuse key named only the settings, so a checkpoint rewritten in place (same
    path, new cfg.json/weights) silently kept the old SAE's optima."""
    _input_max_fixture(tmp_sae, [], with_identity=True)
    assert _run_input_max(tmp_sae, []) is False

    write_cfg(tmp_sae, k=8)  # the same path, now holding a different checkpoint
    with pytest.raises(ReachedTheWork):
        _run_input_max(tmp_sae, [])


def test_a_group_from_before_the_identity_is_accepted_once_and_stamped(tmp_sae: Path) -> None:
    """Transition: a group written before the checkpoint was recorded is not re-optimized (hours of
    GPU); it is taken as current and stamped in place, so the strict check applies next time."""
    _input_max_fixture(tmp_sae, [])
    assert "sae_cfg_sha256" not in read_group_attrs(tmp_sae, INPUT_MAX_GROUP)

    assert _run_input_max(tmp_sae, []) is False
    stamped = read_group_attrs(tmp_sae, INPUT_MAX_GROUP)
    assert stamped["sae_cfg_sha256"] == file_sha256(tmp_sae / "cfg.json")
    assert stamped["sae_weights_sha256"] == ""  # no weights file in this fixture to hash

    write_cfg(tmp_sae, k=16)
    with pytest.raises(ReachedTheWork):
        _run_input_max(tmp_sae, [])


def test_importing_the_command_leaves_matmul_precision_alone() -> None:
    """Regression: the module set TF32 process-wide at import, and `features analyze` imports it,
    so every other stage of an analyze run silently computed in TF32. A fresh interpreter, since
    this one's precision says only what the rest of the suite happened to do first."""
    script = (
        "import torch, zeitgeist.cli.features.input_max;"
        " raise SystemExit(torch.get_float32_matmul_precision() != 'highest')"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_tf32_is_scoped_to_the_optimization(tmp_sae: Path) -> None:
    """TF32 for the optimization's own passes, and the caller's precision back afterwards."""
    write_cfg(tmp_sae)
    seen = []

    def record_precision(*args: object, **kwargs: object) -> None:
        seen.append(torch.get_float32_matmul_precision())
        raise ReachedTheWork

    before = torch.get_float32_matmul_precision()
    with (
        mock.patch("zeitgeist.features.input_max.load_inference_sae", side_effect=record_precision),
        pytest.raises(ReachedTheWork),
    ):
        input_max.main(["--sae-path", str(tmp_sae), "--feature-ids", "0"])
    assert seen == ["high"]
    assert torch.get_float32_matmul_precision() == before


def test_the_gradient_panel_plots_the_mean_absolute_gradient_as_is(tmp_path: Path) -> None:
    """Regression: the panel divided the already-averaged |gradient| by the series length again."""
    history = [
        {"step": float(step), "objective": 1.0, "loss": 0.0, "objective_loss": 0.0, "l2_loss": 0.0, "grad_abs_mean": g}
        for step, g in enumerate([0.5, 0.25, 0.125])
    ]
    with mock.patch.object(input_max_library.plt, "close") as close:
        input_max_library._save_feature_plot(
            image_path=tmp_path / "feature.pdf",
            feature_id=0,
            block="encoder_block_9",
            best_objective=1.0,
            series_np=np.zeros(64),
            feature_values_np=np.arange(4.0),
            patch_size=16,
            history=history,
        )
    (figure,) = close.call_args.args
    (panel,) = [ax for ax in figure.axes if ax.get_title() == "Mean Absolute Gradient"]
    np.testing.assert_allclose(panel.lines[0].get_ydata(), [0.5, 0.25, 0.125])
