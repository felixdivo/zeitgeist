"""``zeitgeist.locality.measure``: the measure-locality stage's skip guard, the recipe constants it pins, and
its patch-window helpers.

The skip guard makes a bare re-run of ``zeitgeist features measure-locality`` reuse a stored
``/locality`` only when it was measured with the same parameters: tested in *both* directions, since
presence-only guards passed the first half for years. The "remeasures" half is asserted by letting the
stage reach work that cannot succeed on these fixtures (the firing index) and catching a sentinel -- a
guard that wrongly fired would return cleanly instead.

``keep_patch_windows`` and ``PerturbationLocality``'s validation are covered directly. The stage's
corpus pass itself (``measure_locality()``, ``gather_firing_pairs``, ``clean_activations``) remains
untested, an accepted gap per AGENTS.md, not an oversight. The perturb-and-rescore loop it drives is
tested in ``test_locality_methods.py``.
"""

from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import h5py
import numpy as np
import pytest
from conftest import ReachedTheWork, parse_cli, write_activation_h5, write_cfg, write_locality

from zeitgeist.cli.compare import locality_sweep
from zeitgeist.cli.features import measure_locality
from zeitgeist.io import FEATURE_ANALYSIS_FILENAME, SAE_WEIGHTS_FILENAME, load_locality_scores, read_group_attrs
from zeitgeist.locality.measure import (
    _LATER_RUN_PARAMETERS,
    DEFAULT_LOCALITY_SEED,
    PerturbationLocality,
    _merge_parts,
    _resumed_state,
    _save_part,
    feature_rows,
    keep_patch_windows,
    locality_input_identity,
    per_feature_mean,
    run_locality_measurement,
)
from zeitgeist.locality.methods import ALPHA, BETA, RHO, RHO1, optimal_binomial_sample_size
from zeitgeist.locality.perturbation import PermutePatches

D_SAE = 8


def test_the_stage_recipe_needs_298_examples_and_277_successes() -> None:
    """The one place the sample size is pinned, against the constants the stage actually uses.

    ``RHO``/``ALPHA`` set the test's level and ``RHO1``/``BETA`` its power; the stage indexes this many
    firing examples per feature (``examples_per_feature``) and calls a feature local at this many
    survivals. A change to any of the four moves both numbers, and with them every stored verdict.
    """
    assert optimal_binomial_sample_size(rho=RHO, rho1=RHO1, alpha=ALPHA, beta=BETA) == (298, 277)


@pytest.mark.parametrize(
    ("firing", "num_hops", "expected"),
    [
        ([0, 3, 7], 2, [[0, 1, 2], [1, 2, 3, 4, 5], [5, 6, 7]]),
        ([2, 5], 0, [[2], [5]]),
    ],
)
def test_keep_patch_windows(firing: list[int], num_hops: int, expected: list[list[int]]) -> None:
    windows = keep_patch_windows(np.array(firing), n_patches=8, num_hops=num_hops)
    assert windows == expected


def test_negative_hops_are_rejected() -> None:
    with pytest.raises(ValueError):
        PerturbationLocality(PermutePatches(16), num_hops=-1)


def test_per_feature_mean_matches_a_per_feature_scan() -> None:
    """The bincount reduction must equal the O(features x pairs) masks it replaced, NaNs dropped."""
    rng = np.random.default_rng(0)
    pair_ids = rng.integers(0, 12, size=200)
    values = rng.random(200)
    values[rng.random(200) < 0.2] = np.nan
    feature_ids = np.array([11, 3, 5, 99, 0])  # unsorted, and 99 has no pairs

    means, counts = per_feature_mean(values, pair_ids, feature_ids)

    for row, feature_id in enumerate(feature_ids):
        own = values[pair_ids == feature_id]
        own = own[np.isfinite(own)]
        assert counts[row] == len(own)
        np.testing.assert_allclose(means[row], own.mean() if len(own) else np.nan, equal_nan=True)
    np.testing.assert_array_equal(feature_rows(np.array([5, 7, 11]), feature_ids), [2, -1, 0])


def test_merging_no_shards_is_an_empty_result() -> None:
    """No common/dense latent means no worker and no part file -- not a ``np.concatenate([])`` crash."""
    feature_ids, scopes, scores, example_counts = _merge_parts([], max_hops=2)
    assert len(feature_ids) == len(scopes) == len(example_counts) == 0
    assert scores.shape == (0, 3)


def test_both_entry_points_default_to_the_pipelines_seed() -> None:
    """``features analyze`` seeds locality with 42; a standalone run must reproduce that realization,
    which is what lets the study call its default variant "the stage's own"."""
    stage = parse_cli(measure_locality.command, "--sae-path", "s", "--hdf5-path", "c.h5", "--devices", "cpu")
    sweep = parse_cli(locality_sweep.command, "--sae-path", "s", "--hdf5-path", "c.h5")
    assert stage.seed == sweep.seed == DEFAULT_LOCALITY_SEED == 42


def test_run_parameters_cover_every_knob_but_the_batching() -> None:
    """Derived from the dataclass, so a new knob is part of the staleness key the moment it exists."""
    args = parse_cli(measure_locality.command, "--sae-path", "s", "--hdf5-path", "c.h5", "--devices", "cpu")
    config = measure_locality._config(vars(args))
    parameters = config.run_parameters()
    knobs = {field.name for field in fields(config)} - {"feature_batch_size", "model_batch_size"}
    assert knobs <= set(parameters)
    assert not {"feature_batch_size", "model_batch_size"} & set(parameters)
    assert (parameters["rho"], parameters["alpha"], parameters["rho1"], parameters["beta"]) == (RHO, ALPHA, RHO1, BETA)


# --- skip guards: measure-locality ------------------------------------------------------------

# measure-locality requires --devices; one in a test's own argv adds a worker (devices are not part
# of the question, so the extra one changes nothing a guard compares).
_DEFAULT_DEVICES = ("--devices", "cuda:0")


def _locality_fixture(sae: Path, argv: list[str], *, old_format: bool = False) -> Path:
    """An SAE whose analysis file already holds ``/locality``, built with ``argv``'s parameters.

    Only the attrs the guard compares are real; the arrays are placeholders, because the guard
    never looks at them and measuring them for real would mean a corpus pass on a GPU.
    ``old_format`` writes the attrs a group got before the input identity and the binomial
    design joined the staleness key.
    """
    write_cfg(sae)
    hdf5_path = sae / "corpus.hdf5"
    write_activation_h5(hdf5_path, np.zeros((2, 3, 4), dtype=np.float32))

    args = parse_cli(
        measure_locality.command, "--sae-path", str(sae), "--hdf5-path", str(hdf5_path), *_DEFAULT_DEVICES, *argv
    )
    # main() fills an unset --model-id from the checkpoint's provenance before recording the
    # run parameters, so the stored attrs must carry the resolved id, not None.
    args.model_id = args.model_id or "amazon/chronos-2"
    # Same reasoning for dtype: main() resolves an unset --inference-dtype from the adapter's
    # own default before recording run parameters, so the stub must match or every reuse test
    # below sees a spurious "inference_dtype changed" and rebuilds.
    args.inference_dtype = args.inference_dtype or "float16"
    attrs = {**measure_locality._config(vars(args)).run_parameters(), **locality_input_identity(sae)}
    if old_format:
        attrs = {key: value for key, value in attrs.items() if key not in _LATER_RUN_PARAMETERS}
    write_locality(
        sae,
        d_sae=D_SAE,
        scope_labels=["hop 0"],
        scores=args.max_hops + 1,
        attrs=attrs,
        hdf5_path=hdf5_path,
        activation_key="encoder_block_9",
    )
    return hdf5_path


def _run_measure_locality(sae: Path, hdf5_path: Path, argv: list[str]) -> bool:
    """``measure_locality.main`` with the first expensive step replaced by a sentinel raise."""
    with mock.patch("zeitgeist.locality.measure.load_feature_firing_index", side_effect=ReachedTheWork):
        return measure_locality.main(["--sae-path", str(sae), "--hdf5-path", str(hdf5_path), *_DEFAULT_DEVICES, *argv])


def test_locality_reuses_results_measured_with_the_same_parameters(tmp_sae: Path) -> None:
    hdf5_path = _locality_fixture(tmp_sae, ["--readout", "ratio", "--seed", "7"])
    before = read_group_attrs(tmp_sae, "locality")

    assert _run_measure_locality(tmp_sae, hdf5_path, ["--readout", "ratio", "--seed", "7"]) is False

    assert read_group_attrs(tmp_sae, "locality") == before


@pytest.mark.parametrize(
    "changed",
    [
        ["--perturbation", "shuffle"],
        ["--max-hops", "1"],
        ["--readout", "fired"],
        ["--example-selection", "corpus"],
        ["--ratio-tolerance", "0.25"],
        ["--seed", "1"],
        ["--amplitude-frac", "0.5"],
    ],
    ids=lambda flags: flags[0].lstrip("-"),
)
def test_locality_remeasures_when_a_parameter_changes(tmp_sae: Path, changed: list[str]) -> None:
    """Every knob here changes what "local" means -- see docs/locality_measures.md §3b.

    The sweep moved the share called local by 15x across perturbation strengths and by 6x
    across example-selection policies, so silently keeping the stored verdicts for a changed
    question is how a re-run reports the previous recipe's numbers.
    """
    hdf5_path = _locality_fixture(tmp_sae, ["--readout", "ratio", "--seed", "7"])

    with pytest.raises(ReachedTheWork):
        _run_measure_locality(tmp_sae, hdf5_path, ["--readout", "ratio", "--seed", "7", *changed])


def test_locality_remeasures_after_the_firing_index_is_rebuilt(tmp_sae: Path) -> None:
    """``build-index --force`` hands the stage a different example set under unchanged knobs."""
    hdf5_path = _locality_fixture(tmp_sae, ["--seed", "7"])
    with h5py.File(tmp_sae / FEATURE_ANALYSIS_FILENAME, "a") as file:
        file.require_group("firing_index").attrs["built_at"] = "2026-10-01T00:00:00+00:00"

    with pytest.raises(ReachedTheWork):
        _run_measure_locality(tmp_sae, hdf5_path, ["--seed", "7"])


def test_locality_remeasures_when_the_sae_weights_change(tmp_sae: Path) -> None:
    """A retrained SAE replaces its weights in place; the path alone would not notice."""
    hdf5_path = _locality_fixture(tmp_sae, ["--seed", "7"])
    (tmp_sae / SAE_WEIGHTS_FILENAME).write_bytes(b"retrained")

    with pytest.raises(ReachedTheWork):
        _run_measure_locality(tmp_sae, hdf5_path, ["--seed", "7"])


def test_an_old_format_locality_group_is_adopted_once_then_checked_strictly(tmp_sae: Path) -> None:
    """Fix the staleness check without recomputing existing artifacts: a group written before the
    input identity joined the key is reused (not re-measured on every checkpoint) and stamped with
    the current identity, after which a real change to the inputs does trigger a re-measure."""
    hdf5_path = _locality_fixture(tmp_sae, ["--seed", "7"], old_format=True)
    assert not _LATER_RUN_PARAMETERS & set(read_group_attrs(tmp_sae, "locality"))

    assert _run_measure_locality(tmp_sae, hdf5_path, ["--seed", "7"]) is False

    stamped = read_group_attrs(tmp_sae, "locality")
    assert set(stamped) >= _LATER_RUN_PARAMETERS
    assert stamped["sae_weights_sha256"] == locality_input_identity(tmp_sae)["sae_weights_sha256"]
    assert stamped["rho"] == RHO
    # From now on the stamped identity is compared like any other knob.
    (tmp_sae / SAE_WEIGHTS_FILENAME).write_bytes(b"retrained")
    with pytest.raises(ReachedTheWork):
        _run_measure_locality(tmp_sae, hdf5_path, ["--seed", "7"])


def test_an_old_format_group_answering_a_different_question_is_remeasured(tmp_sae: Path) -> None:
    """The grace only covers the missing keys; a stored knob that disagrees still rebuilds."""
    hdf5_path = _locality_fixture(tmp_sae, ["--seed", "7"], old_format=True)

    with pytest.raises(ReachedTheWork):
        _run_measure_locality(tmp_sae, hdf5_path, ["--seed", "8"])
    assert not _LATER_RUN_PARAMETERS & set(read_group_attrs(tmp_sae, "locality")), "nothing stamped"


def test_locality_reuse_ignores_how_the_work_was_spread(tmp_sae: Path) -> None:
    """Sharding is not part of the question. Re-running on more GPUs must not invalidate a result.

    True of the numbers too, since the seed is keyed per (seed, perturbation, hop, feature)
    rather than per shard.
    """
    hdf5_path = _locality_fixture(tmp_sae, ["--seed", "7"])

    assert _run_measure_locality(tmp_sae, hdf5_path, ["--seed", "7", "--devices", "cuda:1"]) is False


# --- resuming across a different --devices count ---------------------------------------------


def _part(path: Path, feature_ids: list[int], done_hops: list[int], parameters: str = "p") -> Path:
    """A shard holding ``feature_ids``, each measured through ``done_hops`` hops (score = id + hop / 10)."""
    n_hops = 3
    ids = np.asarray(feature_ids, dtype=np.int64)
    done = np.arange(n_hops)[None, :] < np.asarray(done_hops)[:, None]
    scores = np.where(done, ids[:, None] + np.arange(n_hops)[None, :] / 10, np.nan).astype(np.float32)
    _save_part(path, ids, np.zeros(len(ids), np.int8), scores, np.full(len(ids), 5, np.int64), done, parameters)
    return path


def test_resuming_takes_each_features_row_from_whichever_shard_holds_it(tmp_path: Path) -> None:
    """Rows are per feature: a shard written for one device layout feeds a run with another."""
    two_devices = [_part(tmp_path / "a.npz", [0, 1], [3, 3]), _part(tmp_path / "b.npz", [2, 3], [3, 1])]

    scopes, scores, example_counts, done = _resumed_state(two_devices, np.array([0, 1, 2, 3, 4]), 2, "p")

    assert done.all(axis=1).tolist() == [True, True, True, False, False]
    assert done[3].tolist() == [True, False, False]
    assert scores[1, 2] == np.float32(1.2) and scores[3, 0] == np.float32(3.0) and np.isnan(scores[4]).all()
    assert example_counts.tolist() == [5, 5, 5, 5, 0]
    assert scopes.tolist() == [0, 0, 0, 0, -1]


def test_resuming_prefers_the_furthest_along_row_and_skips_other_questions(tmp_path: Path) -> None:
    behind = _part(tmp_path / "attempt0.npz", [7], [1])
    ahead = _part(tmp_path / "attempt1.npz", [7], [3])
    other_question = _part(tmp_path / "other.npz", [7, 8], [3, 3], parameters="different")

    for order in ([behind, ahead, other_question], [other_question, ahead, behind]):
        _, _, _, done = _resumed_state(order, np.array([7, 8]), 2, "p")
        assert done.sum(axis=1).tolist() == [3, 0]


@pytest.fixture
def faked_workers(tmp_sae: Path):
    """``run_locality_measurement`` with its GPU parts replaced: the firing index, and a serial in-process worker.

    The fake worker resumes through the real :func:`_resumed_state`, "measures" every feature still
    pending (score = feature id) and records which those were in ``measured``; ``crash_after`` makes
    a worker die after finishing that many features, leaving its shard partial as a killed run would.
    """

    Fake = SimpleNamespace(measured=[], crash_after={})

    def worker(config):
        scopes, scores, example_counts, done = _resumed_state(
            [Path(path) for path in config.resume_from], config.feature_ids, config.max_hops, config.run_parameters_json
        )
        part = Path(config.part_path)
        n_measured = 0
        for row, feature_id in enumerate(config.feature_ids):
            if done[row].all():
                continue
            if Fake.crash_after.get(config.worker_id) == n_measured:
                raise RuntimeError("killed")
            Fake.measured.append(int(feature_id))
            n_measured += 1
            scores[row], done[row], example_counts[row], scopes[row] = float(feature_id), True, 5, 0
            _save_part(part, config.feature_ids, scopes, scores, example_counts, done, config.run_parameters_json)
        _save_part(part, config.feature_ids, scopes, scores, example_counts, done, config.run_parameters_json)
        return str(part), "{}"

    @contextmanager
    def firing_index(_path):
        yield mock.Mock(frequent_ids=np.arange(6), d_sae=D_SAE)

    write_cfg(tmp_sae)
    with (
        mock.patch("zeitgeist.locality.measure._measure_worker", worker),
        mock.patch("zeitgeist.locality.measure.run_shards", lambda fn, configs: [fn(c) for c in configs]),
        mock.patch("zeitgeist.locality.measure.load_feature_firing_index", firing_index),
    ):
        yield Fake


def test_locality_resumes_with_a_different_devices_count(tmp_sae: Path, faked_workers) -> None:
    """A two-device run killed part way is finished on one device, with no ``--force`` and no repeated work."""
    args = parse_cli(measure_locality.command, "--sae-path", str(tmp_sae), "--hdf5-path", "c.h5", "--devices", "cpu")
    config = measure_locality._config(vars(args))
    output = tmp_sae / FEATURE_ANALYSIS_FILENAME

    faked_workers.crash_after = {1: 1}  # worker 1 (features 3, 4, 5) dies once feature 3 is done
    with pytest.raises(RuntimeError, match="killed"):
        run_locality_measurement(tmp_sae, tmp_sae / "c.h5", output, config, devices=["cuda:0", "cuda:1"])
    assert sorted(faked_workers.measured) == [0, 1, 2, 3]

    faked_workers.measured.clear()
    faked_workers.crash_after = {}
    assert run_locality_measurement(tmp_sae, tmp_sae / "c.h5", output, config, devices=["cuda:0"]) is True

    assert sorted(faked_workers.measured) == [4, 5]
    feature_ids, _, scores, _ = load_locality_scores(tmp_sae)
    assert feature_ids.tolist() == [0, 1, 2, 3, 4, 5]
    assert scores[:, 0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert not list(tmp_sae.glob("*.locality.parts")), "parts directory is cleaned up after a finished run"
