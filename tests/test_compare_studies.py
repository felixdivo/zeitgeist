"""Which checkpoints a one-knob study draws: the selection rules are the easy part to get wrong."""

import math
import warnings

import numpy as np
import pandas as pd

from zeitgeist.compare.checkpoints import AXES, METRICS
from zeitgeist.compare.studies import (
    STUDIES_BY_NAME,
    _layer_color,
    _studied_layers,
    baseline_for,
    render_study,
    select_study,
)

_BASELINE = baseline_for("amazon/chronos-2")
_MIX = _BASELINE["data-mix"]


def _row(name: str, **overrides) -> dict:
    row = {axis.name: math.nan for axis in AXES}
    row.update(
        name=name,
        layer=7.0,
        model="amazon/chronos-2",
        **{"sae-type": "tsae", "data-mix": _MIX, "contrastive-coef": 0.05, "temperature": 0.05},
        expansion=4.0,
        k=4.0,
        steps=100_000.0,
    )
    row.update(overrides)
    return row


_FRAME = pd.DataFrame(
    [
        _row("baseline_l7"),
        _row("baseline_l3", layer=3.0),
        _row("k8_l7", k=8.0),
        _row("x8_l7", expansion=8.0),
        _row("cc02_l7", **{"contrastive-coef": 0.2}),
        _row("batchtopk_l7", **{"sae-type": "batchtopk", "contrastive-coef": math.nan, "temperature": math.nan}),
        _row("synth_l7", model="autogluon/chronos-2-synth"),
        _row("bolt_l7", model="amazon/chronos-bolt-base"),
    ]
)


def _names(study: str) -> set[str]:
    return set(select_study(_FRAME, STUDIES_BY_NAME[study], _BASELINE)["name"])


def test_a_study_holds_every_other_knob_at_baseline() -> None:
    """The k study must not pick up the expansion or contrastive variants that share its layer."""
    assert _names("k") == {"baseline_l7", "baseline_l3", "k8_l7"}


def test_a_contrastive_ablation_never_passes_as_the_baseline_t_sae() -> None:
    assert "cc02_l7" not in _names("sae-type")
    assert _names("contrastive") == {"baseline_l7", "baseline_l3", "cc02_l7"}


def test_an_architecture_specific_knob_cannot_disqualify_another_architecture() -> None:
    """BatchTopK has no contrastive coefficient (NaN), which must not count as off-baseline."""
    assert "batchtopk_l7" in _names("sae-type")
    assert "batchtopk_l7" not in _names("k")


def test_the_model_study_is_restricted_to_its_listed_models() -> None:
    assert _names("model") == {"baseline_l7", "baseline_l3", "synth_l7"}


def test_the_cli_study_choices_mirror_the_library() -> None:
    """The CLI keeps a literal copy so ``--help`` stays import-light; it must not drift."""
    from zeitgeist.cli.compare.studies import _STUDY_NAMES

    assert tuple(STUDIES_BY_NAME) == _STUDY_NAMES


def test_studied_layers_are_the_ones_holding_two_settings() -> None:
    selected = select_study(_FRAME, STUDIES_BY_NAME["k"], _BASELINE)
    assert _studied_layers(selected, STUDIES_BY_NAME["k"]) == [7.0]


def _metric_frame() -> pd.DataFrame:
    """A baseline on layers 0 (the model input) to 12 and a BatchTopK variant on three of them."""
    rows = [_row(f"baseline_l{layer}", layer=float(layer)) for layer in range(13)]
    rows += [
        _row(f"batchtopk_l{layer}", layer=layer, **{"sae-type": "batchtopk", "contrastive-coef": math.nan})
        for layer in (3.0, 7.0, 11.0)
    ]
    frame = pd.DataFrame(rows)
    rng = np.random.default_rng(0)
    for column in {metric.column for metric in METRICS}:
        frame[column] = rng.uniform(0.05, 0.6, len(frame))
    return frame


def test_a_layer_zero_baseline_renders_without_warnings(tmp_path) -> None:
    frame = _metric_frame()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        written, _ = render_study(frame, STUDIES_BY_NAME["sae-type"], _BASELINE, tmp_path)
    assert (tmp_path / "by_layer.pdf") in written and (tmp_path / "summary.pdf") in written
    assert _layer_color(0.0, 12) != _layer_color(1.0, 12)


def test_a_category_with_no_value_on_its_layers_gets_no_bar_and_no_warning(tmp_path) -> None:
    """Regression: nanmean over an all-NaN metric warned "Mean of empty slice"."""
    frame = _metric_frame()
    frame.loc[frame["sae-type"] == "batchtopk", "locality_hop0"] = math.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        written, _ = render_study(frame, STUDIES_BY_NAME["sae-type"], _BASELINE, tmp_path)
    assert (tmp_path / "summary.pdf") in written
