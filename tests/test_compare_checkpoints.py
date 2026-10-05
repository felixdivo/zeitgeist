"""Unit tests for the tricky, non-obvious parts of the checkpoint comparison tool.

Synthetic cfg dicts and hand-built tidy frames only -- no real checkpoints or HDF5 fixtures, since
the parts worth testing here (axis extraction, series labelling, the metric NaN-on-missing-stage
path, output path resolution) don't need a real ``feature_analysis.h5`` to exercise.
"""

import json
import logging
import math
from pathlib import Path

import h5py
import pandas as pd
import pytest

from zeitgeist.compare import checkpoints
from zeitgeist.compare.checkpoints import (
    AXES,
    AXES_BY_NAME,
    METRICS,
    _fraction_class,
    _locality_hop0,
    _render_metric_figure,
    _series_assignment,
    _series_sort_key,
    build_metrics_frame,
    checkpoint_name,
    discover_checkpoints,
    filter_checkpoints,
    parse_filters,
    resolve_output_dir,
)
from zeitgeist.features.summary import LatentSummary

_COMPUTE = {metric.column: metric.compute for metric in METRICS}
_fraction_mono, _fraction_duo, _fraction_mono_duo = (
    _COMPUTE[column] for column in ("fraction_mono", "fraction_duo", "fraction_mono_duo")
)

#: Every axis but "probing-data" ignores its sae_path argument; this stands in for it.
_UNUSED_SAE_PATH = Path("/unused/sae")


def _cfg(
    *,
    hook_name: str = "encoder_block_9",
    d_in: int = 768,
    d_sae: int = 4608,
    k: float = 8.0,
    training_data: str | None = None,
) -> dict:
    metadata = {"hook_name": hook_name, "model_name": "amazon/chronos-2"}
    if training_data is not None:
        metadata["training_data"] = training_data
    return {
        "d_in": d_in,
        "d_sae": d_sae,
        "k": k,
        "architecture": "batchtopk",
        "metadata": metadata,
    }


def test_layer_axis_is_the_hook_names_block_index_plus_one() -> None:
    """Layers are counted from 1 in every figure, filter and CSV; blocks in hook names from 0."""
    axis = AXES_BY_NAME["layer"]
    assert axis.extract(_cfg(hook_name="encoder_block_9"), _UNUSED_SAE_PATH) == 10.0
    assert axis.extract(_cfg(hook_name="encoder_block_0"), _UNUSED_SAE_PATH) == 1.0
    assert axis.format_value(10.0) == "layer 10"


def test_layer_axis_numbers_the_model_input_layer_zero() -> None:
    """An SAE on the residual stream entering block 0 is layer 0, below every block's layer."""
    assert AXES_BY_NAME["layer"].extract(_cfg(hook_name="encoder_block_input"), _UNUSED_SAE_PATH) == 0.0


def test_a_legacy_checkpoint_missing_axes_logs_no_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Regression: every unanswerable axis logged a warning, once per pass (three passes per run)."""
    sae_path = tmp_path / "run" / "final" / "inference"
    _write_cfg(sae_path, _cfg())  # no steps/data-mix provenance, no analysis file for probing-data
    with caplog.at_level(logging.DEBUG, logger=checkpoints.logger.name):
        values = checkpoints._extract_axis_values(checkpoints.load_training_cfg(sae_path), sae_path)
    assert {"steps", "data-mix", "probing-data"}.isdisjoint(values)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(caplog.records) == 1  # one debug line for the checkpoint, naming every missing axis
    assert all(name in caplog.records[0].getMessage() for name in ("steps", "data-mix", "probing-data"))


def test_expansion_axis_extract_divides_d_sae_by_d_in() -> None:
    axis = AXES_BY_NAME["expansion"]
    assert axis.extract(_cfg(d_in=768, d_sae=4608), _UNUSED_SAE_PATH) == 6.0
    assert axis.format_value(6.0) == r"6$\times$"


def test_contrastive_axes_are_nan_for_architectures_without_them() -> None:
    """Not a KeyError: a BatchTopK SAE has no contrastive loss, which is "not applicable"."""
    tsae = {**_cfg(), "architecture": "tsae", "contrastive_coefficient": 0.2, "temperature": 1.0}
    assert AXES_BY_NAME["contrastive-coef"].extract(tsae, _UNUSED_SAE_PATH) == 0.2
    assert AXES_BY_NAME["temperature"].extract(tsae, _UNUSED_SAE_PATH) == 1.0
    assert math.isnan(AXES_BY_NAME["contrastive-coef"].extract(_cfg(), _UNUSED_SAE_PATH))


def test_k_axis_extract_and_format_drop_trailing_zero() -> None:
    axis = AXES_BY_NAME["k"]
    assert axis.extract(_cfg(k=8.0), _UNUSED_SAE_PATH) == 8.0
    assert axis.format_value(8.0) == "k=8"


def test_categorical_axes_extract_architecture_and_model() -> None:
    cfg = _cfg()
    assert AXES_BY_NAME["sae-type"].extract(cfg, _UNUSED_SAE_PATH) == "batchtopk"
    assert AXES_BY_NAME["model"].extract(cfg, _UNUSED_SAE_PATH) == "amazon/chronos-2"


def test_data_mix_axis_reads_the_provenance_stamp() -> None:
    """The axis separating checkpoints that differ *only* in what they were trained on.

    Every other axis comes from a field every checkpoint has. ``metadata.training_data`` is only
    stamped by training runs after provenance recording was added (every architecture, every
    entry point -- see ``common_sae_kwargs``), so the axis must raise for a checkpoint trained
    before that rather than inventing a value -- ``build_metrics_frame`` turns that into a NaN,
    which is what keeps the column out of ``_varying_axes`` and so out of every other axis's
    legend.
    """
    axis = AXES_BY_NAME["data-mix"]
    assert (
        axis.extract(_cfg(training_data="kernel_synth_1m+tsmixup_10m"), _UNUSED_SAE_PATH)
        == "kernel_synth_1m+tsmixup_10m"
    )
    assert axis.format_value("kernel_synth_1m") == "KernelSynth 1M"
    with pytest.raises(KeyError):
        axis.extract(_cfg(), _UNUSED_SAE_PATH)


def _frame(rows: list[dict]) -> pd.DataFrame:
    """A metrics frame like ``build_metrics_frame`` builds one: every axis has a column.

    Axes a checkpoint cannot answer land as NaN there rather than being absent, so rows here
    default the same way -- ``data-mix``/``steps`` are NaN for anything outside the mix study.
    """
    defaults = {axis.name: math.nan for axis in AXES}
    return pd.DataFrame([{**defaults, **row} for row in rows])


def test_series_labels_only_include_varying_axes() -> None:
    rows = [
        {"layer": 3.0, "expansion": 4.0, "k": 4.0, "sae-type": "batchtopk", "model": "amazon/chronos-2"},
        {"layer": 3.0, "expansion": 4.0, "k": 6.0, "sae-type": "batchtopk", "model": "amazon/chronos-2"},
        {"layer": 7.0, "expansion": 6.0, "k": 4.0, "sae-type": "batchtopk", "model": "amazon/chronos-2"},
        {"layer": 7.0, "expansion": 6.0, "k": 6.0, "sae-type": "batchtopk", "model": "amazon/chronos-2"},
    ]
    keys, labels = _series_assignment(_frame(rows), "k")
    # sae-type and model are constant, so only layer+expansion enter the label.
    assert set(labels.values()) == {r"layer 3, 4$\times$", r"layer 7, 6$\times$"}
    assert keys.nunique() == 2


def test_an_axis_no_checkpoint_answers_never_reaches_a_legend() -> None:
    """A NaN-everywhere axis is not a varying one: dropna keeps ``data-mix`` out of the label."""
    rows = [
        {"layer": 3.0, "expansion": 6.0, "k": 4.0, "sae-type": "batchtopk", "model": "amazon/chronos-2"},
        {"layer": 7.0, "expansion": 6.0, "k": 4.0, "sae-type": "batchtopk", "model": "amazon/chronos-2"},
    ]
    _, labels = _series_assignment(_frame(rows), "k")
    assert set(labels.values()) == {"layer 3", "layer 7"}


def test_data_mix_separates_checkpoints_identical_on_every_other_axis() -> None:
    """The whole point of the axis: three runs that differ only in what they were trained on."""
    common = {"layer": 7.0, "expansion": 4.0, "k": 4.0, "sae-type": "batchtopk", "model": "amazon/chronos-2"}
    rows = [{**common, "data-mix": mix} for mix in ("kernel_synth_1m", "kernel_synth_1m+tsmixup_10m")]
    keys, labels = _series_assignment(_frame(rows), "data-mix")
    # Every other axis is constant, so the mixes are the x-axis, not the legend.
    assert keys.nunique() == 1
    assert set(labels.values()) == {""}


def test_an_axis_that_does_not_apply_is_left_out_of_that_rows_label() -> None:
    """A partly-populated axis must not put a missing value in anyone's legend entry.

    ``steps`` and ``data-mix`` are stamped only by the training-data-mix study. Once its runs share
    a comparison with the rest of the fleet those axes *vary*, so they enter the label -- and the
    rows that never had them would otherwise be formatted straight through `int(nan)`.
    """
    common = {"layer": 7.0, "expansion": 4.0, "k": 4.0, "sae-type": "batchtopk", "model": "amazon/chronos-2"}
    rows = [
        {**common},  # an ordinary checkpoint: no steps stamped at all
        {**common, "steps": 15625.0},
        {**common, "steps": 78125.0},  # two values, so `steps` varies and enters the label
    ]
    _, labels = _series_assignment(_frame(rows), "k")

    assert set(labels.values()) == {"", "15,625 steps", "78,125 steps"}


def test_series_order_survives_a_categorical_axis_mixing_values_and_gaps() -> None:
    """Sorting the raw keys would compare a str against a NaN float and raise."""
    common = {"layer": 7.0, "expansion": 4.0, "k": 4.0, "sae-type": "batchtopk", "model": "amazon/chronos-2"}
    rows = [
        {**common},
        {**common, "data-mix": "kernel_synth_1m"},
        {**common, "data-mix": "kernel_synth_1m+tsmixup_10m"},
    ]
    keys, _ = _series_assignment(_frame(rows), "k")
    ordered = sorted(keys.unique(), key=_series_sort_key)

    # Missing last, present values in their own order.
    assert [k[0] for k in ordered[:2]] == ["kernel_synth_1m", "kernel_synth_1m+tsmixup_10m"]
    assert math.isnan(ordered[-1][0])


def test_series_assignment_constant_everything_gives_one_unlabelled_series() -> None:
    rows = [
        {"layer": 3.0, "expansion": 6.0, "k": 4.0, "sae-type": "batchtopk", "model": "amazon/chronos-2"},
        {"layer": 3.0, "expansion": 6.0, "k": 6.0, "sae-type": "batchtopk", "model": "amazon/chronos-2"},
    ]
    keys, labels = _series_assignment(_frame(rows), "k")
    assert keys.nunique() == 1
    assert set(labels.values()) == {""}


def _summary(**overrides) -> LatentSummary:
    base = dict(
        n_latents=4608,
        n_dead=3738,
        n_rare=0,
        n_common=870,
        n_dense=0,
        mono=306,
        duo=183,
        poly=374,
        too_few_patches=7,
        scope_counts={"hop 0": 189, "hop 1": 114, "hop 2": 39, "hop 3": 29, "nonlocal": 499},
        untestable=4,
    )
    base.update(overrides)
    return LatentSummary(**base)


def test_metric_values_on_a_fully_populated_summary() -> None:
    summary = _summary()
    assert _fraction_class(summary, cls="dead") == 3738 / 4608
    assert _fraction_class(summary, cls="common") == 870 / 4608
    assert summary.n_frequent == 870
    assert _fraction_mono(summary) == 306 / 870
    assert _fraction_duo(summary) == 183 / 870
    assert _fraction_mono_duo(summary) == (306 + 183) / 870
    assert _locality_hop0(summary) == 189 / 870


def test_metrics_are_nan_when_geometricity_never_ran() -> None:
    summary = _summary(mono=0, duo=0, poly=0, too_few_patches=0)
    assert math.isnan(_fraction_mono(summary))
    assert math.isnan(_fraction_duo(summary))
    assert math.isnan(_fraction_mono_duo(summary))
    # The frequency-class fractions never depend on geometricity having run.
    assert not math.isnan(_fraction_class(summary, cls="dead"))
    assert not math.isnan(_fraction_class(summary, cls="common"))


def test_locality_hop0_is_nan_when_locality_never_ran() -> None:
    summary = _summary(scope_counts={})
    assert math.isnan(_locality_hop0(summary))


def test_locality_hop0_is_zero_not_nan_when_measured_but_no_hop0_hits() -> None:
    summary = _summary(scope_counts={"nonlocal": 870})
    assert _locality_hop0(summary) == 0.0


def test_fraction_metrics_nan_when_no_frequent_latents() -> None:
    summary = _summary(
        n_dead=4608, n_rare=0, n_common=0, n_dense=0, mono=0, duo=0, poly=0, too_few_patches=0, scope_counts={}
    )
    assert math.isnan(_fraction_mono(summary))
    assert math.isnan(_locality_hop0(summary))


def _plant(root: Path, *rels: str) -> None:
    for rel in rels:
        path = root / rel
        path.mkdir(parents=True)
        (path / "feature_analysis.h5").touch()


def test_discover_skips_snapshots_and_scratch_trees(tmp_path: Path) -> None:
    """Only ``final/inference`` counts. A mid-training snapshot would double-count a run
    that is already present, and a ``_``-prefixed tree is pipeline scratch, not an experiment."""
    _plant(
        tmp_path,
        "batchtopk_block_2/final/inference",
        "batchtopk_block_2/248889344/inference",  # pre-anneal snapshot of the same run
        "_caption_stage_block_2/final/inference",  # scratch staging tree
    )

    assert discover_checkpoints(tmp_path) == [tmp_path / "batchtopk_block_2/final/inference"]


def test_discover_finds_runs_nested_below_a_base_model_or_study(tmp_path: Path) -> None:
    """Runs are not all siblings, and a one-level glob dropped whole fleets without saying so.

    A base model's runs sit at ``<model>/<run>/final/inference`` and the mix study's at
    ``training-data-mixes/<arm>/<run>/final/inference``; both were invisible before, which showed up
    only as a comparison that came out smaller than the tree.
    """
    _plant(
        tmp_path,
        "batchtopk_block_2/final/inference",
        "chronos_bolt/batchtopk_block_10/final/inference",
        "training-data-mixes/varying-length/kernel_synth/final/inference",
    )

    assert discover_checkpoints(tmp_path) == [
        tmp_path / "batchtopk_block_2/final/inference",
        tmp_path / "chronos_bolt/batchtopk_block_10/final/inference",
        tmp_path / "training-data-mixes/varying-length/kernel_synth/final/inference",
    ]


def test_discover_skips_a_skipped_prefix_at_any_depth(tmp_path: Path) -> None:
    """The skip applies to every component below the root, not just the run directory.

    Searching at depth means a scratch or machinery directory can sit *above* a run as easily as at
    it -- ``.claude/worktrees/...`` and ``_staging/...`` both hold real-looking checkpoints.
    """
    _plant(
        tmp_path,
        "chronos_bolt/batchtopk_block_1/final/inference",
        "_staging/batchtopk_block_1/final/inference",
        "chronos_bolt/_scratch/final/inference",
        ".claude/worktrees/wip/batchtopk_block_1/final/inference",
        "chronos_bolt/.tmp/final/inference",
    )

    assert discover_checkpoints(tmp_path) == [tmp_path / "chronos_bolt/batchtopk_block_1/final/inference"]


def test_checkpoint_name_qualifies_only_as_far_as_the_tree_requires(tmp_path: Path) -> None:
    """Names must be unique within the compared set without getting longer than they need to be.

    The same run name recurs across base models and across the mix study's arms -- the same recipe
    trained on different things -- so an unqualified name would give two rows the same identity.
    """
    flat = tmp_path / "batchtopk_block_10/final/inference"
    nested = tmp_path / "chronos_bolt/batchtopk_block_10/final/inference"
    snapshot = tmp_path / "batchtopk_block_10/248889344/inference"

    assert checkpoint_name(flat, tmp_path) == "batchtopk_block_10"
    assert checkpoint_name(nested, tmp_path) == "chronos_bolt/batchtopk_block_10"
    assert checkpoint_name(flat, tmp_path) != checkpoint_name(nested, tmp_path)
    # A snapshot keeps its step, so it never collides with its own run's final export.
    assert checkpoint_name(snapshot, tmp_path) == "batchtopk_block_10/248889344"
    # No root, or a path outside it: the historical tail-only behaviour.
    assert checkpoint_name(nested) == "batchtopk_block_10"
    assert checkpoint_name(nested, tmp_path / "elsewhere") == "batchtopk_block_10"


def test_steps_axis_reads_the_provenance_stamp() -> None:
    """Same provenance field and same rationale as the ``data-mix`` axis above: a checkpoint
    trained before provenance recording was added has no ``metadata.total_training_steps``, so
    it must raise (landing a NaN via ``build_metrics_frame``) rather than inventing a value."""
    axis = AXES_BY_NAME["steps"]
    cfg = _cfg(training_data="kernel_synth_1m")
    cfg["metadata"]["total_training_steps"] = 78125

    assert axis.extract(cfg, _UNUSED_SAE_PATH) == 78125.0
    assert axis.format_value(78125.0) == "78,125 steps"
    with pytest.raises(KeyError):
        axis.extract(_cfg(), _UNUSED_SAE_PATH)


def test_probing_data_axis_reads_the_analysis_files_root_attr(tmp_path: Path) -> None:
    """Unlike every other axis, this one reads ``sae_path`` -- the value lives in
    ``feature_analysis.h5``'s root attrs (see ``set_root_provenance``), not in ``cfg.json``."""
    sae = tmp_path / "sae"
    sae.mkdir()
    with h5py.File(sae / "feature_analysis.h5", "w") as f:
        f.attrs["probing_data"] = "kernel_synth_1m+tsmixup_10m"

    axis = AXES_BY_NAME["probing-data"]
    assert axis.extract(_cfg(), sae) == "kernel_synth_1m+tsmixup_10m"
    assert axis.format_value("kernel_synth_1m") == "KernelSynth 1M"


def test_probing_data_axis_raises_for_a_checkpoint_that_predates_the_attr(tmp_path: Path) -> None:
    sae = tmp_path / "sae"
    sae.mkdir()
    with h5py.File(sae / "feature_analysis.h5", "w") as f:
        f.attrs["hdf5_path"] = "/data/training_corpus_kernel_synth_1m_encoder_block_6.hdf5"

    with pytest.raises(KeyError):
        AXES_BY_NAME["probing-data"].extract(_cfg(), sae)


def test_resolve_output_dir() -> None:
    assert resolve_output_dir(Path("checkpoints"), "k") == Path("checkpoints/comparisons/by-k")


def test_resolve_output_dir_subset_uses_a_separate_root() -> None:
    """A filtered run must never land on the same path as the unfiltered fleet-wide comparison."""
    assert resolve_output_dir(Path("checkpoints"), "k", subset=True) == Path("checkpoints/comparisons-subset/by-k")


def test_parse_filters_splits_axis_and_comma_separated_values() -> None:
    assert parse_filters(["model=amazon/chronos-2", "k=8,16"]) == {
        "model": ["amazon/chronos-2"],
        "k": ["8", "16"],
    }


def test_parse_filters_rejects_unknown_axis() -> None:
    with pytest.raises(ValueError, match="Unknown axis"):
        parse_filters(["not-an-axis=1"])


def test_parse_filters_rejects_repeated_axis() -> None:
    with pytest.raises(ValueError, match="given more than once"):
        parse_filters(["k=8", "k=16"])


def _write_cfg(sae_path: Path, cfg: dict) -> None:
    sae_path.mkdir(parents=True)
    (sae_path.parent / "cfg.json").write_text(json.dumps(cfg))


def test_filter_checkpoints_ands_across_axes_and_ors_within_one(tmp_path: Path) -> None:
    keep = tmp_path / "keep" / "final" / "inference"
    wrong_k = tmp_path / "wrong_k" / "final" / "inference"
    wrong_block = tmp_path / "wrong_block" / "final" / "inference"
    _write_cfg(keep, _cfg(hook_name="encoder_block_2", k=8.0))
    _write_cfg(wrong_k, _cfg(hook_name="encoder_block_2", k=32.0))
    _write_cfg(wrong_block, _cfg(hook_name="encoder_block_9", k=8.0))

    result = filter_checkpoints([keep, wrong_k, wrong_block], parse_filters(["layer=3", "k=8,16"]))

    assert result == [keep]


def test_filter_checkpoints_categorical_matches_raw_string(tmp_path: Path) -> None:
    sae_path = tmp_path / "run" / "final" / "inference"
    _write_cfg(sae_path, _cfg())

    assert filter_checkpoints([sae_path], parse_filters(["model=amazon/chronos-2"])) == [sae_path]
    assert filter_checkpoints([sae_path], parse_filters(["model=some-other-model"])) == []


def test_filter_checkpoints_drops_axis_not_applicable_to_a_checkpoint(tmp_path: Path) -> None:
    """``steps`` only applies to the training-data-mix study; a checkpoint without it must be
    excluded by a ``--filter steps=...``, not kept vacuously."""
    sae_path = tmp_path / "run" / "final" / "inference"
    _write_cfg(sae_path, _cfg())

    assert filter_checkpoints([sae_path], parse_filters(["steps=1000"])) == []


def test_filter_checkpoints_no_filters_is_a_no_op(tmp_path: Path) -> None:
    sae_path = tmp_path / "run" / "final" / "inference"
    assert filter_checkpoints([sae_path], {}) == [sae_path]


_FVU_METRIC = next(m for m in METRICS if m.stem == "fvu")


def test_render_metric_figure_logs_a_multi_row_collision_instead_of_dropping_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Two checkpoints identical on every axis but for ``fvu`` used to silently collapse to one
    plotted point (``.iloc[0]``, no warning) -- whichever discovery sorted first won, and the
    dropped point stayed in metrics.csv with no way to tell the CSV and the PDF had diverged.
    This is the "else" (multi-category) branch of ``_render_metric_figure``; both rows land on the
    same (single) category and the same (single, unlabelled) series, since nothing varies here."""
    rows = [
        {
            "name": "run_a",
            "layer": 3.0,
            "expansion": 6.0,
            "k": 4.0,
            "sae-type": "batchtopk",
            "model": "amazon/chronos-2",
            "fvu": 0.10,
        },
        {
            "name": "run_b",
            "layer": 3.0,
            "expansion": 6.0,
            "k": 4.0,
            "sae-type": "batchtopk",
            "model": "amazon/chronos-2",
            "fvu": 0.90,
        },
    ]
    frame = _frame(rows)
    axis = AXES_BY_NAME["sae-type"]

    with caplog.at_level(logging.WARNING, logger=checkpoints.logger.name):
        _render_metric_figure(frame, axis, _FVU_METRIC, tmp_path / "fvu.pdf")

    assert (tmp_path / "fvu.pdf").exists()
    messages = " ".join(caplog.messages)
    assert "run_a" in messages
    assert "run_b" in messages


def test_render_metric_figure_logs_a_collision_in_the_single_category_branch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The other cell-lookup loop: when every checkpoint shares one categorical value, the series
    become the x axis instead (see the ``len(categories) == 1`` branch). A collision there needs
    two checkpoints that share every *varying* axis, not the plotted (constant) one."""
    rows = [
        {
            "name": "block2_a",
            "layer": 3.0,
            "expansion": 6.0,
            "k": 4.0,
            "sae-type": "batchtopk",
            "model": "amazon/chronos-2",
            "fvu": 0.10,
        },
        {
            "name": "block2_b",
            "layer": 3.0,
            "expansion": 6.0,
            "k": 4.0,
            "sae-type": "batchtopk",
            "model": "amazon/chronos-2",
            "fvu": 0.90,
        },
        {
            "name": "block6",
            "layer": 7.0,
            "expansion": 6.0,
            "k": 4.0,
            "sae-type": "batchtopk",
            "model": "amazon/chronos-2",
            "fvu": 0.50,
        },
    ]
    frame = _frame(rows)
    axis = AXES_BY_NAME["sae-type"]  # every row is "batchtopk" -- one category, forcing this branch

    with caplog.at_level(logging.WARNING, logger=checkpoints.logger.name):
        _render_metric_figure(frame, axis, _FVU_METRIC, tmp_path / "fvu.pdf")

    messages = " ".join(caplog.messages)
    assert "block2_a" in messages
    assert "block2_b" in messages
    assert "block6" not in messages  # not part of any collision, shouldn't be named


def test_render_metric_figure_logs_a_collision_on_a_numeric_axis_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The numeric (line-chart) branch used to skip collision handling entirely: two checkpoints
    sharing both a series key and the plotted x value (e.g. the layer-sweep fleet and the
    training-data-mix study each training a "layer 7" run at matching step count) got plotted as
    two points at the same x on one line -- silently, with no warning -- instead of the single
    collapsed point the bar-chart branch already gave via ``cell_value``."""
    rows = [
        {
            "name": "fleet_block_6",
            "layer": 7.0,
            "expansion": 4.0,
            "k": 4.0,
            "sae-type": "batchtopk",
            "model": "amazon/chronos-2",
            "data-mix": "kernel_synth_1m+tsmixup_10m",
            "steps": 49139.0,
            "fvu": 0.10,
        },
        {
            "name": "mix_study_block_6",
            "layer": 7.0,
            "expansion": 4.0,
            "k": 4.0,
            "sae-type": "batchtopk",
            "model": "amazon/chronos-2",
            "data-mix": "kernel_synth_1m+tsmixup_10m",
            "steps": 49139.0,
            "fvu": 0.90,
        },
        {
            "name": "fleet_block_7",
            "layer": 8.0,
            "expansion": 4.0,
            "k": 4.0,
            "sae-type": "batchtopk",
            "model": "amazon/chronos-2",
            "data-mix": "kernel_synth_1m+tsmixup_10m",
            "steps": 49139.0,
            "fvu": 0.20,
        },
    ]
    frame = _frame(rows)
    axis = AXES_BY_NAME["layer"]

    with caplog.at_level(logging.WARNING, logger=checkpoints.logger.name):
        _render_metric_figure(frame, axis, _FVU_METRIC, tmp_path / "fvu.pdf")

    assert (tmp_path / "fvu.pdf").exists()
    messages = " ".join(caplog.messages)
    assert "fleet_block_6" in messages
    assert "mix_study_block_6" in messages
    assert "fleet_block_7" not in messages  # not part of any collision, shouldn't be named


def test_build_metrics_frame_keeps_reconstruction_metrics_when_the_analysis_file_is_busy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A checkpoint mid-write (``feature_analysis.h5`` holds an HDF5 lock -> ``BlockingIOError``)
    used to cost its whole row via ``continue``. But ``fvu``/``mean_mse`` come from a separate,
    usually-already-finished ``sae_core_metrics.json`` -- they were never going to be affected, so
    they must survive even though the latent-population summary can't be read."""
    sae_path = tmp_path / "batchtopk_block_2" / "final" / "inference"
    _write_cfg(sae_path, _cfg(hook_name="encoder_block_2"))

    def _raise_blocking(*_args, **_kwargs):
        raise BlockingIOError("Resource temporarily unavailable")

    monkeypatch.setattr(checkpoints, "load_feature_properties", _raise_blocking)
    monkeypatch.setattr(checkpoints, "_reconstruction_summary", lambda sae_path: {"fvu": 0.234, "mean_mse": 0.0056})

    frame = build_metrics_frame([sae_path])

    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["fvu"] == pytest.approx(0.234)
    assert row["mean_mse"] == pytest.approx(0.0056)
    # The latent-population columns are the part that was actually unreadable.
    assert math.isnan(row["n_common"])
    assert math.isnan(row["fraction_common"])


def test_emitted_filenames_are_the_published_interface() -> None:
    """The stems are the published interface -- they name the PDFs a reader goes looking for."""
    assert [metric.stem for metric in METRICS] == [
        "fraction_dead",
        "fraction_rare",
        "fraction_common",
        "fraction_dense",
        "fvu",
        "mse",
        "fraction_mono",
        "fraction_duo",
        "fraction_mono_duo",
        "locality_hop0",
    ]
