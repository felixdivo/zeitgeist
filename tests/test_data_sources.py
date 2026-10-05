"""Unit tests for ``zeitgeist.data.sources``: the series-source vocabulary (spec validation and
parsing, the ``+``-joined data labels) and the mixture plan.

The streaming training buffer built on these specs (token-volume sampling) is covered in
``test_data_streaming.py``.
"""

from __future__ import annotations

import glob
import subprocess
import sys

import numpy as np
import pytest

from zeitgeist.data.sources import (
    HDF5_SOURCES,
    SERIES_SOURCES,
    HDF5ActivationSourceSpec,
    SeriesMixturePlan,
    SeriesSourceSpec,
    corpus_stem,
    parse_source_specs,
    series_lengths,
    source_labels,
    sources_label,
)
from zeitgeist.paths import block_of_corpus, probing_data_of_corpus


def test_sources_label_joins_series_specs_in_order():
    specs = [
        SeriesSourceSpec(dataset="training_corpus_kernel_synth_1m"),
        SeriesSourceSpec(dataset="training_corpus_tsmixup_10m"),
    ]
    assert sources_label(specs) == "kernel_synth_1m+tsmixup_10m"


def test_sources_label_handles_hdf5_sources():
    hdf5_sources = HDF5_SOURCES.validate_python(
        [{"hdf5_path": "/x/training_corpus_kernel_synth_1m_encoder_block_6.hdf5", "hdf5_key": "encoder_block_6"}]
    )
    assert sources_label(hdf5_sources) == "kernel_synth_1m"


def test_sources_label_is_weight_independent():
    a = [SeriesSourceSpec(dataset="training_corpus_kernel_synth_1m", weight=1.0)]
    b = [SeriesSourceSpec(dataset="training_corpus_kernel_synth_1m", weight=5.0)]
    assert sources_label(a) == sources_label(b)


def test_corpus_stem_round_trips_with_path_helpers():
    specs = [
        SeriesSourceSpec(dataset="training_corpus_kernel_synth_1m"),
        SeriesSourceSpec(dataset="training_corpus_tsmixup_10m"),
    ]
    stem = corpus_stem(specs)
    path = f"/data/{stem}_encoder_block_6.hdf5"
    assert block_of_corpus(path) == "encoder_block_6"
    assert probing_data_of_corpus(path) == sources_label(specs)


@pytest.mark.parametrize("path", sorted(glob.glob("/workspaces/zeitgeist/data/*/training_corpus_*.hdf5")) or ["skip"])
def test_probing_data_of_corpus_parses_every_real_corpus_on_disk(path):
    if path == "skip":
        pytest.skip("no activation corpora on disk in this environment")
    label = probing_data_of_corpus(path)
    assert label and all(part for part in label.split("+"))
    block_of_corpus(path)  # must not raise


def test_parse_source_specs_bare_name():
    assert parse_source_specs("training_corpus_tsmixup_10m") == [
        SeriesSourceSpec(dataset="training_corpus_tsmixup_10m")
    ]


def test_parse_source_specs_json_list():
    raw = '[{"dataset":"a","weight":2.0},{"dataset":"gift_eval_pretrain_2k","source":"gift_pretrain","weight":0.5}]'
    parsed = parse_source_specs(raw)
    assert parsed[0] == SeriesSourceSpec(dataset="a", weight=2.0, source="chronos")
    assert parsed[1].source == "gift_pretrain"


def test_parse_source_specs_rejects_bad_json():
    with pytest.raises(ValueError, match="Invalid JSON"):
        parse_source_specs("[not json")


def test_source_specs_require_a_dataset_name_for_every_kind():
    """A chronos config or a gift_pretrain variant has no sensible default."""
    with pytest.raises(ValueError, match="dataset"):
        SERIES_SOURCES.validate_python([{"weight": 1.0}])
    with pytest.raises(ValueError, match="dataset"):
        SERIES_SOURCES.validate_python([{"source": "gift_pretrain", "weight": 1.0}])


@pytest.mark.parametrize(
    "bad",
    [
        [{"dataset": "a", "source": "nope"}],  # unknown kind
        [{"dataset": "a", "weight": 0}],  # weight must be > 0
        [{"dataset": "a", "wieght": 2}],  # a typo is refused, not silently weight 1
        [],  # an empty mixture
    ],
)
def test_source_specs_reject_malformed_entries(bad):
    with pytest.raises(ValueError):
        SERIES_SOURCES.validate_python(bad)


def test_hdf5_source_specs_fill_the_weight_and_accept_paths(tmp_path):
    (spec,) = HDF5_SOURCES.validate_python([{"hdf5_path": tmp_path / "c.h5", "hdf5_key": "block_3"}])
    assert spec == HDF5ActivationSourceSpec(hdf5_path=str(tmp_path / "c.h5"), hdf5_key="block_3", weight=1.0)
    with pytest.raises(ValueError, match="hdf5_key"):
        HDF5_SOURCES.validate_json('[{"hdf5_path": "c.h5"}]')


def test_series_lengths_read_every_row_and_respect_a_selection():
    import datasets

    ds = datasets.Dataset.from_dict({"target": [list(range(n)) for n in (3, 0, 7, 5)]})
    np.testing.assert_array_equal(series_lengths(ds), [3, 0, 7, 5])
    np.testing.assert_array_equal(series_lengths(ds.select([2, 0])), [7, 3])


def test_sources_module_imports_without_torch():
    """The spec vocabulary must stay importable without torch (it is what the config layer reads)."""
    code = "import sys, zeitgeist.data.sources; assert 'torch' not in sys.modules, 'torch was imported'"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_mixture_plan_single_source_full_dump_is_identity():
    plan = SeriesMixturePlan.build([SeriesSourceSpec(dataset="a")], n_available=[1000], seed=0, n_total=1000)
    assert (plan.source_of == 0).all()
    np.testing.assert_array_equal(plan.row_of, np.arange(1000))


def test_mixture_plan_single_source_truncation_is_a_prefix():
    """``--end-series`` on one source keeps the first N rows in order, like ``ds.select(range(N))``."""
    plan = SeriesMixturePlan.build([SeriesSourceSpec(dataset="a")], n_available=[1000], seed=0, n_total=100)
    np.testing.assert_array_equal(plan.row_of, np.arange(100))


def test_mixture_plan_quotas_track_weights():
    plan = SeriesMixturePlan.build(
        [SeriesSourceSpec(dataset="a", weight=3.0), SeriesSourceSpec(dataset="b", weight=1.0)],
        n_available=[10_000, 10_000],
        seed=0,
        n_total=1000,
    )
    assert plan.quotas == (750, 250)


def test_mixture_plan_exhaustion_clamps_and_redistributes():
    plan = SeriesMixturePlan.build(
        [SeriesSourceSpec(dataset="a", weight=0.9), SeriesSourceSpec(dataset="b", weight=0.1)],
        n_available=[10, 100_000],
        seed=1,
        n_total=1000,
    )
    assert plan.quotas[0] == 10
    assert sum(plan.quotas) == 1000


def test_mixture_plan_shrinks_when_every_source_is_exhausted():
    plan = SeriesMixturePlan.build(
        [SeriesSourceSpec(dataset="a"), SeriesSourceSpec(dataset="b")],
        n_available=[5, 5],
        seed=0,
        n_total=1000,
    )
    assert len(plan) == 10


def test_mixture_plan_resume_property_is_a_pure_function_of_its_inputs():
    def build():
        return SeriesMixturePlan.build(
            [SeriesSourceSpec(dataset="a"), SeriesSourceSpec(dataset="b")],
            n_available=[10_000, 10_000],
            seed=42,
            n_total=1000,
        )

    full = build()
    tail_from_fresh_build = build().gather(500, 1000)
    tail_from_full = full.gather(500, 1000)
    for (i1, r1, p1), (i2, r2, p2) in zip(tail_from_full, tail_from_fresh_build, strict=True):
        assert i1 == i2
        np.testing.assert_array_equal(r1, r2)
        np.testing.assert_array_equal(p1, p2)


def test_mixture_plan_check_matches_accepts_its_own_state():
    plan = SeriesMixturePlan.build(
        [SeriesSourceSpec(dataset="a"), SeriesSourceSpec(dataset="b")], n_available=[100, 100], seed=5, n_total=50
    )
    plan.check_matches(recorded_sources_json=plan.as_json(), recorded_seed=5, recorded_n_series=50)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"recorded_sources_json": "MISMATCH", "recorded_seed": 5, "recorded_n_series": 50},
        {"recorded_sources_json": None, "recorded_seed": 6, "recorded_n_series": 50},
        {"recorded_sources_json": None, "recorded_seed": 5, "recorded_n_series": 49},
    ],
)
def test_mixture_plan_check_matches_rejects_any_mismatch(kwargs):
    plan = SeriesMixturePlan.build(
        [SeriesSourceSpec(dataset="a"), SeriesSourceSpec(dataset="b")], n_available=[100, 100], seed=5, n_total=50
    )
    if kwargs["recorded_sources_json"] is None:
        kwargs = {**kwargs, "recorded_sources_json": plan.as_json()}
    with pytest.raises(ValueError, match="Resume"):
        plan.check_matches(**kwargs)


def test_source_labels_follow_source_id_order_and_the_sources_label_formula() -> None:
    """Entry ``i`` of ``probing_sources`` is ``source_id == i``; labels match ``sources_label``'s parts."""
    specs = [
        SeriesSourceSpec(dataset="training_corpus_kernel_synth_1m"),
        SeriesSourceSpec(dataset="gifteval_pretrain_subset_5k", source="gift_pretrain", weight=0.4),
    ]
    plan = SeriesMixturePlan.build(specs, n_available=[10, 4], seed=0)

    labels = source_labels(plan.as_json())

    assert labels == ["kernel_synth_1m", "gifteval_pretrain_subset_5k"]
    assert "+".join(labels) == sources_label(specs)
