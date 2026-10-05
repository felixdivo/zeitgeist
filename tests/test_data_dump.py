"""Unit and integration tests for the multi-source activation dump.

``FakeAdapter`` (from ``conftest``) drives the real ``ActivationCapture``/``dump_activations``
path with no model weights, matching the pattern in ``test_saes_capture.py``.
"""

from __future__ import annotations

import datasets
import h5py
import numpy as np
import pytest
from conftest import FakeAdapter, write_activation_h5

from zeitgeist.data import dump as dump_module
from zeitgeist.data.dump import (
    DumpSpec,
    _append,
    _finalize_usable_tokens,
    _resume_point,
    dump_activation_corpora,
    dump_activations,
)
from zeitgeist.data.sources import (
    SeriesMixturePlan,
    SeriesSourceSpec,
    gather_batch,
    mixture_max_data_size,
    scan_max_data_size,
)
from zeitgeist.paths import corpus_path


def _fake_dataset(lengths: list[int]) -> datasets.Dataset:
    return datasets.Dataset.from_dict({"target": [np.arange(n, dtype=np.float32) for n in lengths]}).with_format(
        "numpy"
    )


def test_mixture_max_data_size_is_bounded_by_the_narrowest_source():
    short = _fake_dataset([16] * 20)
    long = _fake_dataset([64] * 20)
    plan = SeriesMixturePlan.build(
        [SeriesSourceSpec(dataset="short"), SeriesSourceSpec(dataset="long")],
        n_available=[20, 20],
        seed=0,
        n_total=20,
    )
    assert mixture_max_data_size([short, long], plan) == 16


def test_mixture_max_data_size_single_source_matches_plain_scan():
    ds = _fake_dataset([8, 16, 4])
    plan = SeriesMixturePlan.build([SeriesSourceSpec(dataset="only")], n_available=[3], seed=0, n_total=3)
    assert mixture_max_data_size([ds], plan) == scan_max_data_size(ds) == 16


def test_gather_batch_matches_plan_order_and_source():
    a = _fake_dataset([1, 1, 1])
    b = _fake_dataset([2, 2, 2])
    plan = SeriesMixturePlan.build(
        [SeriesSourceSpec(dataset="a"), SeriesSourceSpec(dataset="b")], n_available=[3, 3], seed=0, n_total=6
    )
    targets = gather_batch(plan, [a, b], 0, 6)
    for source_idx, target in zip(plan.source_of, targets, strict=True):
        expected_len = 1 if source_idx == 0 else 2
        assert target.shape == (expected_len,)


def test_append_creates_then_extends():
    with h5py.File("/dev/null", "w", driver="core", backing_store=False) as f:
        _append(f, "x", np.zeros((3, 2), dtype=np.float32))
        assert f["x"].shape == (3, 2)
        _append(f, "x", np.ones((2, 2), dtype=np.float32))
        assert f["x"].shape == (5, 2)
        np.testing.assert_array_equal(f["x"][3:], np.ones((2, 2)))


def test_append_respects_chunk_rows():
    with h5py.File("/dev/null", "w", driver="core", backing_store=False) as f:
        _append(f, "source_id", np.zeros(10, dtype=np.int8), chunk_rows=8192)
        assert f["source_id"].chunks == (8192,)


def test_resume_point_rejects_mismatched_lockstep_datasets():
    with h5py.File("/dev/null", "w", driver="core", backing_store=False) as f:
        _append(f, "encoder_block_1", np.zeros((3, 2), dtype=np.float32))
        _append(f, "model_input", np.zeros((3, 1), dtype=np.float32))
        _append(f, "model_output", np.zeros((3, 1), dtype=np.float32))
        _append(f, "source_id", np.zeros(2, dtype=np.int8))  # one short: a simulated crash mid-append
        with pytest.raises(ValueError, match="interrupted mid-append"):
            _resume_point({"encoder_block_1": f}, ["encoder_block_1"])


def _run_dump(*, output_dir, specs, n_available_datasets, seed, n_total, batch_size=4):
    plan = SeriesMixturePlan.build(
        specs, n_available=[len(ds) for ds in n_available_datasets], seed=seed, n_total=n_total
    )
    block = "encoder_block_1"
    output_paths = {block: corpus_path(output_dir, "test_corpus", block)}
    adapter = FakeAdapter()
    max_data_size = mixture_max_data_size(n_available_datasets, plan)
    appended = dump_activations(
        adapter=adapter,
        datasets_list=n_available_datasets,
        plan=plan,
        blocks=[block],
        batch_size=batch_size,
        output_paths=output_paths,
        max_data_size=max_data_size,
        activation_dtype="float32",
        inference_dtype="float32",
    )
    return plan, output_paths[block], appended


def test_dump_stamps_probing_metadata_and_row_aligned_source_id(tmp_path):
    a = _fake_dataset([8] * 12)
    b = _fake_dataset([8] * 12)
    specs = [SeriesSourceSpec(dataset="a"), SeriesSourceSpec(dataset="b")]
    plan, path, appended = _run_dump(output_dir=tmp_path, specs=specs, n_available_datasets=[a, b], seed=7, n_total=12)
    assert appended == 12

    with h5py.File(path, "r") as f:
        assert f.attrs["probing_data"] == "a+b"
        assert int(f.attrs["probing_seed"]) == 7
        assert int(f.attrs["probing_n_series"]) == 12
        assert f["source_id"].shape == (12,)
        np.testing.assert_array_equal(f["source_id"][:], plan.source_of.astype(np.int8))
        assert f["encoder_block_1"].shape[0] == 12
        assert f["model_input"].shape[0] == 12
        assert f["model_output"].shape[0] == 12
        # Structural tokens are dropped at capture time, and the file says so.
        assert FakeAdapter.n_special > 0
        assert int(f.attrs["n_special"]) == 0
        assert f["encoder_block_1"].shape[1] == FakeAdapter().context_tokens(8)


def test_resume_rejects_a_legacy_dump_that_stores_structural_tokens(tmp_path):
    a = _fake_dataset([8] * 10)
    specs = [SeriesSourceSpec(dataset="a")]
    _, path, _ = _run_dump(output_dir=tmp_path, specs=specs, n_available_datasets=[a], seed=1, n_total=8)
    with h5py.File(path, "a") as f:
        f.attrs["n_special"] = 2
    with pytest.raises(ValueError, match="cannot be resumed"):
        _run_dump(output_dir=tmp_path, specs=specs, n_available_datasets=[_fake_dataset([8] * 10)], seed=1, n_total=8)


def test_resume_after_simulated_crash_reproduces_an_uninterrupted_dump(tmp_path):
    a = _fake_dataset([8] * 10)
    b = _fake_dataset([8] * 10)
    specs = [SeriesSourceSpec(dataset="a"), SeriesSourceSpec(dataset="b")]

    # Control: one uninterrupted run.
    _, control_path, _ = _run_dump(
        output_dir=tmp_path / "control", specs=specs, n_available_datasets=[a, b], seed=3, n_total=16
    )

    # Simulated crash: run the identical plan, but truncate every lockstep dataset back to 7 rows
    # after it finishes, as if the process had died partway through its 3rd batch (batch_size=4).
    _, crash_path, _ = _run_dump(
        output_dir=tmp_path / "resumed", specs=specs, n_available_datasets=[a, b], seed=3, n_total=16
    )
    with h5py.File(crash_path, "a") as f:
        for name in ("encoder_block_1", "model_input", "model_output", "source_id"):
            f[name].resize(7, axis=0)

    # Resume: must reproduce the control file's tail exactly.
    a2, b2 = _fake_dataset([8] * 10), _fake_dataset([8] * 10)
    _run_dump(output_dir=tmp_path / "resumed", specs=specs, n_available_datasets=[a2, b2], seed=3, n_total=16)

    with h5py.File(control_path, "r") as fc, h5py.File(crash_path, "r") as fr:
        for name in ("encoder_block_1", "model_input", "model_output", "source_id"):
            np.testing.assert_array_equal(fc[name][:], fr[name][:])
        assert fr.attrs["probing_n_series"] == fc.attrs["probing_n_series"] == 16


def test_resume_rejects_a_changed_seed(tmp_path):
    a = _fake_dataset([8] * 10)
    b = _fake_dataset([8] * 10)
    specs = [SeriesSourceSpec(dataset="a"), SeriesSourceSpec(dataset="b")]
    _, path, _ = _run_dump(output_dir=tmp_path, specs=specs, n_available_datasets=[a, b], seed=1, n_total=16)
    with h5py.File(path, "a") as f:
        for name in ("encoder_block_1", "model_input", "model_output", "source_id"):
            f[name].resize(6, axis=0)

    a2, b2 = _fake_dataset([8] * 10), _fake_dataset([8] * 10)
    with pytest.raises(ValueError, match="Resume seed mismatch"):
        _run_dump(output_dir=tmp_path, specs=specs, n_available_datasets=[a2, b2], seed=2, n_total=16)


@pytest.mark.parametrize(("cached", "recounted"), [(None, True), (3, False), (-1, True), (10_000, True)])
def test_a_cached_usable_token_count_is_kept_only_if_it_is_a_valid_one(tmp_path, cached, recounted):
    """Valid per the one rule in ``parse_usable_tokens``; anything else (missing, negative, above the raw count) recounts."""
    path = tmp_path / "corpus.h5"
    data = np.ones((4, 3, 2), dtype=np.float32)
    data[0, 0] = np.nan
    write_activation_h5(path, data, key="encoder_block_1", usable_tokens=cached)

    _finalize_usable_tokens(path, "encoder_block_1")

    with h5py.File(path) as f:
        assert f["encoder_block_1"].attrs["usable_tokens"] == (11 if recounted else cached)


def _spec(*blocks: str) -> DumpSpec:
    return DumpSpec(
        model_id="chronos2",
        specs=[SeriesSourceSpec(dataset="training_corpus_tsmixup_10m")],
        blocks=blocks,
        device="cpu",
    )


def test_an_unknown_block_fails_before_the_model_loads(monkeypatch):
    def no_model(*args, **kwargs):
        raise AssertionError("the model must not load for a bad block")

    monkeypatch.setattr(dump_module, "load_adapter", no_model)
    with pytest.raises(ValueError, match="block_2"):  # Chronos keys are encoder_block_N
        dump_activation_corpora(_spec("block_2"))


def test_duplicate_or_empty_blocks_are_refused(monkeypatch):
    monkeypatch.setattr(dump_module, "load_adapter", lambda *a, **k: pytest.fail("model loaded"))
    with pytest.raises(ValueError, match="repeat"):
        dump_activation_corpora(_spec("encoder_block_1", "encoder_block_1"))
    with pytest.raises(ValueError, match="non-empty"):
        dump_activation_corpora(_spec(" "))


def test_the_model_input_key_is_accepted(monkeypatch):
    """``encoder_block_input`` passes the check and reaches the model load (stubbed to stop there)."""

    class Loaded(Exception):
        pass

    def stop(*args, **kwargs):
        raise Loaded

    monkeypatch.setattr(dump_module, "load_adapter", stop)
    with pytest.raises(Loaded):
        dump_activation_corpora(_spec("encoder_block_input", "encoder_block_11"))
