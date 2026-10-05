"""``zeitgeist.data.hdf5``: the activation store, the training buffer and the usable-token counts,
on tiny fabricated inputs."""

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from conftest import LinearFakeSAE, write_activation_h5

from zeitgeist.data.buffers import TrainingActivationBuffer, draw_source
from zeitgeist.data.hdf5 import (
    ActivationHDF5Store,
    count_usable_tokens_drop_nan,
    finite_token_mask,
    parse_usable_tokens,
    read_training_tokens,
    read_usable_tokens_attr,
)
from zeitgeist.data.pairing import TemporalPairingBuffer
from zeitgeist.io.corpus_scan import ScanBatch, scan_corpus
from zeitgeist.models import Chronos2Adapter
from zeitgeist.models.base import CHRONOS2_NUM_SPECIAL_TOKENS
from zeitgeist.saes.capture import encode_series_ids


def _buffer(*sources: tuple[Path, float]) -> TrainingActivationBuffer:
    """A flat training buffer reading block 9 of each ``(hdf5 path, weight)``, unshuffled."""
    return TrainingActivationBuffer(
        [{"hdf5_path": str(path), "hdf5_key": "encoder_block_9", "weight": weight} for path, weight in sources],
        train_batch_size_tokens=8,
        device="cpu",
        seed=42,
        shuffle_block_order=False,
        samples_per_read=3,
    )


class TestHDF5Data(unittest.TestCase):
    def _write_activation_source(
        self,
        hdf5_path: Path,
        *,
        n_samples: int,
        n_tokens: int,
        d_in: int,
        offset: float = 0.0,
        nan_tokens_by_sample: dict[int, list[int]] | None = None,
        partial_nan_tokens_by_sample: dict[int, list[int]] | None = None,
        set_usable_tokens_attr: bool = True,
    ) -> int:
        data = np.arange(n_samples * n_tokens * d_in, dtype=np.float32).reshape(n_samples, n_tokens, d_in) + np.float32(
            offset
        )
        if nan_tokens_by_sample:
            for sample_idx, token_indices in nan_tokens_by_sample.items():
                for token_idx in token_indices:
                    data[sample_idx, token_idx, :] = np.nan
        if partial_nan_tokens_by_sample:
            # NaN in a middle feature only; feature 0 stays finite.
            for sample_idx, token_indices in partial_nan_tokens_by_sample.items():
                for token_idx in token_indices:
                    data[sample_idx, token_idx, d_in // 2] = np.nan

        usable_tokens = int((~np.isnan(data).any(axis=-1)).sum())
        write_activation_h5(
            hdf5_path,
            data,
            chunks=(2, n_tokens, d_in),
            usable_tokens=usable_tokens if set_usable_tokens_attr else None,
        )
        return usable_tokens

    def test_activation_store_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hdf5_path = Path(tmp) / "sample.hdf5"
            write_activation_h5(hdf5_path, np.arange(8 * 4 * 3, dtype=np.float32).reshape(8, 4, 3), chunks=(2, 4, 3))
            with h5py.File(hdf5_path, "a") as h5:
                h5.create_dataset(
                    "model_input", data=np.arange(8 * 16, dtype=np.float32).reshape(8, 16), chunks=(2, 16)
                )
                h5.create_dataset("bad_signal", data=np.arange(7 * 16, dtype=np.float32).reshape(7, 16))

            store = ActivationHDF5Store(hdf5_path, activation_key="encoder_block_9", signal_key="model_input").open()
            self.assertEqual(store.n_series, 8)
            self.assertEqual(store.n_tokens, 4)
            self.assertEqual(store.d_in, 3)
            store.check_activation_dim(3)
            with self.assertRaises(ValueError):
                store.check_activation_dim(4)
            store.close()

            with self.assertRaises(KeyError):
                ActivationHDF5Store(hdf5_path, activation_key="missing", signal_key="model_input").open()
            with self.assertRaises(ValueError):
                ActivationHDF5Store(hdf5_path, activation_key="encoder_block_9", signal_key="bad_signal").open()

    def test_training_buffer_batching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source_a_path = Path(tmp) / "source_a.hdf5"
            source_b_path = Path(tmp) / "source_b.hdf5"
            self._write_activation_source(
                source_a_path,
                n_samples=8,
                n_tokens=4,
                d_in=3,
                offset=0.0,
            )
            self._write_activation_source(
                source_b_path,
                n_samples=10,
                n_tokens=6,
                d_in=3,
                offset=1_000_000.0,
                nan_tokens_by_sample={0: [0, 1], 5: [2]},
            )

            buffer = _buffer((source_a_path, 0.75), (source_b_path, 0.25))
            try:
                batch = buffer.next_batch()
                self.assertEqual(tuple(batch.shape), (8, 3))
                self.assertTrue(np.isfinite(batch.numpy()).all())
                self.assertEqual(buffer.d_in, 3)
                self.assertEqual(len(buffer.source_stats), 2)
                self.assertGreater(buffer.total_usable_tokens, 0)
                self.assertGreater(buffer.total_weighted_usable_tokens, 0)
                self.assertEqual([stats.weight for stats in buffer.source_stats], [0.75, 0.25])
            finally:
                buffer.close()

    def test_training_buffer_get_tokens_returns_finite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source_path = Path(tmp) / "source.hdf5"
            self._write_activation_source(
                source_path,
                n_samples=20,
                n_tokens=5,
                d_in=3,
                nan_tokens_by_sample={3: [0, 1], 4: [2], 7: [3]},
            )
            buffer = _buffer((source_path, 1.0))
            try:
                tokens = buffer.get_tokens(50).numpy()
                self.assertEqual(tokens.shape, (50, 3))
                self.assertTrue(np.isfinite(tokens).all())
            finally:
                buffer.close()

    def test_training_buffer_probability_uses_usable_tokens_times_multiplier(self) -> None:
        # (1.0, 1.0) covers the equal-multiplier case, where probability reduces to the plain
        # usable-token ratio; (4.0, 0.5) covers unequal multipliers, where the weight itself
        # must show up in `weight` and skew both the weighted totals and the sampler.
        with tempfile.TemporaryDirectory() as tmp:
            source_a_path = Path(tmp) / "source_a.hdf5"
            source_b_path = Path(tmp) / "source_b.hdf5"
            usable_a = self._write_activation_source(
                source_a_path,
                n_samples=10,
                n_tokens=4,
                d_in=3,
            )
            usable_b = self._write_activation_source(
                source_b_path,
                n_samples=20,
                n_tokens=4,
                d_in=3,
                offset=1000.0,
            )

            for weight_a, weight_b in [(1.0, 1.0), (4.0, 0.5)]:
                with self.subTest(weight_a=weight_a, weight_b=weight_b):
                    buffer = _buffer((source_a_path, weight_a), (source_b_path, weight_b))
                    try:
                        expected_weighted_a = float(usable_a) * weight_a
                        expected_weighted_b = float(usable_b) * weight_b
                        expected_total = int(expected_weighted_a + expected_weighted_b)
                        expected_prob_a = expected_weighted_a / (expected_weighted_a + expected_weighted_b)
                        expected_prob_b = expected_weighted_b / (expected_weighted_a + expected_weighted_b)

                        stats_a = buffer.source_stats[0]
                        stats_b = buffer.source_stats[1]
                        self.assertAlmostEqual(stats_a.weight, weight_a, places=7)
                        self.assertAlmostEqual(stats_b.weight, weight_b, places=7)
                        self.assertAlmostEqual(stats_a.weighted_usable_tokens, expected_weighted_a, places=7)
                        self.assertAlmostEqual(stats_b.weighted_usable_tokens, expected_weighted_b, places=7)
                        self.assertAlmostEqual(stats_a.probability, expected_prob_a, places=7)
                        self.assertAlmostEqual(stats_b.probability, expected_prob_b, places=7)
                        self.assertEqual(int(buffer.total_weighted_usable_tokens), expected_total)

                        counts = np.zeros(2, dtype=np.int64)
                        for _ in range(25_000):
                            counts[draw_source(buffer._rng, buffer._probabilities)] += 1
                        observed = counts / counts.sum()
                        self.assertAlmostEqual(float(observed[0]), expected_prob_a, delta=0.03)
                        self.assertAlmostEqual(float(observed[1]), expected_prob_b, delta=0.03)
                    finally:
                        buffer.close()

    def test_training_buffer_missing_usable_tokens_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source_path = Path(tmp) / "source_missing_meta.hdf5"
            self._write_activation_source(
                source_path,
                n_samples=8,
                n_tokens=4,
                d_in=3,
                set_usable_tokens_attr=False,
            )
            with self.assertRaisesRegex(ValueError, "usable_tokens"):
                _buffer((source_path, 1.0))

    def test_usable_tokens_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source_path = Path(tmp) / "source.hdf5"
            expected_usable_tokens = self._write_activation_source(
                source_path,
                n_samples=6,
                n_tokens=5,
                d_in=3,
                nan_tokens_by_sample={0: [0], 2: [1, 2], 4: [4]},
            )

            with h5py.File(source_path, "r") as f:
                computed = count_usable_tokens_drop_nan(
                    f["encoder_block_9"],
                    sample_chunk_size=2,
                    show_progress=False,
                )
            self.assertEqual(computed, expected_usable_tokens)

            read = read_usable_tokens_attr(source_path, "encoder_block_9")
            self.assertEqual(read, expected_usable_tokens)

    def test_partially_nan_tokens_are_counted_and_filtered_alike(self) -> None:
        """A token with a NaN in a middle feature (feature 0 finite) must never be trained on."""
        with tempfile.TemporaryDirectory() as tmp:
            source_path = Path(tmp) / "source.hdf5"
            n_samples, n_tokens, d_in = 6, 5, 3
            expected_usable_tokens = self._write_activation_source(
                source_path,
                n_samples=n_samples,
                n_tokens=n_tokens,
                d_in=d_in,
                nan_tokens_by_sample={0: [0]},
                partial_nan_tokens_by_sample={2: [1, 2], 4: [4]},
            )
            # 4 tokens are unusable: 1 all-NaN plus 3 partially-NaN.
            self.assertEqual(expected_usable_tokens, n_samples * n_tokens - 4)

            with h5py.File(source_path, "r") as f:
                self.assertEqual(
                    count_usable_tokens_drop_nan(f["encoder_block_9"], show_progress=False),
                    expected_usable_tokens,
                )

            buffer = _buffer((source_path, 1.0))
            try:
                self.assertEqual(buffer.total_usable_tokens, expected_usable_tokens)
                for _ in range(4):
                    batch = buffer.next_batch()
                    self.assertFalse(bool(torch.isnan(batch).any()))
            finally:
                buffer.close()


def _writable(path: Path) -> bool:
    """Can ``path`` be opened read-write? Not while this process still holds it open read-only."""
    try:
        with h5py.File(path, "r+"):
            return True
    except OSError:
        return False


@pytest.mark.parametrize("buffer_cls", [TrainingActivationBuffer, TemporalPairingBuffer])
def test_a_failing_source_leaves_no_file_open(tmp_path: Path, buffer_cls) -> None:
    """A later source that fails (here: a different d_in) must not leak the ones opened before it."""
    good, bad = tmp_path / "good.h5", tmp_path / "bad.h5"
    write_activation_h5(good, np.ones((4, 3, 2)), usable_tokens=True)
    write_activation_h5(bad, np.ones((4, 3, 5)), usable_tokens=True)
    specs = [
        {"hdf5_path": str(good), "hdf5_key": "encoder_block_9"},
        {"hdf5_path": str(bad), "hdf5_key": "encoder_block_9"},
    ]
    with pytest.raises(ValueError, match="share d_in"):
        buffer_cls(specs, train_batch_size_tokens=4, device="cpu", seed=0)
    assert _writable(good) and _writable(bad)


def test_a_store_that_fails_validation_closes_its_file(tmp_path: Path) -> None:
    path = tmp_path / "acts.h5"
    write_activation_h5(path, np.ones((4, 3, 2)), usable_tokens=True)
    with pytest.raises(KeyError):
        ActivationHDF5Store(path, activation_key="encoder_block_1").open()
    assert _writable(path)


def test_buffers_refuse_a_corpus_without_usable_tokens(tmp_path: Path) -> None:
    """Both HDF5 buffers treat a missing ``usable_tokens`` attr alike: refused, never rescanned."""
    path = tmp_path / "acts.h5"
    write_activation_h5(path, np.ones((4, 3, 2)))
    for buffer_cls in (TrainingActivationBuffer, TemporalPairingBuffer):
        with pytest.raises(ValueError, match="usable_tokens"):
            buffer_cls(
                [{"hdf5_path": str(path), "hdf5_key": "encoder_block_9"}],
                train_batch_size_tokens=4,
                device="cpu",
                seed=0,
            )
    assert _writable(path)


def test_finite_token_mask_excludes_inf_as_well_as_nan() -> None:
    tokens = np.array([[1.0, 2.0], [np.nan, 0.0], [np.inf, 0.0], [0.0, -np.inf]], dtype=np.float32)
    np.testing.assert_array_equal(finite_token_mask(tokens), [True, False, False, False])


@pytest.mark.parametrize("raw", [-1, 11, "many", None])
def test_parse_usable_tokens_rejects_what_is_not_a_count_within_the_dataset(raw: object) -> None:
    with pytest.raises(ValueError, match=r"'usable_tokens' for corpus\.h5:encoder_block_9"):
        parse_usable_tokens(raw, raw_tokens=10, where="corpus.h5:encoder_block_9")


def test_parse_usable_tokens_accepts_the_inclusive_range() -> None:
    assert [parse_usable_tokens(value, raw_tokens=10, where="x") for value in (0, 10, "7", 3.0)] == [0, 10, 7, 3]


# --------------------------------------------------------------------------- legacy layout


LEGACY_N_SERIES, LEGACY_N_CONTEXT, LEGACY_D_IN = 6, 4, 3
LEGACY_KEY = "encoder_block_9"


def _legacy_context_grid() -> np.ndarray:
    """Context tokens only; feature 0 is the token index, feature 1 the series index."""
    rng = np.random.default_rng(0)
    data = rng.normal(size=(LEGACY_N_SERIES, LEGACY_N_CONTEXT, LEGACY_D_IN)).astype(np.float32)
    data[:, :, 0] = np.arange(LEGACY_N_CONTEXT, dtype=np.float32)[None, :]
    data[:, :, 1] = np.arange(LEGACY_N_SERIES, dtype=np.float32)[:, None]
    data[0, 0] = np.nan  # a left-padding token
    return data


def _write_legacy_layout(path: Path, layout: str) -> None:
    """``new``: the context grid as dumped now; ``legacy``/``legacy-no-attr``: plus trailing specials."""
    data = _legacy_context_grid()
    if layout == "new":
        write_activation_h5(path, data, key=LEGACY_KEY, usable_tokens=True, n_special=0)
        return
    n_special = CHRONOS2_NUM_SPECIAL_TOKENS
    specials = np.full((LEGACY_N_SERIES, n_special, LEGACY_D_IN), 99.0, dtype=np.float32)
    write_activation_h5(
        path,
        np.concatenate([data, specials], axis=1),
        key=LEGACY_KEY,
        usable_tokens=True,
        n_special=None if layout == "legacy-no-attr" else n_special,
    )


def _legacy_sae() -> LinearFakeSAE:
    return LinearFakeSAE(torch.eye(LEGACY_D_IN))


class _CollectInputs:
    done = False

    def __init__(self) -> None:
        self.inputs: list[np.ndarray] = []

    def consume(self, batch: ScanBatch) -> None:
        self.inputs.append(batch.inputs)


def _read_everything_legacy(path: Path) -> dict[str, object]:
    out: dict[str, object] = {}
    with ActivationHDF5Store(path, LEGACY_KEY) as store:
        out["n_tokens"] = store.n_tokens
        out["shape"] = tuple(store.act_ds.shape)
        out["usable"] = store.usable_tokens
        out["rows"] = store.act_ds[1:4]
        out["fancy"] = store.act_ds[np.array([0, 2, 5])]
        out["one_row"] = store.act_ds[3]
        out["row_token"] = store.act_ds[3, 1]
        out["encoded"] = encode_series_ids(_legacy_sae(), store.act_ds, np.array([5, 0, 0, 2]), "cpu")
        collect = _CollectInputs()
        scan_corpus(
            sae=_legacy_sae(),
            act_ds=store.act_ds,
            series_order=np.arange(LEGACY_N_SERIES),
            batch_series=4,
            device="cpu",
            consumers=[collect],
            show_progress=False,
        )
        out["scanned"] = np.concatenate(collect.inputs)
    out["training_tokens"] = read_training_tokens(path, LEGACY_KEY)

    source = [{"hdf5_path": str(path), "hdf5_key": LEGACY_KEY, "weight": 1.0}]
    buf = TrainingActivationBuffer(
        source,
        train_batch_size_tokens=8,
        device="cpu",
        seed=0,
        shuffle_block_order=False,
        samples_per_read=LEGACY_N_SERIES,
    )
    with buf:
        out["buffer_usable"] = buf.total_usable_tokens
        out["buffer_tokens"] = buf.get_tokens(buf.total_usable_tokens).numpy()
    with TemporalPairingBuffer(
        source, train_batch_size_tokens=8, device="cpu", seed=0, temporal_offset=1, shuffle=False
    ) as pairs:
        out["pairs"] = pairs.next_batch().numpy()
    return out


class TestLegacyActivationLayout:
    """Legacy dumps (structural tokens stored on disk) must read exactly like capture-time-dropped ones."""

    @pytest.mark.parametrize("layout", ["legacy", "legacy-no-attr"])
    def test_legacy_dump_reads_like_new(self, tmp_path: Path, layout: str) -> None:
        new, legacy = tmp_path / "new.h5", tmp_path / "legacy.h5"
        _write_legacy_layout(new, "new")
        _write_legacy_layout(legacy, layout)
        got_new, got_legacy = _read_everything_legacy(new), _read_everything_legacy(legacy)

        assert got_new["n_tokens"] == LEGACY_N_CONTEXT
        assert got_new["usable"] == LEGACY_N_SERIES * LEGACY_N_CONTEXT - 1
        # No structural-token value (99) leaks into anything the legacy reader emits.
        assert not np.any(got_legacy["buffer_tokens"] == 99.0)
        for name, value in got_new.items():
            np.testing.assert_array_equal(np.asarray(got_legacy[name]), np.asarray(value), err_msg=name)

    def test_legacy_default_is_chronos2(self) -> None:
        assert CHRONOS2_NUM_SPECIAL_TOKENS == Chronos2Adapter.n_special == 2
