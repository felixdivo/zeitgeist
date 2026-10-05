"""The bit-packed ``/activation_mask`` index: round-trip, chunking, and the close-on-error contract.

``ActivationMaskIndex`` is the unbiased-firing-frequency sibling of
``zeitgeist.io.feature_firing_index`` (see ``tests/test_io_corpus_scan.py`` for the shared corpus
pass that fills both). ``TestActivationMaskIndex`` builds a tiny mask the way ``build-index``
does and checks it against a hand-computed reference, plus that sampling is seed-reproducible
and that the packed-feature chunking keeps a single-feature read cheap.
``TestLoaderClosesOnMalformedFile`` covers the other half: `load_activation_mask_index` must not
leak an open HDF5 handle when the file exists but is incomplete.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import torch
from conftest import LinearFakeSAE, write_activation_h5

from zeitgeist.data.hdf5 import ActivationHDF5Store
from zeitgeist.io.activation_mask_index import (
    create_activation_mask_group,
    load_activation_mask_index,
    sample_series_ids,
)
from zeitgeist.io.corpus_scan import ActivationMaskConsumer, scan_corpus
from zeitgeist.io.feature_analysis import set_root_provenance

_D_SAE = 10


def _dummy_sae() -> LinearFakeSAE:
    """`encode(x) = x[:, 0] * feature_scale - x[:, 1]` (feature_scale = 1..d_sae), expressed as
    `x @ weight`."""
    weight = torch.zeros((2, _D_SAE), dtype=torch.float32)
    weight[0] = torch.arange(1, _D_SAE + 1, dtype=torch.float32)
    weight[1] = -1.0
    return LinearFakeSAE(weight)


def _build_mask(sae, *, source_path: Path, output_path: Path, sample_fraction: float, seed: int) -> None:
    """Build a mask group the way ``build-index`` does: create the group, then scan into it."""
    with h5py.File(output_path, "a") as file:
        set_root_provenance(file, sae_path="dummy-sae", hdf5_path=source_path, activation_key="block")
        with ActivationHDF5Store(source_path, "block") as store:
            act_ds = store.act_ds
            n_series = int(act_ds.shape[0])
            sample_ids = sample_series_ids(n_series, fraction=sample_fraction, seed=seed)
            packed_mask = create_activation_mask_group(
                file,
                n_features=sae.d_sae,
                n_patches=int(store.n_tokens),
                sample_ids=sample_ids,
                source_series_count=n_series,
                seed=seed,
                requested_fraction=sample_fraction,
            )
            consumer = ActivationMaskConsumer(packed_mask, source_series_ids=sample_ids, n_features=sae.d_sae)
            scan_corpus(
                sae=sae,
                act_ds=act_ds,
                series_order=sample_ids,
                batch_series=2,
                device="cpu",
                consumers=[consumer],
                show_progress=False,
            )
            # The bitmap cannot tell "silent" from "missing", so build-index stamps the
            # denominator beside it; the index's rate accessors are only exact because of this.
            packed_mask.parent.attrs["finite_token_count"] = int(consumer.finite_tokens)


class TestActivationMaskIndex(unittest.TestCase):
    def _write_source(self, path: Path) -> np.ndarray:
        data = np.zeros((12, 6, 2), dtype=np.float32)
        for series in range(12):
            for patch in range(4):
                data[series, patch] = (series + patch, patch * 2 + 1)
        data[3, 1] = np.nan
        data[:, 4:] = 999  # a legacy dump's two trailing special tokens must never be encoded
        write_activation_h5(path, data, key="block", chunks=(3, 6, 2), n_special=None)
        return data

    def test_seeded_round_trip_and_accessors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path = root / "activations.h5"
            output_path = root / "mask.h5"
            data = self._write_source(source_path)
            sae = _dummy_sae()

            _build_mask(sae, source_path=source_path, output_path=output_path, sample_fraction=0.5, seed=7)

            with load_activation_mask_index(output_path) as index:
                self.assertEqual(index.shape, (10, 6, 4))

                # Which series were sampled is covered by test_same_seed_selects_same_series;
                # here we only need *some* concrete ids to build the mask this index should hold.
                selected = data[index.source_series_ids, :4]
                valid = np.isfinite(selected).all(axis=-1)
                expected = np.zeros((6, 4, 10), dtype=bool)
                expected[valid] = (sae.encode(torch.from_numpy(selected[valid])) > 0).numpy()

                self.assertEqual(index.finite_tokens, int(valid.sum()))
            with h5py.File(output_path, "r") as file:
                packed = file["activation_mask/packed_mask"][:]
                self.assertTrue("finite_token_count" in file["activation_mask"].attrs)  # measured, not assumed
            unpacked = np.unpackbits(packed, axis=-1, bitorder="little")[..., :10].astype(bool)
            np.testing.assert_array_equal(unpacked, expected)

    def test_same_seed_selects_same_series(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_path = root / "activations.h5"
            self._write_source(source_path)
            ids = []
            for name in ("one.h5", "two.h5"):
                path = root / name
                _build_mask(_dummy_sae(), source_path=source_path, output_path=path, sample_fraction=0.25, seed=123)
                with load_activation_mask_index(path) as index:
                    ids.append(index.source_series_ids)
            np.testing.assert_array_equal(ids[0], ids[1])

    def test_packed_feature_axis_is_chunked(self) -> None:
        """One feature's mask is one byte-column, so a chunk must not span every feature byte."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mask.h5"
            n_features, n_patches = 4608, 64
            with h5py.File(path, "w") as file:
                packed_mask = create_activation_mask_group(
                    file,
                    n_features=n_features,
                    n_patches=n_patches,
                    sample_ids=np.arange(1000, dtype=np.int64),
                    source_series_count=10000,
                    seed=1,
                    requested_fraction=0.1,
                )
                chunk_series, chunk_patches, feature_bytes = packed_mask.chunks
                packed_features = (n_features + 7) // 8

            self.assertEqual(chunk_patches, n_patches)
            self.assertLess(feature_bytes, packed_features)
            # One feature costs (n_series / chunk_series) chunks; keep that far below reading
            # the whole bitmap, and keep the chunk itself a reasonable compression unit.
            self.assertLess(feature_bytes * chunk_series * chunk_patches, 1_000_000)
            self.assertGreater(feature_bytes * chunk_series * chunk_patches, 16_000)


class TestLoaderClosesOnMalformedFile(unittest.TestCase):
    """A file that has the group but not its contents must not leak the open handle.

    The loader opens the file, then builds the index from it. Anything raised while reading the
    group (a truncated write, a schema from before an attr existed) escapes with the handle
    still open, and HDF5 then refuses to reopen the file read-write for as long as the process
    lives -- which is exactly when a repair or rebuild is what the caller wanted to do next.
    ``load_activation_mask_index`` gets this from the same
    ``zeitgeist.io.feature_analysis.open_closing_on_error`` helper
    ``test_io_corpus_scan.TestFiringIndexLoaderClosesOnMalformedFile`` pins directly; this test only
    needs to confirm this loader is actually wired through it.
    """

    def test_missing_attr_closes_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "feature_analysis.h5"
            with h5py.File(path, "w") as file:
                set_root_provenance(file, sae_path="dummy-sae", hdf5_path="dummy.hdf5", activation_key="block")
                file.create_group("activation_mask")  # present, but holds none of what it must

            opened: list[h5py.File] = []
            real_file = h5py.File

            def _spy(*args, **kwargs):
                handle = real_file(*args, **kwargs)
                opened.append(handle)
                return handle

            with mock.patch.object(h5py, "File", side_effect=_spy), self.assertRaises(KeyError):
                load_activation_mask_index(path)

            self.assertTrue(opened)
            self.assertFalse(any(handle for handle in opened), "loader leaked an open HDF5 handle")
