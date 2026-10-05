"""``TemporalPairingBuffer``: temporally adjacent token pairs within a series."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from conftest import write_activation_h5

from zeitgeist.data.pairing import TemporalPairingBuffer


class TestTemporalPairingBuffer(unittest.TestCase):
    def _write_source(self, path: Path, *, n_samples, n_tokens, d_in, nan_prefix=0) -> None:
        data = np.arange(n_samples * n_tokens * d_in, dtype=np.float32).reshape(n_samples, n_tokens, d_in)
        if nan_prefix:
            data[:, :nan_prefix, :] = np.nan
        write_activation_h5(path, data, usable_tokens=True)

    def test_pairs_are_adjacent_within_series(self) -> None:
        # n_samples=6, nan_prefix=2 additionally left-pads each series with 2 NaN tokens (finite
        # suffix length 3), checking the NaN prefix doesn't leak into a pair.
        for n_samples, nan_prefix in ((4, 0), (6, 2)):
            with self.subTest(n_samples=n_samples, nan_prefix=nan_prefix), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "src.hdf5"
                # d_in=1 so each token's value identifies its (sample, position).
                self._write_source(path, n_samples=n_samples, n_tokens=5, d_in=1, nan_prefix=nan_prefix)
                buf = TemporalPairingBuffer(
                    [{"hdf5_path": str(path), "hdf5_key": "encoder_block_9", "weight": 1.0}],
                    train_batch_size_tokens=8,
                    device="cpu",
                    seed=0,
                    temporal_offset=1,
                    shuffle=False,
                )
                self.assertEqual(buf.d_in, 1)
                batch = buf.next_batch()
                self.assertTrue(torch.isfinite(batch).all())
                n = batch.shape[0] // 2
                current, partner = batch[:n], batch[n:]
                # current = partner + 1 within a series (values are consecutive integers).
                self.assertTrue(torch.allclose(current - partner, torch.ones_like(current)))
