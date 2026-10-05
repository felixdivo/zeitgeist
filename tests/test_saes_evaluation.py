"""``zeitgeist.saes.evaluation``: the core reconstruction metrics (pooled FVU, L0, cosine, the prefix-FVU
curve) and their JSON round trip, on tiny fabricated token pools."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from conftest import sae_dir, write_activation_h5

from zeitgeist.io.corpus_scan import scan_corpus
from zeitgeist.saes.evaluation import (
    CoreEvalAccumulator,
    CoreEvalMetrics,
    CoreMetricsConsumer,
    load_core_metrics_json,
    save_core_metrics_json,
)


class _FakeInferenceSAE:
    """Stand-in for an inference SAE: ``encode(x) = relu(x @ W_enc)``, linear decode."""

    def __init__(self, W_enc: torch.Tensor, W_dec: torch.Tensor):
        self.d_in, self.d_sae = int(W_enc.shape[0]), int(W_enc.shape[1])
        self.cfg = SimpleNamespace(d_in=self.d_in, d_sae=self.d_sae)  # where infer_sae_dims reads them
        self._W_enc = W_enc
        self.W_dec = W_dec
        self.b_dec = torch.zeros(self.d_in)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x @ self._W_enc)

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        return acts @ self.W_dec + self.b_dec


def _evaluate(sae, pool: np.ndarray, *, batch_size: int = 256, **kwargs) -> CoreEvalMetrics:
    """The accumulator fed one explicit token pool in ``batch_size`` chunks, then finalized."""
    accumulator = CoreEvalAccumulator(sae, **kwargs)
    for start in range(0, len(pool), batch_size):
        accumulator.update(pool[start : start + batch_size])
    return accumulator.finalize()


def _identity_sae(d_in: int = 3) -> _FakeInferenceSAE:
    """``d_in`` latents that each read and rewrite one input dimension: recon = relu(x)."""
    return _FakeInferenceSAE(torch.eye(d_in), W_dec=torch.eye(d_in))


#: Mixed-sign tokens, so relu(x) reconstructs some of them badly.
_SIGNED_POOL = np.array([[1.0, -2.0, 3.0], [4.0, 5.0, -6.0], [-1.0, 2.0, 0.5]], dtype=np.float32)
_POSITIVE_POOL = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)


class TestSaeEvaluation(unittest.TestCase):
    def test_core_metrics_from_a_token_pool(self) -> None:
        # Latents 0-2 read off one input dimension each; latent 3 is wired to nothing and
        # is therefore dead. The decoder mirrors that back out (identity on dims 0-2, latent 3's
        # row zero), so decode is coupled to encode: recon = relu(x), not a fixed constant —
        # this is what makes mean_mse/fvu/mean_cosine/explained_variance below
        # actually exercise the round trip instead of trivially depending only on the decoder.
        # (Frequency-class/firing-rate stats are no longer produced here at all: they are a tail
        # question, decided exactly over the whole corpus scan by FiringTotals -- see
        # zeitgeist.frequency -- rather than estimated from whatever pool the accumulator is given.)
        W_enc = torch.zeros((3, 4))
        W_enc[0, 0] = W_enc[1, 1] = W_enc[2, 2] = 1.0
        W_dec = torch.zeros((4, 3))
        W_dec[0, 0] = W_dec[1, 1] = W_dec[2, 2] = 1.0
        sae = _FakeInferenceSAE(W_enc, W_dec=W_dec)

        pool = np.array([[1.0, -1.0, 2.0], [3.0, -2.0, 0.0], [-1.0, -2.0, -0.5], [2.0, 4.0, 1.0]], dtype=np.float32)
        metrics = _evaluate(sae, pool, batch_size=3, topk_decode=(1, 2))

        # Per-token L0 is [2, 1, 0, 3]; torch.median takes the lower of the two middle values
        # (sorted [0, 1, 2, 3] -> 1), unlike numpy's averaging median.
        self.assertAlmostEqual(metrics.summary["mean_l0"], 1.5)
        self.assertAlmostEqual(metrics.summary["median_l0"], 1.0)
        self.assertEqual(metrics.summary["total_tokens"], 4)
        self.assertEqual(sorted(metrics.topk_fvu_curve), [1, 2])

        # Reconstruction is relu(x) (dead latent 3 contributes nothing): tokens 0 and 3 are
        # reconstructed with some error, token 1's negative entries are clipped to 0 by the
        # dead-on-negative latents, and token 2 (all-negative) reconstructs to all zeros.
        # Values below computed directly from the accumulator's formulas given that recon.
        self.assertAlmostEqual(metrics.summary["mean_mse"], 0.8541666865348816, places=5)
        self.assertAlmostEqual(metrics.summary["fvu"], 0.27563025210084036, places=5)
        self.assertAlmostEqual(metrics.summary["mean_cosine"], 0.6862302869558334, places=5)
        self.assertAlmostEqual(metrics.summary["explained_variance"], 0.7243697478991596, places=5)

    def test_core_metrics_json_roundtrip(self) -> None:
        metrics = _evaluate(_identity_sae(), _POSITIVE_POOL, topk_decode=(2,))

        with sae_dir() as sae:
            out = save_core_metrics_json(metrics, sae)
            self.assertTrue(out.exists())

            loaded = load_core_metrics_json(sae)
            self.assertEqual(loaded.summary, metrics.summary)
            self.assertEqual(loaded.topk_fvu_curve, metrics.topk_fvu_curve)
            np.testing.assert_array_equal(loaded.l0_counts, metrics.l0_counts)
            np.testing.assert_allclose(loaded.l0_bin_edges, metrics.l0_bin_edges)

    def test_prefix_fvu_curve_full_width_matches_headline_fvu(self) -> None:
        """The curve's own w=d_sae point shares the identical pooled sq-err sum and denominator
        as the headline `fvu` -- the same quantity, not just numerically close to it."""
        metrics = _evaluate(_identity_sae(), _SIGNED_POOL, prefix_widths=(3,))

        self.assertEqual(sorted(metrics.prefix_fvu_curve), [3])
        assert metrics.prefix_fvu_curve[3] == pytest.approx(metrics.summary["fvu"], rel=1e-12)

    def test_prefix_fvu_curve_truncated_decoder_is_never_better_than_full(self) -> None:
        """Truncating the decoder to a strict prefix can only add squared error, never remove it
        -- on an SAE whose later latents actually carry signal (latents 1 and 2 read and decode
        dims 1 and 2, not a dead tail like the `test_core_metrics_from_a_token_pool` fixture)."""
        metrics = _evaluate(_identity_sae(), _SIGNED_POOL, prefix_widths=(1, 3))

        self.assertGreaterEqual(metrics.prefix_fvu_curve[1], metrics.summary["fvu"])

    def test_empty_prefix_widths_leaves_json_dict_key_set_unchanged(self) -> None:
        """`prefix_widths=()` -- what a flat (non-Matryoshka/T-SAE) checkpoint passes -- must
        serialize with exactly today's top-level keys: the new key is omitted rather than written
        as `{}`, so that checkpoint's `sae_core_metrics.json` stays byte-identical to before this
        feature existed."""
        metrics = _evaluate(_identity_sae(), _POSITIVE_POOL)

        self.assertEqual(metrics.prefix_fvu_curve, {})
        self.assertEqual(
            set(metrics.to_json_dict().keys()),
            {"schema_version", "created_at_utc", "checkpoint_path", "summary", "topk_fvu_curve", "l0_histogram"},
        )

    def test_prefix_fvu_curve_json_roundtrip_and_defensive_read_of_missing_key(self) -> None:
        metrics = _evaluate(_identity_sae(), _SIGNED_POOL, prefix_widths=(1, 3))
        self.assertTrue(metrics.prefix_fvu_curve)  # fixture actually exercises a non-empty curve

        with sae_dir() as sae_path:
            out = save_core_metrics_json(metrics, sae_path)
            loaded = load_core_metrics_json(sae_path)
            self.assertEqual(loaded.prefix_fvu_curve, metrics.prefix_fvu_curve)

            # A file written before this key existed (e.g. one of today's 46 checkpoints) must
            # still load, with an empty curve -- proving the read is additive, not required.
            raw = json.loads(out.read_text())
            del raw["prefix_fvu_curve"]
            out.write_text(json.dumps(raw))
            reloaded = load_core_metrics_json(sae_path)
            self.assertEqual(reloaded.prefix_fvu_curve, {})

    def test_missing_core_metrics_message(self) -> None:
        with sae_dir() as sae:
            with self.assertRaises(FileNotFoundError) as ctx:
                load_core_metrics_json(sae)
            self.assertIn("zeitgeist build-index", str(ctx.exception))

    def test_core_metrics_consumer_drops_nan_padding(self) -> None:
        # Metrics ride the corpus scan via `CoreMetricsConsumer`, which must drop the same
        # non-finite patches the scan itself already marks in `ScanBatch.finite`.
        n_series, n_tokens, d_in = 6, 5, 3
        data = np.arange(n_series * n_tokens * d_in, dtype=np.float32).reshape(n_series, n_tokens, d_in)
        # Activation stores left-pad short series with NaN; those tokens carry no signal.
        data[0, :2, :] = np.nan
        data[3, 0, 1] = np.nan  # a partial NaN must be dropped just the same

        sae = _identity_sae(d_in)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "acts.hdf5"
            write_activation_h5(path, data, key="act")
            with h5py.File(path, "r") as h5:
                consumer = CoreMetricsConsumer(sae, target_tokens=n_series * n_tokens, device="cpu")
                scan_corpus(
                    sae=sae,
                    act_ds=h5["act"],
                    series_order=np.arange(n_series, dtype=np.int64),
                    batch_series=2,
                    device="cpu",
                    consumers=[consumer],
                    show_progress=False,
                )

        # 3 tokens are non-finite (2 fully-NaN + 1 partially-NaN); only the rest are evaluated.
        self.assertEqual(consumer.total_tokens, n_series * n_tokens - 3)
        metrics = consumer.metrics()
        self.assertEqual(metrics.summary["total_tokens"], n_series * n_tokens - 3)
        self.assertTrue(np.isfinite(metrics.summary["mean_mse"]))

    def test_pooled_fvu_matches_a_direct_pooled_computation_across_batches(self) -> None:
        """The FVU denominator must be one dataset-wide pooled variance, not something computed
        per batch and then combined naively (e.g. an unweighted average of per-batch variances,
        or a pooled mean/M2 combine that drops the cross-batch mean-shift term) -- a regression
        there needs batches that differ in both size *and* scale/location to be caught, since
        same-size, same-location batches can't tell the two apart."""
        d_in = 3
        sae = _identity_sae(d_in)  # recon = relu(x)

        rng = np.random.default_rng(7)
        batches = [
            rng.normal(loc=0.0, scale=1.0, size=(40, d_in)).astype(np.float32),
            rng.normal(loc=50.0, scale=25.0, size=(137, d_in)).astype(np.float32),
            rng.normal(loc=-1000.0, scale=0.5, size=(5, d_in)).astype(np.float32),
        ]

        accumulator = CoreEvalAccumulator(sae, topk_decode=(1, 2), device="cpu")
        for batch in batches:
            accumulator.update(batch)
        metrics = accumulator.finalize()

        # Ground truth: one direct, two-pass pooled computation over the whole concatenated pool.
        pool = np.concatenate(batches, axis=0).astype(np.float64)
        denom = float(((pool - pool.mean(axis=0)) ** 2).sum())
        sq_err_sum = float(np.sum((np.clip(pool, 0, None) - pool) ** 2))
        self.assertAlmostEqual(metrics.summary["fvu"], sq_err_sum / denom, places=9)

    def test_pooled_fvu_does_not_nan_on_a_rogue_high_magnitude_dimension(self) -> None:
        """The old ``sumsq_x.sum() - (sum_x**2).sum() / N`` formula differences two similarly
        huge numbers when one dimension sits at a large offset, so it can and does go negative --
        which the ``denom > 0`` guard then turns into a silent, checkpoint-wide NaN FVU. The
        numerically stable (Welford/Chan) accumulation must stay finite and correct here."""
        d_in = 2
        sae = _identity_sae(d_in)  # recon = relu(x)

        rng = np.random.default_rng(0)
        # Dimension 0 is a "rogue" dimension: huge, near-constant offset with tiny true variance.
        # Dimension 1 is ordinary-scale and supplies the only real reconstruction error (relu
        # clips its negative draws), decoupled from dimension 0's scale.
        rogue_base = 1e12
        batch_a = np.stack([rogue_base + rng.normal(0, 1e-3, size=32), rng.normal(0, 1.0, size=32)], axis=1).astype(
            np.float32
        )
        batch_b = np.stack([rogue_base + rng.normal(0, 1e-3, size=32), rng.normal(0, 1.0, size=32)], axis=1).astype(
            np.float32
        )

        accumulator = CoreEvalAccumulator(sae, topk_decode=(1,), device="cpu")
        accumulator.update(batch_a)
        accumulator.update(batch_b)
        metrics = accumulator.finalize()

        pool = np.concatenate([batch_a, batch_b], axis=0).astype(np.float64)
        # Sanity: this fixture really does exercise the fragile branch -- the naive per-dimension
        # "sum of squares minus square of sum" the old code used (summed per dim, like the removed
        # `_sumsq_x`/`_sum_x` accumulators, not a flat sum over the whole array -- the two round
        # differently at this magnitude) goes negative here, which would have nan'd the FVU via
        # the `denom > 0` guard.
        naive_sumsq = (pool**2).sum(axis=0)
        naive_sum = pool.sum(axis=0)
        naive_denom = naive_sumsq.sum() - (naive_sum**2).sum() / pool.shape[0]
        self.assertLess(naive_denom, 0)

        denom = float(((pool - pool.mean(axis=0)) ** 2).sum())
        sq_err_sum = float(np.sum((np.clip(pool, 0, None) - pool) ** 2))
        self.assertTrue(np.isfinite(metrics.summary["fvu"]))
        self.assertAlmostEqual(metrics.summary["fvu"], sq_err_sum / denom, places=6)
