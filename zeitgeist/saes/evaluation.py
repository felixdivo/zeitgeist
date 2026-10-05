"""Core quality evaluation of a trained SAE against a dumped activation corpus.

Reconstruction quality (MSE/FVU/cosine), sparsity (L0), the top-k decode curve and -- for
Matryoshka/T-SAE checkpoints -- the nested-prefix decode curve, accumulated over tokens the corpus
scan has already read and encoded (:class:`CoreMetricsConsumer`) and serialized next to the
checkpoint as ``sae_core_metrics.json`` so reports can be rendered without a GPU.

These are token-pooled averages, which converge on a modest sample -- unlike per-latent firing
rates, which are a question about the tail and are counted exactly over the whole scanned window
instead (:class:`zeitgeist.io.corpus_scan.FiringTotals`). Liveness used to be decided here, from
whichever latents happened to show up in a 65k-token pool; it no longer is, and this module
deliberately reports no dead-latent count.

Produced by ``zeitgeist build-index``.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sae_lens import SAE

from zeitgeist.io.checkpoints import infer_sae_dims
from zeitgeist.io.corpus_scan import ScanBatch
from zeitgeist.io.feature_analysis import utc_now_iso
from zeitgeist.paths import to_repo_relative

CORE_METRICS_FILENAME = "sae_core_metrics.json"
CORE_METRICS_SCHEMA_VERSION = 3

DEFAULT_TOPK_DECODE: tuple[int, ...] = (4, 8, 16, 32, 64, 100, 128)

# Tokens the reconstruction metrics are measured over. Token-pooled averages (FVU, MSE, L0)
# converge long before this; it is 16x the pool it replaces purely because riding the corpus scan
# makes the tokens free, so there is no reason to be stingy.
DEFAULT_METRICS_TOKENS = 1_048_576
L0_HISTOGRAM_BINS = 60


@dataclass
class CoreEvalMetrics:
    """Reconstruction/sparsity metrics of an SAE over a token pool."""

    summary: dict[str, float | int]  # counts stay ints so reports print them as counts
    topk_fvu_curve: dict[int, float]  # k -> pooled FVU using only the top-k latents
    l0_counts: np.ndarray  # histogram of per-token L0 ...
    l0_bin_edges: np.ndarray  # ... so reports can replot it without the raw pool
    # w -> pooled FVU decoding only latents [0, w): the Matryoshka/T-SAE nested-prefix
    # reconstruction the training objective actually optimizes (see zeitgeist/features/latent_groups.py for
    # what the widths mean). Empty for a flat SAE, which has no such nesting.
    prefix_fvu_curve: dict[int, float] = field(default_factory=dict)

    def to_json_dict(self, *, checkpoint_path: str | Path | None = None) -> dict[str, Any]:
        out = {
            "schema_version": CORE_METRICS_SCHEMA_VERSION,
            "created_at_utc": utc_now_iso(),
            "checkpoint_path": to_repo_relative(checkpoint_path) if checkpoint_path is not None else None,
            "summary": self.summary,
            "topk_fvu_curve": {str(int(k)): float(v) for k, v in self.topk_fvu_curve.items()},
            "l0_histogram": {
                "counts": [int(c) for c in self.l0_counts],
                "bin_edges": [float(e) for e in self.l0_bin_edges],
            },
        }
        # Omitted rather than written as {} for a flat (non-Matryoshka/T-SAE) checkpoint, so
        # `sae_core_metrics.json` for one of those stays byte-identical to before this key existed.
        if self.prefix_fvu_curve:
            out["prefix_fvu_curve"] = {str(int(w)): float(v) for w, v in self.prefix_fvu_curve.items()}
        return out


def save_core_metrics_json(metrics: CoreEvalMetrics, sae_path: str | Path) -> Path:
    """Write ``sae_core_metrics.json`` into the SAE checkpoint directory."""
    out = Path(sae_path) / CORE_METRICS_FILENAME
    with open(out, "w") as f:
        json.dump(metrics.to_json_dict(checkpoint_path=sae_path), f, indent=2)
    return out


def load_core_metrics_json(sae_path: str | Path) -> CoreEvalMetrics:
    """Load ``sae_core_metrics.json`` from an SAE checkpoint directory."""
    path = Path(sae_path)
    metrics_path = path / CORE_METRICS_FILENAME if path.is_dir() else path
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"Missing SAE core metrics: {metrics_path}. "
            "Build them with 'zeitgeist build-index' pointed at this SAE checkpoint."
        )

    with open(metrics_path) as f:
        raw = json.load(f)

    version = raw.get("schema_version")
    if version != CORE_METRICS_SCHEMA_VERSION:
        raise ValueError(
            f"{metrics_path} is core-metrics schema v{version!r}, but this code expects "
            f"v{CORE_METRICS_SCHEMA_VERSION} (the per-token nMSE proxy was replaced by pooled FVU, "
            "a breaking rename with no fallback). Regenerate it with "
            "'zeitgeist build-index --core-metrics-only --sae-path <path> --hdf5-path <path>' "
            "(or a full 'zeitgeist build-index' run)."
        )
    hist = raw["l0_histogram"]
    return CoreEvalMetrics(
        summary=dict(raw["summary"]),
        topk_fvu_curve={int(k): float(v) for k, v in raw["topk_fvu_curve"].items()},
        l0_counts=np.asarray(hist["counts"], dtype=np.int64),
        l0_bin_edges=np.asarray(hist["bin_edges"], dtype=np.float64),
        # Optional by design, not a legacy shim: `to_json_dict` omits the key for a flat SAE, which has
        # no nested prefixes. (It was also added without a CORE_METRICS_SCHEMA_VERSION bump, so files
        # from before it lack it too -- same reading, nothing to retire.)
        prefix_fvu_curve={int(w): float(v) for w, v in raw.get("prefix_fvu_curve", {}).items()},
    )


def _decode_with_topk(acts: torch.Tensor, W_dec: torch.Tensor, b_dec: torch.Tensor, k: int) -> torch.Tensor:
    """Decode using only each token's ``k`` largest latents."""
    k_eff = min(k, acts.shape[1])
    idx = torch.topk(acts, k=k_eff, dim=1).indices
    vals = acts.gather(1, idx)
    return (vals.unsqueeze(-1) * W_dec[idx]).sum(dim=1) + b_dec


def _decode_with_prefix(acts: torch.Tensor, W_dec: torch.Tensor, b_dec: torch.Tensor, w: int) -> torch.Tensor:
    """Decode using only each token's first ``w`` latents (a Matryoshka/T-SAE nesting prefix).

    Unlike :func:`_decode_with_topk`, this does not re-select which latents to use -- it slices
    the already-selected activations at a fixed cut point, exactly matching
    ``MatryoshkaBatchTopKTrainingSAE._iterable_decode``'s nested reconstruction loss.
    """
    return acts[:, :w] @ W_dec[:w] + b_dec


def top_feature_indices(values: np.ndarray, n: int = 20) -> np.ndarray:
    """Indices of the ``n`` largest entries of ``values``, descending."""
    values = np.asarray(values)
    if values.size == 0:
        return np.array([], dtype=np.int64)
    n = min(n, values.shape[0])
    idx = np.argpartition(values, -n)[-n:]
    return idx[np.argsort(values[idx])[::-1]]


class CoreEvalAccumulator:
    """Streaming accumulator for an SAE's reconstruction and sparsity metrics.

    Split out of a single-shot function so the same sufficient statistics can be gathered batch by
    batch off the corpus scan (:class:`CoreMetricsConsumer`), without ever materializing the
    evaluated tokens. Feed it NaN-free tokens with :meth:`update`, then :meth:`finalize`.
    """

    def __init__(
        self,
        sae: SAE,
        *,
        topk_decode: tuple[int, ...] = DEFAULT_TOPK_DECODE,
        prefix_widths: tuple[int, ...] = (),
        device: str = "cpu",
    ):
        self.d_in, self.d_sae = infer_sae_dims(sae)
        self.topk_decode = tuple(topk_decode)
        # Sorted, de-duplicated, and clipped to the only widths a decode slice can use -- unlike
        # topk_decode (which is meaningful past d_sae, clamped per-call in _decode_with_topk), a
        # prefix width outside [1, d_sae] is not a valid slice at all.
        self.prefix_widths = tuple(sorted({int(w) for w in prefix_widths if 1 <= int(w) <= self.d_sae}))
        self.total_tokens = 0
        self._sae = sae
        self._device = device
        self._W_dec = sae.W_dec.detach()
        self._b_dec = sae.b_dec.detach()

        self._mse_sum = 0.0
        self._cos_sum = 0.0
        # Per-dimension running mean and sum-of-squared-deviations (Welford/Chan), combined across
        # batches in float64 -- not sum(x^2) - sum(x)^2/N, the textbook "sum of squares minus
        # square of sum". That form is fine at today's scale (activations ~93, d_in=768, pool
        # 65536 -> relative error ~1e-14) but subtracts two similarly-sized large numbers, so a
        # single rogue high-magnitude dimension can push it negative and the `denom > 0` guard
        # below then silently nans the whole checkpoint's FVU. This form never differences two
        # large sums, so it stays accurate regardless of the data's magnitude, at no extra cost.
        self._mean_x = torch.zeros(self.d_in, dtype=torch.float64)
        self._m2_x = torch.zeros(self.d_in, dtype=torch.float64)  # sum_t (x_td - mean_d)^2, per dim
        self._sq_err_sum = 0.0  # sum_t ||x_t - recon_t||^2, over tokens AND dims (not a per-token mean)
        self._topk_sq_err_sum = dict.fromkeys(self.topk_decode, 0.0)
        self._prefix_sq_err_sum: dict[int, float] = dict.fromkeys(self.prefix_widths, 0.0)
        self._l0_values: list[torch.Tensor] = []

    def update(self, tokens: np.ndarray | torch.Tensor) -> None:
        """Ingest one batch of NaN-free activation tokens, shape ``(n, d_in)``."""
        x = torch.as_tensor(np.asarray(tokens, dtype=np.float32)).to(device=self._device, dtype=torch.float32)
        if x.ndim != 2 or int(x.shape[1]) != self.d_in:
            raise ValueError(f"tokens must be rank-2 (n, {self.d_in}), got shape={tuple(x.shape)}")
        if x.shape[0] == 0:
            return

        with torch.no_grad():
            acts = self._sae.encode(x)
            recon = self._sae.decode(acts)

        n_prior = self.total_tokens
        self.total_tokens += int(x.shape[0])
        self._mse_sum += torch.mean((recon - x) ** 2, dim=1).sum().item()
        self._cos_sum += F.cosine_similarity(recon, x, dim=1).sum().item()

        # Chan's parallel-variance update: combine this batch's own (numerically stable, two-pass)
        # mean/M2 into the running pooled mean/M2, rather than ever accumulating x or x^2 directly.
        x64 = x.detach().to(torch.float64).cpu()
        n_batch = int(x64.shape[0])
        batch_mean = x64.mean(dim=0)
        batch_m2 = ((x64 - batch_mean) ** 2).sum(dim=0)
        if n_prior == 0:
            self._mean_x = batch_mean
            self._m2_x = batch_m2
        else:
            delta = batch_mean - self._mean_x
            n_total = n_prior + n_batch
            self._mean_x = self._mean_x + delta * (n_batch / n_total)
            self._m2_x = self._m2_x + batch_m2 + delta**2 * (n_prior * n_batch / n_total)
        self._sq_err_sum += ((recon - x).detach().to(torch.float64) ** 2).sum().item()
        self._l0_values.append((acts.detach() > 0).sum(dim=1).cpu())

        for k in self.topk_decode:
            with torch.no_grad():
                recon_k = _decode_with_topk(acts, self._W_dec, self._b_dec, k=k)
            self._topk_sq_err_sum[k] += ((recon_k - x).detach().to(torch.float64) ** 2).sum().item()

        for w in self.prefix_widths:
            with torch.no_grad():
                recon_w = _decode_with_prefix(acts, self._W_dec, self._b_dec, w=w)
            self._prefix_sq_err_sum[w] += ((recon_w - x).detach().to(torch.float64) ** 2).sum().item()

    def finalize(self) -> CoreEvalMetrics:
        """Reduce the accumulated statistics to :class:`CoreEvalMetrics`."""
        if self.total_tokens == 0:
            raise ValueError("no tokens were evaluated; nothing to finalize")
        l0_all = torch.cat(self._l0_values, dim=0).float()

        # Pooled denominator: total variance of the evaluated tokens around their own dataset mean
        # vector (a d_in-vector), not any one token's variance. Guarded against a degenerate,
        # non-positive pool (e.g. every token identical) rather than epsilon-padding it into a
        # huge-but-finite FVU.
        denom = float(self._m2_x.sum().item())
        fvu = self._sq_err_sum / denom if denom > 0 else float("nan")
        # Every k uses the same pooled denominator as the headline `fvu`, so the curve and the
        # summary number are the same quantity at different k.
        topk_fvu_curve = {
            int(k): (self._topk_sq_err_sum[k] / denom if denom > 0 else float("nan")) for k in self.topk_decode
        }
        # Same pooled denominator again, so the prefix curve and the headline `fvu` (its own
        # w=d_sae point) are the same quantity at different Matryoshka/T-SAE nesting widths.
        prefix_fvu_curve = {
            int(w): (self._prefix_sq_err_sum[w] / denom if denom > 0 else float("nan")) for w in self.prefix_widths
        }

        l0_counts, l0_bin_edges = np.histogram(l0_all.numpy(), bins=L0_HISTOGRAM_BINS)
        return CoreEvalMetrics(
            summary={
                "total_tokens": self.total_tokens,
                "mean_mse": self._mse_sum / self.total_tokens,
                "fvu": fvu,
                "mean_cosine": self._cos_sum / self.total_tokens,
                "explained_variance": 1.0 - fvu,
                "mean_l0": float(l0_all.mean().item()),
                "median_l0": float(l0_all.median().item()),
            },
            topk_fvu_curve=topk_fvu_curve,
            l0_counts=l0_counts,
            l0_bin_edges=l0_bin_edges,
            prefix_fvu_curve=prefix_fvu_curve,
        )


class CoreMetricsConsumer:
    """Measure reconstruction quality on tokens the corpus scan has already read.

    A :class:`~zeitgeist.io.corpus_scan.BatchConsumer` that evaluates every ``stride``-th scan
    batch until ``target_tokens`` NaN-free tokens have been seen. Striding rather than taking a
    prefix keeps the evaluated tokens spread across the scanned window, and riding the scan rather
    than drawing an independent pool means these metrics describe exactly the window the firing
    counts describe -- and costs no extra corpus reads at all. (The previous scheme sampled single
    random tokens from the *whole* corpus: 65,536 of them touched 27,482 of a 31,250-chunk file,
    decompressing ~88% of 203 GB to keep 0.1% of it, and reported FVU over series a windowed run
    never scanned.)

    Only these batches are decoded, so the SAE's decode and the top-k decode curve -- the
    expensive part -- are paid for on ~1.5% of the scan's tokens.
    """

    def __init__(
        self,
        sae: SAE,
        *,
        target_tokens: int = DEFAULT_METRICS_TOKENS,
        stride: int = 1,
        topk_decode: tuple[int, ...] = DEFAULT_TOPK_DECODE,
        prefix_widths: tuple[int, ...] = (),
        device: str = "cpu",
        batch_size: int = 4096,
    ):
        if target_tokens <= 0:
            raise ValueError(f"target_tokens must be > 0, got {target_tokens}")
        self._accumulator = CoreEvalAccumulator(
            sae, topk_decode=topk_decode, prefix_widths=prefix_widths, device=device
        )
        self._target_tokens = int(target_tokens)
        self._stride = max(1, int(stride))
        self._batch_size = int(batch_size)

    @property
    def done(self) -> bool:
        return self._accumulator.total_tokens >= self._target_tokens

    @property
    def total_tokens(self) -> int:
        return self._accumulator.total_tokens

    def consume(self, batch: ScanBatch) -> None:
        if batch.index % self._stride or self.done:
            return
        finite = batch.finite.reshape(-1)
        tokens = batch.inputs.reshape(-1, int(batch.inputs.shape[-1]))[finite]
        tokens = tokens[: self._target_tokens - self._accumulator.total_tokens]
        for start in range(0, int(tokens.shape[0]), self._batch_size):
            self._accumulator.update(tokens[start : start + self._batch_size])

    def metrics(self) -> CoreEvalMetrics:
        """The accumulated reconstruction/sparsity metrics."""
        return self._accumulator.finalize()


def metrics_batch_stride(*, n_series: int, batch_series: int, n_patches: int, target_tokens: int) -> int:
    """How many scan batches to skip between evaluated ones to cover ``target_tokens`` in one pass."""
    tokens_per_batch = max(1, int(batch_series) * int(n_patches))
    batches_needed = max(1, -(-int(target_tokens) // tokens_per_batch))
    n_batches = max(1, -(-int(n_series) // int(batch_series)))
    return max(1, n_batches // batches_needed)
