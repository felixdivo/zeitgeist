"""One ordered pass over a set of corpus series, encoded once, fanned out to consumers.

``build-index`` needs three things from the activation corpus that used to be three separate
passes: exact per-latent firing counts and a uniform random sample of every latent's firing series
(``/firing_index`` and ``/properties``), a bit-packed ``feature x series x patch`` firing bitmap
over a random sample of series (``/activation_mask``), and the SAE's reconstruction metrics
(``sae_core_metrics.json``). All three are derived from the same quantity -- ``sae.encode`` of every
patch -- so this module walks an ascending union of the series each output needs, encodes each
batch exactly once, and hands the result to a list of :class:`BatchConsumer` objects.

On a corpus mixing several data sources, the firing counts are also split by the ``source_id`` each
row was dumped from (:class:`FiringBySource`, stored as ``/firing_by_source``), within the same pass.

The transient per-batch latent tensor is ``(batch_series * n_patches, d_sae)`` -- the peak
GPU allocation of the whole command. Lower ``batch_series`` if it does not fit.

The end of the module wires the pieces into the two scans ``build-index`` runs:
:func:`build_firing_index_and_mask` (the full pass writing ``/firing_index`` + ``/activation_mask``
and the core metrics) and :func:`run_core_metrics_only` (the short pass for ``--core-metrics-only``).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import h5py
import numpy as np
import torch
from numpy.typing import NDArray
from sae_lens import SAE
from tqdm.auto import tqdm

from zeitgeist.data.sources import source_labels
from zeitgeist.features.latent_groups import matryoshka_prefix_widths
from zeitgeist.frequency import COMMON_MIN_FIRING_RATE, firing_rate, frequency_class
from zeitgeist.io.activation_mask_index import (
    create_activation_mask_group,
    load_activation_mask_index,
    sample_series_ids,
)
from zeitgeist.io.checkpoints import infer_sae_dims
from zeitgeist.io.feature_analysis import FIRING_GROUP, MASK_GROUP, RDCC_NBYTES, RDCC_NSLOTS, set_root_provenance

logger = logging.getLogger("build_index")


@dataclass
class SeriesHit:
    """One series in which a feature fired on at least one token.

    **One hit == one series, never one firing.** ``fired_token_count`` can be anywhere from 1
    to ``n_tokens``: the hit carries the feature's activation at *every* token of the series,
    including the tokens where it did not fire (those are 0). A series is sampled into the
    index on the strength of firing *somewhere*, so hits are an unbiased sample of firing
    series — they are **not** a sample of firing tokens, and the two differ whenever features
    fire at different rates within a series.

    What this means when you consume hits:

    - Reducing each hit to one number or one patch (the argmax patch, one perturbation
      target) keeps the per-series weighting and is safe. This is what
      ``zeitgeist.clustering.patches`` and ``zeitgeist.locality.measure`` do.
    - Averaging a per-token quantity across hits (``zeitgeist.features.positional``) is also safe:
      every series contributes exactly one row, so the result is "mean activation at position
      p over firing series", and a series that fires on many tokens adds mass at many
      positions *because that is the positional fact being measured*, not because it is
      over-weighted.
    - Pooling every fired token of every hit into one flat population and treating it as a
      random sample of the SAE's firings is **wrong** — it weights each series by its own
      ``fired_token_count``. If you want token-level statistics over the corpus, use the
      exact counts in :class:`FiringTotals` (or ``/activation_mask``), not this index.
    """

    series_id: int  # row index of the series in ``act_ds``
    token_activation: NDArray[np.float32]  # per-token activation of the feature, shape (n_tokens,)
    fired_mask: NDArray[np.bool_]  # token_activation > 0 (selected by the SAE's top-k gate), shape (n_tokens,)
    max_activation: float  # max over token_activation
    fired_token_count: int  # number of tokens that fired (fired_mask.sum()); NOT a sampling weight

    @property
    def peak_token(self) -> int:
        """The token where the feature fired strongest -- the hit's one representative patch.

        NaN-safe: a NaN activation is never the peak (``argmax`` alone would pick it, since NaN
        compares as the maximum), so a corrupted token cannot stand in for the series.
        """
        return int(np.where(np.isnan(self.token_activation), -np.inf, self.token_activation).argmax())


@dataclass(frozen=True)
class ScanBatch:
    """One encoded batch of corpus series, as every consumer sees it.

    ``latents`` is zero wherever ``finite`` is False: :func:`scan_corpus` never sends a
    non-finite patch through the SAE, so ``latents > 0`` is already exactly "fired on a measurable
    patch" and the consumers below do not carry a separate finite mask into their firing tests.
    ``finite`` is still needed for the *denominator*: a patch that was never measured is not a
    patch where nothing fired, and counting it as one biases every firing rate downwards.
    """

    ids: NDArray[np.int64]  # ascending corpus row ids, shape (bsz,)
    inputs: NDArray[np.float32]  # raw activations, shape (bsz, n_patches, d_in)
    latents: NDArray[np.float32]  # encoded latents, shape (bsz, n_patches, d_sae)
    finite: NDArray[np.bool_]  # (bsz, n_patches), False where the input patch held any non-finite value
    index: int  # 0-based batch counter, so a consumer can subsample batches deterministically


@runtime_checkable
class BatchConsumer(Protocol):
    """A per-batch sink for decoded latents. ``scan_corpus`` stops when all report ``done``."""

    @property
    def done(self) -> bool:
        """True once this consumer has everything it needs (lets the scan stop early)."""
        ...

    def consume(self, batch: ScanBatch) -> None:
        """Ingest one batch."""
        ...


def scan_corpus(
    *,
    sae: Any,
    act_ds: Any,
    series_order: NDArray[np.int64],
    batch_series: int,
    device: str,
    consumers: list[BatchConsumer],
    show_progress: bool = True,
    progress_desc: str = "Scanning corpus",
) -> int:
    """Encode ``series_order`` once, ascending, feeding every batch to each consumer.

    Args:
        sae: Inference SAE mapping ``(n, d_in) -> (n, d_sae)`` latents via ``encode``.
        act_ds: Rank-3 ``(n_series, n_patches, d_in)`` activations, an
            :class:`~zeitgeist.data.hdf5.ActivationHDF5Store`'s ``act_ds``.
        series_order: Ascending, unique int array of corpus rows to visit.
        batch_series: Rows loaded and encoded per batch.
        device: Torch device for the forward pass.
        consumers: Sinks; the scan returns as soon as they are all ``done``.
        show_progress: Show a tqdm bar.
        progress_desc: tqdm label.

    Returns:
        The number of series actually visited before every consumer was satisfied.
    """
    series_order = np.asarray(series_order, dtype=np.int64)
    if batch_series <= 0:
        raise ValueError(f"batch_series must be > 0, got {batch_series}")
    _, d_sae = infer_sae_dims(sae)

    visited = 0
    pbar = tqdm(total=int(series_order.shape[0]), desc=progress_desc, unit="series", disable=not show_progress)
    try:
        for index, start in enumerate(range(0, int(series_order.shape[0]), batch_series)):
            if all(consumer.done for consumer in consumers):
                break
            ids = series_order[start : start + batch_series]

            act_np = np.asarray(act_ds[ids], dtype=np.float32)
            bsz, n_patches, d_in = act_np.shape

            finite = np.isfinite(act_np).all(axis=-1)  # (bsz, n_patches)
            flat = act_np.reshape(bsz * n_patches, d_in)
            flat_finite = finite.reshape(-1)

            latents = np.zeros((bsz * n_patches, d_sae), dtype=np.float32)
            if flat_finite.any():
                with torch.no_grad():
                    x = torch.as_tensor(flat[flat_finite], device=device, dtype=torch.float32)
                    encoded = sae.encode(x)
                latents[flat_finite] = encoded.detach().cpu().numpy().astype(np.float32)

            batch = ScanBatch(
                ids=ids,
                inputs=act_np,
                latents=latents.reshape(bsz, n_patches, d_sae),
                finite=finite,
                index=index,
            )
            for consumer in consumers:
                if not consumer.done:
                    consumer.consume(batch)

            visited += bsz
            pbar.update(bsz)
            pbar.set_postfix(done=sum(c.done for c in consumers))
    finally:
        pbar.close()

    return visited


@dataclass(frozen=True)
class FiringTotals:
    """Exact per-latent firing statistics over the scanned window.

    This is what the frequency class is decided from (see :mod:`zeitgeist.frequency`): a count and
    the number of tokens it was counted over, rather than a verdict. Every array is length
    ``d_sae`` and covers latents that never fired as well.
    """

    fired_tokens: NDArray[np.int64]  # tokens on which the latent fired
    fired_series: NDArray[np.int64]  # series in which it fired on at least one token
    sum_activation: NDArray[np.float64]  # summed activation over those tokens
    max_activation: NDArray[np.float64]  # largest single activation seen
    finite_tokens: int  # tokens actually measured -- the denominator of any rate
    finite_series: int  # series actually measured

    @property
    def mean_activation(self) -> NDArray[np.float64]:
        """Mean activation over the tokens where the latent fired (0 where it never did).

        Mean *when active*: a latent that fires rarely but strongly must not be averaged down by
        the tokens it stayed silent on.
        """
        mean = np.zeros_like(self.sum_activation)
        fired = self.fired_tokens > 0
        mean[fired] = self.sum_activation[fired] / self.fired_tokens[fired]
        return mean


@dataclass(frozen=True)
class FiringBySource:
    """:class:`FiringTotals`' token count and max activation, split by data-mix component.

    Row ``s`` covers only the scanned series whose corpus ``source_id`` is ``s`` (labelled
    ``labels[s]``, from the corpus's ``probing_sources``), so summing ``fired_tokens`` /
    ``finite_tokens`` / ``finite_series`` over sources, or taking the max of ``max_activation``,
    recovers the whole-window totals exactly. Only built for a corpus of two or more sources.
    """

    labels: tuple[str, ...]
    fired_tokens: NDArray[np.int64]  # (n_sources, d_sae) tokens on which the latent fired
    max_activation: NDArray[np.float64]  # (n_sources, d_sae) largest single activation seen
    finite_tokens: NDArray[np.int64]  # (n_sources,) tokens measured -- each row's rate denominator
    finite_series: NDArray[np.int64]  # (n_sources,) series scanned

    @property
    def firing_rates(self) -> NDArray[np.float64]:
        """``(n_sources, d_sae)`` per-source firing rate; an all-NaN row for a source never measured."""
        return np.stack(
            [
                firing_rate(counts, int(tokens))
                for counts, tokens in zip(self.fired_tokens, self.finite_tokens, strict=True)
            ]
        )


@dataclass(frozen=True)
class FiringExamples:
    """The sampled firing series of every latent that fired at least once, packed for storage.

    Rows are aligned to ``feature_ids``, and the fixed-width arrays are zero- / ``-1``-padded past
    each row's ``hit_counts`` entry — the exact layout ``/firing_index`` stores.
    """

    feature_ids: NDArray[np.int64]  # latents with at least one stored example, ascending
    token_activation: NDArray[np.float32]  # (n_rows, target_examples, n_tokens)
    series_ids: NDArray[np.int64]  # (n_rows, target_examples), -1 past hit_counts
    hit_counts: NDArray[np.int64]  # (n_rows,) stored examples, capped at target_examples


class FiringExamplesConsumer:
    """Count every latent's firings exactly, and keep a uniform sample of its firing series.

    **Every latent is measured.** There is no liveness pre-filter: deciding which latents to look
    at needs a firing rate, and a firing rate is what this consumer produces. The scan sees each
    token once, so the counts here are exact over ``[start_series, end_series)`` rather than
    estimated from a sample, and a latent firing once per million tokens is measured as precisely
    as one firing on every token.

    **The sampling unit is the series, not the firing.** A series enters the candidate pool
    once if the feature fired on *any* of its patches, so a series where the feature fires on
    thirty patches is exactly as likely to be kept as one where it fires on a single patch.
    The stored :class:`SeriesHit` then carries that series' whole ``token_activation`` vector,
    which is what lets a consumer pick the max-activating patch (or profile every position)
    after the fact — see :class:`SeriesHit` for how to use it without reintroducing a bias.
    Token-level questions belong to :class:`FiringTotals`, which is exact and unweighted.

    Selection is Algorithm R reservoir sampling over the feature's firing series in
    ``[start_series, end_series)``, so every firing series in the window has the same
    ``min(1, target_examples / n_firing_series)`` chance of being stored regardless of where
    it sits in the corpus. Taking the *first* ``target_examples`` instead — the scheme this
    replaced — biases the sample toward the head of the corpus, which matters as soon as the
    corpus is ordered by anything meaningful (dataset, length, provenance).

    Ids outside ``[start_series, end_series)`` are ignored, so the same scan can also carry
    mask-sample rows that fall outside that window.

    The sample is reproducible from ``seed`` alone: randomness is drawn as one float per
    *replacement candidate* in ascending series order, so the result does not depend on
    ``batch_series`` or on how the scan batches the corpus.

    Selection *among* the stored examples is a separate, downstream choice: this consumer
    decides which series are kept, and :class:`~zeitgeist.io.FeatureFiringIndex` decides which
    of the kept ones a given stage receives (see :data:`zeitgeist.io.EXAMPLE_SELECTIONS`).

    Given ``source_of`` -- the data-mix component of every corpus row, indexed by row id (a
    corpus's ``source_id`` dataset) -- and its ``source_labels``, the same counts are also split
    by component (:meth:`by_source`). That split rides on the per-series reductions the totals
    are built from anyway, so it costs no extra pass over the latent tensor.
    """

    def __init__(
        self,
        *,
        d_sae: int,
        start_series: int,
        end_series: int,
        target_examples: int,
        seed: int,
        source_of: NDArray[np.integer] | None = None,
        source_labels: tuple[str, ...] = (),
    ):
        if target_examples <= 0:
            raise ValueError(f"target_examples must be > 0, got {target_examples}")
        if d_sae <= 0:
            raise ValueError(f"d_sae must be > 0, got {d_sae}")
        if source_of is not None and not source_labels:
            raise ValueError("source_of needs its source_labels")
        self.d_sae = int(d_sae)
        self.target_examples = int(target_examples)
        self.start_series = int(start_series)
        self.end_series = int(end_series)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

        # Firing series seen so far per latent. This is the reservoir's arrival counter and the
        # true firing-series count at once -- which the stored ``hit_counts`` stops revealing as
        # soon as the reservoir fills.
        self._seen = np.zeros(self.d_sae, dtype=np.int64)
        self._fired_tokens = np.zeros(self.d_sae, dtype=np.int64)
        self._sum_activation = np.zeros(self.d_sae, dtype=np.float64)
        self._max_activation = np.zeros(self.d_sae, dtype=np.float64)
        self._finite_tokens = 0
        self.scanned_series = 0

        self._source_of = None if source_of is None else np.asarray(source_of, dtype=np.int64)
        self._source_labels = tuple(str(label) for label in source_labels)
        n_sources = len(self._source_labels)
        self._fired_by_source = np.zeros((n_sources, self.d_sae), dtype=np.int64)
        self._max_by_source = np.zeros((n_sources, self.d_sae), dtype=np.float64)
        self._finite_tokens_by_source = np.zeros(n_sources, dtype=np.int64)
        self._series_by_source = np.zeros(n_sources, dtype=np.int64)

        # Reservoir slots, in the very layout ``/firing_index`` stores. Dense rather than a dict
        # of per-latent lists: covering every latent makes the dict's per-hit object overhead the
        # dominant cost, and this shape hands the writer its arrays with no repacking pass.
        # Sized on the first batch, once ``n_tokens`` is known.
        self._token_activation: NDArray[np.float32] | None = None
        self._series_ids: NDArray[np.int64] | None = None

    @property
    def done(self) -> bool:
        # Never: a uniform sample requires seeing every firing series in the window, and exact
        # counts require seeing every token of it.
        return False

    def totals(self) -> FiringTotals:
        """The exact per-latent firing statistics accumulated so far."""
        return FiringTotals(
            fired_tokens=self._fired_tokens.copy(),
            fired_series=self._seen.copy(),
            sum_activation=self._sum_activation.copy(),
            max_activation=self._max_activation.copy(),
            finite_tokens=int(self._finite_tokens),
            finite_series=int(self.scanned_series),
        )

    def by_source(self) -> FiringBySource | None:
        """The firing totals split by data-mix component, or ``None`` when no ``source_of`` was given."""
        if self._source_of is None:
            return None
        return FiringBySource(
            labels=self._source_labels,
            fired_tokens=self._fired_by_source.copy(),
            max_activation=self._max_by_source.copy(),
            finite_tokens=self._finite_tokens_by_source.copy(),
            finite_series=self._series_by_source.copy(),
        )

    def examples(self) -> FiringExamples:
        """The sampled firing series, restricted to latents that fired at least once.

        Consuming: the reservoir buffers are handed over rather than copied, and the consumer is
        left empty. They are the largest thing this pass holds (2.4 GB at production sizes), and
        the caller goes straight on to stream them to disk -- keeping a second reference alive
        through that write would double the peak for no benefit. Call it once.
        """
        if self._token_activation is None or self._series_ids is None:
            raise RuntimeError("FiringExamplesConsumer has no collected examples to hand over")
        token_activation, self._token_activation = self._token_activation, None
        series_ids, self._series_ids = self._series_ids, None

        hit_counts = np.minimum(self._seen, self.target_examples)
        feature_ids = np.nonzero(hit_counts > 0)[0].astype(np.int64)
        if feature_ids.shape[0] < hit_counts.shape[0]:
            # Only pay for the subsetting copy when there is actually something to drop.
            token_activation, series_ids = token_activation[feature_ids], series_ids[feature_ids]
        return FiringExamples(
            feature_ids=feature_ids,
            token_activation=token_activation,
            series_ids=series_ids,
            hit_counts=hit_counts[feature_ids],
        )

    def _allocate(self, n_tokens: int) -> None:
        if self._token_activation is not None:
            return
        self._token_activation = np.zeros((self.d_sae, self.target_examples, n_tokens), dtype=np.float32)
        self._series_ids = np.full((self.d_sae, self.target_examples), -1, dtype=np.int64)

    def consume(self, batch: ScanBatch) -> None:
        # ``batch.ids`` is ascending, so the window is a contiguous span -- take it as a *slice*.
        # Selecting with a boolean or index array instead would copy the whole latent tensor
        # (~300 MB at production batch sizes) on every batch, and in the usual case where the whole
        # batch is in window that copy is byte-for-byte identical to what it copied from.
        lo, hi = np.searchsorted(batch.ids, [self.start_series, self.end_series])
        lo, hi = int(lo), int(hi)
        if hi <= lo:
            return
        self.scanned_series += hi - lo
        acts = batch.latents[lo:hi]  # (n_rows, n_patches, d_sae), a view
        self._allocate(int(acts.shape[1]))

        # See ScanBatch: non-finite patches are already zero, so "> 0" is exactly "fired on a
        # measurable patch" and no separate finite mask is needed here. The magnitude reductions
        # take ``where=fired`` rather than a masked copy: at this tensor's size (hundreds of MB per
        # batch) a temporary is the whole cost, and it also keeps the sum honest for an SAE whose
        # encode can go negative, where a plain sum would fold silent tokens into the mean.
        #
        # Count and max are reduced over patches first, per series: the (n_rows, d_sae) results are
        # small, so the whole-window totals, the "fired in this series" bit and the per-source split
        # below all come from them without another pass over the big tensor.
        fired = acts > 0
        row_finite = batch.finite[lo:hi].sum(axis=1, dtype=np.int64)  # (n_rows,)
        row_fired = fired.sum(axis=1, dtype=np.int64)  # (n_rows, d_sae)
        row_max = acts.max(axis=1, initial=0.0, where=fired)  # (n_rows, d_sae)
        self._finite_tokens += int(row_finite.sum())
        self._fired_tokens += row_fired.sum(axis=0)
        self._sum_activation += acts.sum(axis=(0, 1), dtype=np.float64, where=fired)
        np.maximum(self._max_activation, row_max.max(axis=0), out=self._max_activation)
        if self._source_of is not None:
            self._accumulate_by_source(self._source_of[batch.ids[lo:hi]], row_finite, row_fired, row_max)

        # One bit per (series, latent): patch multiplicity within a series is collapsed here, so a
        # series counts once however many of its patches fired.
        fired_series = row_fired > 0  # (n_rows, d_sae)
        if not fired_series.any():
            return

        # Arrival index of every (row, latent) firing, continuing the per-latent count from
        # previous batches: seen_before + how many earlier rows of this batch also fired.
        arrival = self._seen + np.cumsum(fired_series, axis=0) - 1
        pair_rows, pair_cols = np.nonzero(fired_series)  # row-major: ascending series order
        n_arr = arrival[pair_rows, pair_cols]

        # Algorithm R: arrival n fills slot n while the reservoir has room, else replaces a
        # uniformly drawn slot in [0, n] and is dropped when that slot is out of range.
        slots = n_arr.copy()
        full = n_arr >= self.target_examples
        if full.any():
            draws = (self._rng.random(int(full.sum())) * (n_arr[full] + 1)).astype(np.int64)
            np.minimum(draws, n_arr[full], out=draws)  # guard the 1.0 floating-point edge
            slots[full] = np.where(draws < self.target_examples, draws, -1)

        self._seen += fired_series.sum(axis=0, dtype=np.int64)

        keep = np.nonzero(slots >= 0)[0]
        if not keep.size:
            return
        # Two firings in one batch can draw the same slot of the same latent. Strictly sequential
        # Algorithm R lets the later series win, and ``keep`` is already in ascending series
        # order, so keep each (latent, slot) key's last occurrence and write the rest in one go.
        keys = pair_cols[keep] * self.target_examples + slots[keep]
        _, last_reversed = np.unique(keys[::-1], return_index=True)
        keep = keep[keep.size - 1 - last_reversed]

        rows, cols, dst = pair_rows[keep], pair_cols[keep], slots[keep]
        assert self._token_activation is not None and self._series_ids is not None
        self._token_activation[cols, dst] = acts[rows, :, cols]
        self._series_ids[cols, dst] = batch.ids[lo + rows]

    def _accumulate_by_source(
        self,
        sources: NDArray[np.int64],
        row_finite: NDArray[np.int64],
        row_fired: NDArray[np.int64],
        row_max: NDArray[np.float32],
    ) -> None:
        """Fold one batch's per-series reductions into the per-source totals (``sources`` is per row)."""
        n_sources = len(self._source_labels)
        self._finite_tokens_by_source += np.bincount(sources, weights=row_finite, minlength=n_sources).astype(np.int64)
        self._series_by_source += np.bincount(sources, minlength=n_sources)
        for source in np.unique(sources).tolist():
            rows = sources == source
            self._fired_by_source[source] += row_fired[rows].sum(axis=0)
            np.maximum(self._max_by_source[source], row_max[rows].max(axis=0), out=self._max_by_source[source])


class ActivationMaskConsumer:
    """Pack ``latents > 0`` for a fixed set of sampled series into a bit-packed dataset.

    Constructed with an open, zero-initialised ``packed_mask`` dataset of shape
    ``(n_sample, n_patches, ceil(n_features / 8))`` and the ascending ``source_series_ids``
    it indexes. Non-finite patches stay all-false, which is why :attr:`finite_tokens` is
    accumulated alongside: a rate derived from the stored bitmap needs a denominator that
    excludes them, and the bitmap itself cannot tell the two kinds of zero apart.
    ``source_series_ids`` must be a subset of the ``series_order`` passed to
    :func:`scan_corpus`, so each batch's matching rows land at a contiguous block of stored
    positions.

    Each write covers only the *sampled* rows of one scan batch, so it is a partial-chunk
    write; open the file with a chunk cache (``RDCC_NBYTES``) or HDF5 recompresses the chunk
    on every touch.
    """

    def __init__(
        self,
        packed_mask: h5py.Dataset,
        *,
        source_series_ids: NDArray[np.int64],
        n_features: int,
        bitorder: str = "little",
    ):
        self._packed = packed_mask
        self._ids = np.asarray(source_series_ids, dtype=np.int64)
        self._pos_by_id = {int(s): i for i, s in enumerate(self._ids)}
        self._n_features = int(n_features)
        self._bitorder = bitorder
        self._written = 0
        self.finite_tokens = 0

    @property
    def done(self) -> bool:
        return self._written >= int(self._ids.shape[0])

    def consume(self, batch: ScanBatch) -> None:
        rows = [i for i, s in enumerate(batch.ids.tolist()) if int(s) in self._pos_by_id]
        if not rows:
            return
        positions = [self._pos_by_id[int(batch.ids[r])] for r in rows]
        first = positions[0]
        if positions != list(range(first, first + len(positions))):
            raise AssertionError("mask-sample rows are not contiguous in stored order; series_order must be sorted")

        rows_arr = np.asarray(rows, dtype=np.int64)
        fired = batch.latents[rows_arr] > 0  # non-finite patches are already zero (see ScanBatch)
        packed = np.packbits(fired[:, :, : self._n_features], axis=-1, bitorder=self._bitorder)
        self._packed[first : first + len(positions)] = packed
        self.finite_tokens += int(batch.finite[rows_arr].sum())
        self._written += len(positions)


# --------------------------------------------------------------------------------------
# The build-index scans: one full pass for the firing index + mask, one short one for metrics
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexScanConfig:
    """How one ``build-index`` scan is sized: its scan-sizing flags, its seed and its device.

    The field names are the ``build-index`` flags' own (``--target-examples`` -> ``target_examples``),
    which is what lets the three commands that size a scan build this straight from their parsed
    options.
    """

    target_examples: int
    batch_series: int
    start_series: int
    end_series: int | None  # None scans to the end of the corpus
    sample_fraction: float
    seed: int
    device: str

    def __post_init__(self) -> None:
        if self.target_examples <= 0:
            raise ValueError(f"target_examples must be > 0, got {self.target_examples}")
        if self.batch_series <= 0:
            raise ValueError(f"batch_series must be > 0, got {self.batch_series}")
        if not 0 < self.sample_fraction <= 1:
            raise ValueError(f"sample_fraction must be in (0, 1], got {self.sample_fraction}")


#: The corpus dataset recording which data-mix component produced each row (:mod:`zeitgeist.data.dump`).
CORPUS_SOURCE_KEY = "source_id"


def corpus_sources(corpus: h5py.File, n_series: int) -> tuple[NDArray[np.int64], tuple[str, ...]] | None:
    """Every corpus row's data-mix component and the components' labels -- or ``None``: no split.

    ``None`` for a corpus with nothing to split: one dumped before ``source_id`` existed (every
    such corpus is a single source), a single-source one, or one whose ``source_id`` does not
    line up with its rows or its ``probing_sources`` -- the last with a warning, since the split
    is an extra the scan must not fail over.
    """
    if CORPUS_SOURCE_KEY not in corpus or "probing_sources" not in corpus.attrs:
        return None
    try:
        labels = tuple(source_labels(str(corpus.attrs["probing_sources"])))
    except (ValueError, KeyError, TypeError) as exc:
        logger.warning("Not splitting firing counts by source: unreadable probing_sources (%s)", exc)
        return None
    if len(labels) < 2:
        return None
    source_of = np.asarray(corpus[CORPUS_SOURCE_KEY][:], dtype=np.int64)
    if source_of.shape != (int(n_series),) or (
        source_of.size and not 0 <= source_of.min() <= source_of.max() < len(labels)
    ):
        logger.warning(
            "Not splitting firing counts by source: %s (shape %s) does not match the corpus's %d series "
            "or its %d sources in probing_sources.",
            CORPUS_SOURCE_KEY,
            source_of.shape,
            n_series,
            len(labels),
        )
        return None
    return source_of, labels


def _save_core_metrics(metrics_consumer: Any, sae_path: Path) -> None:
    """Write ``sae_core_metrics.json`` from a finished consumer and log what went into it."""
    from zeitgeist.saes.evaluation import save_core_metrics_json  # deferred -- see build_firing_index_and_mask

    metrics = metrics_consumer.metrics()
    path = save_core_metrics_json(metrics, sae_path)
    logger.info("Saved core metrics to %s (%s tokens)", path, f"{metrics_consumer.total_tokens:,}")
    for key, value in metrics.summary.items():
        logger.info("  %-24s %s", key, f"{value:.6g}" if isinstance(value, float) else value)


def build_firing_index_and_mask(
    config: IndexScanConfig,
    *,
    sae: SAE,
    d_in: int,
    d_sae: int,
    sae_path: Path,
    hdf5_path: Path,
    activation_key: str,
    model_name: str,
    output_path: Path,
    sae_weights_sha256: str | None,
    sae_architecture: str,
    firing_attrs: Mapping[str, object],
) -> None:
    """Evaluate the SAE and write ``/firing_index`` + ``/activation_mask`` from one corpus pass.

    ``firing_attrs`` are this run's scan parameters, stamped onto ``/firing_index`` so a later run
    can tell whether the stored groups answer its question.
    """
    # Deferred: each of these imports this module, directly or through ``zeitgeist.io``'s package
    # init, so a top-level import here would be circular (likewise in the two functions below).
    from zeitgeist.data.hdf5 import opened_store
    from zeitgeist.io.feature_firing_index import save_feature_firing_index
    from zeitgeist.saes.evaluation import DEFAULT_METRICS_TOKENS, CoreMetricsConsumer, metrics_batch_stride

    with opened_store(hdf5_path, activation_key, d_in) as (store, n_tokens):
        n_series_total = int(store.n_series)

        # Series ranges — both within [start, end).
        start_series = int(config.start_series)
        end_series = n_series_total if config.end_series is None else min(int(config.end_series), n_series_total)
        if start_series < 0 or start_series >= n_series_total:
            raise ValueError(f"Invalid --start-series={start_series} for corpus of {n_series_total} series")
        if end_series <= start_series:
            raise ValueError(f"Empty scan range [{start_series}, {end_series})")

        window = np.arange(start_series, end_series, dtype=np.int64)
        # The mask's sample is drawn from the window, so scanning the window serves both outputs.
        mask_sample = sample_series_ids(window, fraction=config.sample_fraction, seed=config.seed)
        series_order = window

        logger.info(
            "Indexing all %d latents; scanning series [%s, %s) of %s "
            "(n_tokens=%d, target_examples=%d); mask sample = %d series (%.3g of the window)",
            d_sae,
            f"{start_series:,}",
            f"{end_series:,}",
            f"{n_series_total:,}",
            n_tokens,
            config.target_examples,
            int(mask_sample.shape[0]),
            mask_sample.shape[0] / max(window.shape[0], 1),
        )

        # No liveness pre-filter: deciding which latents are worth indexing needs a firing rate,
        # and the firing rate is what this scan produces. Covering every latent is also *cheaper*
        # than the old filtered path, which gathered the selected columns out of each batch.
        sources = corpus_sources(store.file, n_series_total)
        firing_consumer = FiringExamplesConsumer(
            d_sae=d_sae,
            start_series=start_series,
            end_series=end_series,
            target_examples=config.target_examples,
            seed=config.seed,
            source_of=None if sources is None else sources[0],
            source_labels=() if sources is None else sources[1],
        )
        metrics_consumer = CoreMetricsConsumer(
            sae,
            target_tokens=DEFAULT_METRICS_TOKENS,
            stride=metrics_batch_stride(
                n_series=int(series_order.shape[0]),
                batch_series=config.batch_series,
                n_patches=n_tokens,
                target_tokens=DEFAULT_METRICS_TOKENS,
            ),
            prefix_widths=matryoshka_prefix_widths(sae_path),
            device=config.device,
        )

        # Create /activation_mask up front so a crash mid-scan leaves only that group partial.
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # The mask is filled in partial-chunk slices (only the sampled rows of each scan
        # batch), so give the handle a chunk cache big enough to hold the chunks in flight —
        # otherwise every touch recompresses the whole chunk.
        with h5py.File(output_path, "a", rdcc_nbytes=RDCC_NBYTES, rdcc_nslots=RDCC_NSLOTS) as file:
            set_root_provenance(
                file,
                sae_path=sae_path,
                hdf5_path=hdf5_path,
                activation_key=activation_key,
                sae_weights_sha256=sae_weights_sha256,
                sae_architecture=sae_architecture,
                d_in=d_in,
                model_name=model_name,
            )
            try:
                packed_mask = create_activation_mask_group(
                    file,
                    n_features=d_sae,
                    n_patches=n_tokens,
                    sample_ids=mask_sample,
                    source_series_count=int(window.shape[0]),
                    seed=config.seed,
                    requested_fraction=config.sample_fraction,
                )
                mask_consumer = ActivationMaskConsumer(packed_mask, source_series_ids=mask_sample, n_features=d_sae)
                scan_corpus(
                    sae=sae,
                    act_ds=store.act_ds,
                    series_order=series_order,
                    batch_series=config.batch_series,
                    device=config.device,
                    consumers=[firing_consumer, mask_consumer, metrics_consumer],
                    progress_desc="Building index",
                )
                # The bitmap cannot tell "silent" from "missing", so its denominator has to be
                # recorded beside it or every rate derived from it is biased low.
                packed_mask.parent.attrs["finite_token_count"] = int(mask_consumer.finite_tokens)
            except BaseException:
                if MASK_GROUP in file:
                    del file[MASK_GROUP]
                raise

    totals = firing_consumer.totals()
    by_source = firing_consumer.by_source()
    examples = firing_consumer.examples()

    _save_core_metrics(metrics_consumer, sae_path)

    classes = np.asarray(frequency_class(totals.fired_tokens, totals.finite_tokens, totals.finite_series))
    labels, label_counts = np.unique(classes, return_counts=True)
    counts = dict(zip(labels.tolist(), label_counts.tolist(), strict=True))
    never = counts.get("dead", 0)
    logger.info(
        "Scanned %s series / %s finite tokens; %d dead, %d rare, %d common (rate >= %g), %d dense "
        "(> 1 firing/series) out of %d latents",
        f"{totals.finite_series:,}",
        f"{totals.finite_tokens:,}",
        counts.get("dead", 0),
        counts.get("rare", 0),
        counts.get("common", 0),
        COMMON_MIN_FIRING_RATE,
        counts.get("dense", 0),
        d_sae,
    )
    reached_cap = int((examples.hit_counts >= config.target_examples).sum())
    logger.info(
        "Features with a full reservoir (%d sampled of more): %d / %d indexed",
        config.target_examples,
        reached_cap,
        int(examples.feature_ids.shape[0]),
    )
    firing_series = totals.fired_series[totals.fired_series > 0]
    if firing_series.size:
        logger.info(
            "Firing series per firing latent over the window: min=%s median=%s max=%s "
            "(sampling fraction %.3g at the median)",
            f"{firing_series.min():,}",
            f"{int(np.median(firing_series)):,}",
            f"{firing_series.max():,}",
            min(1.0, config.target_examples / max(int(np.median(firing_series)), 1)),
        )
    if never:
        logger.info("Leaving %d never-firing latent(s) out of the index (their scalars are still stored)", never)
    if by_source is not None:
        for label, series, tokens, fired in zip(
            by_source.labels, by_source.finite_series, by_source.finite_tokens, by_source.fired_tokens, strict=True
        ):
            logger.info(
                "Source %s: %s series / %s finite tokens; %d latents fire on it",
                label,
                f"{int(series):,}",
                f"{int(tokens):,}",
                int((fired > 0).sum()),
            )

    save_feature_firing_index(
        examples,
        totals=totals,
        by_source=by_source,
        sae_path=sae_path,
        hdf5_path=hdf5_path,
        activation_key=activation_key,
        target_examples=config.target_examples,
        n_tokens=n_tokens,
        output_path=output_path,
        extra_attrs=firing_attrs,
    )

    with load_activation_mask_index(output_path) as mask_index:
        logger.info(
            "/%s = %d indexed features, /%s logical shape %s",
            FIRING_GROUP,
            int(examples.feature_ids.shape[0]),
            MASK_GROUP,
            mask_index.shape,
        )


def run_core_metrics_only(
    config: IndexScanConfig,
    *,
    sae: SAE,
    d_in: int,
    sae_path: Path,
    hdf5_path: Path,
    activation_key: str,
) -> None:
    """Refresh ``sae_core_metrics.json`` without touching ``feature_analysis.h5``.

    Scans just enough series to reach ``DEFAULT_METRICS_TOKENS``, starting at
    ``--start-series``. Reconstruction quality is a token-pooled average, so a contiguous block of
    series is as good a sample as a scattered one and costs a sequential read instead of the random
    per-token reads this replaced. Never creates or opens the output HDF5 file, so there is no
    partially-written group to worry about on a crash mid-evaluation.
    """
    from zeitgeist.data.hdf5 import opened_store  # deferred -- see build_firing_index_and_mask
    from zeitgeist.saes.evaluation import DEFAULT_METRICS_TOKENS, CoreMetricsConsumer

    with opened_store(hdf5_path, activation_key, d_in) as (store, n_tokens):
        needed = -(-DEFAULT_METRICS_TOKENS // max(n_tokens, 1))
        start = int(config.start_series)
        series_order = np.arange(start, min(start + needed, int(store.n_series)), dtype=np.int64)
        logger.info(
            "Evaluating SAE over %s series (~%s tokens)", f"{len(series_order):,}", f"{DEFAULT_METRICS_TOKENS:,}"
        )

        metrics_consumer = CoreMetricsConsumer(
            sae,
            target_tokens=DEFAULT_METRICS_TOKENS,
            prefix_widths=matryoshka_prefix_widths(sae_path),
            device=config.device,
        )
        scan_corpus(
            sae=sae,
            act_ds=store.act_ds,
            series_order=series_order,
            batch_series=config.batch_series,
            device=config.device,
            consumers=[metrics_consumer],
            progress_desc="Evaluating SAE",
        )

    _save_core_metrics(metrics_consumer, sae_path)
