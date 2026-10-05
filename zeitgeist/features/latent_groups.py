"""How a Matryoshka or T-SAE checkpoint partitions its latents into nested groups, in one place.

A Matryoshka BatchTopK SAE (and T-SAE, which adds a temporal contrastive loss on top of it) is
trained with a nested reconstruction loss: latents ``[0, w0)`` alone must already reconstruct the
input, latents ``[0, w1)`` must reconstruct it better, and so on up to the full ``d_sae``. The
training cfg's ``matryoshka_widths`` records those cut points as CUMULATIVE PREFIX BOUNDARIES
ending at ``d_sae`` -- e.g. ``[614, 3072]``, not ``[614, 2458]`` group sizes.

An SAE checkpoint directory is ``<run>/final/inference/`` (the inference export sae-lens loads for
everything downstream). sae-lens rewrites that export's own ``cfg.json`` -- it always writes
``architecture: "jumprelu"`` there and drops ``k``/``matryoshka_widths`` entirely, because at
inference time a Matryoshka/T-SAE checkpoint *is* just a JumpReLU SAE; the nested structure only
mattered for training. The one directory up, ``<run>/final/cfg.json``, is the original TRAINING
cfg and is the only place any of this survives on disk.

T-SAE (Bhalla et al., ICLR 2026) is Matryoshka BatchTopK plus a temporal InfoNCE loss applied to
group 0 only -- see ``zeitgeist/saes/tsae/sae.py``, which owns the 20%/80% high/low split at
training time. This module only reads what was recorded; it never re-derives that split.

Deliberately import-light: reading a checkpoint's group structure is a cheap, frequent operation
(the report does it for every discovered checkpoint), so this module pulls in only ``numpy`` and
stdlib at parse time. ``zeitgeist.io`` is imported lazily, inside the functions that need it,
because it transitively imports ``torch`` and ``sae_lens`` -- and
importing ``zeitgeist.saes.tsae`` (which registers a training class with sae-lens as a side
effect of import) must never happen just because someone asked what group a latent is in.

The end of the module holds two cheap whole-SAE health checks the report draws on (firing
persistence, decoder near-duplication); they follow the same lazy-import rule.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

GROUPED_ARCHITECTURES: frozenset[str] = frozenset({"matryoshka_batchtopk", "tsae"})

# Training-only hyperparameters T-SAE adds on top of Matryoshka BatchTopK (see sae.py's
# ``TSAETrainingSAEConfig``); carried through verbatim for anything that wants to show them.
_TSAE_EXTRA_KEYS = ("temporal_offset", "temperature", "contrastive_coefficient")


@dataclass(frozen=True)
class LatentGroups:
    """One checkpoint's latent partition, read from its training cfg.

    ``boundaries`` are cumulative (as stored in ``matryoshka_widths``): group ``g`` owns latent
    indices ``[boundaries[g-1], boundaries[g])`` (or ``[0, boundaries[0])`` for ``g == 0``).
    """

    architecture: str
    d_sae: int
    boundaries: tuple[int, ...]
    k: float | None
    extra: Mapping[str, object]

    @property
    def n_groups(self) -> int:
        return len(self.boundaries)

    @property
    def sizes(self) -> tuple[int, ...]:
        """Group sizes -- the deltas between consecutive boundaries (first delta from 0)."""
        return tuple(int(size) for size in np.diff((0, *self.boundaries)))

    @property
    def labels(self) -> tuple[str, ...]:
        """Human-readable per-group labels, e.g. ``"g0 [0:614] · temporal"`` for T-SAE's group 0."""
        labels = []
        start = 0
        for group, end in enumerate(self.boundaries):
            label = f"g{group} [{start}:{end}]"
            if group == 0 and self.is_temporal:
                label += " · temporal"
            labels.append(label)
            start = end
        return tuple(labels)

    @property
    def is_temporal(self) -> bool:
        """Whether group 0 carries T-SAE's temporal contrastive loss."""
        return self.architecture == "tsae"

    def group_of(self, ids: NDArray[np.integer]) -> NDArray[np.int64]:
        """The group index of each latent id in ``ids``."""
        return np.searchsorted(np.asarray(self.boundaries), np.asarray(ids), side="right").astype(np.int64)

    def mask(self, group: int) -> NDArray[np.bool_]:
        """A length-``d_sae`` boolean mask selecting latent indices belonging to ``group``."""
        start = 0 if group == 0 else self.boundaries[group - 1]
        end = self.boundaries[group]
        mask = np.zeros(self.d_sae, dtype=bool)
        mask[start:end] = True
        return mask


def true_architecture(sae_path: str | Path) -> str:
    """The architecture this checkpoint was TRAINED with.

    sae-lens rewrites the inference export's own ``architecture`` to ``"jumprelu"`` for every
    checkpoint (see module docstring), so this reads the training ``cfg.json`` one directory up
    from ``sae_path`` and only falls back to the (rewritten) inference value when no training cfg
    exists at all.
    """
    sae_path = Path(sae_path)
    from zeitgeist.io.checkpoints import load_sae_cfg_json, load_training_cfg  # deferred -- see module docstring

    architecture = load_training_cfg(sae_path, default={}).get("architecture")
    if architecture:
        return architecture
    return load_sae_cfg_json(sae_path).get("architecture", "jumprelu")


def read_latent_groups(sae_path: str | Path, *, d_sae: int | None = None) -> LatentGroups | None:
    """The latent partition for this SAE, or ``None`` when it has none.

    Reads the training ``cfg.json`` one directory up from ``sae_path`` -- the inference export's
    own cfg can't be trusted (see module docstring). Never raises: a checkpoint whose training cfg
    is missing, unreadable, not a grouped architecture, or records a ``matryoshka_widths`` that
    doesn't hold together is exactly as ungrouped as one that was never Matryoshka/T-SAE, and 30
    flat checkpoints hit this path on every report render, so failures are logged at ``debug``
    rather than ``warning``.

    ``d_sae``, when given, must agree with the cfg's own ``d_sae`` -- this guards the "look one
    directory up" heuristic against silently reading an unrelated checkpoint's config.
    """
    sae_path = Path(sae_path)
    from zeitgeist.io.checkpoints import load_training_cfg  # deferred -- see module docstring

    try:
        cfg = load_training_cfg(sae_path)
    except FileNotFoundError:
        logger.debug("No training cfg.json above %s; not a grouped checkpoint.", sae_path)
        return None
    except (OSError, ValueError) as exc:
        # ValueError covers json.JSONDecodeError; OSError covers permission/IO issues on read.
        logger.debug("Training cfg.json above %s is unreadable: %s", sae_path, exc)
        return None

    architecture = cfg.get("architecture")
    if architecture not in GROUPED_ARCHITECTURES:
        logger.debug("%s was trained as %r, not a grouped architecture.", sae_path, architecture)
        return None

    widths = cfg.get("matryoshka_widths")
    if not isinstance(widths, list) or len(widths) < 2:
        logger.debug("%s has no usable matryoshka_widths: %r", sae_path, widths)
        return None
    try:
        boundaries = tuple(int(width) for width in widths)
    except (TypeError, ValueError):
        logger.debug("%s has non-integer matryoshka_widths: %r", sae_path, widths)
        return None
    if any(b <= 0 for b in boundaries) or any(later <= earlier for earlier, later in pairwise(boundaries)):
        logger.debug("%s has non-increasing or non-positive matryoshka_widths: %r", sae_path, boundaries)
        return None

    try:
        cfg_d_sae = int(cfg.get("d_sae"))
    except (TypeError, ValueError):
        logger.debug("%s has no usable d_sae in its training cfg: %r", sae_path, cfg.get("d_sae"))
        return None
    if boundaries[-1] != cfg_d_sae:
        logger.debug("%s matryoshka_widths %r don't end at its own cfg d_sae=%r", sae_path, boundaries, cfg_d_sae)
        return None
    if d_sae is not None and int(d_sae) != cfg_d_sae:
        logger.debug("%s: caller-passed d_sae=%r disagrees with cfg d_sae=%r", sae_path, d_sae, cfg_d_sae)
        return None

    extra = {key: cfg[key] for key in _TSAE_EXTRA_KEYS if key in cfg} if architecture == "tsae" else {}
    raw_k = cfg.get("k")

    return LatentGroups(
        architecture=architecture,
        d_sae=cfg_d_sae,
        boundaries=boundaries,
        k=float(raw_k) if raw_k is not None else None,
        extra=extra,
    )


def matryoshka_prefix_widths(sae_path: Path) -> tuple[int, ...]:
    """This checkpoint's Matryoshka/T-SAE nesting-prefix widths, for ``CoreMetricsConsumer``.

    Delegates to :func:`read_latent_groups`, which is the one place that
    knows where a checkpoint's nesting lives and what a well-formed set of widths looks like. It
    reads the TRAINING cfg one directory up, never the inference export's own ``cfg.json`` --
    sae-lens rewrites that export's ``architecture`` to ``"jumprelu"`` and drops
    ``matryoshka_widths`` entirely. A flat BatchTopK SAE, a missing training cfg (e.g.
    ``checkpoints/_caption_stage_block_2_4x_k4``) and a malformed one all come back as "no
    prefixes to report" rather than as a half-trusted list: a curve drawn from boundaries that
    were never validated would be worse than no curve.

    The final boundary always equals ``d_sae`` -- it's dropped here because that point is already
    the headline ``fvu``, not a new one for the curve.
    """
    groups = read_latent_groups(sae_path)
    return () if groups is None else groups.boundaries[:-1]


def max_cosine_to_earlier_groups(
    w_dec: NDArray[np.floating], ids: NDArray[np.integer], groups: LatentGroups, *, chunk: int = 512
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per row of ``w_dec``: max |cosine| to a row in an EARLIER group, and to any other row.

    Both come out of the one chunked pass :func:`max_cosine_by_latent` makes (the second value *is*
    its result), so a grouped report never builds the cosine matrix twice. Callers pass a
    common/dense subset, never all-latent decoder weights (see :func:`max_cosine_by_latent`).
    ``ids`` gives each row's latent id, used to look up its group via ``groups.group_of``.
    Self-comparison is always excluded. The earlier-group value is NaN for group 0 (no earlier
    group exists) and for a zero-norm row.
    """
    ids = np.asarray(ids)
    if np.shape(w_dec)[0] != ids.shape[0]:
        raise ValueError(f"w_dec has {np.shape(w_dec)[0]} rows but ids has {ids.shape[0]} entries")
    whole, earlier = _max_cosines(w_dec, groups.group_of(ids), chunk=chunk)
    return earlier, whole


# --------------------------------------------------------------------------------------------------
# Two cheap whole-SAE health checks.
#
# Both are derived from artifacts ``build-index``/``features analyze`` already store, so neither
# needs a corpus pass or a GPU:
#
# - **Temporal persistence** (:func:`firing_persistence` / :func:`persistence_by_latent`): does a
#   latent's firing cluster in time, or is it as good as a coin flip at every token? Answered from
#   the per-latent firing examples already sitting in ``/firing_index`` (see
#   :mod:`zeitgeist.io.feature_firing_index`).
# - **Decoder near-duplication** (:func:`max_cosine_by_latent`): does a latent's decoder direction
#   just copy another latent's? Answered from the decoder weight matrix alone.
#
# Neither writes anything; both return plain arrays for a caller (report code, a notebook) to fold
# into whatever table it is building.
# --------------------------------------------------------------------------------------------------

#: Cosine similarity above which two decoder directions are called near-duplicates. The share of
#: common/dense latents whose :func:`max_cosine_by_latent` exceeds this is the reported statistic.
NEAR_DUPLICATE_COSINE = 0.9


def firing_persistence(fired: NDArray[np.bool_], *, lag: int = 1) -> tuple[float, float]:
    """Temporal clustering of one latent's firings. ``fired`` is ``(n_examples, n_tokens)``.

    Only pairs *within* one example (row) count -- the lag-``lag`` pair is taken between
    ``fired[:, :-lag]`` and ``fired[:, lag:]``, so the last token of one example is never paired
    with the first token of the next.

    Returns ``(phi, lift)``:
      phi  = corr(f[t], f[t+lag]), the lag-``lag`` correlation of the binary firing indicator
             (the phi coefficient, since the data is binary).
      lift = P(f[t+lag]=1 | f[t]=1) / P(f[t+lag]=1)

    Null values: ``phi == 0`` and ``lift == 1`` mean firings are temporally independent. Both are
    NaN when the latent never fires, always fires, has no examples, or has fewer than ``lag + 1``
    tokens -- the zero-variance cases where neither statistic is defined.
    """
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}")
    fired = np.asarray(fired, dtype=bool)
    n_tokens = fired.shape[-1]
    if n_tokens <= lag or not fired.size:
        return float("nan"), float("nan")

    a = fired[:, :-lag]
    b = fired[:, lag:]
    pa = float(a.mean())
    pb = float(b.mean())

    # Zero variance in either shifted vector (never/always fires over this slice) leaves both
    # statistics undefined; guarding here -- rather than dividing and catching the warning --
    # means no RuntimeWarning is ever raised.
    denom = pa * (1.0 - pa) * pb * (1.0 - pb)
    if denom <= 0.0:
        return float("nan"), float("nan")

    p11 = float(np.logical_and(a, b).mean())
    phi = (p11 - pa * pb) / math.sqrt(denom)
    lift = (p11 / pa) / pb
    return float(phi), float(lift)


def persistence_by_latent(
    sae_path: str | Path, *, lag: int = 1, chunk: int = 64
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """``(feature_ids, phi, lift)`` for every latent in ``/firing_index``, streamed in chunks.

    Reads ``<sae_path>/feature_analysis.h5``'s ``/firing_index/feature_ids``, ``hit_counts`` and
    ``token_activation`` (see :mod:`zeitgeist.io.feature_firing_index`) ``chunk`` latent rows at a
    time -- never the whole ``(n_indexed, target_examples, n_tokens)`` array, which does not fit
    comfortably in memory at production widths. Each latent's row is cut to its first
    ``hit_counts`` examples: the slots past that are all-zero padding, and counting them as "never
    fired" examples would deflate both marginals and inflate ``lift`` by ``target_examples /
    hit_count``. A token counts as fired when its stored activation is finite and ``> 0``;
    non-finite entries (there should be none, but NaNs are tolerated per the repo's missing-value
    convention) count as not fired.
    """
    from zeitgeist.io.feature_analysis import FIRING_GROUP, open_closing_on_error, resolve_analysis_path

    path = resolve_analysis_path(sae_path)
    with open_closing_on_error(path, "r") as file:
        group = file[FIRING_GROUP]
        feature_ids = np.asarray(group["feature_ids"][:], dtype=np.int64)
        hit_counts = np.asarray(group["hit_counts"][:], dtype=np.int64)
        token_activation = group["token_activation"]
        n_rows = int(feature_ids.shape[0])

        phi = np.full(n_rows, np.nan, dtype=np.float64)
        lift = np.full(n_rows, np.nan, dtype=np.float64)
        for start in range(0, n_rows, chunk):
            stop = min(start + chunk, n_rows)
            block = np.asarray(token_activation[start:stop], dtype=np.float32)
            fired_block = np.isfinite(block) & (block > 0)
            for offset in range(stop - start):
                stored = fired_block[offset, : hit_counts[start + offset]]
                phi[start + offset], lift[start + offset] = firing_persistence(stored, lag=lag)

    return feature_ids, phi, lift


def max_cosine_by_latent(w_dec: NDArray[np.floating], *, chunk: int = 512) -> NDArray[np.float64]:
    """Per row, the largest absolute cosine to any OTHER row. Self-comparison excluded.

    ``w_dec`` is the decoder weight matrix, ``(d_sae, d_in)``, one row per latent. The caller is
    expected to pass only COMMON/DENSE latents in -- this function does no frequency filtering of
    its own, so a dead latent's near-zero direction would otherwise show up as spuriously "unique".

    Computed in row chunks against the full normalized matrix (float32, to keep memory to
    ``O(chunk * d_sae)`` rather than materializing the whole ``d_sae x d_sae`` similarity matrix
    at once); the result is returned as float64. A zero-norm row yields NaN, both as the row
    itself (no direction to compare) and implicitly as a candidate match for others (it
    contributes a cosine of 0, never the max unless every other row is also zero-norm).
    """
    return _max_cosines(w_dec, None, chunk=chunk)[0]


def _max_cosines(
    w_dec: NDArray[np.floating], row_groups: NDArray[np.integer] | None, *, chunk: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(max |cos| to any other row, max |cos| to a row of an earlier group)`` in one chunked pass.

    The earlier-group array is all-NaN when ``row_groups`` is ``None``. See
    :func:`max_cosine_by_latent` for the memory bound and the zero-norm rule.
    """
    w = np.asarray(w_dec, dtype=np.float32)
    n = int(w.shape[0])
    whole = np.full(n, np.nan, dtype=np.float64)
    earlier = np.full(n, np.nan, dtype=np.float64)
    if n <= 1:
        return whole, earlier

    norms = np.linalg.norm(w, axis=1)
    nonzero = norms > 0
    normalized = np.zeros_like(w)
    normalized[nonzero] = w[nonzero] / norms[nonzero, None]

    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        cos = np.abs(normalized[start:stop] @ normalized.T)  # (stop-start, n), float32
        rows = np.arange(start, stop)
        cos[np.arange(stop - start), rows] = -1.0  # exclude self; cosine is never < 0 here otherwise
        row_max = cos.max(axis=1).astype(np.float64)
        row_max[~nonzero[start:stop]] = np.nan
        whole[start:stop] = row_max
        if row_groups is not None:
            is_earlier = row_groups[None, :] < row_groups[start:stop, None]  # never self
            row_earlier = np.where(is_earlier, cos, -np.inf).max(axis=1).astype(np.float64)
            row_earlier[~is_earlier.any(axis=1) | ~nonzero[start:stop]] = np.nan
            earlier[start:stop] = row_earlier

    return whole, earlier


@dataclass
class FrequentDecoder:
    """The common/dense latents' decoder rows, plus their near-duplication maxima.

    Loaded once per report by :func:`load_frequent_decoder` and handed to every consumer --
    the embedding figure, the whole-SAE duplication figure and, for a grouped checkpoint, the
    latent-groups section -- because the cosine pass costs ~37s on a 6144-latent SAE and must not
    run twice. Both maxima come out of the same single pass, on first access.
    """

    ids: NDArray[np.int64]  # feature ids, in the row order of ``weights``
    weights: NDArray[np.float64]  # (len(ids), d_in)
    groups: LatentGroups | None = None

    @cached_property
    def _maxima(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        row_groups = None if self.groups is None else self.groups.group_of(self.ids)
        return _max_cosines(self.weights, row_groups, chunk=512)

    @property
    def max_cosine(self) -> NDArray[np.float64]:
        """:func:`max_cosine_by_latent` over these rows."""
        return self._maxima[0]

    @property
    def max_cosine_to_earlier(self) -> NDArray[np.float64]:
        """The earlier-group half of :func:`max_cosine_to_earlier_groups`; all-NaN without groups."""
        return self._maxima[1]


def load_frequent_decoder(
    sae_dir: Path, frame: pd.DataFrame, groups: LatentGroups | None = None
) -> FrequentDecoder | None:
    """``W_dec`` rows for ``frame``'s common/dense latents, or ``None`` when there is nothing to use.

    ``None`` (logging a warning when the cause is unexpected) when fewer than two latents are
    common/dense, the SAE weights fail to load -- the broad ``except`` is deliberate, sae-lens
    loading fails in more ways than are worth enumerating -- or ``W_dec``'s shape doesn't agree
    with ``len(frame)``. A frame without ``frequency_class`` counts every latent as common/dense
    (:func:`zeitgeist.frequency.is_frequent_series`).
    """
    from zeitgeist.frequency import is_frequent_series  # deferred -- see module docstring

    frequent = is_frequent_series(frame).to_numpy()
    all_ids = frame["feature_id"].to_numpy(dtype=np.int64) if "feature_id" in frame else np.arange(len(frame))
    if int(frequent.sum()) < 2:
        return None
    try:
        from zeitgeist.io import load_inference_sae

        weights = np.asarray(load_inference_sae(sae_dir, "cpu").W_dec.detach().cpu().numpy(), dtype=np.float64)
    except Exception as exc:
        logger.warning("Skipping decoder-direction figures: could not load SAE weights (%s).", exc)
        return None
    d_sae = len(frame)
    if weights.shape[0] != d_sae and weights.shape[1] == d_sae:
        weights = weights.T
    if weights.shape[0] != d_sae:
        logger.warning("Skipping decoder-direction figures: W_dec %s vs d_sae=%d.", weights.shape, d_sae)
        return None
    return FrequentDecoder(ids=all_ids[frequent], weights=weights[frequent], groups=groups)
