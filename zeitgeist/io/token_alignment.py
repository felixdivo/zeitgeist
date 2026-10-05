"""Map SAE token indices onto the signal samples they were patched from.

The model patches a context into contiguous, non-overlapping blocks: token ``t`` is
exactly ``signal[t * patch_size : (t + 1) * patch_size]``. That *block* convention is what
every measurement in the library slices with -- activating-patch extraction
(:mod:`zeitgeist.clustering.patches`), the preserved-patch windows the locality stage keeps,
and the distance ramp in :mod:`zeitgeist.locality.perturbation` -- so it is defined once here and
called rather than re-derived.

The helpers below accept ``n_tokens``/``signal_len`` rather than a patch size because
that is what a caller holding a token grid and a series has; the implied patch size is
``signal_len / n_tokens``, which is an integer in production (1024 samples / 64 tokens)
and is handled as a fraction when it is not.
"""

import numpy as np


def patch_slice(token_idx: int, patch_size: int) -> slice:
    """The samples token ``token_idx`` covers: ``[t * patch_size, (t + 1) * patch_size)``.

    This is the block convention in its primitive form, for callers that already know the
    model's patch size and want to index a signal directly.
    """
    if patch_size <= 0:
        raise ValueError(f"patch_size must be > 0, got {patch_size}")
    start = int(token_idx) * int(patch_size)
    return slice(start, start + int(patch_size))


def token_index_to_patch_bounds(token_idx: int, n_tokens: int, signal_len: int) -> tuple[int, int]:
    """Convert a token index into the inclusive ``[left, right]`` signal slice it covers.

    Inclusive (rather than a :class:`slice`) because callers plot spans with it; use
    ``signal[left : right + 1]`` to slice.
    """
    if n_tokens <= 0:
        raise ValueError("n_tokens must be > 0")
    if token_idx < 0 or token_idx >= n_tokens:
        raise IndexError(f"token_idx out of range: {token_idx} not in [0, {n_tokens})")
    if signal_len <= 0:
        raise ValueError("signal_len must be > 0")

    left = int(np.floor(token_idx * signal_len / n_tokens))
    right = int(np.floor((token_idx + 1) * signal_len / n_tokens)) - 1
    return min(left, signal_len - 1), min(max(right, left), signal_len - 1)


def token_index_to_signal_index(token_idx: int, n_tokens: int, signal_len: int) -> int:
    """The signal index at the *centre* of token ``token_idx``'s patch.

    The single-sample stand-in for a token -- what to draw a marker at, not what to slice
    (:func:`token_index_to_patch_bounds` gives the extent).
    """
    if n_tokens <= 0:
        raise ValueError("n_tokens must be > 0")
    if signal_len <= 0:
        raise ValueError("signal_len must be > 0")
    return min(int((token_idx + 0.5) * signal_len / n_tokens), signal_len - 1)


def token_indices_to_signal_indices(n_tokens: int, signal_len: int) -> np.ndarray:
    """Vectorized :func:`token_index_to_signal_index` for every token in ``range(n_tokens)``."""
    if n_tokens <= 0:
        return np.zeros((0,), dtype=np.int64)
    if signal_len <= 0:
        return np.zeros((n_tokens,), dtype=np.int64)
    centers = (np.arange(n_tokens, dtype=np.float64) + 0.5) * signal_len / n_tokens
    return np.minimum(centers.astype(np.int64), signal_len - 1)


def token_mask_to_signal_spans(token_mask: np.ndarray, signal_len: int) -> list[tuple[int, int]]:
    """Merge runs of active tokens into inclusive signal spans.

    Adjacent active tokens produce touching patches, so their spans are merged into one.
    """
    n_tokens = int(token_mask.shape[0])
    if n_tokens == 0 or signal_len <= 0:
        return []

    fired_idx = np.flatnonzero(token_mask)
    if fired_idx.size == 0:
        return []

    spans: list[tuple[int, int]] = []
    for token in fired_idx:
        left, right = token_index_to_patch_bounds(int(token), n_tokens, signal_len)
        if spans and left <= spans[-1][1] + 1:
            spans[-1] = (spans[-1][0], max(spans[-1][1], right))
        else:
            spans.append((left, right))
    return spans
