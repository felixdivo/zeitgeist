"""Temporal InfoNCE contrastive loss for T-SAE.

Ported from the official Temporal Sparse Autoencoders implementation
(AI4LIFE-GROUP/temporal-saes, Apache-2.0) and stripped to the time-series setting.
The reference acts on the high-level (first matryoshka group) features, uses a
symmetric two-term InfoNCE with raw dot-product logits, and relies on the data
buffer to supply only valid adjacent pairs.
"""

import torch
import torch.nn.functional as F


def temporal_infonce(
    current_hl: torch.Tensor,
    partner_hl: torch.Tensor,
    valid: torch.Tensor | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Symmetric InfoNCE pulling each step's high-level features toward its partner's.

    Args:
        current_hl: ``[B, w0]`` high-level features at step ``t``.
        partner_hl: ``[B, w0]`` high-level features at step ``t - offset`` (same series).
            Row ``i`` of ``partner_hl`` is the positive for row ``i`` of ``current_hl``.
        valid: optional ``[B]`` boolean mask; rows without a valid partner are dropped
            entirely (excluded both as anchors and as in-batch negatives).
        temperature: logit temperature. The reference uses raw dot products
            (``temperature=1.0``).

    Returns:
        Scalar loss. Returns 0 when fewer than two valid rows remain (no negatives).
    """
    if valid is not None:
        keep = valid.to(torch.bool)
        current_hl = current_hl[keep]
        partner_hl = partner_hl[keep]

    n = current_hl.shape[0]
    if n < 2:
        return current_hl.new_zeros(())

    # Raw dot-product similarity over the sparse, non-negative high-level features
    # (the geometry the official code ships; no cosine normalisation, no epsilon).
    logits = (current_hl @ partner_hl.t()) / temperature  # [B, B]
    labels = torch.arange(n, device=logits.device)
    # Symmetric: pull t -> t-offset and t-offset -> t equally.
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
