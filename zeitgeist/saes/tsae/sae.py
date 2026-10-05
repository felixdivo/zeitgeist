"""T-SAE: Matryoshka BatchTopK SAE + temporal InfoNCE contrastive loss.

T-SAE (Bhalla et al., "Temporal Sparse Autoencoders", ICLR 2026; arXiv 2511.05541)
is a Matryoshka BatchTopK SAE with one extra training-only loss term: a temporal
InfoNCE contrastive loss on the high-level (first matryoshka group) features that
pulls each step's high-level activation toward the previous step's (same series).

Everything else -- nested reconstruction, BatchTopK, the auxiliary dead-latent
loss, unit-norm decoder, and the BatchTopK -> JumpReLU inference export -- is
inherited unchanged from the base. The contrastive term is dropped at inference.

The contrastive loss is adapted from the official implementation
(AI4LIFE-GROUP/temporal-saes, Apache-2.0); see ``loss.py``.
"""

from dataclasses import dataclass
from typing import override

from sae_lens.registry import register_sae_training_class
from sae_lens.saes.matryoshka_batchtopk_sae import (
    MatryoshkaBatchTopKTrainingSAE,
    MatryoshkaBatchTopKTrainingSAEConfig,
)
from sae_lens.saes.sae import TrainStepInput, TrainStepOutput

from zeitgeist.saes.tsae.loss import temporal_infonce


def matryoshka_widths_for_split(d_sae: int, high_frac: float = 0.2) -> list[int]:
    """Two-level matryoshka widths for a high/low split (e.g. 20%/80%).

    The first width is the high-level boundary used by both the nested
    reconstruction and the contrastive slice, so they can never drift apart.
    """
    w0 = round(high_frac * d_sae)
    w0 = max(1, min(w0, d_sae - 1))
    return [w0, d_sae]


@dataclass
class TSAETrainingSAEConfig(MatryoshkaBatchTopKTrainingSAEConfig):
    """Config for :class:`TSAETrainingSAE`.

    Adds the temporal contrastive hyperparameters on top of the Matryoshka
    BatchTopK config. ``matryoshka_widths[0]`` defines the high-level group that
    the contrastive loss acts on (use :func:`matryoshka_widths_for_split`).

    Args:
        contrastive_coefficient: weight on the contrastive term (paper alpha = 1.0; this repo's
            baseline fleet trains at the tuned 0.05, which is why that's the default here and on
            the ``train tsae`` CLI -- see the A/B cell against 1.0/1.0 in
            ``checkpoints/chronos2-baseline-ks1m-gift5k/``).
        temperature: logit temperature; the reference uses raw dot products (1.0), this repo's
            baseline is the same tuned 0.05.
        temporal_offset: partner is step ``t - temporal_offset`` (reference default 1).
    """

    contrastive_coefficient: float = 0.05
    temperature: float = 0.05
    temporal_offset: int = 1

    @override
    @classmethod
    def architecture(cls) -> str:
        return "tsae"


class TSAETrainingSAE(MatryoshkaBatchTopKTrainingSAE):
    """Matryoshka BatchTopK training SAE with a temporal contrastive loss.

    The training batch is supplied as ``sae_in = cat([current, partner], dim=0)``
    of shape ``[2B, d_in]``: the first half are steps ``t`` and the second half the
    matching partners ``t - offset`` (same series). Reconstruction / aux losses run
    over all ``2B`` rows; the contrastive term uses the high-level slice of the
    half-split. Only valid pairs are emitted by the buffer, so no mask is needed here.
    """

    cfg: TSAETrainingSAEConfig  # type: ignore[assignment]

    @override
    def training_forward_pass(self, step_input: TrainStepInput) -> TrainStepOutput:
        out = super().training_forward_pass(step_input)

        # Same boundary as the high-level matryoshka group -- never define it twice.
        w0 = self.cfg.matryoshka_widths[0]
        feature_acts = out.feature_acts
        if feature_acts.is_sparse:
            feature_acts = feature_acts.to_dense()
        high_level = feature_acts[:, :w0]

        n_pairs = high_level.shape[0] // 2
        current_hl = high_level[:n_pairs]
        partner_hl = high_level[n_pairs : 2 * n_pairs]

        contrastive = temporal_infonce(current_hl, partner_hl, temperature=self.cfg.temperature)
        out.losses["contrastive_loss"] = contrastive
        out.loss = out.loss + self.cfg.contrastive_coefficient * contrastive
        return out


register_sae_training_class("tsae", TSAETrainingSAE, TSAETrainingSAEConfig)
