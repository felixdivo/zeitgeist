"""The training loop behind ``zeitgeist train``: sae-lens' ``SAETrainer`` plus decoder renorm and
b_dec initialization (zeros / mean / geometric median).
"""

import logging
from typing import TYPE_CHECKING

import torch
from sae_lens.training.sae_trainer import SAETrainer
from tqdm.auto import tqdm

if TYPE_CHECKING:
    from zeitgeist.data.buffers import ActivationBuffer

logger = logging.getLogger(__name__)


def set_decoder_norm_to_unit_norm(sae) -> None:
    with torch.no_grad():
        norms = sae.W_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
        sae.W_dec.data = sae.W_dec.data / norms


@torch.no_grad()
def geometric_median(
    points: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    eps: float = 1e-6,
    maxiter: int = 100,
    ftol: float = 1e-20,
) -> torch.Tensor:
    """Geometric median via the Weiszfeld algorithm, vectorized over the point cloud.

    Equivalent to ``geom_median.torch.compute_geometric_median(points, weights, ...).median``
    but operates on the full ``(n, d)`` tensor batched instead of looped.

    Reference implementation: geom_median.torch.weiszfeld_array
    (https://github.com/krishnap25/geom_median)

    Args:
        points:  Float tensor of shape ``(n, d)``.
        weights: Optional non-negative tensor of shape ``(n,)``. Uniform if omitted.
        eps:     Smoothing constant for the Weiszfeld denominator (avoids divide-by-zero).
        maxiter: Maximum number of Weiszfeld iterations.
        ftol:    Stop early when the relative improvement in the objective drops below
                 this threshold (mirrors the library's convergence criterion).

    Returns:
        Geometric median as a tensor of shape ``(d,)``.
    """
    n = points.shape[0]
    if weights is None:
        weights = points.new_ones(n)
    weights = weights / weights.sum()

    # Initialise at the weighted mean, same as the reference implementation.
    median = (points * weights.unsqueeze(1)).sum(dim=0)
    objective = (weights * (points - median).norm(dim=1)).sum().item()

    for _ in range(maxiter):
        norms = (points - median).norm(dim=1).clamp(min=eps)
        w = weights / norms
        w = w / w.sum()
        median = (points * w.unsqueeze(1)).sum(dim=0)

        new_objective = (weights * (points - median).norm(dim=1)).sum().item()
        if abs(objective - new_objective) <= ftol * new_objective:
            break
        objective = new_objective

    return median


class ZeitgeistSAETrainer(SAETrainer):
    """sae-lens' SAETrainer as every ``zeitgeist train`` run uses it.

    Adds:
    - decoder renorm to unit norm before each train step
    - trainer-owned b_dec initialization
    """

    def __init__(
        self,
        *args,
        b_dec_init_method: str,
        b_dec_init_tokens: int = 50_000,
        activation_buffer: "ActivationBuffer | None" = None,
        resume_from_checkpoint: str | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.b_dec_init_method = b_dec_init_method
        self.b_dec_init_tokens = int(b_dec_init_tokens)
        self.activation_buffer = activation_buffer
        self.resume_from_checkpoint = resume_from_checkpoint

        if self.resume_from_checkpoint:
            logger.info("b_dec init: skipped because resuming from checkpoint")
        else:
            self._initialize_b_dec()

    @torch.no_grad()
    def _initialize_b_dec(self) -> None:
        match self.b_dec_init_method:
            case "zero":
                logger.info("b_dec init: method=zero (library default)")

            case "mean" | "geometric_median":
                if self.activation_buffer is None:
                    raise ValueError(
                        "activation_buffer is required for b_dec init methods 'mean' and 'geometric_median'"
                    )

                chunk_size = 2048
                chunks: list[torch.Tensor] = []
                remaining = self.b_dec_init_tokens
                with tqdm(total=remaining, desc="b_dec init: loading tokens", leave=False, disable=None) as progress:
                    while remaining > 0:
                        take = min(chunk_size, remaining)
                        chunks.append(self.activation_buffer.get_tokens(take))
                        remaining -= take
                        progress.update(take)
                init_tokens = torch.cat(chunks, dim=0)

                if self.b_dec_init_method == "mean":
                    b_dec_init = init_tokens.mean(dim=0)
                else:
                    b_dec_init = geometric_median(init_tokens)

                self.sae.b_dec.data = b_dec_init.to(
                    dtype=self.sae.b_dec.dtype,
                    device=self.sae.b_dec.device,
                )
                logger.info(
                    "b_dec init: method=%s, tokens=%s, norm=%.4f",
                    self.b_dec_init_method,
                    f"{self.b_dec_init_tokens:,}",
                    self.sae.b_dec.data.norm().item(),
                )
                del init_tokens, b_dec_init

            case _:
                raise ValueError(
                    f"Unsupported b_dec_init_method='{self.b_dec_init_method}'. "
                    "Expected one of: zero, mean, geometric_median"
                )

    def _train_step(self, sae, sae_in):
        set_decoder_norm_to_unit_norm(sae)
        return super()._train_step(sae=sae, sae_in=sae_in)
