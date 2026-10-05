"""``ZeitgeistSAETrainer``: the unit-norm decoder step, and its from-scratch geometric median checked
against the ``geom_median`` reference."""

from collections.abc import Callable

import pytest
import torch
from geom_median.torch import compute_geometric_median

from zeitgeist.saes.training.trainer import geometric_median


def test_the_decoder_is_renormalized_before_every_train_step() -> None:
    """Unit-norm decoder columns, with no way left to switch them off.

    This is what stops a latent buying reconstruction error by growing its decoder vector
    instead of firing, so every activation magnitude downstream -- locality, geometricity, the
    atlas -- rests on it. It was a flag until nothing could reach the other value, and the
    two trainers had disagreed on its default, so one of them silently trained without it.
    Pinned here because nothing else exercises the step.
    """
    import torch

    from zeitgeist.saes.training import trainer as trainer_mod
    from zeitgeist.saes.training.trainer import ZeitgeistSAETrainer

    class _SAE(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.W_dec = torch.nn.Parameter(torch.arange(1, 13, dtype=torch.float32).reshape(4, 3) * 10.0)

    sae = _SAE()
    seen: dict[str, torch.Tensor] = {}

    def fake_super_step(self, sae, sae_in):
        seen["norms"] = sae.W_dec.norm(dim=1).clone()
        return {"losses": {}}

    trainer = ZeitgeistSAETrainer.__new__(ZeitgeistSAETrainer)
    trainer.n_training_steps = 0
    trainer.cfg = type("_Cfg", (), {"logger": type("_Log", (), {"wandb_log_frequency": 10**9})()})()

    original = trainer_mod.SAETrainer._train_step
    trainer_mod.SAETrainer._train_step = fake_super_step
    try:
        trainer._train_step(sae=sae, sae_in=torch.zeros(2, 3))
    finally:
        trainer_mod.SAETrainer._train_step = original

    assert "norms" in seen, "_train_step never reached the superclass"
    assert torch.allclose(seen["norms"], torch.ones(4), atol=1e-6), seen["norms"]


def _reference(points: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return compute_geometric_median(points, weights=weights, maxiter=100, eps=1e-6).median


@pytest.mark.parametrize(
    ("seed", "n", "d", "weights_fn", "pass_weights"),
    [
        pytest.param(0, 200, 16, lambda n: torch.ones(n), True, id="random_points"),
        pytest.param(1, 150, 8, lambda n: torch.ones(n), False, id="uniform_weights_default"),
        pytest.param(2, 100, 32, lambda n: torch.rand(n).add_(0.1), True, id="non_uniform_weights"),
    ],
)
def test_matches_library(
    seed: int, n: int, d: int, weights_fn: Callable[[int], torch.Tensor], pass_weights: bool
) -> None:
    torch.manual_seed(seed)
    points = torch.randn(n, d)
    weights = weights_fn(n)
    ref = _reference(points, weights)
    ours = geometric_median(points, weights=weights) if pass_weights else geometric_median(points)
    torch.testing.assert_close(ours, ref, atol=1e-4, rtol=1e-4)


def test_single_point_returns_that_point() -> None:
    point = torch.tensor([[1.0, 2.0, 3.0]])
    result = geometric_median(point)
    torch.testing.assert_close(result, point.squeeze(0), atol=1e-6, rtol=0)
