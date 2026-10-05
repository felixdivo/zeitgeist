"""``TSAETrainingSAE``: the matryoshka split, the contrastive term in the forward pass, and the registered export."""

import math
import tempfile
import unittest
from pathlib import Path

import torch
from sae_lens.saes.sae import TrainStepInput

from zeitgeist.saes.tsae import (
    TSAETrainingSAE,
    TSAETrainingSAEConfig,
    matryoshka_widths_for_split,
)


def _make_sae(d_sae=20, high_frac=0.2, **cfg_kwargs) -> TSAETrainingSAE:
    cfg = TSAETrainingSAEConfig(
        d_in=8,
        d_sae=d_sae,
        k=5.0,
        matryoshka_widths=matryoshka_widths_for_split(d_sae, high_frac),
        use_sparse_activations=True,
        **cfg_kwargs,
    )
    return TSAETrainingSAE(cfg)


def _step_input(sae, sae_in) -> TrainStepInput:
    return TrainStepInput(
        sae_in=sae_in,
        coefficients=sae.get_coefficients(),
        dead_neuron_mask=None,
        n_training_steps=0,
        is_logging_step=False,
    )


class TestTSAEForwardPass(unittest.TestCase):
    def test_high_level_slice_matches_matryoshka_boundary(self) -> None:
        widths = matryoshka_widths_for_split(20, 0.2)
        self.assertEqual(widths[0], round(0.2 * 20))
        self.assertEqual(widths[-1], 20)

    def test_forward_pass_adds_finite_contrastive_loss(self) -> None:
        torch.manual_seed(0)
        sae = _make_sae(contrastive_coefficient=1.0)
        sae_in = torch.randn(12, sae.cfg.d_in)  # 6 pairs
        out = sae.training_forward_pass(_step_input(sae, sae_in))
        self.assertIn("contrastive_loss", out.losses)
        self.assertTrue(math.isfinite(float(out.loss.detach())))
        self.assertTrue(math.isfinite(float(out.losses["contrastive_loss"].detach())))

    def test_loss_increases_with_coefficient(self) -> None:
        torch.manual_seed(0)
        sae_a = _make_sae(contrastive_coefficient=1.0)
        sae_b = _make_sae(contrastive_coefficient=20.0)
        sae_b.load_state_dict(sae_a.state_dict())
        sae_in = torch.randn(12, sae_a.cfg.d_in)
        loss_a = float(sae_a.training_forward_pass(_step_input(sae_a, sae_in)).loss.detach())
        loss_b = float(sae_b.training_forward_pass(_step_input(sae_b, sae_in)).loss.detach())
        self.assertGreater(loss_b, loss_a)

    def test_registered_and_inference_export_is_jumprelu(self) -> None:
        from sae_lens import SAE
        from sae_lens.registry import get_sae_training_class

        cls, cfg_cls = get_sae_training_class("tsae")
        self.assertIs(cls, TSAETrainingSAE)
        self.assertIs(cfg_cls, TSAETrainingSAEConfig)

        sae = _make_sae()
        with tempfile.TemporaryDirectory() as tmp:
            inference_path = Path(tmp) / "inference"
            sae.save_inference_model(str(inference_path))
            loaded = SAE.load_from_disk(str(inference_path), device="cpu")
            self.assertEqual(loaded.cfg.architecture(), "jumprelu")
