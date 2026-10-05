"""``temporal_infonce``: the symmetric temporal contrastive loss."""

import unittest

import torch
import torch.nn.functional as F

from zeitgeist.saes.tsae import (
    temporal_infonce,
)


def _reference_infonce(logits: torch.Tensor) -> torch.Tensor:
    labels = torch.arange(logits.shape[0])
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


class TestTemporalInfoNCE(unittest.TestCase):
    def test_matches_reference(self) -> None:
        """`temporal_infonce` matches the symmetric InfoNCE reference: on a hand-checkable
        2-pair batch, under temperature scaling, and on asymmetric logits."""
        cases = {
            # logits = current @ partner.T = [[3, 0], [0, 2]]
            "hand_computation": (
                torch.tensor([[1.0, 0.0], [0.0, 2.0]]),
                torch.tensor([[3.0, 0.0], [0.0, 1.0]]),
                1.0,
            ),
            "temperature_scaling": (torch.randn(5, 4), torch.randn(5, 4), 0.5),
            "asymmetric_logits": (
                torch.tensor([[2.0, 0.0], [0.0, 0.5]]),
                torch.tensor([[1.0, 1.0], [1.0, 1.0]]),
                1.0,
            ),
        }
        for name, (current, partner, temperature) in cases.items():
            with self.subTest(case=name):
                logits = (current @ partner.t()) / temperature
                expected = _reference_infonce(logits)
                got = temporal_infonce(current, partner, temperature=temperature)
                self.assertAlmostEqual(float(got), float(expected), places=6)

    def test_valid_mask_drops_rows_as_anchors_and_negatives(self) -> None:
        current = torch.randn(4, 3)
        partner = torch.randn(4, 3)
        valid = torch.tensor([True, False, True, False])
        # Masked result must equal computing on the kept rows only.
        masked = temporal_infonce(current, partner, valid=valid)
        direct = temporal_infonce(current[[0, 2]], partner[[0, 2]])
        self.assertAlmostEqual(float(masked), float(direct), places=6)

    def test_returns_zero_below_two_valid_rows(self) -> None:
        current = torch.randn(3, 3)
        partner = torch.randn(3, 3)
        valid = torch.tensor([True, False, False])
        self.assertEqual(float(temporal_infonce(current, partner, valid=valid)), 0.0)
        self.assertEqual(float(temporal_infonce(current[:1], partner[:1])), 0.0)
