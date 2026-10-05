"""The known-concepts corpus generator (``zeitgeist gen-concepts``): its pattern primitives."""

import unittest
from dataclasses import asdict

import numpy as np

from zeitgeist.features import known_concepts_generator
from zeitgeist.features.known_concepts_generator import SyntheticDatasetConfig


class TestGenerator(unittest.TestCase):
    def test_spike_width_counts_raised_samples(self) -> None:
        """Regression: the falloff hit zero at the edges, so a "width 3" spike raised a single sample."""
        for patch_length in (16, 32):
            cfg = SyntheticDatasetConfig(patch_length=patch_length, samples_per_pattern=1, flat_jitter_std=0.0)
            widths = set(known_concepts_generator._spike_widths(patch_length).tolist())
            for seed in range(20):
                patch = known_concepts_generator._spike_positive_patch(cfg, np.random.default_rng(seed))
                raised = int((patch > 0).sum())
                self.assertIn(raised, widths)
                self.assertEqual(int(np.argmax(patch)), int(np.flatnonzero(patch > 0).mean()))  # symmetric

    def test_oscillations_complete_their_cycles(self) -> None:
        cfg = SyntheticDatasetConfig(patch_length=16, samples_per_pattern=1)
        sine = known_concepts_generator.PATTERN_BUILDERS["sine_2"](cfg, np.random.default_rng(0))
        shifted = known_concepts_generator.PATTERN_BUILDERS["sine_2_shifted"](cfg, np.random.default_rng(0))
        np.testing.assert_allclose(sine, -shifted, atol=1e-6)
        np.testing.assert_allclose(sine[:8], sine[8:], atol=1e-6)  # two whole periods per patch

    def test_dropped_config_key_is_not_written(self) -> None:
        self.assertNotIn("oscillation_cycles_range", asdict(SyntheticDatasetConfig()))


if __name__ == "__main__":
    unittest.main()
