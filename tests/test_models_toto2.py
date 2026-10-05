"""``Toto2Adapter``: its two layer layouts and its load-time size guard."""

import unittest

import torch

from zeitgeist.models import (
    Toto2Adapter,
)


class TestTotoLayerLayout(unittest.TestCase):
    """Toto-2's two layer layouts, and the guard that its constants are the 2.5B's.

    Pure tensor algebra on ``hidden_from_output`` / ``with_hidden``: no weights involved.
    """

    def test_the_variate_layer_s_layout_is_folded_back(self) -> None:
        adapter = Toto2Adapter.__new__(Toto2Adapter)
        adapter._batch = 4
        # A time-axis layer returns (batch * n_var, tokens, d) -- already what everyone wants.
        time_output = torch.zeros(4, 33, 8)
        self.assertIs(adapter.hidden_from_output(time_output), time_output)
        # A variate-axis layer returns (batch * tokens, n_var, d).
        variate_output = torch.arange(4 * 33 * 8, dtype=torch.float32).reshape(4 * 33, 1, 8)
        folded = adapter.hidden_from_output(variate_output)
        self.assertEqual(tuple(folded.shape), (4, 33, 8))
        self.assertTrue(torch.equal(folded[1, 2], variate_output[1 * 33 + 2, 0]))
        self.assertTrue(torch.equal(adapter.with_hidden(variate_output, folded), variate_output))

    def test_another_size_of_the_family_is_refused_at_load(self) -> None:
        """Every Toto-2.0 id resolves to this adapter, but its constants are the 2.5B's."""
        adapter = Toto2Adapter.__new__(Toto2Adapter)
        adapter.model = _StubTotoConfigHolder()
        adapter.model_id = "Datadog/Toto-2.0-313m"
        with self.assertRaises(RuntimeError) as caught:
            adapter._check_config()
        self.assertIn("Toto-2.0-2.5B", str(caught.exception))


class _StubTotoConfigHolder:
    """A Toto-2 model whose config is a smaller member of the family (313m)."""

    class config:
        patch_size = 32
        d_model = 768
        num_layers = 12
        num_output_patches = 1
