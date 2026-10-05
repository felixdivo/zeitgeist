"""``TTMR3Adapter``: its structural-tokens-first layout and its load-time config guard."""

import unittest

import torch

from zeitgeist.models import (
    TTMR3Adapter,
)


class TestTTMTokenLayout(unittest.TestCase):
    """TTM-R3's structural-tokens-first layout, rolled to match this repo's contract.

    Pure tensor algebra on ``hidden_from_output`` / ``with_hidden``: no weights involved.
    """

    def test_hidden_from_output_squeezes_the_variate_axis_and_rolls_data_first(self) -> None:
        adapter = TTMR3Adapter.__new__(TTMR3Adapter)
        # (batch, n_var=1, n_patches=84, d) -- 52 structural patches, then 32 real ones.
        raw = torch.arange(2 * 1 * 84 * 4, dtype=torch.float32).reshape(2, 1, 84, 4)
        hidden = adapter.hidden_from_output((raw, ["debug"]))
        self.assertEqual(tuple(hidden.shape), (2, 84, 4))
        # The first token after rolling is the model's 53rd (index 52): the first real patch.
        self.assertTrue(torch.equal(hidden[:, 0], raw[:, 0, 52]))
        self.assertTrue(torch.equal(hidden[:, -1], raw[:, 0, 51]))

    def test_with_hidden_inverts_the_roll_and_restores_the_variate_axis(self) -> None:
        adapter = TTMR3Adapter.__new__(TTMR3Adapter)
        raw = torch.randn(2, 1, 84, 4)
        output = (raw, ["debug"])
        hidden = adapter.hidden_from_output(output)
        restored, debug = adapter.with_hidden(output, hidden)
        self.assertTrue(torch.equal(restored, raw))
        self.assertEqual(debug, ["debug"])

    def test_block_zero_s_input_gets_the_same_layout_as_a_block_output(self) -> None:
        adapter = TTMR3Adapter.__new__(TTMR3Adapter)
        raw = torch.randn(2, 1, 84, 4)
        torch.testing.assert_close(adapter.hidden_from_input((raw,), {}), adapter.hidden_from_output((raw, ["debug"])))

    def test_with_input_hidden_inverts_hidden_from_input(self) -> None:
        """A layer-0 splice puts the hidden state back structural-tokens-first, variate axis restored."""
        adapter = TTMR3Adapter.__new__(TTMR3Adapter)
        raw, extra = torch.randn(2, 1, 84, 4), object()
        args, kwargs = adapter.with_input_hidden((raw, extra), {"k": 1}, adapter.hidden_from_input((raw, extra), {}))
        self.assertTrue(torch.equal(args[0], raw))
        self.assertIs(args[1], extra)
        self.assertEqual(kwargs, {"k": 1})
        edited = adapter.hidden_from_input((raw,), {}).clone()
        edited[:, 0] = 0.0  # the first *real* patch, which the model holds at index 52
        (spliced,), _ = adapter.with_input_hidden((raw,), {}, edited)
        self.assertTrue(torch.equal(spliced[:, 0, 52], torch.zeros(2, 4)))
        self.assertTrue(torch.equal(spliced[:, 0, :52], raw[:, 0, :52]))

    def test_a_mismatched_checkpoint_is_refused_at_load(self) -> None:
        adapter = TTMR3Adapter.__new__(TTMR3Adapter)
        adapter.model = _StubTTMConfigHolder()
        adapter.model_id = "ibm-granite/granite-timeseries-ttm-r3"
        with self.assertRaises(RuntimeError) as caught:
            adapter._check_config()
        self.assertIn("2048-96-r3", str(caught.exception))


class _StubTTMConfigHolder:
    """A TTM-R3 config that disagrees with the ``2048-96-r3`` branch this adapter declares."""

    class config:
        d_model = 256
        adaptive_patching_levels = 3
        patch_length = 64
        patch_stride = 64
        context_length = 1024  # wrong: half of the declared 2048
        prediction_length = 96
        num_patches = 48  # wrong: consistent with the smaller context_length above
