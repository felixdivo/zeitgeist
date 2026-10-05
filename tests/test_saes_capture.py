"""Regression test for the multi-batch capture gathering in ``run_signals_through_sae``, and tests of
the batch iterators (``iter_block_activations``/``iter_sae_latents``) it shares with the concept pass.

The activation-capture hook can fire more than once per chunk (a model's forward may process
a chunk in several internal batches). Reading only ``captures[block_key][0]`` silently drops
every later batch and returns fewer activations than signals -- which then blows up in the
caller's ``reshape(n_pairs, n_perturbations)`` (the intermittent locality crash this test was
written for). ``FakeAdapter(inner_batches=...)`` drives that exact shape through the *real*
``ActivationCapture``; no model weights are needed.

``SAEReconstructionHook``, the shared reconstruction hook, must leave NaN and structural-token rows
untouched: the part a silent regression would corrupt, since everything still runs and the forecasts just
quietly come from reconstructed [REG]/output-patch positions the SAE never saw, or from rows that were NaN
in the input. At the input key (layer 0) it runs the same reconstruction from a pre-hook on block 0, and
on the cached real Chronos-2 an identity SAE spliced there must leave the forecast bit-identical.

The readout encodes only as far as the SAE's block (``adapter.encode`` under
``ActivationCapture(stop_early=True)``) rather than running a full forecast.
"""

import unittest

import numpy as np
import pytest
import torch
from conftest import FakeAdapter

from zeitgeist.saes.capture import (
    ActivationCapture,
    SAEReconstructionHook,
    iter_block_activations,
    iter_sae_latents,
    run_signals_through_sae,
)

BLOCK_KEY = "encoder_block_2"
T_TOKENS = 3
D_SAE = 5


class _FakeSAE:
    """``encode`` maps each (constant-valued) row to a ``d_sae`` vector of that same value,
    so the gathered latent equals the signal id regardless of which token/feature is read."""

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :1].repeat(1, D_SAE)


def _token_varying_hidden(ids: torch.Tensor, n_tokens: int, d_model: int) -> torch.Tensor:
    """A hidden state that varies by *token*, not just by signal.

    ``FakeAdapter`` broadcasts one constant per signal to every token, which cannot distinguish
    gathering the right token from gathering the wrong one (or all of them); this encodes
    ``signal_id * 10 + token_index`` into feature 0, so reading the wrong token changes the
    observed value.
    """
    hidden = torch.zeros(len(ids), n_tokens, d_model)
    hidden[..., 0] = ids[:, None] * 10 + torch.arange(n_tokens)
    return hidden


def _token_varying_adapter(**kwargs) -> FakeAdapter:
    return FakeAdapter(hidden_fn=_token_varying_hidden, **kwargs)


class TestRunSignalsThroughSAE(unittest.TestCase):
    def test_gathers_the_firing_token_not_another_one(self) -> None:
        """Reading the wrong token per series would change the value; this catches that.

        Regression test for gathering ``block_act[row, firing_token]`` *before* the SAE
        encode instead of encoding every token and indexing after -- both must read exactly
        the same scalar per series.
        """
        n_signals = 5
        signal_len = 16
        # Signal ids start at 1: a zero-valued signal is indistinguishable from an unwritten row.
        signals = [np.full(signal_len, i + 1, dtype=np.float32) for i in range(n_signals)]
        feature_ids = np.zeros(n_signals, dtype=np.int64)
        # Distinct, non-zero firing tokens per signal so gathering token 0 (or any other
        # fixed/wrong token) would be caught.
        firing_tokens = np.array([0, 1, 2, 1, 0], dtype=np.int64)

        out = run_signals_through_sae(
            signals,
            adapter=_token_varying_adapter(n_tokens=T_TOKENS),
            sae=_FakeSAE(),
            feature_ids=feature_ids,
            firing_tokens=firing_tokens,
            block_key=BLOCK_KEY,
            device="cpu",
            batch_size=8,
        )

        expected = np.array([(i + 1) * 10 + t for i, t in enumerate(firing_tokens)], dtype=np.float32)
        np.testing.assert_array_equal(out, expected)

    def test_all_internal_batches_are_gathered_in_order(self) -> None:
        n_signals = 21  # not a multiple of batch_size -> exercises the leftover chunk
        signal_len = 16
        # Signal ids start at 1: a zero-valued signal is indistinguishable from an unwritten row.
        signals = [np.full(signal_len, i + 1, dtype=np.float32) for i in range(n_signals)]
        feature_ids = np.zeros(n_signals, dtype=np.int64)
        firing_tokens = np.zeros(n_signals, dtype=np.int64)

        out = run_signals_through_sae(
            signals,
            adapter=FakeAdapter(inner_batches=2, n_tokens=T_TOKENS),  # 4+ internal batches per chunk
            sae=_FakeSAE(),
            feature_ids=feature_ids,
            firing_tokens=firing_tokens,
            block_key=BLOCK_KEY,
            device="cpu",
            batch_size=8,
        )

        # One activation per signal (the bug returned ~1/inner of these), in input order.
        self.assertEqual(out.shape, (n_signals,))
        np.testing.assert_array_equal(out, np.arange(1, n_signals + 1, dtype=np.float32))

    def test_unknown_block_key_is_rejected(self) -> None:
        with self.assertRaises(KeyError):
            run_signals_through_sae(
                [np.ones(16, dtype=np.float32)],
                adapter=FakeAdapter(),
                sae=_FakeSAE(),
                feature_ids=[0],
                firing_tokens=[0],
                block_key="encoder_block_99",
                device="cpu",
            )


class TestIterBlockActivations(unittest.TestCase):
    """The shared model + SAE batch iterator behind the concept pass, the export and the probes."""

    N_MODEL_TOKENS = 5

    def _signals(self, n_signals: int) -> np.ndarray:
        # Signal ids start at 1, so a zero is an unwritten row.
        return np.repeat(np.arange(1, n_signals + 1, dtype=np.float32)[:, None], 4 * self.N_MODEL_TOKENS, axis=1)

    def test_batches_start_offsets_and_input_order(self) -> None:
        adapter = _token_varying_adapter(inner_batches=2, n_tokens=self.N_MODEL_TOKENS)
        batches = list(iter_block_activations(self._signals(7), adapter=adapter, block_key=BLOCK_KEY, batch_size=3))
        self.assertEqual([start for start, _ in batches], [0, 3, 6])
        activation = torch.cat([block_act for _, block_act in batches])
        self.assertEqual(tuple(activation.shape), (7, self.N_MODEL_TOKENS, adapter.d_model))
        expected = torch.arange(1, 8)[:, None] * 10 + torch.arange(self.N_MODEL_TOKENS)[None, :]
        torch.testing.assert_close(activation[..., 0], expected.to(torch.float32))

    def test_n_tokens_keeps_the_trailing_tokens_of_a_wider_grid(self) -> None:
        adapter = _token_varying_adapter(n_tokens=self.N_MODEL_TOKENS)
        (_, block_act), *rest = iter_block_activations(
            self._signals(2), adapter=adapter, block_key=BLOCK_KEY, batch_size=8, n_tokens=T_TOKENS
        )
        self.assertEqual(rest, [])
        self.assertEqual(tuple(block_act.shape), (2, T_TOKENS, adapter.d_model))
        first_kept = self.N_MODEL_TOKENS - T_TOKENS
        np.testing.assert_array_equal(block_act[:, 0, 0].numpy(), np.array([10 + first_kept, 20 + first_kept]))

    def test_n_tokens_wider_than_the_model_grid_is_an_error(self) -> None:
        with self.assertRaises(RuntimeError):
            list(
                iter_block_activations(
                    self._signals(2),
                    adapter=FakeAdapter(n_tokens=T_TOKENS),
                    block_key=BLOCK_KEY,
                    batch_size=8,
                    n_tokens=T_TOKENS + 1,
                )
            )

    def test_sae_latents_are_float32_numpy_per_batch(self) -> None:
        adapter = _token_varying_adapter(n_tokens=T_TOKENS)
        batches = list(
            iter_sae_latents(
                self._signals(5), adapter=adapter, sae=_FakeSAE(), block_key=BLOCK_KEY, device="cpu", batch_size=2
            )
        )
        self.assertEqual([start for start, _ in batches], [0, 2, 4])
        latents = np.concatenate([batch for _, batch in batches])
        self.assertEqual(latents.dtype, np.float32)
        self.assertEqual(latents.shape, (5, T_TOKENS, D_SAE))
        # _FakeSAE copies feature 0 (signal id * 10 + token index) into every latent.
        expected = np.arange(1, 6)[:, None] * 10 + np.arange(T_TOKENS)[None, :]
        np.testing.assert_array_equal(latents[..., 0], expected)


# --- SAEReconstructionHook ------------------------------------------------------------


D_IN, HOOK_D_SAE = 4, 6
BATCH, TOKENS = 3, 5


class _StubSAE(torch.nn.Module):
    """A deterministic invertible-ish stand-in; no model weights needed."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.enc = torch.nn.Linear(D_IN, HOOK_D_SAE, bias=False)
        self.dec = torch.nn.Linear(HOOK_D_SAE, D_IN, bias=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)


def _hidden_with_nan_row() -> torch.Tensor:
    """(BATCH, TOKENS, D_IN) with series 1, token 0 made non-finite."""
    hidden = torch.arange(BATCH * TOKENS * D_IN, dtype=torch.float32).reshape(BATCH, TOKENS, D_IN) / 10.0
    hidden[1, 0, :] = float("nan")
    return hidden


def _run(hook: SAEReconstructionHook, hidden: torch.Tensor) -> torch.Tensor:
    """Drive the hook directly with a layer output shaped the way its adapter reads it."""
    return hook.adapter.hidden_from_output(hook._hook(None, None, (hidden, None)))


def test_nan_and_special_rows_pass_through_unchanged():
    sae = _StubSAE()
    n_special = 2
    hidden = _hidden_with_nan_row()
    result = _run(SAEReconstructionHook(FakeAdapter(), "encoder_block_0", sae, n_special=n_special), hidden)

    # The NaN row is passed through, still NaN -- not reconstructed into finite garbage.
    assert torch.isnan(result[1, 0]).all()

    # Trailing structural tokens are byte-identical to the input.
    torch.testing.assert_close(result[:, TOKENS - n_special :, :], hidden[:, TOKENS - n_special :, :])

    # Every other position is the SAE round-trip.
    context = hidden[:, : TOKENS - n_special, :].reshape(-1, D_IN)
    finite = torch.isfinite(context).all(dim=-1)
    expected = sae.decode(sae.encode(context[finite]))
    torch.testing.assert_close(result[:, : TOKENS - n_special, :].reshape(-1, D_IN)[finite], expected)


def test_no_special_tokens_reconstructs_every_finite_row():
    sae = _StubSAE()
    hidden = torch.ones(BATCH, TOKENS, D_IN)
    result = _run(SAEReconstructionHook(FakeAdapter(), "encoder_block_0", sae, n_special=0), hidden)

    expected = sae.decode(sae.encode(hidden.reshape(-1, D_IN))).reshape(BATCH, TOKENS, D_IN)
    torch.testing.assert_close(result, expected)


class _AddOneBlock(torch.nn.Module):
    """A residual-ish block that visibly changes the stream: ``(hidden + 1, None)``."""

    ran = False

    def forward(self, hidden: torch.Tensor):
        self.ran = True
        return (hidden + 1, None)


class _ChainedAdapter(FakeAdapter):
    """A :class:`FakeAdapter` whose blocks run in sequence, each adding 1 -- so block 0's input
    (the series' own mean) differs from every block's output (mean + 1, + 2, ...)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = torch.nn.ModuleList(_AddOneBlock() for _ in range(self.n_layers))

    def _forward_for_capture(self, context: torch.Tensor) -> None:
        hidden = self.hidden_fn(torch.nanmean(context, dim=1), self.fake_context_tokens + self.n_special, self.d_model)
        for block in self._layers:
            hidden = block(hidden)[0]


def _hooks_on(adapter: FakeAdapter) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in adapter._layers)


def test_input_key_captures_what_enters_block_zero():
    """Layer 0 is the residual stream *entering* block 0, trimmed and NaN-masked like any block's output."""
    adapter = _ChainedAdapter(n_tokens=3, n_special=2)
    assert adapter.input_key == "encoder_block_input" and adapter.capture_keys[0] == adapter.input_key
    # Series 1 has an all-NaN first patch (patch_size 4), so its first token must come back NaN.
    context = torch.tensor([[1.0] * 12, [float("nan")] * 4 + [5.0] * 8])
    with ActivationCapture(adapter, keys={adapter.input_key, "encoder_block_0", "encoder_block_2"}) as capture:
        adapter.encode(context)
    (inputs,), (block_0,), (block_2,) = (
        capture.captures[k] for k in (adapter.input_key, "encoder_block_0", "encoder_block_2")
    )

    assert inputs.shape == (2, 3, adapter.d_model)  # the 2 structural tokens are dropped
    torch.testing.assert_close(inputs[0], torch.full((3, adapter.d_model), 1.0))
    assert torch.isnan(inputs[1, 0]).all()
    torch.testing.assert_close(inputs[1, 1:], torch.full((2, adapter.d_model), 5.0))
    torch.testing.assert_close(block_0[0], inputs[0] + 1)
    torch.testing.assert_close(block_2[0], inputs[0] + 3)
    assert _hooks_on(adapter) == 0


def test_input_key_alone_stops_before_any_block_runs():
    adapter = _ChainedAdapter()
    with ActivationCapture(adapter, keys={adapter.input_key}, stop_early=True) as capture:
        adapter.encode(torch.ones(2, 12))
    assert not any(block.ran for block in adapter._layers)
    assert capture.captures[adapter.input_key][0].shape[0] == 2


def test_an_unknown_key_registers_no_hook():
    adapter = FakeAdapter()
    with pytest.raises(KeyError, match="encoder_block_99"):
        ActivationCapture(adapter, keys={"encoder_block_0", "encoder_block_99", adapter.input_key})
    assert _hooks_on(adapter) == 0


def test_the_input_key_is_not_a_module_output():
    adapter = FakeAdapter()
    with pytest.raises(KeyError, match="input_module"):
        adapter.layer_module(adapter.input_key)


def _token_varying_with_a_nan_row(ids: torch.Tensor, n_tokens: int, d_model: int) -> torch.Tensor:
    """Each series' mean plus a per-(token, dim) ramp, with series 1's token 0 made non-finite."""
    ramp = torch.arange(n_tokens * d_model, dtype=torch.float32).reshape(1, n_tokens, d_model) / 10.0
    hidden = ids[:, None, None] + ramp
    hidden[1, 0] = float("nan")
    return hidden


def test_the_input_key_is_spliced_into_block_zero_s_arguments():
    """A layer-0 SAE rewrites what *enters* block 0, through the same reconstruction a block output gets."""
    n_special = 2
    adapter = _ChainedAdapter(n_tokens=3, n_special=n_special, hidden_fn=_token_varying_with_a_nan_row)
    sae = _StubSAE()
    context = torch.tensor([[1.0] * 12, [2.0] * 12])
    original = _token_varying_with_a_nan_row(torch.tensor([1.0, 2.0]), 3 + n_special, adapter.d_model)

    with (
        SAEReconstructionHook(adapter, adapter.input_key, sae, n_special=n_special) as hook,
        ActivationCapture(adapter, keys={"encoder_block_0"}, drop_special_tokens=False) as capture,
    ):
        adapter.encode(context)
    assert _hooks_on(adapter) == 0

    (seen,), (spliced,), (block_0,) = hook.hidden_states, hook.reconstructions, capture.captures["encoder_block_0"]
    torch.testing.assert_close(seen, original, equal_nan=True)
    # Block 0 ran on the reconstruction, not on the original input.
    torch.testing.assert_close(block_0, spliced + 1, equal_nan=True)
    # One code path: exactly what the forward-hook splice makes of the same hidden state --
    # the NaN row and the structural tail passed through, every other row the SAE round-trip.
    forward_path = _run(SAEReconstructionHook(FakeAdapter(), "encoder_block_0", sae, n_special=n_special), original)
    torch.testing.assert_close(spliced, forward_path, equal_nan=True)
    assert torch.isnan(spliced[1, 0]).all()
    torch.testing.assert_close(spliced[:, -n_special:], original[:, -n_special:])
    assert not torch.allclose(spliced[0, :-n_special], original[0, :-n_special])


class _IdentitySAE(torch.nn.Module):
    """``decode(encode(x)) == x`` exactly, or ``0`` with ``zero=True``."""

    def __init__(self, zero: bool = False) -> None:
        super().__init__()
        self.device_anchor = torch.nn.Parameter(torch.zeros(1))  # the hook reads the SAE's device off it
        self.zero = zero

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(z) if self.zero else z


def _cached_chronos2() -> str | None:
    """The locally cached Chronos-2 snapshot directory, or ``None`` (never downloads)."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    from zeitgeist.models import Chronos2Adapter

    try:
        return snapshot_download(Chronos2Adapter.default_model_id, local_files_only=True)
    except LocalEntryNotFoundError:
        return None


@pytest.mark.skipif(_cached_chronos2() is None, reason="Chronos-2 is not in the local HuggingFace cache")
def test_a_layer_zero_splice_on_the_real_chronos2():
    """On the real model, an identity SAE at the input key leaves the forecast bit-identical; zeroing changes it."""
    from zeitgeist.models import Chronos2Adapter

    adapter = Chronos2Adapter.load(_cached_chronos2(), device="cpu").eval()
    t = torch.arange(256, dtype=torch.float32)
    context = torch.stack([torch.sin(t / 7.0) * 3 + 10, torch.cos(t / 11.0) + 0.01 * t])
    context[1, :40] = float("nan")
    context[0, 100:105] = float("nan")
    horizon = 24
    n_special = adapter.n_special_for(horizon)

    def forecast(sae=None) -> torch.Tensor:
        with torch.no_grad():
            if sae is None:
                return adapter.predict_quantiles(context, horizon)[0]
            with SAEReconstructionHook(adapter, adapter.input_key, sae, n_special=n_special):
                return adapter.predict_quantiles(context, horizon)[0]

    baseline = forecast()
    assert torch.equal(forecast(_IdentitySAE()), baseline)
    assert (forecast(_IdentitySAE(zero=True)) - baseline).abs().mean() > baseline.abs().mean()
