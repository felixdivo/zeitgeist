"""``generate_forecasts`` must splice the SAE into every forward pass a long-horizon forecast makes.

A model whose forecast rolls out over several passes (or appends horizon-sized placeholder
tokens) still has to hand the hook the right number of trailing structural tokens, whatever the
horizon: a hook told the wrong count either reconstructs tokens the SAE never saw or leaves
context tokens unspliced.
"""

import math

import numpy as np
import pandas as pd
import torch
from conftest import FakeAdapter

from zeitgeist.gift_eval.forecasting import EvaluationModelSetup, generate_forecasts
from zeitgeist.saes.capture import SAEReconstructionHook

D_MODEL, D_SAE, CONTEXT_TOKENS, PREDICTION_LENGTH = 4, 6, 3, 48


class _StubSAE(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.enc = torch.nn.Linear(D_MODEL, D_SAE, bias=False)
        self.dec = torch.nn.Linear(D_SAE, D_MODEL, bias=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)


class _RolloutAdapter(FakeAdapter):
    """A fixed grid (context + ``n_special`` tail) forecast in ``output_patch_size``-step passes."""

    def predict_quantiles(self, context, prediction_length, quantile_levels=(0.5,)):
        for _ in range(math.ceil(prediction_length / self.output_patch_size)):
            self._run_pass(context, self.n_special)
        return super().predict_quantiles(context, prediction_length, quantile_levels)

    def _run_pass(self, context: torch.Tensor, tail: int) -> None:
        tokens = torch.arange(CONTEXT_TOKENS + tail, dtype=torch.float32)
        hidden = torch.nanmean(context, dim=1)[:, None, None] + tokens[None, :, None]
        for block in self._layers:
            block(hidden.expand(-1, -1, D_MODEL).clone())


class _HorizonGridAdapter(_RolloutAdapter):
    """One pass whose tail is one placeholder patch per output patch of the horizon."""

    def n_special_for(self, prediction_length: int) -> int:
        return math.ceil(prediction_length / self.output_patch_size)

    def predict_quantiles(self, context, prediction_length, quantile_levels=(0.5,)):
        self._run_pass(context, self.n_special_for(prediction_length))
        return FakeAdapter.predict_quantiles(self, context, prediction_length, quantile_levels)


def _forecast(adapter: FakeAdapter, activation_key: str = "encoder_block_0") -> SAEReconstructionHook:
    """Run the SAE forecast path over 3 series (one batch) and return that batch's hook."""
    setup = EvaluationModelSetup(
        adapter=adapter,
        sae=_StubSAE(),
        sae_path="unused",
        activation_key=activation_key,
        model_name="fake",
        model_device="cpu",
        sae_device="cpu",
        d_in=D_MODEL,
        d_sae=D_SAE,
    )
    data = [
        ({"target": np.arange(12, dtype=np.float32) + i, "start": pd.Period("2020-01-01", freq="D")}, None)
        for i in range(3)
    ]
    hooks: list[SAEReconstructionHook] = []

    def factory(*args, **kwargs):
        hooks.append(SAEReconstructionHook(*args, **kwargs))
        return hooks[-1]

    _, sae_forecasts = generate_forecasts(
        data, setup, PREDICTION_LENGTH, batch_size=8, hook_factory=factory, run_baseline=False
    )
    assert len(sae_forecasts) == 3
    (hook,) = hooks
    return hook


def _assert_spliced(hook: SAEReconstructionHook, *, passes: int, tail: int) -> None:
    assert len(hook.hidden_states) == passes
    for hidden, reconstructed in zip(hook.hidden_states, hook.reconstructions, strict=True):
        assert hidden.shape[1] == CONTEXT_TOKENS + tail
        torch.testing.assert_close(reconstructed[:, CONTEXT_TOKENS:], hidden[:, CONTEXT_TOKENS:])
        assert not torch.allclose(reconstructed[:, :CONTEXT_TOKENS], hidden[:, :CONTEXT_TOKENS])


def test_fixed_grid_rollout_is_spliced_on_every_pass() -> None:
    adapter = _RolloutAdapter()
    assert adapter.output_patch_size < PREDICTION_LENGTH
    hook = _forecast(adapter)
    assert hook.n_special == adapter.n_special
    _assert_spliced(hook, passes=PREDICTION_LENGTH // adapter.output_patch_size, tail=adapter.n_special)


def test_horizon_sized_tail_is_skipped_in_full() -> None:
    adapter = _HorizonGridAdapter()
    hook = _forecast(adapter)
    assert hook.n_special == PREDICTION_LENGTH // adapter.output_patch_size > adapter.n_special
    _assert_spliced(hook, passes=1, tail=hook.n_special)


def test_the_model_input_is_spliced_on_every_pass() -> None:
    """A layer-0 SAE goes in through block 0's pre-hook, on every pass of the rollout, tail skipped."""
    adapter = _RolloutAdapter()
    hook = _forecast(adapter, activation_key=adapter.input_key)
    _assert_spliced(hook, passes=PREDICTION_LENGTH // adapter.output_patch_size, tail=adapter.n_special)
