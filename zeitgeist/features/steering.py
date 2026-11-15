"""Chronos-2 hidden-state edits shared by the synthetic and Christmas experiments.

Add decoded SAE-code directions to captured hidden states, preserving the original
SAE reconstruction residual and every token outside the selected context window.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from chronos.chronos2.model import Chronos2EncoderBlockOutput
from torch import nn

from zeitgeist.io.checkpoints import block_id_from_activation_key
from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS as QUANTILES

PROFILES = ("uniform", "alternate")
NORMALIZATIONS = ("energy", "per_token")


def _module_for_key(model: nn.Module, activation_key: str) -> nn.Module:
    block_id = block_id_from_activation_key(activation_key)
    return model.encoder.block[block_id]  # type: ignore[attr-defined]


def _replace_hidden(output, hidden: torch.Tensor) -> Chronos2EncoderBlockOutput:
    return Chronos2EncoderBlockOutput(
        hidden_states=hidden,
        time_self_attn_weights=output.time_self_attn_weights,
        group_self_attn_weights=output.group_self_attn_weights,
    )


class BlockHiddenCapture:
    """Capture one encoder-block output without changing the forward pass."""

    def __init__(self, model: nn.Module, activation_key: str):
        self.module = _module_for_key(model, activation_key)
        self.handle = None
        self.outputs: list[torch.Tensor] = []

    def _hook(self, module, inputs, output):
        del module, inputs
        hidden = output.hidden_states
        if hidden is None:
            raise TypeError("Chronos block output has no hidden states")
        self.outputs.append(hidden.detach().clone())

    def __enter__(self):
        self.handle = self.module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def _encode_codes(sae: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    original_shape = hidden.shape
    flat = hidden.reshape(-1, original_shape[-1]).to(
        device=next(sae.parameters()).device,
        dtype=torch.float32,
    )
    return sae.encode(flat).reshape(*original_shape[:-1], -1)


def _forecast_array(
    pipeline,
    contexts: np.ndarray,
    *,
    prediction_length: int,
) -> np.ndarray:
    inputs = [torch.from_numpy(row) for row in np.asarray(contexts, dtype=np.float32)]
    quantiles, _ = pipeline.predict_quantiles(
        inputs,
        prediction_length=prediction_length,
        quantile_levels=list(QUANTILES),
        batch_size=len(inputs),
    )
    return np.stack([item[0].detach().cpu().float().numpy() for item in quantiles])


class HiddenReplacementHook:
    """Replace one captured block output with a precomputed edited state."""

    def __init__(
        self,
        model: nn.Module,
        activation_key: str,
        hidden: torch.Tensor,
    ):
        self.module = _module_for_key(model, activation_key)
        self.hidden = hidden
        self.handle = None
        self.calls = 0

    def _hook(self, module, inputs, output):
        del module, inputs
        original = output.hidden_states
        if original is None:
            raise TypeError("Chronos block output has no hidden states")
        if original.shape != self.hidden.shape:
            raise ValueError(f"Replacement hidden shape {self.hidden.shape} != {original.shape}")
        self.calls += 1
        return _replace_hidden(
            output,
            self.hidden.to(device=original.device, dtype=original.dtype),
        )

    def __enter__(self):
        self.handle = self.module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def _forecast_with_hidden(
    pipeline,
    contexts: np.ndarray,
    hidden: torch.Tensor,
    *,
    activation_key: str,
    prediction_length: int,
) -> np.ndarray:
    with HiddenReplacementHook(
        pipeline.model,
        activation_key,
        hidden,
    ) as hook:
        forecast = _forecast_array(
            pipeline,
            contexts,
            prediction_length=prediction_length,
        )
    if hook.calls != 1:
        raise RuntimeError(f"Expected one replacement hook call, observed {hook.calls}")
    return forecast


def _forecast_and_capture(
    pipeline,
    contexts: np.ndarray,
    *,
    activation_key: str,
    prediction_length: int,
) -> tuple[np.ndarray, torch.Tensor]:
    with BlockHiddenCapture(pipeline.model, activation_key) as capture:
        forecast = _forecast_array(
            pipeline,
            contexts,
            prediction_length=prediction_length,
        )
    if len(capture.outputs) != 1:
        raise RuntimeError(f"Expected one captured forward pass, observed {len(capture.outputs)}")
    return forecast, capture.outputs[0]


def _final_patch_codes(
    sae: nn.Module,
    hidden: torch.Tensor,
    *,
    n_special: int,
) -> torch.Tensor:
    data_tokens = hidden.shape[1] - n_special
    if data_tokens <= 0:
        raise ValueError("Special tokens leave no context-patch token")
    return _encode_codes(sae, hidden[:, data_tokens - 1 : data_tokens])[:, 0]


def _apply_final_hidden_edit(
    reference_hidden: torch.Tensor,
    hidden_edit: torch.Tensor,
    *,
    n_special: int,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Add one edit to the final context token while preserving all other tokens."""
    if reference_hidden.ndim != 3 or hidden_edit.shape != (
        len(reference_hidden),
        reference_hidden.shape[-1],
    ):
        raise ValueError("Hidden edits must align with reference batch and model width")
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    if alpha == 0:
        return reference_hidden.clone()
    data_tokens = reference_hidden.shape[1] - n_special
    if data_tokens <= 0:
        raise ValueError("Special tokens leave no context-patch token")
    result = reference_hidden.clone()
    result[:, data_tokens - 1] += float(alpha) * hidden_edit.to(device=result.device, dtype=result.dtype)
    return result


def _window_edit(
    hidden: torch.Tensor,
    direction: torch.Tensor,
    *,
    n_special: int,
    width: int,
    profile: str,
    normalization: str,
    alpha: float,
) -> torch.Tensor:
    """Edit the last width *context* patches, leaving structural tokens intact."""
    if hidden.ndim != 3 or direction.shape != (len(hidden), hidden.shape[-1]):
        raise ValueError("Direction and hidden state disagree")
    data_tokens = hidden.shape[1] - n_special
    if not 1 <= width <= data_tokens:
        raise ValueError("Invalid context width")
    if profile not in PROFILES or normalization not in NORMALIZATIONS:
        raise ValueError("Unknown temporal edit pattern")
    weights = torch.ones(width, device=hidden.device, dtype=hidden.dtype)
    if profile == "alternate":
        weights = torch.where(torch.arange(width, device=hidden.device) % 2 == (width - 1) % 2, 1.0, -1.0)
        weights = weights.to(hidden.dtype)
    if normalization == "energy":
        weights /= torch.linalg.vector_norm(weights)
    result = hidden.clone()
    result[:, data_tokens - width : data_tokens] += (
        float(alpha) * weights[None, :, None] * direction.to(device=hidden.device, dtype=hidden.dtype)[:, None, :]
    )
    return result
