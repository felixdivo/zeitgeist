"""TimesFM 3.0 (``google/timesfm-3.0-pytorch``) -- a causal decoder-only forecaster.

Gotchas:

- The whole model is one non-autoregressive ``decode`` call; there is no encoder-only entry
  point, so a capture runs ``model.decode(target=(B, 1, L), horizon=CAPTURE_HORIZON)``. That
  appends horizon patches to the token grid -- 2 of them at ``horizon=64`` (1 forecast patch
  plus ``rolls - 1`` stitching patches), which is this adapter's ``n_special``. :meth:`load`
  re-derives that count from the loaded config and refuses a checkpoint that disagrees.
- ``decode`` is decorated ``@torch.no_grad``, so no gradient-based analysis can run through
  this adapter (the gradient locality scorer is Chronos-2-only anyway).
- Missing values go in as a separate ``mask`` (True = missing) *and* as zeros in ``target``;
  NaNs left in the values would survive the model's ``nan_to_num`` clamp but poison the
  running statistics.
- float32 only: ``.half()`` breaks float32 tensors built inside ``decode`` with a dtype-mismatch
  ``RuntimeError``; bf16 fails the same way (confirmed directly against the underlying
  ``TimesFM3Forecaster``, bypassing this adapter's own guard). Activations peak around 343, so
  float16 *storage* of the captured activations is still fine.
- Normalization is a causal running RevIN per patch, plus a data-dependent linear detrending
  inside ``decode`` -- unlike the Chronos family, the statistics a token is normalized by
  depend only on its own past, so restoring a perturbed series' global moments does not leave
  them untouched (see :mod:`zeitgeist.locality.perturbation`).
"""

import math
from collections.abc import Sequence
from typing import Any

import torch

from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS, ModelAdapter


class TimesFM3Adapter(ModelAdapter):
    """TimesFM-3 transformer stack, hooked per ``model.transformer_stack.layers[i]``."""

    name = "timesfm3"
    display_name = "TimesFM 3"
    default_model_id = "google/timesfm-3.0-pytorch"
    hf_prefix = "google/timesfm-3"
    default_blocks = (2, 10, 18)
    patch_size = 32
    context_length = 15360
    d_model = 1280
    n_layers = 20
    n_special = 2  # horizon patches appended by decode(horizon=CAPTURE_HORIZON)
    normalization = "causal running RevIN per patch + linear detrending"
    default_dtype = torch.float32
    float32_only = True  # decode builds float32 tensors internally (module docstring)
    output_patch_size = 64

    #: Horizon used for capture passes. It fixes the token grid, so it must not vary: 64 is the
    #: model's own output patch length, the shortest horizon that needs no extra stitching.
    CAPTURE_HORIZON = 64

    def __init__(self, forecaster: Any, model_id: str, device: str | torch.device = "cpu"):
        super().__init__(forecaster.model, model_id, device)
        self.forecaster = forecaster

    @classmethod
    def _from_pretrained(cls, model_id: str, *, device, dtype) -> "TimesFM3Adapter":
        from timesfm3.torch.timesfm3_forecaster import TimesFM3Forecaster

        return cls(TimesFM3Forecaster.from_pretrained(model_id, device=str(device)), model_id, device=device)

    def _check_config(self) -> None:
        """Re-derive the horizon-patch count from the loaded model and compare to ``n_special``."""
        declared = {"patch": self.patch_size, f"horizon_patches@{self.CAPTURE_HORIZON}": self.n_special}
        actual = {
            "patch": int(self.model.input_patch_len),
            f"horizon_patches@{self.CAPTURE_HORIZON}": self.n_special_for(self.CAPTURE_HORIZON),
        }
        self._require_config(declared, actual)

    def n_special_for(self, prediction_length: int) -> int:
        """Horizon patches ``decode(horizon=prediction_length)`` appends, as ``decode`` itself counts them."""
        model = self.model
        horizon, patch = int(prediction_length), int(model.input_patch_len)
        if not bool(getattr(model, "use_stitching", False)):
            return (horizon + -horizon % int(model.output_patch_len)) // patch
        overlap = int(model._stitching_extract_len) - patch
        return max(math.ceil((horizon - overlap) / patch), 1) + int(model.rolls) - 1

    @property
    def _layers(self) -> Sequence[torch.nn.Module]:
        return self.model.transformer_stack.layers

    def hidden_from_output(self, output: Any) -> torch.Tensor:
        return self.hidden_from_input(tuple(output), {})

    def hidden_from_input(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
        # A layer's input and its output's first element are both laid out
        # (batch, variates, tokens, d_model), with one variate: these series are univariate.
        hidden = args[0]
        if hidden.ndim == 4:
            if hidden.shape[1] != 1:
                raise ValueError(f"{self.name}: expected a single variate, got shape {tuple(hidden.shape)}")
            return hidden[:, 0]
        return hidden

    def with_input_hidden(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], hidden: torch.Tensor
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        return (self._variate_layout(args[0], hidden), *args[1:]), kwargs

    def with_hidden(self, output: Any, hidden: torch.Tensor) -> Any:
        return (self._variate_layout(output[0], hidden), *tuple(output)[1:])

    @staticmethod
    def _variate_layout(original: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """``hidden`` with the single-variate axis put back where ``original`` has one."""
        return hidden.unsqueeze(1) if original.ndim == 4 else hidden

    def _forward_for_capture(self, context: torch.Tensor) -> None:
        target, missing = self._prepare(context)
        self.model.decode(target=target, horizon=self.CAPTURE_HORIZON, mask=missing)

    def _prepare(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(target (B, 1, L) zero-filled, mask (B, L) True where missing)`` on this device."""
        values, observed = self._zero_filled(context)
        return values.unsqueeze(1), ~observed

    def predict_quantiles(
        self,
        context: torch.Tensor,
        prediction_length: int,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        target, missing = self._prepare(context)
        logits = self.model.decode(target=target, horizon=int(prediction_length), mask=missing)
        native = logits[:, 0]  # (batch, horizon, n_native_quantiles)
        quantiles = self._select_quantiles(native, quantile_levels)
        return quantiles, self._median_of(quantiles, quantile_levels)
