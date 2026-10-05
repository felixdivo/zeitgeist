"""FlowState (``ibm-research/flowstate``, revision ``r1.1``) -- an S5 state-space forecaster.

Gotchas:

- The modelling code comes from ``granite-tsfm`` (``tsfm_public.models.flowstate``), which also
  provides TTM-R3; it is not a standalone PyPI package.
- **Pointwise**: ``patch_size == 1``, one token per sample, and no structural tokens in a
  capture. A forecast longer than the decoder's ``decoder_patch_len`` (6) samples appends one
  masked "unknown" token per extra step to the encoder sequence (contiguous patch masking), so
  its tail grows with the horizon: :meth:`FlowStateAdapter.n_special_for`.
- The last encoder layer normally returns only the final position (``config.min_context``
  gates it). A capture sets ``min_context = 1`` so every layer emits all ``L`` positions;
  ``FlowStateForPrediction.forward`` sets ``min_context`` itself on every call, so the two
  paths do not interfere.
- Layer outputs are **time-first** ``(L, batch, d_model)``, so this is the one adapter whose
  :meth:`hidden_from_output` transposes.
- NaNs are handled natively (``config.with_missing`` is True for this checkpoint: the model
  appends an is-missing channel), so nothing has to be filled in.
- Normalization is a causal RevIN, so -- as with TimesFM -- restoring a perturbed series'
  global moments does not leave the per-position statistics untouched.
- **float32 is required, not just the default -- both other dtypes crash.** Neither the HF model
  card, the ``granite-tsfm`` README, nor the FlowState paper (arXiv:2508.05287) says anything
  about inference precision, so this was tested directly (5 short synthetic series, weights and
  input both cast). fp16: the S5 recurrence's complex state (``modeling_flowstate.py``'s
  ``lambda_ = -exp(log_Lambda_real) + 1j * Lambda_imag``) becomes a ``ComplexHalf`` tensor, and
  PyTorch's own CUDA backend has no ``reciprocal_cuda`` kernel for that dtype --
  ``NotImplementedError`` on the first forward. bf16: a different code path (the continuous-time
  decoder basis functions in ``get_t``/``get_kernel``) hardcodes ``.float()`` internally, so a
  bf16 forward hits a plain dtype-mismatch ``RuntimeError`` a few layers in. Both are crashes in
  the upstream model code itself, not accuracy regressions to weigh.
"""

from collections.abc import Sequence
from typing import Any

import torch

from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS, ModelAdapter


class FlowStateAdapter(ModelAdapter):
    """FlowState S5 encoder, hooked per ``model.encoder.layers[i]``."""

    name = "flowstate"
    display_name = "FlowState"
    default_model_id = "ibm-research/flowstate"
    hf_prefix = "ibm-research/flowstate"
    default_blocks = (1, 3, 4)
    patch_size = 1
    context_length = 4096
    d_model = 512
    n_layers = 6
    n_special = 0
    normalization = "causal RevIN (running mean/std)"
    default_dtype = torch.float32
    float32_only = True  # fp16 and bf16 both crash upstream (module docstring)
    output_patch_size = 64  # no native output patch; the dump stores a 64-step forecast

    #: The checkpoint the numbers in this repo were measured on; the ``main`` revision differs.
    REVISION = "r1.1"

    def __init__(self, prediction_model: Any, model_id: str, device: str | torch.device = "cpu"):
        super().__init__(prediction_model.model, model_id, device)
        #: ``FlowStateForPrediction`` (the forecast head around :attr:`model`).
        self.prediction_model = prediction_model

    @classmethod
    def _from_pretrained(cls, model_id: str, *, device, dtype) -> "FlowStateAdapter":
        from tsfm_public.models.flowstate import FlowStateForPrediction

        # The r1.1 config still says prediction_type="quantile", which upstream now rejects with a
        # warning; the point forecast is unused anyway, predict_quantiles reads quantile_outputs.
        prediction_model = FlowStateForPrediction.from_pretrained(
            model_id, revision=cls.REVISION, prediction_type="mean"
        )
        return cls(prediction_model, model_id)

    def to(self, device: str | torch.device, dtype: torch.dtype | None = None) -> "FlowStateAdapter":
        # The forecast head wraps :attr:`model`; moving it moves both.
        self.prediction_model.to(device)
        return super().to(device, dtype)

    @property
    def _layers(self) -> Sequence[torch.nn.Module]:
        return self.model.encoder.layers

    def hidden_from_output(self, output: Any) -> torch.Tensor:
        # Time-first (L, batch, d_model).
        return output.transpose(0, 1)

    def hidden_from_input(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
        # Block 0 takes the embedding in the same time-first layout its output has.
        return self.hidden_from_output(args[0])

    def with_input_hidden(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], hidden: torch.Tensor
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        return (self.with_hidden(args[0], hidden), *args[1:]), kwargs

    def with_hidden(self, output: Any, hidden: torch.Tensor) -> Any:
        return hidden.transpose(0, 1)

    def n_special_for(self, prediction_length: int) -> int:
        # predict_quantiles runs at scale_factor 1.0, where upstream masks ``h - decoder_patch_len``
        # trailing positions of the encoder input to reach the horizon.
        return max(0, int(prediction_length) - int(self.model.config.decoder_patch_len))

    def _forward_for_capture(self, context: torch.Tensor) -> None:
        values = self._window(context)
        # min_context gates how many positions the *last* layer returns; 1 = all of them.
        self.model.config.min_context = 1
        self.model(values.unsqueeze(-1), scale_factor=1.0, batch_first=True)

    def predict_quantiles(
        self,
        context: torch.Tensor,
        prediction_length: int,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values = self._window(context)
        outputs = self.prediction_model(
            values.unsqueeze(-1),
            scale_factor=1.0,
            prediction_length=int(prediction_length),
            batch_first=True,
        )
        # (batch, n_quantiles, horizon, channels=1) -> (batch, horizon, n_quantiles)
        native = outputs.quantile_outputs[..., 0].transpose(1, 2)
        quantiles = self._select_quantiles(native, quantile_levels)
        return quantiles, self._median_of(quantiles, quantile_levels)
