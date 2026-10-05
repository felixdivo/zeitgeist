"""Toto-2.0-2.5B (``Datadog/Toto-2.0-2.5B``) -- a decoder-only patched transformer, 2.5 B params.

Gotchas:

- **Alternating axes.** The stack is 48 ``SelfAttentionTransformerLayer``s, and
  ``VariateTimeTransformerDecoder.forward`` re-lays the residual stream out around each one:
  time-axis layers see ``(batch * n_var, tokens, d)``, variate-axis layers see
  ``(batch * tokens, n_var, d)``. For this checkpoint (``layer_group_size=48``,
  ``num_variate_layers_per_group=1``, ``variate_layer_first=False``) only the *last* layer
  (``block_47``) is a variate one, and with univariate input its attention is over a single
  element -- but it still rewrites the stream through its projections and MLP, so it stays
  hookable like any other. :meth:`hidden_from_output` folds that layout back to
  ``(batch, tokens, d)``, which is why this adapter has to remember the batch size of the
  forward pass it is inside.
- **Capture goes through** ``forecast(horizon=patch_size)``: the shortest horizon that exists,
  so the context tokens see exactly the scaler/embedding a real forecast gives them. That path
  appends ``ceil(horizon / patch_size)`` contiguous-patch-masked (CPM) horizon patches after the
  context -- one at this horizon, which is this adapter's ``n_special``.
- **Single-pass decoding** (``decode_block_size=0``). Upstream's README calls the single pass
  "faster, better for short-term accuracy. Used for all leaderboard results", and it keeps a
  capture to exactly one transformer call (block decoding with a KV cache would fire every hook
  once per block). ``scaler_fallback_min_obs`` / ``quantile_real_cap_k`` are set to the values
  ``Toto2GluonTSModelConfig`` defaults to, i.e. the ones Datadog's own evaluations use, and are
  shared by the capture and the forecast so the two preprocess identically.
- **The token grid must be exact.** Every patching step is an ``einops`` reshape, so the model
  neither pads nor truncates: :meth:`_inputs` left-pads the context with NaN to a whole number
  of patches itself. Missing samples go in as ``target_mask=False`` *and* as zeros in
  ``target`` -- NaNs would poison the scaler's cumulative sums (``0 * nan == nan``), and the
  value under a False mask is discarded anyway (``scaler`` returns 0 there). One exception,
  upstream's own: ``_prepare_forecast_inputs`` forces the *last* context patch's mask to True
  (training never left the end of a context unobserved), so a final patch with gaps is read as
  real zeros. That is what a forecast sees too, which is the point of capturing through it.
- ``forecast`` is decorated ``@torch.no_grad()``, so -- as for TimesFM-3 -- no gradient-based
  analysis can run through this adapter; input maximization raises on the detached capture.
- Normalization is a *causal* patch-wise mean/std (the cumulative statistics at the last sample
  of each patch, broadcast over it) followed by ``arcsinh``. Like TimesFM-3 and FlowState, and
  unlike the Chronos family, restoring a perturbed series' global moments therefore does not
  leave a preserved patch's statistics untouched (see :mod:`zeitgeist.locality.perturbation`).
- float32: bf16 is emulated on GPUs below compute capability 8.0 (e.g. V100s), and in **fp16
  the forecast comes back non-finite** (measured -- somewhere in 48 layers of unscaled
  attention logits something overflows), so the 2x is not on offer. Activations grow with depth -- ~90 at ``block_1``, ~790 at ``block_23``,
  ~2e3 at ``block_47`` -- so float16 *storage* of a capture keeps ample headroom against 65504.
- Residual adds are *unit-scaled* (``residual_add``: ``(skip + tau * f(x)) / sqrt(1 + tau^2)`` per
  sublayer), so the stream's magnitude is rescaled by a constant at every layer: the input key
  (block 0's input) lives in the same space as the block outputs, but at a different scale.
- The class constants describe the 2.5 B checkpoint; :meth:`load` re-reads them off the loaded
  config and refuses a different size of the family rather than mis-declaring its grid.
"""

from collections.abc import Sequence
from typing import Any, ClassVar

import torch

from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS, ModelAdapter


class Toto2Adapter(ModelAdapter):
    """Toto-2 decoder stack, hooked per ``model.transformer.layers[i]``."""

    name = "toto2"
    display_name = "Toto 2"
    default_model_id = "Datadog/Toto-2.0-2.5B"
    hf_prefix = "Datadog/Toto-2.0"
    default_blocks = (2, 24, 46)
    patch_size = 32
    # Trained on 4096-timestep contexts (tech report, arXiv:2605.20119), which is also the
    # context GIFT-Eval was run at. The rotary tables reach much further (8192 *patches*).
    context_length = 4096
    d_model = 2048
    n_layers = 48  # 47 time-axis layers + block_47, the one variate-axis layer
    n_special = 1  # the single CPM horizon patch forecast(horizon=patch_size) appends
    normalization = "causal patch-wise mean/std then arcsinh"
    default_dtype = torch.float32
    output_patch_size = 32  # the next-patch head emits patch_size * num_output_patches

    #: Horizon used for capture passes. It fixes the token grid, so it must not vary: one patch
    #: is the shortest horizon the model has, hence the fewest structural tokens to throw away.
    CAPTURE_HORIZON = patch_size

    #: ``forecast`` kwargs, shared by the capture and the forecast so both preprocess alike.
    #: ``decode_block_size=0`` is the single-pass decode upstream used for its leaderboard
    #: numbers; the other two are ``Toto2GluonTSModelConfig``'s defaults.
    FORECAST_KWARGS: ClassVar[dict[str, Any]] = {
        "decode_block_size": 0,
        "has_missing_values": True,
        "scaler_fallback_min_obs": 8,
        "quantile_real_cap_k": 1e4,
    }

    def __init__(self, model: Any, model_id: str, device: str | torch.device = "cpu"):
        super().__init__(model, model_id, device)
        #: Series in the forward pass currently running, needed to undo the variate layers'
        #: ``(batch * tokens, n_var, d)`` layout. Set by :meth:`_forecast`.
        self._batch: int | None = None

    @classmethod
    def _from_pretrained(cls, model_id: str, *, device, dtype) -> "Toto2Adapter":
        from toto2 import Toto2Model

        return cls(Toto2Model.from_pretrained(model_id), model_id)

    def _check_config(self) -> None:
        """Compare the loaded checkpoint's architecture against this class' constants."""
        config = self.model.config
        declared = {
            "patch_size": self.patch_size,
            "d_model": self.d_model,
            "num_layers": self.n_layers,
            "num_output_patches": 1,
        }
        actual = {name: int(getattr(config, name)) for name in declared}
        horizon_patches = f"horizon_patches@{self.CAPTURE_HORIZON}"
        self._require_config(
            {**declared, horizon_patches: self.n_special},
            {**actual, horizon_patches: self.n_special_for(self.CAPTURE_HORIZON)},
            hint=f"Toto 2.0 ships in five sizes -- point this adapter at {self.default_model_id}, "
            "or add the size as its own adapter.",
        )

    @property
    def _layers(self) -> Sequence[torch.nn.Module]:
        return self.model.transformer.layers

    @property
    def _dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    def hidden_from_output(self, output: Any) -> torch.Tensor:
        # A time-axis layer returns (batch * n_var, tokens, d); a variate-axis one returns
        # (batch * tokens, n_var, d). Both are univariate here, so n_var == 1 and the first is
        # already (batch, tokens, d) -- the second is the one that has to be folded back.
        if output.ndim != 3:
            raise ValueError(f"{self.name}: expected a 3-D layer output, got {tuple(output.shape)}")
        if self._batch is None or output.shape[0] == self._batch:
            return output
        if output.shape[1] != 1:
            raise ValueError(
                f"{self.name}: expected a single variate, got {tuple(output.shape)} for a batch of {self._batch}"
            )
        return output.reshape(self._batch, -1, output.shape[-1])

    def with_hidden(self, output: Any, hidden: torch.Tensor) -> Any:
        return hidden.reshape(output.shape)

    def n_special_for(self, prediction_length: int) -> int:
        # Single-pass decoding: one CPM horizon patch per output patch, in the one forward.
        return -(-int(prediction_length) // self.output_patch_size)

    def _inputs(self, context: torch.Tensor) -> dict[str, torch.Tensor]:
        """``forecast`` inputs for a ``(batch, length)`` context, on this device.

        The context is truncated to the window and left-padded with NaN to a whole number of
        patches (the model's own reshapes require that), then split into zero-filled values and
        an is-observed mask.
        """
        context = context[:, -self.context_length :]
        pad = -int(context.shape[1]) % self.patch_size
        if pad:
            context = torch.nn.functional.pad(context, (pad, 0), value=torch.nan)
        values, observed = self._zero_filled(context)
        return {
            "target": values.to(self._dtype).unsqueeze(1),
            "target_mask": observed.unsqueeze(1),
            "series_ids": torch.zeros(int(context.shape[0]), 1, dtype=torch.long, device=self.device),
        }

    def _forecast(self, context: torch.Tensor, horizon: int) -> torch.Tensor:
        """``(n_quantiles, batch, 1, horizon)`` from the one code path both capture and forecast use."""
        inputs = self._inputs(context)
        self._batch = int(inputs["target"].shape[0])
        return self.model.forecast(inputs, horizon=int(horizon), **self.FORECAST_KWARGS)

    def _forward_for_capture(self, context: torch.Tensor) -> None:
        self._forecast(context, self.CAPTURE_HORIZON)

    def predict_quantiles(
        self,
        context: torch.Tensor,
        prediction_length: int,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        native = self._forecast(context, int(prediction_length))
        # (n_quantiles, batch, n_var=1, horizon) -> (batch, horizon, n_quantiles)
        native = native[:, :, 0, :].permute(1, 2, 0).float()
        quantiles = self._select_quantiles(native, quantile_levels)
        return quantiles, self._median_of(quantiles, quantile_levels)
