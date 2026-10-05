"""TTM-R3 (``ibm-granite/granite-timeseries-ttm-r3`` @ ``2048-96-r3``) -- an MLP-Mixer, no attention.

Gotchas:

- **Checkpoints are git branches**, one per (context length, horizon) pair; the Apache-2.0
  mirror ``ibm-granite/granite-timeseries-ttm-r3`` publishes the same branches as the
  CC-BY-NC-SA ``ibm-research/ttm-r3``. :attr:`REVISION` pins ``2048-96-r3``: a large 2048-sample
  context paired with a short, single-forward-pass horizon. It is not the largest context TTM-R3
  ships (``2560-96-r3`` and ``3072-96-r3`` exist too). Only two non-``-lite`` branches share the
  2048-sample context: this one and ``2048-720-r3``. GIFT-Eval's own run used a 2048-sample
  context for 66 of its 97 configs, routed by requested horizon to one of those two per
  ``granite-tsfm``'s own mapping (horizon <= 96 to this branch, else to ``2048-720-r3``); 24 of
  those 66 fit within this branch's own 96-step horizon, the other 42 needed ``2048-720-r3``. A
  different (context, horizon) needs a different revision, and ``prediction_length`` is baked
  into the checkpoint's head -- see :meth:`predict_quantiles`.
- **Adaptive patching, not attention.** The backbone is three
  ``TinyTimeMixerAdaptivePatchingBlock``s (``model.backbone.encoder.mlp_mixer_encoder.mixers``,
  one per adaptive-patching level), each itself 8 inner patch/feature-mixer layers deep. Every
  block's *output* is the same ``(batch, n_var, n_patches, d_model)`` shape as its input, so
  the three blocks are treated as this adapter's three layers even though the real compute
  runs at finer effective patch sizes inside each one.
- **The token grid is a fixed 84 patches, and the model's own ones come first.** Patchify
  produces the 32 finest (real, patch-length-64) patches; the encoder then prepends 31 coarser
  multi-scale patches (avg-pooled at factors 2..32, coarsest first), 5 learnable register
  tokens, and 16 top-FFT-bin tokens -- in that order, before the 32 real ones. This repo's
  contract wants context patches first, so :meth:`hidden_from_output` rolls the token axis by
  ``-n_special`` to bring the 32 real patches to the front, and :meth:`with_hidden` rolls back.
  The 52 rolled-off tokens (FFT + register + every coarser scale) are this adapter's
  ``n_special``: none of them is a single real patch's span, so none of them could be reported
  as one.
- **Fixed context, whatever the input length.** ``forward`` itself left-zero-pads a shorter
  ``past_values`` and truncates a longer one to exactly ``context_length``, so
  :meth:`grid_length`/:meth:`context_tokens` are overridden fixed, as in
  :mod:`zeitgeist.models.tirex2`.
- Missing samples go in as ``0`` plus ``past_observed_mask=False`` -- unlike the model's own
  zero-padding for a short series, NaN cannot go in directly (``TinyTimeMixerStdScaler``
  multiplies by the mask, and ``0 * nan == nan``).
- ``forward`` has no ``@torch.no_grad``, so gradients reach the input (input-max works here,
  unlike TimesFM-3 and Toto-2).
- The input scaler is a masked mean/std over the whole (padded) context, i.e. global like
  Chronos, not causal. It is not the whole normalization story, though: ``base_norm`` is a
  LayerNorm over the *entire flattened token grid* (all 84 patches x 256 features, active
  whenever ``multi_scale`` is on, which this checkpoint has), run before the mixer blocks.
  Restoring a perturbed patch's moments leaves the scaler's output unchanged, but not that
  LayerNorm's -- its statistics mix every patch, so a perturbation anywhere can still shift the
  preserved patch's post-LayerNorm representation (see :mod:`zeitgeist.locality.perturbation`).
- **float32 is required, not just the leaderboard's arbitrary choice -- both other dtypes break,
  and one of them breaks silently.** Neither the HF model card, the ``granite-tsfm`` README, nor
  the TTM paper (arXiv:2401.03955) states a required or recommended inference dtype -- the
  leaderboard's ``model_dtype: float32`` looks like it just reflects the submission's own choice.
  Tested directly (5 short synthetic series, weights and input both cast): bf16 fails outright,
  ``RuntimeError: Unsupported dtype BFloat16`` inside the backbone -- ``torch.fft.rfft``, which
  builds the 16 top-FFT-bin tokens (see above), does not accept bf16 input at all. fp16 is worse:
  it does not raise, but the same ``torch.fft.rfft`` call silently produces a ``ComplexHalf``
  result (PyTorch warns this is "experimental"), and the corruption surfaces only in the final
  quantile forecast -- every hooked layer's captured activation stayed finite in this test, but
  ``predict_quantiles`` came back with non-finite values. A capture-only pipeline stage would
  not have caught this on its own.
"""

from collections.abc import Sequence
from typing import Any

import torch

from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS, ModelAdapter


class TTMR3Adapter(ModelAdapter):
    """TTM-R3's adaptive-patching backbone, hooked per ``model.backbone.encoder.mlp_mixer_encoder.mixers[i]``."""

    name = "ttm_r3"
    display_name = "TTM R3"
    default_model_id = "ibm-granite/granite-timeseries-ttm-r3"
    hf_prefix = "ibm-granite/granite-timeseries-ttm-r3"
    default_blocks = (0, 1, 2)
    patch_size = 64
    context_length = 2048
    d_model = 256
    n_layers = 3  # adaptive-patching levels, each 8 inner mixer layers deep
    n_special = 52  # 16 FFT + 5 register + 31 coarser multi-scale patches, all rolled to the tail
    normalization = "masked mean/std, then a whole-grid LayerNorm"
    default_dtype = torch.float32
    float32_only = True  # bf16 raises in torch.fft.rfft, fp16 silently corrupts the forecast
    output_patch_size = 96  # this checkpoint's fixed forecast horizon

    #: The (context, horizon) branch this adapter's constants describe. TTM-R3 ships as one
    #: checkpoint per branch, not one config knob, so a different horizon needs a new adapter.
    REVISION = "2048-96-r3"

    @classmethod
    def _from_pretrained(cls, model_id: str, *, device, dtype) -> "TTMR3Adapter":
        from tsfm_public import TinyTimeMixerForPrediction

        return cls(TinyTimeMixerForPrediction.from_pretrained(model_id, revision=cls.REVISION), model_id)

    def _check_config(self) -> None:
        """Compare the loaded checkpoint's architecture against this class' constants."""
        config = self.model.config
        declared = {
            "d_model": self.d_model,
            "adaptive_patching_levels": self.n_layers,
            "patch_length": self.patch_size,
            "patch_stride": self.patch_size,  # non-overlapping
            "context_length": self.context_length,
            "prediction_length": self.output_patch_size,
            "num_patches": self.context_length // self.patch_size + self.n_special,
        }
        actual = {name: int(getattr(config, name)) for name in declared}
        self._require_config(
            declared,
            actual,
            hint=f"Point this adapter at a checkpoint matching {self.REVISION!r}, or add the branch as its own adapter.",
        )

    @property
    def _layers(self) -> Sequence[torch.nn.Module]:
        return self.model.backbone.encoder.mlp_mixer_encoder.mixers

    def hidden_from_output(self, output: Any) -> torch.Tensor:
        # Each adaptive-patching block returns (hidden (batch, n_var, n_patches, d), debug list).
        return self._context_first(output[0])

    def hidden_from_input(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
        # Block 0 takes the post-base_norm embedding, laid out exactly like a block's output.
        return self._context_first(args[0])

    def _context_first(self, hidden: torch.Tensor) -> torch.Tensor:
        """``(batch, 1, n_patches, d)`` -> ``(batch, n_patches, d)``, the 32 real patches first."""
        # n_var == 1 for this repo's univariate series.
        if hidden.ndim != 4 or hidden.shape[1] != 1:
            raise ValueError(f"{self.name}: expected a single-variate 4-D layer output, got {tuple(hidden.shape)}")
        hidden = hidden.squeeze(1)
        return torch.roll(hidden, shifts=-self.n_special, dims=1)

    def _grid_order(self, hidden: torch.Tensor) -> torch.Tensor:
        """The inverse of :meth:`_context_first`: structural tokens back in front, variate axis restored."""
        return torch.roll(hidden, shifts=self.n_special, dims=1).unsqueeze(1)

    def with_hidden(self, output: Any, hidden: torch.Tensor) -> Any:
        return (self._grid_order(hidden), output[1])

    def with_input_hidden(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], hidden: torch.Tensor
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        return (self._grid_order(hidden), *args[1:]), kwargs

    def grid_length(self, data_size: int) -> int:
        # Fixed: forward() left-zero-pads every batch to the full context, whatever the input.
        return self.context_length

    def context_tokens(self, data_size: int) -> int:
        return self.context_length // self.patch_size

    def _inputs(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(values, observed_mask)``, both ``(batch, length, 1)``, on this device.

        Left-zero-padding of a shorter series happens inside ``forward`` itself; this only has to
        turn NaN into zero-plus-unobserved, since the scaler's ``0 * mask`` would otherwise poison
        on NaN.
        """
        values, observed = self._zero_filled(context)
        return values.unsqueeze(-1), observed.unsqueeze(-1)

    def _forward_for_capture(self, context: torch.Tensor) -> None:
        values, mask = self._inputs(context)
        self.model(past_values=values, past_observed_mask=mask, return_dict=True)

    def predict_quantiles(
        self,
        context: torch.Tensor,
        prediction_length: int,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if int(prediction_length) > self.output_patch_size:
            raise NotImplementedError(
                f"{self.name}: checkpoint {self.REVISION!r} forecasts {self.output_patch_size} steps in "
                f"one pass; prediction_length={prediction_length} would need an autoregressive rollout "
                "this adapter does not implement -- load a longer-horizon branch instead."
            )
        values, mask = self._inputs(context)
        output = self.model(past_values=values, past_observed_mask=mask, return_dict=True)
        # quantile_outputs: (batch, 9, horizon, n_var=1) -> (batch, prediction_length, 9)
        native = output.quantile_outputs[:, :, : int(prediction_length), 0].permute(0, 2, 1).float()
        quantiles = self._select_quantiles(native, quantile_levels)
        return quantiles, self._median_of(quantiles, quantile_levels)
