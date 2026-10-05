"""Chronos-2 (``amazon/chronos-2``) -- the model this repo started with.

Gotchas:

- The encoder sequence is ``[ctx patches..., [REG], output patch]``: two trailing structural
  tokens whenever ``num_output_patches == 1``, which every capture path uses. A multi-patch
  forecast grows that tail, which is what :meth:`Chronos2Adapter.n_special_for` is for.
- ``model.encode`` takes a *separate* mask rather than reading NaNs, so the context handed to
  it is NaN-free with the missing positions carried in ``context_mask``.
- Whole-context instance norm (mean/std over every observed sample), so a perturbation that
  restores the series' moments leaves the normalization statistics untouched.
- fp16 is safe: activations peak around 93 against float16's 65504.

:class:`Chronos2SynthAdapter` is the same encoder architecture trained only on synthetic data
(``autogluon/chronos-2-synth``) -- a leakage-free control for asking which properties of
Chronos-2's features come from the real-data half of its training mix. Its one architectural
difference is a smaller native quantile head (13 levels vs. Chronos-2's 21); every capture-path
constant this adapter declares (patch size, context length, d_model, layer count, structural
tokens) is unaffected by that, since they describe the shared encoder, not the quantile head.
The quantile-head difference is also inconsequential for :meth:`predict_quantiles`, which never
reads ``native_quantile_levels`` -- it hands its requested levels straight to
``pipeline.predict_quantiles``, which interpolates regardless of how many levels the checkpoint
natively has. fp16 is safe for this checkpoint too, measured separately from Chronos-2's own
number: activations peak around 72 (even lower than Chronos-2's ~93), fully finite. It gets its
own
:attr:`~zeitgeist.models.base.ModelAdapter.name` (``chronos2_synth``) so its dumps and
checkpoints land under ``data/chronos2_synth/`` rather than overwriting Chronos-2's; every other
constant and hook is inherited unchanged, and ``isinstance(adapter, Chronos2Adapter)`` still
holds, so the Chronos-2-only locality variants (:func:`zeitgeist.locality.methods._require_chronos2`)
run on it too.
"""

from collections.abc import Sequence
from typing import Any

import torch

from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS, ModelAdapter


class Chronos2Adapter(ModelAdapter):
    """Chronos-2 encoder, hooked per ``model.encoder.block[i]``."""

    name = "chronos2"
    display_name = "Chronos-2"
    default_model_id = "amazon/chronos-2"
    hf_prefix = "amazon/chronos-2"
    default_blocks = (2, 6, 10)
    patch_size = 16
    context_length = 8192
    d_model = 768
    n_layers = 12
    n_special = 2  # [REG] + one output patch
    normalization = "global mean/std instance norm"
    default_dtype = torch.float16
    layer_key_prefix = "encoder_block"
    output_patch_size = 16

    def __init__(self, pipeline: Any, model_id: str, device: str | torch.device = "cpu"):
        super().__init__(pipeline.model, model_id, device)
        #: Kept for the Chronos-2-only callers (attention/gradient attribution) that still
        #: reach into the pipeline's own API.
        self.pipeline = pipeline

    @classmethod
    def _from_pretrained(cls, model_id: str, *, device, dtype) -> "Chronos2Adapter":
        from chronos import Chronos2Pipeline

        return cls(Chronos2Pipeline.from_pretrained(model_id, device_map=None), model_id)

    def _check_config(self) -> None:
        """Compare the loaded checkpoint's architecture against this class' constants.

        Both Chronos-2 checkpoints on the registry (real and synthetic-only) share this class'
        constants, so a mismatch here means a different Chronos-2 variant needs its own adapter
        rather than silently mis-declaring its grid, as :mod:`zeitgeist.models.toto2` does.
        """
        core, forecasting = self.model.config, self.model.chronos_config
        declared = {
            "d_model": self.d_model,
            "num_layers": self.n_layers,
            "input_patch_size": self.patch_size,
            "input_patch_stride": self.patch_size,  # non-overlapping patches
        }
        actual = {
            "d_model": int(core.d_model),
            "num_layers": int(core.num_layers),
            "input_patch_size": int(forecasting.input_patch_size),
            "input_patch_stride": int(forecasting.input_patch_stride),
        }
        self._require_config(declared, actual)

    @property
    def _layers(self) -> Sequence[torch.nn.Module]:
        return self.model.encoder.block

    def hidden_from_output(self, output: Any) -> torch.Tensor:
        return output.hidden_states

    def with_hidden(self, output: Any, hidden: torch.Tensor) -> Any:
        from chronos.chronos2.model import Chronos2EncoderBlockOutput

        return Chronos2EncoderBlockOutput(
            hidden_states=hidden,
            time_self_attn_weights=output.time_self_attn_weights,
            group_self_attn_weights=output.group_self_attn_weights,
        )

    def n_special_for(self, prediction_length: int) -> int:
        config = self.model.chronos_config
        output_patches = -(-int(prediction_length) // self.output_patch_size)
        if output_patches > config.max_output_patches:
            raise NotImplementedError(
                f"{self.name}: prediction_length={prediction_length} needs {output_patches} output patches, "
                f"more than the {config.max_output_patches} one pass holds; the autoregressive rollout's "
                "passes would have different token tails."
            )
        return int(bool(getattr(config, "use_reg_token", True))) + output_patches

    def _forward_for_capture(self, context: torch.Tensor) -> None:
        values, observed = self._zero_filled(context)
        self.model.encode(context=values, context_mask=observed.to(torch.float32), num_output_patches=1)

    def predict_quantiles(
        self,
        context: torch.Tensor,
        prediction_length: int,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        quantiles, mean = self.pipeline.predict_quantiles(
            # A tensor input must be (n_series, n_variates, length); these series are univariate.
            context.to(torch.float32).unsqueeze(1),
            prediction_length=int(prediction_length),
            quantile_levels=[float(level) for level in quantile_levels],
            batch_size=int(context.shape[0]),
        )
        # Chronos-2 is multivariate: every element is (n_variates, horizon, n_levels) and this
        # repo's series are univariate, so the variate axis is always length 1.
        return torch.stack(quantiles, dim=0)[:, 0], torch.stack(mean, dim=0)[:, 0]


class Chronos2SynthAdapter(Chronos2Adapter):
    """Chronos-2, trained only on synthetic data (``autogluon/chronos-2-synth``).

    Same encoder architecture and hooks as :class:`Chronos2Adapter` (its quantile head is
    smaller -- 13 native levels vs. 21 -- which this adapter's capture path never touches); only
    ``name`` and ``default_model_id`` differ, so its dumps and checkpoints get their own
    ``chronos2_synth`` slug instead of colliding with Chronos-2's ``data/chronos2/``.
    """

    name = "chronos2_synth"
    display_name = "Chronos-2 Synth"
    default_model_id = "autogluon/chronos-2-synth"
    hf_prefix = "autogluon/chronos-2-synth"
