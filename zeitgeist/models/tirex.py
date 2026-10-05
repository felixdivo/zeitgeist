"""TiRex (``NX-AI/TiRex``) -- TiRex-2's predecessor, an all-sLSTM (xLSTM) recurrent forecaster.

A separate model from TiRex-2, with its own package (PyPI ``tirex-ts``, import name ``tirex``)
and weights, not an older TiRex-2 checkpoint -- NX-AI never calls it "TiRex1"; this repo's
``tirex`` slug does the same, only to keep it apart from :mod:`zeitgeist.models.tirex2`. Full
derivation of every fact below, including the precision and input-max measurements:
docs/multi_model.md's "TiRex" entry.

Gotchas:

- **No trailing structural tokens** (``n_special = 0``), unlike TiRex-2's 10 future patches.
  TiRex's forward pass is a pure next-patch predictor: the *last context token's* hidden state is
  what predicts the next patch (``prediction[:, :, -1:, :]`` in upstream's
  ``_forecast_single_step``), the same relationship as a decoder LM's last token predicting the
  next one -- there is no dedicated non-content readout position to expose as a structural token.
- **The token grid is fixed at 64 tokens**, exactly like TiRex-2 minus its 10 future tokens:
  every series is left-padded with NaN to the full 2048-sample :attr:`context_length` (or the
  last 2048 samples kept, if longer). ``tirex-ts`` 1.4.2 has no way to turn this off (no
  ``dynamic_padding`` argument on this version's ``forecast()``).
- Each ``sLSTMBlock.forward`` returns a plain tensor, not a tuple, so :meth:`hidden_from_output`
  and :meth:`with_hidden` are the identity.
- Always pass ``backend="torch"`` and an explicit ``device`` to ``load_model``: it defaults to
  ``cuda:0`` whenever CUDA is visible, and the ``xlstm`` package already installed here for
  TiRex-2 raises ``OSError`` (not the ``ModuleNotFoundError`` upstream's own guard catches) when
  ``backend="cuda"`` probes it without a ``CUDA_HOME``.
- **float32.** ``forecast()`` itself hard-casts its input to float32 and crashes on a bf16 model,
  so this couldn't even be measured through the public API; replicating the forward by hand (see
  docs/multi_model.md) found ~0.24% bf16 / ~0.10% fp16 relative drift in the median forecast --
  both far more usable than TiRex-2's ~24% fp16 failure -- but nothing upstream sanctions any
  dtype but float32, and no TiRex SAE fleet exists yet to weigh a switch against, so
  :attr:`default_dtype` stays float32 per this repo's convention (never flip it on drift numbers
  alone).
- **Input-max is not usable here.** ``_forecast_quantiles``/``_embed_context`` are
  ``@torch.inference_mode()``, so :meth:`_forward_for_capture` calls the undecorated
  ``_prepare_context_for_embedding`` + ``_forward_model`` directly, and the resulting hidden
  states do carry gradients -- but for any input shorter than the full 2048-sample context, the
  NaN left-padding poisons the scaler's ``(x - loc).square()`` and the gradient back to the input
  comes back 0% finite (the same class of silent failure as t0-beta's). Not worked around here.
"""

from collections.abc import Sequence
from typing import Any

import torch

from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS, ModelAdapter


class TiRexAdapter(ModelAdapter):
    """TiRex's sLSTM block stack, hooked per ``model.blocks[i]``."""

    name = "tirex"
    display_name = "TiRex"
    default_model_id = "NX-AI/TiRex"
    hf_prefix = "NX-AI/TiRex"
    default_blocks = (2, 6, 10)
    patch_size = 32
    context_length = 2048
    d_model = 512
    n_layers = 12
    n_special = 0
    normalization = "global mean/std over the observed samples (no arcsinh)"
    default_dtype = torch.float32
    output_patch_size = 32

    @classmethod
    def _from_pretrained(cls, model_id: str, *, device, dtype) -> "TiRexAdapter":
        from tirex import load_model

        # load_model defaults to cuda:0 whenever CUDA is visible, and the cuda backend needs
        # xlstm plus a real CUDA_HOME (see module docstring); always pass both explicitly.
        return cls(load_model(model_id, device=str(device), backend="torch"), model_id, device=device)

    def _check_config(self) -> None:
        declared = {"blocks": self.n_layers, "train_ctx_len": self.context_length}
        actual = {"blocks": len(self.model.blocks), "train_ctx_len": int(self.model.config.train_ctx_len)}
        self._require_config(declared, actual)

    @property
    def _layers(self) -> Sequence[torch.nn.Module]:
        return self.model.blocks

    def hidden_from_output(self, output: Any) -> torch.Tensor:
        # A block's forward return IS the hidden tensor (no wrapping tuple, unlike TiRex-2).
        return output

    def with_hidden(self, output: Any, hidden: torch.Tensor) -> Any:
        return hidden

    def grid_length(self, data_size: int) -> int:
        # Fixed: every forward left-pads (or truncates) to the full context, like TiRex-2.
        return self.context_length

    def context_tokens(self, data_size: int) -> int:
        return self.context_length // self.patch_size

    def _forward_for_capture(self, context: torch.Tensor) -> None:
        values = self._window(context)
        # _prepare_context_for_embedding + _forward_model, not the upstream _embed_context: the
        # latter is @torch.inference_mode(), which would silently strip gradients (see docstring).
        input_embeds, _padded_tokens = self.model._prepare_context_for_embedding(
            values, max_context=self.context_length
        )
        self.model._forward_model(input_embeds)

    def predict_quantiles(
        self,
        context: torch.Tensor,
        prediction_length: int,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values = self._window(context)
        native, _mean = self.model.forecast(values, prediction_length=int(prediction_length), output_type="torch")
        quantiles = self._select_quantiles(native.to(self.device), quantile_levels)
        return quantiles, self._median_of(quantiles, quantile_levels)
