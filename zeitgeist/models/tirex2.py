"""TiRex-2 (``NX-AI/TiRex-2``) -- an xLSTM (mLSTM/sLSTM) recurrent forecaster.

Gotchas:

- ``CUDA_HOME`` must be set *before* ``import tirex2``: xlstm resolves ``torch.utils
  .cpp_extension`` paths at import time and there is no CUDA toolkit on this box. :meth:`load`
  does that itself.
- The FlashRNN CUDA kernels need sm80; the V100s here are sm70. Loading with ``device="cpu"``
  selects the pure-PyTorch kernels, and the module is moved to the GPU afterwards -- the
  kernel choice is baked in at construction, so the order matters.
- The token grid is **fixed at 74 tokens**: ``TiRex2._predict`` left-pads every batch to
  ``context_len`` (2048) and right-pads ``future_len`` (320) with NaN, so a 1024-sample series
  arrives with 32 all-NaN padding tokens on the left and 10 future patches on the right. The
  padding tokens are NaN-ed out of every capture by
  :meth:`~zeitgeist.models.base.ModelAdapter.token_valid_mask`; the 10 future patches are the
  structural tail. :meth:`grid_length` reports the full 2048-sample grid, so token ``k`` still
  covers samples ``[32k, 32k + 32)`` of the stored (left-padded) signal.
- Test-time augmentation is disabled everywhere in this repo (``tta_diff=False``,
  ``tta_sign_flip=False``) so the backbone always sees the raw series: differencing a trending
  series would mean the activations no longer belong to the input we analyse.
- NaNs are handled by the model (mask channel + arcsinh scaler), so nothing has to be filled in.
- **float32, and upstream doesn't officially support anything else on this hardware.** NX-AI's
  own kernel selection (``tirex2.model.component.mlstm_block._mlstm_backend_config``) only
  autocasts to bf16 on ``device="cuda"`` with sm80+ (Ampere) GPUs, using the fused FlashRNN/
  Triton kernel; fp16 is never selected anywhere in their code, and their own FAQ says Volta
  (sm70, i.e. the V100s here) "cannot run ``device='cuda'``; use ``device='cpu'`` instead" --
  which forces fp32 throughout, never bf16. This repo's :meth:`load` deviates from that guidance
  (it loads with ``device="cpu"`` to pick the pure-PyTorch kernel, then moves the module to the
  real GPU afterward), so upstream has never validated any dtype on the exact combination this
  adapter runs. Measured anyway, on this configuration (5 short synthetic series, forced
  weight+input cast): bf16 tracks the fp32 forecast closely (~0.3% relative drift in the median),
  consistent with xLSTM's architecture deliberately forcing several reductions (LayerNorm,
  normalization statistics) to float32 regardless of the ambient dtype
  (``force_float32_reductions=True``, both in the shared ``xlstm`` library and TiRex-2's own
  sLSTM code) -- exactly the kind of stability guard that would explain why bf16 survives while
  still being unvalidated by NX-AI on this hardware. fp16 is markedly worse (~24% relative
  drift) and NX-AI never exposes it as an option for this model family, so it should not be
  used. Given bf16 here is empirically promising but neither upstream-sanctioned nor validated
  beyond this small smoke test, and this repo already has a baseline SAE fleet trained on fp32
  TiRex-2 activations (``checkpoints/tirex2-baseline-ks1m-gift5k/``), :attr:`default_dtype`
  stays float32 rather than being flipped on this evidence alone.
"""

import os
from collections.abc import Sequence
from typing import Any

import torch

from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS, ModelAdapter


class TiRex2Adapter(ModelAdapter):
    """TiRex-2 block stack, hooked per ``model.stack[i]``."""

    name = "tirex2"
    display_name = "TiRex-2"
    default_model_id = "NX-AI/TiRex-2"
    hf_prefix = "NX-AI/TiRex-2"
    default_blocks = (2, 6, 10)
    patch_size = 32
    context_length = 2048
    d_model = 512
    n_layers = 12
    n_special = 10  # future patches: future_len 320 / patch 32
    normalization = "global std then arcsinh (binary-aware scaler)"
    default_dtype = torch.float32
    output_patch_size = 32

    def __init__(self, forecast_model: Any, model_id: str, device: str | torch.device = "cpu"):
        super().__init__(forecast_model.model, model_id, device)
        self.forecast_model = forecast_model

    @classmethod
    def _from_pretrained(cls, model_id: str, *, device, dtype) -> "TiRex2Adapter":
        # xlstm reads cpp_extension paths at import time; there is no CUDA toolkit here.
        os.environ.setdefault("CUDA_HOME", "/usr")
        from tirex2 import load_model

        # device="cpu" picks the pure-PyTorch recurrent kernels (FlashRNN's CUDA ones need
        # sm80); load() moves the module to the GPU after, which the native kernels are fine with.
        return cls(load_model(model_id, device="cpu"), model_id)

    def _check_config(self) -> None:
        # The structural tail is the future window: n_special patches of patch_size samples.
        self._require_config(
            {"future_len": self.n_special * self.patch_size}, {"future_len": int(self.model.future_len)}
        )

    def to(self, device: str | torch.device, dtype: torch.dtype | None = None) -> "TiRex2Adapter":
        super().to(device, dtype)
        # TiRex2 keeps its own device string, used by the forecast API's OOM handling.
        self.model.device = "cuda" if str(device).startswith("cuda") else str(device)
        return self

    @property
    def _layers(self) -> Sequence[torch.nn.Module]:
        return self.model.stack

    def hidden_from_output(self, output: Any) -> torch.Tensor:
        # A MultivariateBlock returns (hidden, block_state).
        return output[0]

    def with_hidden(self, output: Any, hidden: torch.Tensor) -> Any:
        return (hidden, *tuple(output)[1:])

    def grid_length(self, data_size: int) -> int:
        # Fixed: _predict left-pads every batch to the full context, whatever the input length.
        return self.context_length

    def context_tokens(self, data_size: int) -> int:
        return self.context_length // self.patch_size

    def _forward_for_capture(self, context: torch.Tensor) -> None:
        batch_size = int(context.shape[0])
        values = self._window(context)
        left = self.context_length - int(values.shape[1])
        # Exactly what TiRex2._predict builds: the context left-padded to context_len and the
        # prediction window right-padded, both with NaN.
        values = torch.nn.functional.pad(values, (left, self.n_special * self.patch_size), value=torch.nan)
        self.model(
            {
                "x": values,
                # One group per series (no cross-series mixing), every row a target.
                "group_vector": torch.arange(1, batch_size + 1, device=self.device, dtype=torch.float32),
                "target_mask": torch.ones(batch_size, dtype=torch.bool, device=self.device),
            }
        )

    def predict_quantiles(
        self,
        context: torch.Tensor,
        prediction_length: int,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from tirex2 import TimeseriesType

        series = [
            # TimeseriesType has no defaults; univariate target, no covariates.
            TimeseriesType(target=row[None, :], past_covariates=None, future_covariates=None)
            for row in self._window(context)
        ]
        forecasts = self.model.predict(
            series,
            prediction_length=int(prediction_length),
            tta_diff=False,
            tta_sign_flip=False,
        )
        # Each forecast is (n_variates, n_quantiles, horizon) for a univariate series.
        native = torch.stack([forecast[0] for forecast in forecasts], dim=0).transpose(1, 2)
        quantiles = self._select_quantiles(native, quantile_levels)
        return quantiles, self._median_of(quantiles, quantile_levels)
