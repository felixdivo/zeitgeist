"""Chronos-Bolt (``amazon/chronos-bolt-base``) -- the T5 encoder-decoder predecessor.

Gotchas:

- Loaded through ``BaseChronosPipeline``, which dispatches on the checkpoint's own
  ``chronos_pipeline_class`` and hands back a ``ChronosBoltPipeline``.
- Only *one* trailing structural token: the ``[REG]`` embedding. Bolt's decoder produces the
  whole horizon in one shot, so there is no future patch in the encoder sequence.
- ``model.encode(context=...)`` derives its own mask from NaNs, runs the encoder (so every
  hook fires) and skips the decoder entirely.
- Whole-context instance norm, like Chronos-2; fp16 is safe (activations peak around 5).
"""

from collections.abc import Sequence
from typing import Any

import torch

from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS, ModelAdapter


class ChronosBoltAdapter(ModelAdapter):
    """Chronos-Bolt T5 encoder, hooked per ``model.encoder.block[i]``."""

    name = "chronos_bolt"
    display_name = "Chronos-Bolt"
    default_model_id = "amazon/chronos-bolt-base"
    hf_prefix = "amazon/chronos-bolt"
    default_blocks = (2, 6, 10)
    patch_size = 16
    context_length = 2048
    d_model = 768
    n_layers = 12
    n_special = 1  # [REG] only
    normalization = "global mean/std instance norm"
    default_dtype = torch.float16
    layer_key_prefix = "encoder_block"
    output_patch_size = 64  # Bolt's single-shot forecast head

    def __init__(self, pipeline: Any, model_id: str, device: str | torch.device = "cpu"):
        super().__init__(pipeline.model, model_id, device)
        self.pipeline = pipeline

    @classmethod
    def _from_pretrained(cls, model_id: str, *, device, dtype) -> "ChronosBoltAdapter":
        from chronos import BaseChronosPipeline

        return cls(BaseChronosPipeline.from_pretrained(model_id, device_map=None), model_id)

    @property
    def _layers(self) -> Sequence[torch.nn.Module]:
        return self.model.encoder.block

    def hidden_from_output(self, output: Any) -> torch.Tensor:
        # A HuggingFace T5Block returns a tuple whose first element is (batch, tokens, d_model).
        return output[0]

    def with_hidden(self, output: Any, hidden: torch.Tensor) -> Any:
        return (hidden, *tuple(output)[1:])

    def _forward_for_capture(self, context: torch.Tensor) -> None:
        self.model.encode(context=context.to(device=self.device, dtype=torch.float32))

    def predict_quantiles(
        self,
        context: torch.Tensor,
        prediction_length: int,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        quantiles, mean = self.pipeline.predict_quantiles(
            context.to(device=self.device, dtype=torch.float32),
            prediction_length=int(prediction_length),
            quantile_levels=[float(level) for level in quantile_levels],
        )
        return quantiles, mean
