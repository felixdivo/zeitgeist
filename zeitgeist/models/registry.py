"""Which adapter a HuggingFace model id means, and how to load it.

The mapping is by id *prefix* (:attr:`ModelAdapter.hf_prefix`), so a size variant
(``amazon/chronos-bolt-small``) or a local fine-tune directory name that keeps the family prefix
resolves without a new entry. Every adapter module imports its model package lazily, inside
:meth:`ModelAdapter.load`, so ``import zeitgeist.models`` never pulls in chronos, timesfm, tirex or
transformers.
"""

import torch

from zeitgeist.models.base import ModelAdapter
from zeitgeist.models.chronos2 import Chronos2Adapter, Chronos2SynthAdapter
from zeitgeist.models.chronos_bolt import ChronosBoltAdapter
from zeitgeist.models.flowstate import FlowStateAdapter
from zeitgeist.models.t0 import T0Adapter
from zeitgeist.models.timesfm3 import TimesFM3Adapter
from zeitgeist.models.tirex import TiRexAdapter
from zeitgeist.models.tirex2 import TiRex2Adapter
from zeitgeist.models.toto2 import Toto2Adapter
from zeitgeist.models.ttm_r3 import TTMR3Adapter

#: Every adapter, in the paper's model-table order (encoder transformers, decoder transformers,
#: recurrent, SSM, MLP-mixer). The two lookups below are derived from it.
ADAPTER_CLASSES: tuple[type[ModelAdapter], ...] = (
    Chronos2Adapter,
    Chronos2SynthAdapter,
    ChronosBoltAdapter,
    TimesFM3Adapter,
    Toto2Adapter,
    T0Adapter,
    TiRexAdapter,
    TiRex2Adapter,
    FlowStateAdapter,
    TTMR3Adapter,
)

#: Model-id prefix -> adapter class. Matched longest-prefix-first, so ``NX-AI/TiRex-2`` wins
#: over ``NX-AI/TiRex``.
ADAPTER_BY_PREFIX: dict[str, type[ModelAdapter]] = {cls.hf_prefix: cls for cls in ADAPTER_CLASSES}

#: Slug -> the HuggingFace id loaded when only the slug is known.
MODEL_SLUGS: dict[str, str] = {cls.name: cls.default_model_id for cls in ADAPTER_CLASSES}

assert len(ADAPTER_BY_PREFIX) == len(MODEL_SLUGS) == len(ADAPTER_CLASSES), "hf_prefix and name must be unique"

#: The model every stage defaults to -- and the one every activation corpus dumped before the
#: dump stamped a ``model_id`` attr holds.
DEFAULT_MODEL_ID: str = Chronos2Adapter.default_model_id


def adapter_class_for(model_id: str) -> type[ModelAdapter]:
    """The adapter class for a HuggingFace model id (or a slug from :data:`MODEL_SLUGS`)."""
    key = str(model_id).strip()
    if key in MODEL_SLUGS:
        key = MODEL_SLUGS[key]
    for prefix in sorted(ADAPTER_BY_PREFIX, key=len, reverse=True):
        if key.lower().startswith(prefix.lower()):
            return ADAPTER_BY_PREFIX[prefix]
    raise ValueError(
        f"No model adapter for {model_id!r}. Known prefixes: {sorted(ADAPTER_BY_PREFIX)}; "
        f"known slugs: {sorted(MODEL_SLUGS)}."
    )


def slug_for(model_id: str) -> str:
    """The short slug (``chronos2``, ``tirex2``, ...) a model id belongs to."""
    return adapter_class_for(model_id).name


def resolve_model_id(model_id: str) -> str:
    """Expand a slug to its default HuggingFace id; leave a real id untouched."""
    key = str(model_id).strip()
    return MODEL_SLUGS.get(key, key)


def load_adapter(
    model_id: str,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> ModelAdapter:
    """Load the model ``model_id`` names, in eval mode with its parameters frozen.

    ``dtype=None`` uses the adapter's :attr:`~ModelAdapter.default_dtype`.
    """
    adapter_class = adapter_class_for(model_id)
    adapter = adapter_class.load(resolve_model_id(model_id), device=device, dtype=dtype)
    return adapter.eval()
