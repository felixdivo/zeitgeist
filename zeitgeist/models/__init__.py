"""Model adapters: one interface over the time-series foundation models this repo probes.

``load_adapter("amazon/chronos-2", "cuda:0")`` is the entry point every stage uses; see
:mod:`zeitgeist.models.base` for what an adapter promises and :mod:`zeitgeist.models.registry`
for the id -> adapter mapping. Importing this package does not import any model library.
"""

from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS, EarlyStop, ModelAdapter
from zeitgeist.models.chronos2 import Chronos2Adapter, Chronos2SynthAdapter
from zeitgeist.models.chronos_bolt import ChronosBoltAdapter
from zeitgeist.models.flowstate import FlowStateAdapter
from zeitgeist.models.registry import (
    ADAPTER_BY_PREFIX,
    ADAPTER_CLASSES,
    DEFAULT_MODEL_ID,
    MODEL_SLUGS,
    adapter_class_for,
    load_adapter,
    resolve_model_id,
    slug_for,
)
from zeitgeist.models.t0 import T0Adapter
from zeitgeist.models.timesfm3 import TimesFM3Adapter
from zeitgeist.models.tirex import TiRexAdapter
from zeitgeist.models.tirex2 import TiRex2Adapter
from zeitgeist.models.toto2 import Toto2Adapter
from zeitgeist.models.ttm_r3 import TTMR3Adapter

__all__ = [
    "ADAPTER_BY_PREFIX",
    "ADAPTER_CLASSES",
    "DEFAULT_MODEL_ID",
    "DEFAULT_QUANTILE_LEVELS",
    "MODEL_SLUGS",
    "Chronos2Adapter",
    "Chronos2SynthAdapter",
    "ChronosBoltAdapter",
    "EarlyStop",
    "FlowStateAdapter",
    "ModelAdapter",
    "T0Adapter",
    "TTMR3Adapter",
    "TiRex2Adapter",
    "TiRexAdapter",
    "TimesFM3Adapter",
    "Toto2Adapter",
    "adapter_class_for",
    "load_adapter",
    "resolve_model_id",
    "slug_for",
]
