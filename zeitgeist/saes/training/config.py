"""Shared config and argument parsing helpers for SAE training."""

from __future__ import annotations

import json
import math
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any

from sae_lens.saes.sae import SAEMetadata

from zeitgeist.data.sources import HDF5_SOURCES, SERIES_SOURCES, sources_label
from zeitgeist.models import DEFAULT_MODEL_ID, slug_for
from zeitgeist.paths import DEFAULT_SEED, REPO_ROOT, default_activation_corpus_path


def parse_hdf5_sources(raw_sources: str) -> list[dict[str, Any]]:
    """``--hdf5-sources``: a JSON list of ``{hdf5_path, hdf5_key[, weight]}``, validated and filled in."""
    return [spec.model_dump() for spec in HDF5_SOURCES.validate_json(raw_sources)]


def normalize_inference_devices(raw_devices: Any) -> list[str]:
    if raw_devices is None:
        return []
    if isinstance(raw_devices, str):
        if not raw_devices:
            return []
        try:
            raw_devices = json.loads(raw_devices)
        except json.JSONDecodeError as e:
            raise ValueError(f"inference_devices is not valid JSON: {e}") from e
    if not isinstance(raw_devices, list):
        raise TypeError("inference_devices must be a JSON list, list, or None")
    return [str(device) for device in raw_devices]


#: Tokens per training step; not a flag, so every run's step means the same amount of data.
TRAIN_BATCH_SIZE_TOKENS = 4096


def model_id_from_sources(hdf5_sources: list[dict[str, Any]]) -> str:
    """The model id an HDF5 activation corpus records, or the legacy Chronos-2 default.

    ``prepare-activations`` stamps ``model_id`` on every file it writes. Reading it back here is
    what keeps a checkpoint's recorded provenance honest without the caller having to repeat on
    the command line which model the corpus came from. Sources must agree.
    """
    import h5py

    found: set[str] = set()
    for source in hdf5_sources or []:
        path = Path(str(source["hdf5_path"]))
        if not path.exists():
            continue
        with h5py.File(path, "r") as file:
            recorded = file.attrs.get("model_id")
        if recorded:
            found.add(str(recorded))
    if len(found) > 1:
        raise ValueError(f"hdf5_sources come from different models {sorted(found)}; train one SAE per model.")
    # legacy: every corpus dumped before ``prepare-activations`` recorded a model holds Chronos-2;
    # retire after every corpus without a `model_id` attr (pre multi-model dumps) is re-dumped.
    return found.pop() if found else DEFAULT_MODEL_ID


def epochs_for_steps(training_tokens: int, training_steps: int) -> float:
    """Weight (epochs) a corpus of ``training_tokens`` needs to sustain ``training_steps``.

    The runner clamps the step count to ``weighted tokens // TRAIN_BATCH_SIZE_TOKENS``, so the
    weight is rounded *up* (to 2 decimals); never below one epoch. Derived per corpus because a
    fixed value cannot fit every model: the default mix holds ~88.9M training tokens for
    Chronos-2 but ~44M for the patch-32 models.
    """
    if training_tokens <= 0:
        raise ValueError(f"corpus has no training tokens ({training_tokens})")
    needed = training_steps * TRAIN_BATCH_SIZE_TOKENS / training_tokens
    return max(1.0, math.ceil(needed * 100) / 100)


def default_hdf5_source(model_id: str, block: str, training_steps: int) -> dict[str, Any]:
    """The one HDF5 source a run given no sources trains on.

    The ``DEFAULT_TRAINING_MIX`` corpus of ``model_id`` (Chronos-2 if empty) at ``block``, weighted
    with just enough epochs to sustain ``training_steps`` (:func:`epochs_for_steps`).
    """
    from zeitgeist.data.hdf5 import read_training_tokens  # deferred: the data stack is heavy

    corpus = default_activation_corpus_path(model_id or DEFAULT_MODEL_ID, block)
    if not corpus.exists():
        raise FileNotFoundError(
            f"Default training corpus {corpus} does not exist; dump it with "
            "`zeitgeist prepare-activations` or pass --hdf5-sources/--streaming-datasets."
        )
    weight = epochs_for_steps(read_training_tokens(corpus, block), training_steps)
    return {"hdf5_path": str(corpus), "hdf5_key": block, "weight": weight}


@dataclass(kw_only=True)
class TrainConfig:
    hdf5_sources: list[dict[str, Any]] = field(default_factory=list)
    streaming_sources: list[dict[str, Any]] = field(default_factory=list)
    block: str = ""
    # Which foundation model the activations come from. Empty means "ask the corpus": every
    # dump records its own model, and mislabelling a checkpoint here would send every later
    # stage (build-index, locality, input-max) to the wrong model.
    model_id: str = ""
    inference_batch_size: int = 128

    lr: float = 0.0001
    adam_beta1: float = 0.0
    adam_beta2: float = 0.999
    lr_scheduler_name: str = "constant"
    lr_warm_up_ratio: int = 20
    lr_decay_ratio: int = 5
    lr_end: float | None = None

    train_batch_size_tokens: int = TRAIN_BATCH_SIZE_TOKENS
    expansion_factor: int = 4
    k: int = 4
    total_training_steps: int = 100_000

    b_dec_init_method: str = "geometric_median"
    b_dec_init_tokens: int = 50_000

    architecture: str  # a zeitgeist.saes.training.REGISTRY key; the CLI's required subcommand
    aux_loss_coefficient: float = 1.0
    temporal_offset: int = 1

    checkpoint_dir: str = ""
    n_checkpoints: int = 1

    log_every_n_steps: int = 50
    wandb_project: str = "zeitgeist-sae"
    wandb_entity: str | None = None
    wandb_run_name: str | None = None
    wandb_group: str | None = None

    device: str = "cuda"
    #: Streaming inference devices, one worker each; empty runs the one worker on ``device``.
    inference_devices: list[str] = field(default_factory=list)
    #: Shorthand for a single entry of ``inference_devices`` (the CLI's --inference-device).
    inference_device: InitVar[str] = ""
    #: Precision for streaming capture. Empty means the adapter's own default: float16 for the
    #: Chronos encoders (their activations peak around 93, far inside float16's range), float32
    #: for the models whose forward builds float32 tensors internally. bfloat16 is emulated on
    #: V100s (sm_70) and lands slower than float32 there.
    inference_dtype: str = ""
    seed: int = DEFAULT_SEED
    resume_from_checkpoint: str | None = None

    def __post_init__(self, inference_device: str) -> None:
        if self.lr_end is None:
            self.lr_end = self.lr / 10
        if self.total_training_steps < 0:
            raise ValueError(
                f"total_training_steps must be >= 0 (0 = one weighted pass), got {self.total_training_steps}"
            )
        for name in ("lr_warm_up_ratio", "lr_decay_ratio"):
            ratio = getattr(self, name)
            if ratio <= 0:
                raise ValueError(f"{name} must be > 0, got {ratio}")
        has_hdf5_sources = len(self.hdf5_sources) > 0
        has_streaming_sources = len(self.streaming_sources) > 0
        if has_hdf5_sources == has_streaming_sources:
            raise ValueError("Specify exactly one of hdf5_sources or streaming_sources, not both or neither")
        if has_hdf5_sources:
            self.hdf5_sources = [spec.model_dump() for spec in HDF5_SOURCES.validate_python(self.hdf5_sources)]
        if has_streaming_sources:
            if not self.block:
                raise ValueError("block is required when streaming_sources is set")
            # Streaming has no corpus to read the model from, and a silent Chronos-2 default
            # would mislabel the checkpoint for every later stage.
            if not self.model_id:
                raise ValueError("model_id is required when streaming_sources is set")
            self.streaming_sources = [
                spec.model_dump() for spec in SERIES_SOURCES.validate_python(self.streaming_sources)
            ]
        self.inference_devices = normalize_inference_devices(self.inference_devices) or (
            [inference_device] if inference_device else []
        )
        if self.architecture == "tsae" and not self.hdf5_sources:
            raise ValueError(
                "architecture='tsae' requires hdf5_sources (temporal pairing needs within-series adjacency)"
            )
        if not self.model_id:
            self.model_id = model_id_from_sources(self.hdf5_sources)
        if not self.checkpoint_dir:
            primary_key = self.hdf5_sources[0]["hdf5_key"] if self.hdf5_sources else f"streaming_{self.block}"
            slug = slug_for(self.model_id)
            self.checkpoint_dir = str(
                REPO_ROOT / "checkpoints" / f"sae_{slug}_{primary_key}_{self.architecture}_{self.expansion_factor}x"
            )

    @property
    def lr_warm_up_steps(self) -> int:
        """Warmup length derived from the effective training-step budget."""
        return self.total_training_steps // self.lr_warm_up_ratio

    @property
    def lr_decay_steps(self) -> int:
        """Decay length derived from the effective training-step budget."""
        return self.total_training_steps // self.lr_decay_ratio


def resolve_hook_name(cfg: TrainConfig) -> str:
    """The activation key (encoder block) this SAE is trained on.

    Streaming runs carry it directly in ``cfg.block``; hdf5 runs read it from the sources,
    which must all target the same key (multi-source runs mix datasets, not blocks).
    """
    if cfg.streaming_sources:
        return cfg.block
    keys = {source["hdf5_key"] for source in cfg.hdf5_sources}
    if len(keys) != 1:
        raise ValueError(f"hdf5_sources span multiple activation keys {sorted(keys)}; cannot record provenance")
    return next(iter(keys))


def training_data_label(cfg: TrainConfig) -> str:
    """Which corpora this SAE saw, as a ``+``-joined label in the order they were declared.

    Deliberately **weight-independent**: a run that reaches its step budget by training five
    epochs of ``kernel_synth_1m`` (weight 5.0) saw the same *data* as a one-epoch run at weight
    1.0, so both must land on the same point of the ``data-mix`` comparison axis rather than
    splitting into two categories. The weights themselves are recorded separately, in
    ``training_sources``. Thin delegate onto :func:`zeitgeist.data.sources.sources_label`, the
    same formula the dump side stamps as ``probing_data``.
    """
    if cfg.streaming_sources:
        return sources_label(SERIES_SOURCES.validate_python(cfg.streaming_sources))
    return sources_label(HDF5_SOURCES.validate_python(cfg.hdf5_sources))


def common_sae_kwargs(cfg: TrainConfig, buffer: Any) -> dict[str, Any]:
    return {
        "d_in": buffer.d_in,
        "d_sae": buffer.d_in * cfg.expansion_factor,
        "dtype": "float32",
        "device": cfg.device,
        "apply_b_dec_to_input": True,
        "normalize_activations": "none",
        "k": float(cfg.k),
        "use_sparse_activations": True,
        "aux_loss_coefficient": cfg.aux_loss_coefficient,
        "metadata": SAEMetadata(
            hook_name=resolve_hook_name(cfg),
            model_name=cfg.model_id,
            training_data=training_data_label(cfg),
            training_sources=json.dumps(cfg.streaming_sources or cfg.hdf5_sources),
            # Resolved by `buffer_preflight` (0 -> one pass over the weighted data; more steps than
            # the data holds is refused) -- so this is the count trained.
            total_training_steps=cfg.total_training_steps,
        ),
    }
