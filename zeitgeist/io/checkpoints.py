import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from sae_lens import SAE
from safetensors.torch import save_file

TRAINING_ONLY_ARCHITECTURES = {"batchtopk", "matryoshka_batchtopk", "tsae"}
# sae-lens writes an inference export's weights under this name (see save_inference_model).
SAE_WEIGHTS_FILENAME = "sae_weights.safetensors"

logger = logging.getLogger(__name__)


def load_inference_sae(path: Path, device: str) -> SAE:
    """Load an SAE checkpoint from disk using sae-lens."""
    return SAE.load_from_disk(str(path), device=device)


def infer_sae_dims(sae: SAE) -> tuple[int, int]:
    """``(d_in, d_sae)`` of an SAE -- sae-lens 6 keeps both on ``sae.cfg`` and nowhere else."""
    return int(sae.cfg.d_in), int(sae.cfg.d_sae)


def load_sae_cfg_json(sae_path: Path) -> dict:
    """Load cfg.json from an SAE checkpoint directory."""
    cfg_json_path = Path(sae_path) / "cfg.json"
    if not cfg_json_path.exists():
        raise FileNotFoundError(f"Missing SAE config: {cfg_json_path}")
    with open(cfg_json_path) as f:
        return json.load(f)


def assert_inference_checkpoint(cfg_dict: dict) -> None:
    """Ensure checkpoint is an inference-export-compatible SAE."""
    sae_architecture = cfg_dict.get("architecture")
    if sae_architecture in TRAINING_ONLY_ARCHITECTURES:
        raise RuntimeError(
            "This checkpoint is training-only; point `sae_path` to an inference export (`.../inference`)."
        )


@dataclass(frozen=True)
class SaeProvenance:
    """What an SAE checkpoint was trained on, recorded in its ``cfg.json`` metadata.

    ``activation_key`` and ``model_name`` are required; the training-data fields are optional
    because checkpoints predating them exist on disk and must stay loadable and comparable
    along every other axis.
    """

    activation_key: str  # e.g. "encoder_block_9"
    model_name: str  # e.g. "amazon/chronos-2"
    training_data: str | None = None  # e.g. "kernel_synth_1m+tsmixup_10m", weights excluded
    training_sources: str | None = None  # the full source list as JSON, weights included
    total_training_steps: int | None = None  # the count actually trained


def read_sae_provenance(cfg_dict: dict) -> SaeProvenance:
    """Read what an SAE ``cfg.json`` dict records about how the SAE was trained.

    The checkpoint is the single source of truth for which block/model it belongs to;
    raises if the block/model provenance was never stamped (e.g. a checkpoint trained before
    provenance was recorded).
    """
    metadata = cfg_dict.get("metadata") or {}
    activation_key = metadata.get("hook_name")
    model_name = metadata.get("model_name")
    if not activation_key or not model_name:
        raise ValueError(
            "SAE checkpoint has no recorded provenance (metadata.hook_name/model_name); retrain to record it."
        )
    steps = metadata.get("total_training_steps")
    return SaeProvenance(
        activation_key=activation_key,
        model_name=model_name,
        training_data=metadata.get("training_data") or None,
        training_sources=metadata.get("training_sources") or None,
        total_training_steps=int(steps) if steps else None,
    )


def block_id_from_activation_key(activation_key: str) -> int:
    """Parse the numeric block id from an activation key, e.g. ``encoder_block_9`` -> ``9``."""
    match = re.search(r"block[_-](\d+)", activation_key)
    if match is None:
        raise ValueError(f"No block id in activation_key={activation_key!r} (expected a token like 'block_9').")
    return int(match.group(1))


def patch_size_for_sae(sae_path: Path) -> int:
    """The patch size of the model an SAE reads, for a ``--patch-size`` left unset.

    A patch is only a patch on the model's own grid -- token ``k`` covers samples
    ``[k * patch_size, (k + 1) * patch_size)`` -- so slicing 16-sample windows out of a patch-32
    model's corpus would cluster the wrong halves of the wrong patches. The adapter *class* knows
    the size, so this costs no model load. The checkpoint's ``cfg.json`` is the source of truth,
    the analysis file's ``model_name`` root attr is the fallback for an analysis directory whose
    checkpoint has moved, and only if neither says anything does this keep the historical default
    (every corpus dumped before multi-model support is Chronos-2, which patches at 16).

    Shared by ``features measure-geometricity`` (and so ``features analyze``) and ``compare
    cluster-sweep``, which must extract the same patches -- the sweep varies how patches are
    *grouped*, never which ones exist.
    """
    # Deferred: zeitgeist.clustering.patches imports zeitgeist.io, and the model registry is only
    # needed here.
    from zeitgeist.clustering.patches import DEFAULT_PATCH_SIZE
    from zeitgeist.io.feature_analysis import read_root_provenance
    from zeitgeist.models import adapter_class_for

    sae_path = Path(sae_path)
    from_cfg = read_sae_provenance(load_sae_cfg_json(sae_path)).model_name if (sae_path / "cfg.json").exists() else None
    from_analysis = str(read_root_provenance(sae_path).get("model_name") or "") or None
    for source, model_name in (("the SAE's cfg.json", from_cfg), ("the analysis file's root attrs", from_analysis)):
        if model_name:
            patch_size = adapter_class_for(model_name).patch_size
            logger.info("Patch size %d, from %s (%s)", patch_size, source, model_name)
            return patch_size
    logger.warning(
        "Neither the checkpoint nor the analysis file records a model; assuming patch size %d. "
        "Pass --patch-size if this SAE reads a model that patches differently.",
        DEFAULT_PATCH_SIZE,
    )
    return DEFAULT_PATCH_SIZE


def _load_validated(sae_path: Path, device: str) -> tuple[SAE, SaeProvenance, dict]:
    """``cfg.json`` checked (an inference export, with provenance) before the weights load, eval mode."""
    cfg_dict = load_sae_cfg_json(sae_path)
    assert_inference_checkpoint(cfg_dict)
    provenance = read_sae_provenance(cfg_dict)  # fail before loading weights if none was recorded
    sae = load_inference_sae(sae_path, device=device)
    sae.eval()
    return sae, provenance, cfg_dict


def load_sae_with_provenance(sae_path: Path, device: str) -> tuple[SAE, SaeProvenance]:
    """Load + validate an inference SAE (eval mode) together with what it was trained on.

    The one call for a stage that needs the SAE *and* its block/model: ``cfg.json`` is read once,
    checked to be an inference export carrying provenance, and only then are the weights loaded.
    ``d_in``/``d_sae`` are :func:`infer_sae_dims` of the returned SAE.
    """
    sae, provenance, _ = _load_validated(Path(sae_path), device)
    return sae, provenance


def load_sae_for_inference(sae_path: Path, device: str) -> tuple[SAE, int, int, dict]:
    """Like :func:`load_sae_with_provenance`, but returns ``(sae, d_in, d_sae, cfg_dict)``."""
    sae, _, cfg_dict = _load_validated(Path(sae_path), device)
    return sae, *infer_sae_dims(sae), cfg_dict


def save_sae_artifacts_with_inference_export(
    sae,
    path: Path,
    sparsity: torch.Tensor | None = None,
) -> Path:
    """Save train + inference SAE artifacts and optional sparsity tensor."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    sae.save_model(str(path))
    inference_path = path / "inference"
    sae.save_inference_model(str(inference_path))

    if sparsity is not None:
        save_file({"sparsity": sparsity}, str(path / "sparsity.safetensors"))
        save_file({"sparsity": sparsity}, str(inference_path / "sparsity.safetensors"))

    return inference_path


def load_training_cfg(sae_path: Path, default: dict | None = None) -> dict:
    """The TRAINING ``cfg.json`` one directory above the inference export ``sae_path``.

    sae-lens rewrites the inference export's own ``cfg.json`` (``architecture`` always
    ``"jumprelu"``, no ``k``/``matryoshka_widths``/T-SAE knobs), so ``<run>/final/cfg.json`` is the
    only place those survive. Raises ``FileNotFoundError`` when there is none, unless ``default`` is
    given, in which case a copy of it is returned instead.
    """
    try:
        return load_sae_cfg_json(Path(sae_path).parent)
    except FileNotFoundError:
        if default is None:
            raise
        return dict(default)
