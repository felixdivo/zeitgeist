"""Fetch the GIFT-Eval train/test data from the Hugging Face Hub on demand.

The benchmark data lives in the public dataset repo ``Salesforce/GiftEval`` (~1.6 GB for
the full suite; not the terabyte-scale ``GiftEvalPretrain``). It is **not** gated, so no
Hugging Face login is required. Downloads land in the standard HF cache
(``$HF_HOME``/``$HF_HOME/hub``), so they persist and are shared across runs.
"""

import logging
import os
from pathlib import Path

from huggingface_hub import snapshot_download

GIFT_EVAL_REPO_ID = "Salesforce/GiftEval"

logger = logging.getLogger("gift_eval.download")


def _top_level_dirs(dataset_names: list[str] | None) -> list[str] | None:
    if not dataset_names:
        return None
    return sorted({name.split("/", 1)[0] for name in dataset_names})


def ensure_gift_eval_data(
    *,
    storage_path: str | Path | None = None,
    dataset_names: list[str] | None = None,
) -> Path:
    """Ensure the GIFT-Eval data is present locally and return its root directory.

    ``storage_path`` — explicit target dir. When ``None``, the data is pulled into the HF
    cache via :func:`snapshot_download` and the snapshot dir is returned. Either way, the
    returned path is what should be exported as ``GIFT_EVAL`` for the loader.

    ``dataset_names`` — when given, only those datasets' sub-directories are fetched
    (handy for smoke runs); otherwise the whole suite is fetched.
    """
    tops = _top_level_dirs(dataset_names)
    allow_patterns = None
    if tops is not None:
        allow_patterns = [p for top in tops for p in (f"{top}/*", f"{top}/**")]

    if storage_path is not None:
        storage_path = Path(storage_path)
        storage_path.mkdir(parents=True, exist_ok=True)
        logger.info("Fetching GIFT-Eval data into %s", storage_path)
        snapshot_download(
            repo_id=GIFT_EVAL_REPO_ID,
            repo_type="dataset",
            local_dir=str(storage_path),
            allow_patterns=allow_patterns,
        )
        return storage_path

    logger.info(
        "Fetching GIFT-Eval data from %s into the HF cache (%s)",
        GIFT_EVAL_REPO_ID,
        os.getenv("HF_HOME", "~/.cache/huggingface"),
    )
    snapshot_dir = snapshot_download(
        repo_id=GIFT_EVAL_REPO_ID,
        repo_type="dataset",
        allow_patterns=allow_patterns,
    )
    return Path(snapshot_dir)
