"""Published GIFT-Eval Chronos-2 results: fetch, cache, and expose per-config lookups.

The Salesforce GIFT-Eval leaderboard numbers are committed per model in the
``SalesforceAIResearch/gift-eval`` repo under ``results/<model>/all_results.csv``. These
are loaded purely as a **reproduction cross-check** for our own clean baseline -- the
degradation number itself is a same-pipeline delta (see :mod:`zeitgeist.gift_eval.runner`).
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from zeitgeist.paths import REPO_ROOT

logger = logging.getLogger("gift_eval.leaderboard")

DEFAULT_MODEL = "chronos-2"
OFFICIAL_CSV_URL_TEMPLATE = (
    "https://raw.githubusercontent.com/SalesforceAIResearch/gift-eval/main/results/{model}/all_results.csv"
)
CACHE_DIR = REPO_ROOT / "data" / "gift_eval"

CRPS_COL = "eval_metrics/mean_weighted_sum_quantile_loss"
MASE_COL = "eval_metrics/MASE[0.5]"


@dataclass(frozen=True)
class OfficialResults:
    model: str
    source: str  # "download", "cache", or "local"
    frame: pd.DataFrame  # indexed by config name, columns: crps, mase, domain, num_variates

    def get(self, config: str) -> pd.Series | None:
        if config in self.frame.index:
            return self.frame.loc[config]
        return None


def _cache_path(model: str) -> Path:
    return CACHE_DIR / f"{model}_all_results.csv"


def _normalize(raw: pd.DataFrame, model: str) -> pd.DataFrame:
    missing = {CRPS_COL, MASE_COL, "dataset"} - set(raw.columns)
    if missing:
        raise ValueError(f"Published results for {model!r} missing expected columns: {sorted(missing)}")
    frame = raw.rename(columns={CRPS_COL: "crps", MASE_COL: "mase", "dataset": "config"})
    frame = frame[["config", "crps", "mase", "domain", "num_variates"]].copy()
    if frame["config"].duplicated().any():
        dups = frame.loc[frame["config"].duplicated(), "config"].tolist()
        raise ValueError(f"Published results for {model!r} have duplicate config rows: {dups}")
    return frame.set_index("config").sort_index()


def load_official_results(
    *,
    model: str = DEFAULT_MODEL,
    url: str | None = None,
    local_path: str | Path | None = None,
    refresh: bool = False,
) -> OfficialResults:
    """Load the published per-config results for ``model``.

    Resolution order: explicit ``local_path`` -> cached copy (unless ``refresh``) ->
    download from GitHub (and write the cache). A download failure falls back to any
    cached copy before raising.
    """
    if local_path is not None:
        return OfficialResults(model, "local", _normalize(pd.read_csv(local_path), model))

    cache = _cache_path(model)
    if cache.exists() and not refresh:
        return OfficialResults(model, "cache", _normalize(pd.read_csv(cache), model))

    csv_url = url or OFFICIAL_CSV_URL_TEMPLATE.format(model=model)
    try:
        raw = pd.read_csv(csv_url)
    except Exception as exc:  # network/parse errors all fall back the same way
        if cache.exists():
            logger.warning("Could not fetch %s (%s); using cached copy %s", csv_url, exc, cache)
            return OfficialResults(model, "cache", _normalize(pd.read_csv(cache), model))
        raise RuntimeError(
            f"Could not fetch official results from {csv_url} and no cache at {cache}. "
            f"Pass --official-csv-path or --skip-repro-check."
        ) from exc

    frame = _normalize(raw, model)  # validate before caching
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_csv(cache, index=False)
    logger.info("Cached official %s results (%d rows) at %s", model, len(raw), cache)
    return OfficialResults(model, "download", frame)
