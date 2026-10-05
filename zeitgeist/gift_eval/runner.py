"""Drive GIFT-Eval configs through the SAE-spliced forecast pass and score the degradation.

For each ``(dataset, term)`` config we run the checkpoint's model (the one its SAE was trained
on) twice through the *same* pipeline -- once clean, once with the SAE ``encode -> decode``
reconstruction spliced into its block -- and measure the change in nCRPS
(``mean_weighted_sum_quantile_loss``, the GIFT-Eval leaderboard's "CRPS"). That **same-pipeline
delta is the headline number**: any fixed offset between our pipeline and the published
leaderboard run cancels out of it.

The published leaderboard numbers (Chronos-2's by default) are loaded purely as a
*reproduction cross-check* -- our own clean baseline is compared to them per config so operators
can see where our univariate, covariate-free forecast path tracks the leaderboard (most configs,
to ~1 %) and where it does not (strongly seasonal datasets, where the leaderboard predictor
likely feeds calendar features we do not). The check only means something for the model the
numbers were published for, so it is skipped when the checkpoint's model is another one.

Only univariate, covariate-free configs are evaluated by default; ``include_noncomparable``
adds multivariate/covariate configs (same-pipeline delta only -- no published cross-check).

:func:`run_degradation` is the whole run for one checkpoint (model + data setup, the sweep), shared
by ``features gift-eval-degradation`` -- which also saves it, :func:`run_and_save_degradation` --
and ``features analyze --with-gift-eval``, which folds the summary into ``/gift_eval`` instead.
"""

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
from gluonts.dataset.split import split

from zeitgeist.gift_eval.constants import (
    ALL_DATASETS,
    DEFAULT_DATASETS,
    MED_LONG_DATASET_SET,
    dataset_key,
    load_dataset_properties,
    official_config_name,
)
from zeitgeist.gift_eval.data import Dataset, Term
from zeitgeist.gift_eval.download import ensure_gift_eval_data
from zeitgeist.gift_eval.forecasting import (
    EvaluationModelSetup,
    evaluate_quantile_forecasts,
    generate_forecasts,
    setup_model,
)
from zeitgeist.gift_eval.leaderboard import DEFAULT_MODEL, OfficialResults, load_official_results
from zeitgeist.io.feature_analysis import utc_now_iso
from zeitgeist.paths import REPO_ROOT, git_revision

logger = logging.getLogger("gift_eval.runner")

#: Every forecast term; a run over all of them (and every dataset) is the full benchmark sweep.
ALL_TERMS = frozenset(term.value for term in Term)


@dataclass
class DegradationConfig:
    datasets: list[str]  # explicit names, or ["all"]
    terms: list[str]
    batch_size: int = 256
    max_windows: int | None = None
    limit_series: int | None = None
    limit_configs: int | None = None
    include_noncomparable: bool = False
    repro_check: bool = True
    repro_tol_pct: float = 5.0

    @property
    def is_smoke(self) -> bool:
        """True when a knob has restricted the eval below the real benchmark."""
        return self.max_windows is not None or self.limit_series is not None or self.limit_configs is not None

    def smoke_reasons(self) -> list[str]:
        reasons = []
        if self.max_windows is not None:
            reasons.append(f"--max-windows {self.max_windows}")
        if self.limit_series is not None:
            reasons.append(f"--limit-series {self.limit_series}")
        if self.limit_configs is not None:
            reasons.append(f"--limit-configs {self.limit_configs}")
        return reasons


@dataclass
class DegradationResults:
    per_config: pd.DataFrame
    aggregate: dict
    warnings: list[str] = field(default_factory=list)


def _resolve_names(names: list[str]) -> list[str]:
    if names == ["all"]:
        return list(ALL_DATASETS)
    if names == ["default"]:
        return list(DEFAULT_DATASETS)
    unknown = sorted(set(names) - set(ALL_DATASETS))
    if unknown:
        raise ValueError(
            f"Unknown GIFT-Eval dataset(s): {unknown}. Use 'default' (curated ~15-config subset), "
            f"'all' (full sweep), or names from: {ALL_DATASETS}"
        )
    return names


def _iter_configs(names: list[str], terms: list[str]):
    for name in names:
        for term in terms:
            if term in ("medium", "long") and name not in MED_LONG_DATASET_SET:
                continue
            yield name, term


def _effective_windows(ds: Dataset, max_windows: int | None) -> int:
    return ds.windows if max_windows is None else min(ds.windows, max_windows)


def _scale_bucket(total_obs: int) -> str:
    """Bucket a config's total observation count into a size tier.

    Defined for ANY GIFT-Eval dataset, not just :data:`~zeitgeist.gift_eval.constants.DEFAULT_DATASETS`
    -- this is a general "how big is this config" label surfaced in ``/gift_eval`` for every run.
    """
    if total_obs < 100_000:
        return "small"
    if total_obs < 5_000_000:
        return "medium"
    return "large"


def _make_test_data(ds: Dataset, max_windows: int | None, limit_series: int | None):
    """Rebuild ``ds.test_data`` honouring the smoke-test knobs.

    With both knobs unset this is byte-for-byte ``ds.test_data``. The split offset always
    uses the full ``ds.windows`` (as upstream) so ``--max-windows`` only trims how many
    of the rolling windows are actually scored.
    """
    data = ds.gluonts_dataset
    if limit_series is not None:
        data = list(islice(data, limit_series))
    _, template = split(data, offset=-ds.prediction_length * ds.windows)
    return template.generate_instances(
        prediction_length=ds.prediction_length,
        windows=_effective_windows(ds, max_windows),
        distance=ds.prediction_length,
    )


def _metric_row(forecasts, test_data, season_length: int) -> dict:
    """Aggregate nCRPS + MASE exactly like the upstream ``evaluate_model(axis=None, ...)``."""
    row = evaluate_quantile_forecasts(forecasts, test_data, seasonality=season_length).iloc[0]
    return {
        "crps": float(row["mean_weighted_sum_quantile_loss"]),
        "mase": float(row["MASE[0.5]"]),
    }


def _finite_positive(values: pd.Series) -> pd.Series:
    return values[np.isfinite(values) & (values > 0)]


def _geomean(ratio: pd.Series, warnings: list[str], label: str) -> float:
    clean = _finite_positive(ratio)
    dropped = len(ratio) - len(clean)
    if dropped:
        warnings.append(f"{label}: dropped {dropped} non-finite/non-positive ratio(s) from the geomean")
    if clean.empty:
        return float("nan")
    return float(np.exp(np.mean(np.log(clean))))


def _expected_comparable_configs(cfg: DegradationConfig, official: OfficialResults | None) -> int:
    """How many comparable configs the requested datasets x terms *should* yield.

    Comparability needs the data (multivariate/covariate check), so when we cannot tell
    without loading, fall back to "has a published row" as the proxy.
    """
    names = _resolve_names(cfg.datasets)
    count = 0
    for name, term in _iter_configs(names, cfg.terms):
        if official is not None and official.get(official_config_name(name, term)) is None:
            continue
        count += 1
    return count


def _aggregate(
    frame: pd.DataFrame, cfg: DegradationConfig, official: OfficialResults | None, warnings: list[str]
) -> dict:
    valid = frame[frame["valid"]]
    valid_comparable = int((valid["comparable"]).sum())
    expected = _expected_comparable_configs(cfg, official)
    full_sweep = cfg.datasets == ["all"] and set(cfg.terms) == ALL_TERMS and not cfg.is_smoke
    out: dict = {
        "headline_metric": "same_pipeline_crps_ratio (SAE nCRPS / clean nCRPS, identical pipeline)",
        "smoke_run": cfg.is_smoke,
        "smoke_reasons": cfg.smoke_reasons(),
        "requested_datasets": cfg.datasets,
        "requested_terms": cfg.terms,
        "full_comparable_sweep": bool(full_sweep and valid_comparable >= expected),
        "n_configs_evaluated": int(len(frame)),
        "n_configs_valid": int(len(valid)),
        "n_configs_invalid": int((~frame["valid"]).sum()),
        "comparable_coverage": f"{valid_comparable} of {expected} requested comparable configs",
        "partial_run": bool(valid_comparable < expected or not full_sweep),
    }
    for label, subset in (("comparable", valid[valid["comparable"]]), ("all_evaluated", valid)):
        if subset.empty:
            continue
        rel = subset["rel_delta_pct"]
        entry = {
            "n_configs": int(len(subset)),
            "n_configs_sae_worse": int((subset["delta_CRPS"] > 0).sum()),
            "mean_rel_delta_pct": float(rel.mean()),
            "median_rel_delta_pct": float(rel.median()),
            "max_rel_delta_pct": float(rel.max()),
            "geomean_crps_ratio": _geomean(subset["sae_CRPS"] / subset["baseline_CRPS"], warnings, f"{label} CRPS"),
            "geomean_mase_ratio": _geomean(subset["sae_MASE"] / subset["baseline_MASE"], warnings, f"{label} MASE"),
        }
        out[label] = entry

    checked = valid[valid["repro_rel_err_pct"].notna()]
    if not checked.empty:
        abs_err = checked["repro_rel_err_pct"].abs()
        published = "leaderboard" if official is None else official.model
        out["reproduction_cross_check"] = {
            "note": f"our clean baseline vs the published {published} nCRPS; not used for the degradation number",
            "n_checked": int(len(checked)),
            "n_reproduced_within_tol": int((abs_err <= cfg.repro_tol_pct).sum()),
            "tol_pct": cfg.repro_tol_pct,
            "median_abs_rel_err_pct": float(abs_err.median()),
            "max_abs_rel_err_pct": float(abs_err.max()),
            "worst_configs": checked.reindex(abs_err.sort_values(ascending=False).index)["config"].head(5).tolist(),
        }
    return out


def _evaluate_config(model_setup, name: str, term: str, cfg: DegradationConfig, official: OfficialResults | None):
    props = load_dataset_properties()
    prop = props[dataset_key(name)]

    probe = Dataset(name=name, term=term, to_univariate=False)
    to_univariate = probe.target_dim != 1
    ds = probe if not to_univariate else Dataset(name=name, term=term, to_univariate=True)

    has_covariates = ds.past_feat_dynamic_real_dim > 0
    comparable = (not to_univariate) and (not has_covariates)
    if not comparable and not cfg.include_noncomparable:
        # Say so. A silent return here is how a non-comparable name sits unnoticed in a curated
        # dataset list, turning a "15-config" run into a 14-row table nobody questions.
        logger.info(
            "%s / %s skipped: not comparable (multivariate=%s, covariates=%s); pass --include-noncomparable to keep it.",
            name,
            term,
            to_univariate,
            has_covariates,
        )
        return None

    config_name = official_config_name(name, term)
    windows = _effective_windows(ds, cfg.max_windows)
    test_data = _make_test_data(ds, cfg.max_windows, cfg.limit_series)
    n_instances = sum(1 for _ in test_data.input)
    n_series = len(ds.hf_dataset) * ds.target_dim
    total_obs = int(ds.sum_series_length)

    base_row: dict = {
        "dataset": name,
        "config": config_name,
        "term": term,
        "freq": ds.freq,
        "num_variates": prop.num_variates,
        "domain": prop.domain,
        "comparable": comparable,
        "univariate_path": to_univariate,
        "has_covariates": has_covariates,
        "windows": windows,
        "n_instances": n_instances,
        "n_series": n_series,
        "total_obs": total_obs,
        "scale": _scale_bucket(total_obs),
        "smoke": cfg.is_smoke,
        "valid": False,
        "baseline_CRPS": float("nan"),
        "sae_CRPS": float("nan"),
        "delta_CRPS": float("nan"),
        "rel_delta_pct": float("nan"),
        "baseline_MASE": float("nan"),
        "sae_MASE": float("nan"),
        "mase_rel_delta_pct": float("nan"),
        "published_CRPS": float("nan"),
        "repro_rel_err_pct": float("nan"),
        "note": "",
    }

    logger.info(
        "%s / %s  (variates=%d, univariate_path=%s, covariates=%s, comparable=%s, pred_len=%d, windows=%d, instances=%d)",
        name,
        term,
        prop.num_variates,
        to_univariate,
        has_covariates,
        comparable,
        ds.prediction_length,
        windows,
        n_instances,
    )

    if n_instances == 0:
        base_row["note"] = "no test instances (series too short for windows*pred_len); skipped"
        logger.warning("%s: %s", config_name, base_row["note"])
        return base_row

    base_fc, sae_fc = generate_forecasts(
        test_data,
        model_setup,
        prediction_length=ds.prediction_length,
        batch_size=cfg.batch_size,
    )
    base = _metric_row(base_fc, test_data, ds.season_length)
    sae = _metric_row(sae_fc, test_data, ds.season_length)

    if not (np.isfinite(base["crps"]) and np.isfinite(sae["crps"]) and base["crps"] > 0):
        base_row["note"] = f"non-finite or non-positive CRPS (baseline={base['crps']}, sae={sae['crps']}); excluded"
        logger.warning("%s: %s", config_name, base_row["note"])
        return base_row

    delta = sae["crps"] - base["crps"]
    base_row.update(
        valid=True,
        baseline_CRPS=base["crps"],
        sae_CRPS=sae["crps"],
        delta_CRPS=delta,
        rel_delta_pct=100.0 * delta / abs(base["crps"]),
        baseline_MASE=base["mase"],
        sae_MASE=sae["mase"],
        mase_rel_delta_pct=(100.0 * (sae["mase"] - base["mase"]) / abs(base["mase"]) if base["mase"] else float("nan")),
    )

    if comparable and official is not None and not cfg.is_smoke:
        published = official.get(config_name)
        if published is None:
            logger.warning("No published %s row for comparable config %s", official.model, config_name)
        else:
            base_row["published_CRPS"] = float(published["crps"])
            base_row["repro_rel_err_pct"] = 100.0 * (base["crps"] - float(published["crps"])) / float(published["crps"])
    return base_row


def published_for(official_model: str, model_name: str) -> bool:
    """Whether leaderboard results published as ``official_model`` describe the model ``model_name``.

    Leaderboard names are a model's own short name (``chronos-2``), checkpoint provenance its
    Hugging Face id (``amazon/chronos-2``), so the id's last path segment is compared, case-
    insensitively. A variant is a different model: ``autogluon/chronos-2-synth`` was trained on
    synthetic data only, and Chronos-2's published numbers say nothing about its clean baseline.
    """
    return model_name.rsplit("/", 1)[-1].lower() == official_model.lower()


def run_gift_eval_degradation(
    model_setup, cfg: DegradationConfig, official: OfficialResults | None
) -> DegradationResults:
    if cfg.is_smoke:
        logger.warning(
            "SMOKE RUN (%s): numbers are on a restricted slice, NOT the full benchmark, and the "
            "published-baseline cross-check is disabled. Do not report these as benchmark results.",
            ", ".join(cfg.smoke_reasons()),
        )
    if official is None:
        logger.warning("Reproduction cross-check disabled: no published results loaded.")
    elif not published_for(official.model, model_setup.model_name):
        logger.warning(
            "Reproduction cross-check skipped: the published numbers are %s's, but this checkpoint's model is %s.",
            official.model,
            model_setup.model_name,
        )
        official = None

    names = _resolve_names(cfg.datasets)
    rows: list[dict] = []
    n_evaluated = 0
    for name, term in _iter_configs(names, cfg.terms):
        row = _evaluate_config(model_setup, name, term, cfg, official)
        if row is None:
            continue
        rows.append(row)
        n_evaluated += 1
        if cfg.limit_configs is not None and n_evaluated >= cfg.limit_configs:
            break

    per_config = pd.DataFrame(rows)
    warnings: list[str] = []
    if per_config.empty:
        warnings.append("No configs evaluated -- check --datasets / --terms / --include-noncomparable.")
        return DegradationResults(per_config=per_config, aggregate={"error": warnings[-1]}, warnings=warnings)

    invalid = per_config[~per_config["valid"]]
    if not invalid.empty:
        warnings.append(f"{len(invalid)} config(s) produced no usable metric: {invalid['config'].tolist()}")

    if cfg.repro_check and official is not None and not cfg.is_smoke:
        checked = per_config[per_config["repro_rel_err_pct"].notna()]
        comparable_valid = per_config[per_config["valid"] & per_config["comparable"]]
        missing = sorted(set(comparable_valid["config"]) - set(checked["config"]))
        if missing:
            warnings.append(f"No published cross-check for {len(missing)} comparable config(s): {missing}")
        off = checked[checked["repro_rel_err_pct"].abs() > cfg.repro_tol_pct]
        if not off.empty:
            warnings.append(
                f"{len(off)} comparable config(s) diverge >{cfg.repro_tol_pct:g}% from the published "
                f"baseline (our clean nCRPS): "
                + ", ".join(f"{c}={e:+.1f}%" for c, e in zip(off["config"], off["repro_rel_err_pct"], strict=True))
                + ". The same-pipeline delta is unaffected; treat 'vs published' for these as indicative only."
            )

    expected = _expected_comparable_configs(cfg, official)
    valid_comparable = int((per_config["valid"] & per_config["comparable"]).sum())
    if valid_comparable < expected:
        warnings.append(
            f"PARTIAL: only {valid_comparable} of {expected} requested comparable configs produced a "
            "result -- aggregates cover only those."
        )
    if cfg.datasets == ["default"]:
        warnings.append(
            f"DEFAULT RUN: the curated {len(DEFAULT_DATASETS)}-config small/medium/large "
            f"scale-spanning default (--datasets=default --terms={cfg.terms}), not the full "
            "55-config GIFT-Eval benchmark sweep. Aggregates describe only this curated subset "
            "-- do not read them as a leaderboard score."
        )
    elif not (cfg.datasets == ["all"] and set(cfg.terms) == ALL_TERMS):
        warnings.append(
            f"SUBSET RUN: --datasets={cfg.datasets} --terms={cfg.terms}. Aggregates describe this "
            "subset, not the whole GIFT-Eval benchmark."
        )

    aggregate = _aggregate(per_config, cfg, official, warnings)
    for w in warnings:
        logger.warning(w)
    return DegradationResults(per_config=per_config, aggregate=aggregate, warnings=warnings)


# --- One checkpoint's run: setup, sweep, outputs ------------------------------------------------


def _split_list(value: str) -> list[str]:
    return [token for token in value.replace(",", " ").split() if token]


def parse_datasets(value: str) -> list[str]:
    """``'default'``, ``'all'`` (kept as the one-element sentinel lists) or a comma/space list of names."""
    value = value.strip()
    names = [value] if value in ("all", "default") else _split_list(value)
    if not names:
        raise ValueError("no GIFT-Eval datasets given")
    return names


def parse_terms(value: str) -> list[str]:
    """A comma/space subset of ``short medium long``."""
    terms = _split_list(value)
    unknown = sorted(set(terms) - ALL_TERMS)
    if unknown:
        raise ValueError(f"unknown term(s) {unknown}; choose from {sorted(ALL_TERMS)}")
    if not terms:
        raise ValueError("no GIFT-Eval terms given")
    return terms


@dataclass(frozen=True, kw_only=True)
class DegradationJob:
    """One checkpoint's degradation run: the sweep (``run``) plus where it runs and what it compares to.

    ``sae_device`` unset uses ``model_device``; ``gift_eval_path`` unset downloads into the HF
    cache (or uses ``$GIFT_EVAL``). The ``official_*`` fields say where the published numbers for
    the reproduction cross-check come from; they are not read when ``run.repro_check`` is off.
    """

    sae_path: Path
    run: DegradationConfig
    model_device: str
    sae_device: str | None = None
    gift_eval_path: Path | None = None
    official_model: str = DEFAULT_MODEL
    official_csv_path: Path | None = None
    official_csv_url: str | None = None
    refresh_official_csv: bool = False


def _resolve_gift_eval_dir(job: DegradationJob) -> Path:
    # "all" -> None so `ensure_gift_eval_data` fetches the whole suite unfiltered; any other
    # sentinel ("default") or explicit list is resolved to real dataset names first so the
    # download only fetches the subset actually needed.
    dataset_names = None if job.run.datasets == ["all"] else sorted(set(_resolve_names(job.run.datasets)))
    path = ensure_gift_eval_data(storage_path=job.gift_eval_path, dataset_names=dataset_names)
    if not path.is_dir():
        raise FileNotFoundError(f"GIFT-Eval data directory does not exist: {path}")
    os.environ["GIFT_EVAL"] = str(path)
    logger.info("GIFT_EVAL=%s", path)
    return path


def run_degradation(
    job: DegradationJob,
) -> tuple[EvaluationModelSetup, DegradationResults, OfficialResults | None]:
    """Set up the model + data, run the sweep, and return ``(model_setup, results, official)``.

    The SAE checkpoint is validated (an inference export carrying provenance) before any weights
    or data load.
    """
    model_setup = setup_model(sae_path=job.sae_path, model_device=job.model_device, sae_device=job.sae_device)
    logger.info(
        "SAE %s: block=%s model=%s (%d -> %d)",
        model_setup.sae_path,
        model_setup.activation_key,
        model_setup.model_name,
        model_setup.d_in,
        model_setup.d_sae,
    )
    _resolve_gift_eval_dir(job)

    official = None
    if job.run.repro_check:
        official = load_official_results(
            model=job.official_model,
            url=job.official_csv_url,
            local_path=job.official_csv_path,
            refresh=job.refresh_official_csv,
        )
        logger.info(
            "Published %s results: %d configs (source=%s)", official.model, len(official.frame), official.source
        )

    results = run_gift_eval_degradation(model_setup, job.run, official)
    return model_setup, results, official


def default_output_dir() -> Path:
    """``data/gift_eval/degradation/<UTC timestamp>``: a fresh directory per standalone run."""
    return REPO_ROOT / "data" / "gift_eval" / "degradation" / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def run_and_save_degradation(job: DegradationJob, output_dir: Path) -> None:
    """:func:`run_degradation`, then write ``per_config_degradation.csv`` + ``aggregate_summary.json``.

    What ``features gift-eval-degradation`` runs. Logs the per-config table, the aggregate and
    every warning to review before reporting, and flags a smoke run as not a benchmark number.
    """
    started = time.perf_counter()
    model_setup, results, official = run_degradation(job)
    elapsed_s = time.perf_counter() - started

    output_dir.mkdir(parents=True, exist_ok=True)
    results.per_config.to_csv(output_dir / "per_config_degradation.csv", index=False)
    if results.per_config.empty:
        logger.info("Per-config nCRPS degradation: (empty)")
    else:
        logger.info(
            "Per-config nCRPS degradation (positive rel_delta_pct = SAE worse)\n%s",
            results.per_config.to_markdown(index=False),
        )
    logger.info("Aggregate:\n%s", json.dumps(results.aggregate, indent=2, default=str))
    if results.warnings:
        logger.warning("=== REVIEW BEFORE REPORTING ===")
        for warning in results.warnings:
            logger.warning("• %s", warning)
    if job.run.is_smoke:
        logger.warning(
            "SMOKE RUN (%s): these are NOT benchmark numbers -- restricted slice, published "
            "cross-check disabled. Re-run without smoke knobs for a reportable result.",
            ", ".join(job.run.smoke_reasons()),
        )

    summary = {
        "elapsed_seconds": elapsed_s,
        "elapsed_human": f"{elapsed_s / 60:.1f} min",
        "timestamp": utc_now_iso(),
        "git_head": git_revision() or "unknown",
        "smoke_run": job.run.is_smoke,
        "sae": {
            "path": str(model_setup.sae_path),
            "activation_key": model_setup.activation_key,
            "model_name": model_setup.model_name,
            "d_in": model_setup.d_in,
            "d_sae": model_setup.d_sae,
        },
        "config": {**asdict(job.run), "model_device": job.model_device},
        "official_results_source": official.source if official is not None else None,
        "warnings": results.warnings,
        "aggregate": results.aggregate,
    }
    (output_dir / "aggregate_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    logger.info("Wrote outputs to %s", output_dir)
    logger.info("Total compute time: %.1f s (%.1f min)", elapsed_s, elapsed_s / 60)
