"""Unit tests for the GIFT-Eval degradation plumbing (no GPU, no data download)."""

import pandas as pd
import pytest

from zeitgeist.gift_eval import runner
from zeitgeist.gift_eval.constants import (
    ALL_DATASETS,
    DEFAULT_DATASETS,
    MED_LONG_DATASETS,
    SHORT_DATASETS,
    dataset_key,
    load_dataset_properties,
    official_config_name,
)
from zeitgeist.gift_eval.leaderboard import OfficialResults
from zeitgeist.gift_eval.runner import (
    DegradationConfig,
    _aggregate,
    _geomean,
    _resolve_names,
    _scale_bucket,
    published_for,
    run_gift_eval_degradation,
)


@pytest.mark.parametrize(
    ("name", "term", "expected"),
    [
        ("m4_weekly", "short", "m4_weekly/W/short"),
        ("m4_yearly", "short", "m4_yearly/A/short"),
        ("bizitobs_l2c/H", "short", "bizitobs_l2c/H/short"),
        ("bizitobs_l2c/5T", "long", "bizitobs_l2c/5T/long"),
        ("bitbrains_fast_storage/5T", "long", "bitbrains_fast_storage/5T/long"),
        ("LOOP_SEATTLE/H", "medium", "loop_seattle/H/medium"),
        ("SZ_TAXI/15T", "short", "sz_taxi/15T/short"),
        ("M_DENSE/D", "short", "m_dense/D/short"),
        ("saugeenday/D", "short", "saugeen/D/short"),
        ("kdd_cup_2018_with_missing/H", "long", "kdd_cup_2018/H/long"),
        ("car_parts_with_missing", "short", "car_parts/M/short"),
        ("temperature_rain_with_missing", "short", "temperature_rain/D/short"),
        ("hospital", "short", "hospital/M/short"),
        ("covid_deaths", "short", "covid_deaths/D/short"),
        ("bizitobs_application", "short", "bizitobs_application/10S/short"),
    ],
)
def test_official_config_name(name, term, expected):
    assert official_config_name(name, term) == expected


def test_dataset_lists_consistent():
    assert set(MED_LONG_DATASETS.split()) <= set(SHORT_DATASETS.split())
    assert set(ALL_DATASETS) == set(SHORT_DATASETS.split())
    assert len(ALL_DATASETS) == len(set(ALL_DATASETS))


def test_default_datasets_curated_15():
    assert len(DEFAULT_DATASETS) == 15
    assert len(DEFAULT_DATASETS) == len(set(DEFAULT_DATASETS))
    for name in DEFAULT_DATASETS:
        assert name in ALL_DATASETS, name


def test_resolve_names_default_sentinel():
    resolved = _resolve_names(["default"])
    assert resolved == list(DEFAULT_DATASETS)
    assert len(resolved) == 15
    for name in resolved:
        assert name in ALL_DATASETS


def test_resolve_names_all_sentinel():
    assert _resolve_names(["all"]) == list(ALL_DATASETS)
    assert len(_resolve_names(["all"])) == 55


def test_resolve_names_unknown_raises():
    with pytest.raises(ValueError, match="Unknown GIFT-Eval dataset"):
        _resolve_names(["not_a_real_dataset"])


def test_resolve_names_explicit_passthrough():
    assert _resolve_names(["hospital", "covid_deaths"]) == ["hospital", "covid_deaths"]


@pytest.mark.parametrize(
    ("total_obs", "expected"),
    [
        (0, "small"),
        (99_999, "small"),
        (100_000, "medium"),
        (4_999_999, "medium"),
        (5_000_000, "large"),
        (51_900_000, "large"),
    ],
)
def test_scale_bucket_thresholds(total_obs, expected):
    assert _scale_bucket(total_obs) == expected


def test_every_dataset_has_properties():
    props = load_dataset_properties()
    for name in ALL_DATASETS:
        assert dataset_key(name) in props, name


@pytest.mark.parametrize(
    ("series", "expected", "warning_substrs"),
    [
        # ratios 2 and 4 -> geomean sqrt(8), nothing dropped.
        (pd.Series([2.0, 4.0]), 8**0.5, []),
        # NaN + non-positive ratios are dropped before the geomean.
        (pd.Series([2.0, float("nan"), -1.0, 0.0]), 2.0, ["dropped 3"]),
    ],
)
def test_geomean(series, expected, warning_substrs):
    warnings: list[str] = []
    assert _geomean(series, warnings, "x") == pytest.approx(expected)
    assert len(warnings) == len(warning_substrs)
    for warning, substr in zip(warnings, warning_substrs, strict=True):
        assert substr in warning


def _smoke_free_cfg(**kw) -> DegradationConfig:
    return DegradationConfig(datasets=["all"], terms=["short"], **kw)


def _frame(rows: list[dict]) -> pd.DataFrame:
    base = dict(
        comparable=True,
        valid=True,
        delta_CRPS=0.0,
        rel_delta_pct=0.0,
        baseline_CRPS=1.0,
        sae_CRPS=1.0,
        baseline_MASE=1.0,
        sae_MASE=1.0,
        mase_rel_delta_pct=0.0,
        repro_rel_err_pct=float("nan"),
    )
    return pd.DataFrame([{**base, **r} for r in rows])


def test_aggregate_headline_is_same_pipeline():
    frame = _frame(
        [
            dict(baseline_CRPS=1.0, sae_CRPS=1.1, delta_CRPS=0.1, rel_delta_pct=10.0),
            dict(baseline_CRPS=2.0, sae_CRPS=2.4, delta_CRPS=0.4, rel_delta_pct=20.0),
            dict(comparable=False, baseline_CRPS=4.0, sae_CRPS=4.0, delta_CRPS=0.0, rel_delta_pct=0.0),
        ]
    )
    agg = _aggregate(frame, _smoke_free_cfg(), None, [])
    assert agg["comparable"]["n_configs"] == 2
    assert agg["comparable"]["n_configs_sae_worse"] == 2
    assert agg["comparable"]["median_rel_delta_pct"] == pytest.approx(15.0)
    assert agg["comparable"]["geomean_crps_ratio"] == pytest.approx((1.1 * 1.2) ** 0.5)
    assert agg["all_evaluated"]["n_configs"] == 3
    assert agg["partial_run"] is True  # only 3 of 55


def test_aggregate_excludes_invalid():
    frame = _frame(
        [
            dict(rel_delta_pct=10.0, sae_CRPS=1.1),
            dict(valid=False, rel_delta_pct=float("nan"), baseline_CRPS=float("nan"), sae_CRPS=float("nan")),
        ]
    )
    agg = _aggregate(frame, _smoke_free_cfg(), None, [])
    assert agg["n_configs_valid"] == 1
    assert agg["n_configs_invalid"] == 1
    assert agg["comparable"]["n_configs"] == 1


def test_aggregate_reproduction_cross_check():
    frame = _frame(
        [
            dict(rel_delta_pct=5.0, sae_CRPS=1.05, repro_rel_err_pct=1.0),
            dict(rel_delta_pct=5.0, sae_CRPS=1.05, repro_rel_err_pct=12.0, config="x/H/short"),
        ]
    )
    agg = _aggregate(frame, _smoke_free_cfg(), None, [])
    cc = agg["reproduction_cross_check"]
    assert cc["n_checked"] == 2
    assert cc["n_reproduced_within_tol"] == 1
    assert cc["max_abs_rel_err_pct"] == pytest.approx(12.0)


def test_smoke_detection():
    assert not _smoke_free_cfg().is_smoke
    assert _smoke_free_cfg(limit_series=10).is_smoke
    assert _smoke_free_cfg(max_windows=2).smoke_reasons() == ["--max-windows 2"]


@pytest.mark.parametrize(
    ("model_name", "checked"),
    [("amazon/chronos-2", True), ("autogluon/chronos-2-synth", False), ("NX-AI/TiRex", False)],
)
def test_cross_check_only_runs_for_the_model_the_numbers_were_published_for(monkeypatch, model_name, checked):
    """Chronos-2's leaderboard numbers say nothing about another model's clean baseline."""
    handed = []
    monkeypatch.setattr(runner, "_evaluate_config", lambda setup, name, term, cfg, official: handed.append(official))
    official = OfficialResults("chronos-2", "local", pd.DataFrame())
    setup = type("Setup", (), {"model_name": model_name})()
    run_gift_eval_degradation(setup, DegradationConfig(datasets=["hospital"], terms=["short"]), official)
    assert handed == [official if checked else None]
    assert published_for("chronos-2", model_name) is checked


def test_dataset_and_term_lists_parse_and_unknown_terms_are_refused():
    assert runner.parse_datasets(" all ") == ["all"]
    assert runner.parse_datasets("default") == ["default"]
    assert runner.parse_datasets("hospital, m4_daily") == ["hospital", "m4_daily"]
    assert runner.parse_terms("short,long") == ["short", "long"]
    with pytest.raises(ValueError, match="bogus"):
        runner.parse_terms("short bogus")
    with pytest.raises(ValueError):
        runner.parse_terms(" ")
    with pytest.raises(ValueError):
        runner.parse_datasets(",")


def test_the_cli_refuses_an_unknown_term_as_a_usage_error():
    from zeitgeist.cli.features import gift_eval_degradation

    with pytest.raises(SystemExit) as caught:
        gift_eval_degradation.main(["--sae-path", "sae", "--terms", "bogus"])
    assert caught.value.code == 2


def test_the_cli_hands_its_flags_to_the_runner_as_one_job(tmp_path, monkeypatch):
    """The run config owns whether the cross-check happens, so the job must hand it through."""
    from zeitgeist.cli.features import gift_eval_degradation

    calls = []
    monkeypatch.setattr(gift_eval_degradation, "run_and_save_degradation", lambda job, out: calls.append((job, out)))
    argv = ["--sae-path", "sae", "--model-device", "cpu", "--terms", "short medium", "--skip-repro-check"]
    gift_eval_degradation.main([*argv, "--limit-series", "3", "--output-dir", str(tmp_path)])
    ((job, out),) = calls
    assert out == tmp_path
    assert job.model_device == "cpu"
    assert job.run == DegradationConfig(
        datasets=["default"], terms=["short", "medium"], limit_series=3, repro_check=False
    )
