from __future__ import annotations

from pathlib import Path
from typing import Any

import click
import pytest
from conftest import parse_cli

from zeitgeist.cli.study import rate
from zeitgeist.study import GUI_CONFIG_ENV
from zeitgeist.study.items import DEFAULT_N_FEATURES


def test_parser_requires_sae_path_and_rater_id_and_has_study_defaults() -> None:
    params = parse_cli(rate.cli, "--sae-path", "/ckpt/sae", "--rater-id", "alice")
    assert params.sae_path == Path("/ckpt/sae")
    assert (params.rater_id, params.n_features, params.seed) == ("alice", DEFAULT_N_FEATURES, 0)
    assert params.database is None
    assert (params.host, params.port, params.confirm_nonlocal) == ("127.0.0.1", 8501, False)

    with pytest.raises(click.UsageError):
        parse_cli(rate.cli, "--sae-path", "/ckpt/sae")
    with pytest.raises(click.UsageError):
        parse_cli(rate.cli, "--rater-id", "alice")
    with pytest.raises(click.UsageError):
        parse_cli(rate.cli, "--sae-path", "s", "--rater-id", "a", "--n-features", "0")


def test_a_blank_rater_id_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as caught:
        rate.main(["--sae-path", "sae", "--rater-id", "  "])
    assert caught.value.code == 2


def test_launch_passes_the_study_to_the_app_with_the_default_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launched: dict[str, Any] = {}
    monkeypatch.setattr(rate, "launch_streamlit", lambda app, **kwargs: launched.update(app=app, **kwargs))
    sae = tmp_path / "sae"
    rate.main(["--sae-path", str(sae), "--rater-id", " bob ", "--n-features", "5", "--seed", "3", "--port", "9100"])

    assert launched["app"].name == "app.py" and launched["app"].parent.name == "study"
    assert launched["config_env"] == GUI_CONFIG_ENV
    assert launched["config"] == {
        "sae_path": str(sae.resolve()),
        "rater_id": "bob",
        "n_features": 5,
        "seed": 3,
        "database": str(sae.resolve() / "study" / "ratings.sqlite"),
    }
    assert (launched["host"], launched["port"], launched["confirm_nonlocal"]) == ("127.0.0.1", 9100, False)


def test_an_explicit_database_overrides_the_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launched: dict[str, Any] = {}
    monkeypatch.setattr(rate, "launch_streamlit", lambda app, **kwargs: launched.update(kwargs))
    database = tmp_path / "elsewhere.sqlite"
    rate.main(["--sae-path", str(tmp_path), "--rater-id", "bob", "--database", str(database)])
    assert launched["config"]["database"] == str(database)
