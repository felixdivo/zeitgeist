from __future__ import annotations

import json
from pathlib import Path

import click
import pytest
from conftest import parse_cli

from zeitgeist.cli.study import agreement
from zeitgeist.study.ratings import SUMMARY_TARGET, Rating, RatingStore, default_database


def test_parser_requires_sae_path_and_defaults_the_database() -> None:
    params = parse_cli(agreement.cli, "--sae-path", "/ckpt/sae")
    assert params.sae_path == Path("/ckpt/sae") and params.database is None
    with pytest.raises(click.UsageError):
        parse_cli(agreement.cli)


def test_prints_the_study_statistics_as_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    database = default_database(tmp_path)  # <SAE>/study/ratings.sqlite
    store = RatingStore(database)
    for rater, score in (("alice", 5), ("bob", 4)):
        store.submit(
            rater,
            1,
            [Rating("cluster 1", "a ramp", score), Rating(SUMMARY_TARGET, "ramps", score)],
            sae_weights_sha256="s",
        )

    agreement.main(["--sae-path", str(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    assert set(report) == {"all", "summary", "cluster"}
    assert report["all"]["ratings"] == 4 and report["all"]["raters"] == 2
    assert report["cluster"]["histogram"]["5"] == 1 and report["cluster"]["histogram"]["4"] == 1
    assert report["summary"]["items_with_multiple_raters"] == 1


def test_a_missing_database_is_a_usage_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        agreement.main(["--sae-path", str(tmp_path)])
    assert caught.value.code == 2
    assert "nobody has rated" in capsys.readouterr().err
    assert not default_database(tmp_path).exists()  # reporting does not create an empty database
