"""Streamlit AppTest flows for the caption-study rating page, against a captioned ``synthetic_analysis``.

Each test drives ``zeitgeist/study/app.py`` as ``zeitgeist study rate`` would: it sets the
``ZEITGEIST_STUDY_GUI_CONFIG`` environment variable, runs the page with
``streamlit.testing.v1.AppTest``, fills the radios and text inputs by key, and asserts on the
rendered messages and on the rows in the ratings database.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from atlas_data import add_captions
from streamlit.testing.v1 import AppTest

from zeitgeist.paths import REPO_ROOT
from zeitgeist.study.app import patch_grid_figure
from zeitgeist.study.items import FeatureItem, load_feature_item, rater_order, study_features
from zeitgeist.study.ratings import SUMMARY_TARGET, RatingStore

APP_PATH = REPO_ROOT / "zeitgeist" / "study" / "app.py"
RATER = "alice"
BUTTON = "Submit and next"


@pytest.fixture
def sae_path(synthetic_analysis: Path) -> Path:
    add_captions(synthetic_analysis)
    return synthetic_analysis


def _run(sae_path: Path, database: Path, monkeypatch: pytest.MonkeyPatch, *, n_features: int = 2) -> AppTest:
    config = {
        "sae_path": str(sae_path),
        "rater_id": RATER,
        "database": str(database),
        "n_features": n_features,
        "seed": 0,
    }
    monkeypatch.setenv("ZEITGEIST_STUDY_GUI_CONFIG", json.dumps(config))
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    return _settled(at)


def _settled(at: AppTest) -> AppTest:
    assert not at.exception, [str(exc) for exc in at.exception]
    return at


def _first_item(sae_path: Path, *, n_features: int = 2) -> FeatureItem:
    """The feature the page shows first: ``RATER``'s first pending feature of the study."""
    order = rater_order(study_features(sae_path, n=n_features, seed=0), RATER, seed=0)
    return load_feature_item(sae_path, order[0], seed=0)


def _targets(item: FeatureItem) -> list[str]:
    return [cluster.label for cluster in item.clusters] + [SUMMARY_TARGET]


def _score(at: AppTest, item: FeatureItem, target: str, score: int, alternative: str = "") -> None:
    at.radio(key=f"score_{item.feature_id}_{target}").set_value(score)
    if alternative:
        at.text_input(key=f"alt_{item.feature_id}_{target}").set_value(alternative)


def _submit(at: AppTest) -> AppTest:
    next(button for button in at.button if button.label == BUTTON).click().run()
    return _settled(at)


def test_the_page_shows_each_caption_with_its_patches_and_no_feature_identity(
    sae_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    at = _run(sae_path, tmp_path / "ratings.sqlite", monkeypatch)
    item = _first_item(sae_path)
    shown = " ".join(markdown.value for markdown in at.markdown)
    assert item.title in shown
    assert all(cluster.caption in shown for cluster in item.clusters)
    assert len(at.radio) == len(item.clusters) + 1  # one score per cluster, plus the summary
    assert f"feature {item.feature_id}" not in shown.lower()
    assert "0 of 2 features rated" in at.get("progress")[0].proto.text


def test_submitting_an_empty_form_shows_errors_and_writes_nothing(
    sae_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "ratings.sqlite"
    at = _submit(_run(sae_path, database, monkeypatch))
    assert len(at.error) == 1
    assert "Score the summary." in at.error[0].value and "Score cluster 1." in at.error[0].value
    assert RatingStore(database).latest().empty


def test_a_low_score_without_an_alternative_is_an_error(
    sae_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "ratings.sqlite"
    at = _run(sae_path, database, monkeypatch)
    item = _first_item(sae_path)
    for target in _targets(item):
        _score(at, item, target, 5)
    _score(at, item, SUMMARY_TARGET, 2)  # poor, but no better caption given
    at = _submit(at)
    assert "Give an alternative caption for the summary (scored 2)." in at.error[0].value
    assert RatingStore(database).latest().empty


def test_a_valid_submit_writes_every_caption_and_advances_to_the_next_feature(
    sae_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = tmp_path / "ratings.sqlite"
    at = _run(sae_path, database, monkeypatch)
    item = _first_item(sae_path)
    targets = _targets(item)
    _score(at, item, targets[0], 1, alternative="a sharp spike")
    for target in targets[1:]:
        _score(at, item, target, 4)
    at.text_input(key=f"comment_{item.feature_id}_{targets[0]}").set_value("clearly off")
    at = _submit(at)

    assert not at.error
    latest = RatingStore(database).latest().set_index("target")
    assert sorted(latest.index) == sorted(targets)
    assert latest.loc[targets[0], "score"] == 1
    assert latest.loc[targets[0], "alternative"] == "a sharp spike"
    assert latest.loc[targets[0], "comment"] == "clearly off"
    assert latest.loc[SUMMARY_TARGET, "caption_shown"] == item.title
    assert set(latest["rater_id"]) == {RATER} and set(latest["feature_id"]) == {item.feature_id}
    assert set(latest["sae_weights_sha256"]) != {""}

    # The page moved on: one feature is done, and the form now belongs to another feature.
    assert "1 of 2 features rated" in at.get("progress")[0].proto.text
    assert not any(radio.key.startswith(f"score_{item.feature_id}_") for radio in at.radio)
    assert at.radio and not at.success


def test_when_every_feature_is_rated_the_page_says_so(
    sae_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    at = _run(sae_path, tmp_path / "ratings.sqlite", monkeypatch, n_features=1)
    item = _first_item(sae_path, n_features=1)
    for target in _targets(item):
        _score(at, item, target, 5)
    at = _submit(at)
    assert any("Every feature of this study is rated" in success.value for success in at.success)
    assert not at.radio

    reopened = _run(sae_path, tmp_path / "ratings.sqlite", monkeypatch, n_features=1)  # a resumed session
    assert any("Every feature of this study is rated" in success.value for success in reopened.success)


def test_a_missing_configuration_shows_a_load_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ZEITGEIST_STUDY_GUI_CONFIG", raising=False)
    at = AppTest.from_file(str(APP_PATH), default_timeout=60).run()
    assert "could not be loaded" in at.error[0].value


def test_patch_grid_has_one_trace_per_patch_on_a_shared_axis() -> None:
    patches = np.linspace(-1, 1, 7 * 16).reshape(7, 16)
    figure = patch_grid_figure(patches)
    assert len(figure.data) == 7
    assert figure.layout.yaxis.range[0] < -1 and figure.layout.yaxis.range[1] > 1
