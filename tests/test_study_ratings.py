"""The caption study's SQLite store: validation, latest-row-wins and completion tracking."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from zeitgeist.study.ratings import LOW_SCORE, SUMMARY_TARGET, Rating, RatingError, RatingStore, default_database

SHA = "abc123"


@pytest.fixture
def store(tmp_path: Path) -> RatingStore:
    return RatingStore(tmp_path / "nested" / "ratings.sqlite")  # the parent directory is created


def _ratings(score: int = 4) -> list[Rating]:
    return [Rating("cluster 1", "a ramp", score), Rating(SUMMARY_TARGET, "ramps", 5, comment=" nice ")]


def test_default_database_lives_beside_the_checkpoint() -> None:
    assert default_database(Path("/ckpt/sae")) == Path("/ckpt/sae/study/ratings.sqlite")


@pytest.mark.parametrize("score", [0, 6, -1])
def test_an_out_of_range_score_is_rejected(score: int) -> None:
    with pytest.raises(RatingError, match="score must be one of"):
        Rating("cluster 1", "a ramp", score, alternative="a spike")


@pytest.mark.parametrize("alternative", ["", "   "])
def test_a_low_score_needs_an_alternative(alternative: str) -> None:
    with pytest.raises(RatingError, match="needs an alternative"):
        Rating("cluster 1", "a ramp", LOW_SCORE, alternative=alternative)
    Rating("cluster 1", "a ramp", LOW_SCORE + 1)  # a passing score needs none
    Rating("cluster 1", "a ramp", LOW_SCORE, alternative="a spike")


def test_submit_stores_stripped_rows_with_provenance(store: RatingStore) -> None:
    store.submit("alice", 7, _ratings(), sae_weights_sha256=SHA)
    latest = store.latest()
    assert latest["rater_id"].tolist() == ["alice", "alice"]
    assert latest["feature_id"].tolist() == [7, 7]
    assert latest["target"].tolist() == ["cluster 1", SUMMARY_TARGET]
    assert latest["caption_shown"].tolist() == ["a ramp", "ramps"]
    assert latest["comment"].tolist() == ["", "nice"]
    assert set(latest["sae_weights_sha256"]) == {SHA}
    assert latest["submitted_at_utc"].str.len().gt(0).all()


def test_a_blank_rater_or_an_empty_submission_is_rejected(store: RatingStore) -> None:
    with pytest.raises(RatingError, match="rater_id"):
        store.submit(" ", 7, _ratings(), sae_weights_sha256=SHA)
    with pytest.raises(RatingError, match="no ratings"):
        store.submit("alice", 7, [], sae_weights_sha256=SHA)
    assert store.latest().empty


def test_the_latest_row_wins_after_a_resubmit_but_history_is_kept(store: RatingStore) -> None:
    store.submit("alice", 7, _ratings(score=4), sae_weights_sha256=SHA)
    store.submit("alice", 7, _ratings(score=3), sae_weights_sha256=SHA)
    store.submit("bob", 7, _ratings(score=5), sae_weights_sha256=SHA)
    latest = store.latest().set_index(["rater_id", "target"])["score"]
    assert latest["alice", "cluster 1"] == 3
    assert latest["bob", "cluster 1"] == 5
    assert len(latest) == 4
    with closing(sqlite3.connect(store.path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM rating").fetchone() == (6,)


def test_completed_features_are_per_rater(store: RatingStore) -> None:
    store.submit("alice", 7, _ratings(), sae_weights_sha256=SHA)
    store.submit("alice", 9, _ratings(), sae_weights_sha256=SHA)
    store.submit("bob", 3, _ratings(), sae_weights_sha256=SHA)
    assert store.completed_features("alice") == {7, 9}
    assert store.completed_features("bob") == {3}
    assert store.completed_features("carol") == set()


def test_the_schema_itself_rejects_a_low_score_with_a_blank_alternative(store: RatingStore) -> None:
    insert = (
        "INSERT INTO rating (rater_id, feature_id, target, caption_shown, score, alternative, "
        "sae_weights_sha256, submitted_at_utc) VALUES ('alice', 1, 'summary', 'x', ?, ?, 's', 't')"
    )
    with closing(sqlite3.connect(store.path)) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(insert, (LOW_SCORE, "  "))
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(insert, (6, "fine"))
        connection.execute(insert, (LOW_SCORE, "a spike"))
        connection.execute(insert, (LOW_SCORE + 1, ""))
