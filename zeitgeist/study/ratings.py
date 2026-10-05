"""The caption study's SQLite store: one append-only row per rating.

A rater rates each caption of a feature (the summary title and every cluster's phrase) from 1 to
5. A score of :data:`LOW_SCORE` or below must come with a better alternative caption: a low score
alone says a caption is wrong, the alternative says what it should have been. A feature's ratings
are written in one transaction, and re-rating a feature appends new rows — readers take the latest
row per ``(rater_id, feature_id, target)`` (:meth:`RatingStore.latest`), so nothing is ever lost.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from zeitgeist.io.feature_analysis import utc_now_iso

SCORES = (1, 2, 3, 4, 5)
LOW_SCORE = 2
SUMMARY_TARGET = "summary"

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS rating (
    rating_id INTEGER PRIMARY KEY AUTOINCREMENT,
    rater_id TEXT NOT NULL,
    feature_id INTEGER NOT NULL,
    target TEXT NOT NULL,
    caption_shown TEXT NOT NULL,
    score INTEGER NOT NULL CHECK (score BETWEEN 1 AND 5),
    alternative TEXT NOT NULL DEFAULT '',
    comment TEXT NOT NULL DEFAULT '',
    sae_weights_sha256 TEXT NOT NULL,
    submitted_at_utc TEXT NOT NULL,
    CHECK (score > {LOW_SCORE} OR length(trim(alternative)) > 0)
);
CREATE INDEX IF NOT EXISTS rating_by_rater ON rating (rater_id, feature_id);
"""


def default_database(sae_path: Path) -> Path:
    """Where a study of the SAE at ``sae_path`` keeps its ratings unless told otherwise."""
    return Path(sae_path) / "study" / "ratings.sqlite"


class RatingError(ValueError):
    """A rating the study cannot accept."""


@dataclass(frozen=True)
class Rating:
    """One rater's judgement of one caption.

    ``target`` is :data:`SUMMARY_TARGET` for the feature's summary title, else the cluster label.
    """

    target: str
    caption_shown: str
    score: int
    alternative: str = ""
    comment: str = ""

    def __post_init__(self) -> None:
        if self.score not in SCORES:
            raise RatingError(f"score must be one of {SCORES}, got {self.score!r}")
        if self.score <= LOW_SCORE and not self.alternative.strip():
            raise RatingError(f"a score of {LOW_SCORE} or lower needs an alternative caption ({self.target})")


class RatingStore:
    """The study database at ``path``, created on first use."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            with connection:  # commits on success, rolls back on error
                yield connection
        finally:
            connection.close()

    def submit(self, rater_id: str, feature_id: int, ratings: Sequence[Rating], *, sae_weights_sha256: str) -> None:
        """Write all of one feature's ratings at once, or none of them."""
        if not rater_id.strip():
            raise RatingError("rater_id is empty")
        if not ratings:
            raise RatingError("no ratings to submit")
        now = utc_now_iso()
        rows = [
            (
                rater_id,
                int(feature_id),
                r.target,
                r.caption_shown,
                r.score,
                r.alternative.strip(),
                r.comment.strip(),
                sae_weights_sha256,
                now,
            )
            for r in ratings
        ]
        with self._connect() as connection:
            connection.executemany(
                "INSERT INTO rating (rater_id, feature_id, target, caption_shown, score, alternative, comment, "
                "sae_weights_sha256, submitted_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def latest(self) -> pd.DataFrame:
        """The latest rating per ``(rater_id, feature_id, target)``, one row each."""
        with self._connect() as connection:
            return pd.read_sql_query(
                "SELECT * FROM rating WHERE rating_id IN "
                "(SELECT MAX(rating_id) FROM rating GROUP BY rater_id, feature_id, target) ORDER BY rating_id",
                connection,
            )

    def completed_features(self, rater_id: str) -> set[int]:
        """The features ``rater_id`` has already submitted."""
        with self._connect() as connection:
            rows = connection.execute("SELECT DISTINCT feature_id FROM rating WHERE rater_id = ?", (rater_id,))
            return {int(feature_id) for (feature_id,) in rows}
