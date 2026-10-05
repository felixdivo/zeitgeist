"""The vendored GIFT-Eval loader, on tiny on-disk datasets shaped like the benchmark's.

GIFT-Eval stores its frequencies with pandas' pre-2.2 aliases (``H``, ``5T``, ``10S``, ``A-DEC``);
loading one must neither warn about them nor change what upstream derives from them.
"""

import warnings
from pathlib import Path

import datasets
import numpy as np
import pytest

from zeitgeist.gift_eval.data import Dataset, modern_period_freq

#: (stored freq, dataset name, expected short-term prediction length, expected season length)
#: -- the prediction lengths and season lengths upstream GIFT-Eval derives for these frequencies.
CASES = [
    ("H", "hourly", 48, 24),
    ("5T", "five_minutely", 48, 288),
    ("10S", "ten_secondly", 60, 360),
    ("D", "daily", 30, 1),
    ("W-SUN", "weekly", 8, 1),
    ("M", "monthly", 12, 12),
    ("A-DEC", "m4_yearly", 6, 1),
    ("Q-DEC", "m4_quarterly", 8, 4),
    ("M", "m4_monthly", 18, 12),
]


def _write_dataset(root: Path, name: str, freq: str, length: int = 400) -> None:
    values = np.sin(np.arange(length, dtype=np.float32))
    values[5] = np.nan  # series may carry missing values
    datasets.Dataset.from_dict(
        {
            "item_id": ["a", "b"],
            "start": [np.datetime64("2020-01-01T00:00:00", "s")] * 2,
            "freq": [freq, freq],
            "target": [values.tolist(), (values * 2).tolist()],
        }
    ).save_to_disk(str(root / name))


@pytest.mark.parametrize(("stored", "name", "prediction_length", "season_length"), CASES)
def test_loads_without_deprecation_warnings_and_matches_upstream(
    tmp_path: Path, stored: str, name: str, prediction_length: int, season_length: int
) -> None:
    _write_dataset(tmp_path, name, stored)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        ds = Dataset(name=name, storage_path=tmp_path)
        assert ds.prediction_length == prediction_length
        assert ds.season_length == season_length
        instances = list(ds.test_data.input)
    assert len(instances) == 2 * ds.windows
    assert instances[0]["start"].freqstr == ds.freq


@pytest.mark.parametrize(
    ("stored", "modern"),
    [
        ("H", "h"),
        ("5T", "5min"),
        ("10S", "10s"),
        ("A-DEC", "Y-DEC"),
        ("YE-DEC", "Y-DEC"),
        ("ME", "M"),
        ("W-WED", "W-WED"),
    ],
)
def test_modern_period_freq(stored: str, modern: str) -> None:
    assert modern_period_freq(stored) == modern
