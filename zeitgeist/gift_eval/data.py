# Copyright (c) 2023, Salesforce, Inc.
# SPDX-License-Identifier: Apache-2
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
"""Vendored GIFT-Eval dataset loader.

Ported near-verbatim from ``SalesforceAIResearch/gift-eval`` (``src/gift_eval/data.py``).
We vendor rather than depend on ``salesforce-gift-eval`` because that package pins
``gluonts~=0.15.1`` and ``datasets~=2.17.1``, incompatible with this repo. GIFT-Eval is a
frozen benchmark, so the port is stable. Local changes: the ``storage_path`` resolution accepts
an explicit path as well as the ``GIFT_EVAL`` env var; the stored frequency strings, written with
pandas' pre-2.2 aliases (``H``, ``5T``, ``10S``, ``A-DEC``), are respelled once on load
(:func:`modern_period_freq`) instead of the upstream mapping *to* those deprecated aliases, which
warns on every dataset under pandas 2.2+ and breaks under pandas 3; and ``season_length`` is a
property here rather than computed by each caller.

The class builds exactly the same gluonts ``test_data`` (rolling windows, split offsets,
univariate expansion) as the upstream leaderboard runs, so our metrics are comparable to
the published numbers.
"""

import math
import os
import re
from collections.abc import Iterable, Iterator
from enum import Enum
from functools import cached_property
from pathlib import Path

import datasets
import pandas as pd
import pyarrow.compute as pc
from gluonts.dataset import DataEntry
from gluonts.dataset.common import ProcessDataEntry
from gluonts.dataset.split import TestData, TrainingDataset, split
from gluonts.itertools import Map
from gluonts.time_feature import get_seasonality, norm_freq_str
from gluonts.transform import Transformation
from toolz import compose

TEST_SPLIT = 0.1
MAX_WINDOW = 20

# Keyed by pandas' (>= 2.2) *offset* unit, the base of :func:`freq_offset`'s name.
M4_PRED_LENGTH_MAP = {
    "YE": 6,
    "QE": 8,
    "ME": 18,
    "W": 13,
    "D": 14,
    "h": 48,
}

PRED_LENGTH_MAP = {
    "ME": 12,
    "W": 8,
    "D": 30,
    "h": 48,
    "min": 48,
    "s": 60,
}

#: Frequency units pandas 2.2 deprecated (or never accepts for a period), and their current
#: *period* spelling. A period, not an offset, because gluonts turns every ``start`` into a
#: ``pd.Period``, and pandas spells monthly/quarterly/yearly periods ``M``/``Q``/``Y`` -- only the
#: offsets became ``ME``/``QE``/``YE`` (see :func:`freq_offset` for those).
_PERIOD_UNITS = {
    "A": "Y",
    "YE": "Y",
    "QE": "Q",
    "ME": "M",
    "H": "h",
    "T": "min",
    "S": "s",
    "L": "ms",
    "U": "us",
    "N": "ns",
}
_FREQ = re.compile(r"(\d*)([A-Za-z]+)(-[A-Za-z]+)?")


class Term(Enum):
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"

    @property
    def multiplier(self) -> int:
        if self == Term.SHORT:
            return 1
        elif self == Term.MEDIUM:
            return 10
        elif self == Term.LONG:
            return 15
        raise ValueError(self)


def itemize_start(data_entry: DataEntry) -> DataEntry:
    data_entry["start"] = data_entry["start"].item()
    return data_entry


def modern_period_freq(freq: str) -> str:
    """``freq`` with its unit in pandas' current period spelling: ``5T`` → ``5min``, ``A-DEC`` → ``Y-DEC``.

    Multiplier and anchor are kept; an already-current string comes back unchanged.
    """
    match = _FREQ.fullmatch(freq)
    if match is None:
        raise ValueError(f"Not a pandas frequency string: {freq!r}")
    count, unit, anchor = match.groups()
    return f"{count}{_PERIOD_UNITS.get(unit, unit)}{anchor or ''}"


def freq_offset(period_freq: str) -> pd.DateOffset:
    """The offset a period frequency steps by -- ``M`` → ``MonthEnd``, ``5min`` → ``5 * Minute``.

    Read off a ``pd.Period`` because ``to_offset("M")`` still accepts the period spelling but warns
    that it is deprecated for an offset.
    """
    return pd.Period("2000-01-01", freq=period_freq).freq


class MultivariateToUnivariate(Transformation):
    def __init__(self, field):
        self.field = field

    def __call__(self, data_it: Iterable[DataEntry], is_train: bool = False) -> Iterator:
        for data_entry in data_it:
            item_id = data_entry["item_id"]
            val_ls = list(data_entry[self.field])
            for dim_id, val in enumerate(val_ls):
                univariate_entry = data_entry.copy()
                univariate_entry[self.field] = val
                univariate_entry["item_id"] = item_id + "_dim" + str(dim_id)
                yield univariate_entry


class Dataset:
    def __init__(
        self,
        name: str,
        term: Term | str = Term.SHORT,
        to_univariate: bool = False,
        storage_path: str | Path | None = None,
        storage_env_var: str = "GIFT_EVAL",
    ):
        if storage_path is None:
            env_value = os.getenv(storage_env_var)
            if not env_value:
                raise RuntimeError(f"GIFT-Eval storage path not set: pass storage_path or set ${storage_env_var}.")
            storage_path = env_value
        self.storage_path = Path(storage_path)
        self.hf_dataset = datasets.load_from_disk(str(self.storage_path / name)).with_format("numpy")
        process = ProcessDataEntry(
            self.freq,
            one_dim_target=self.target_dim == 1,
        )
        self.gluonts_dataset = Map(compose(process, itemize_start), self.hf_dataset)
        if to_univariate:
            self.gluonts_dataset = MultivariateToUnivariate("target").apply(self.gluonts_dataset)

        self.term = Term(term)
        self.name = name

    @cached_property
    def prediction_length(self) -> int:
        unit = norm_freq_str(freq_offset(self.freq).name)
        pred_len = M4_PRED_LENGTH_MAP[unit] if "m4" in self.name else PRED_LENGTH_MAP[unit]
        return self.term.multiplier * pred_len

    @cached_property
    def freq(self) -> str:
        """The dataset's frequency in pandas' current period spelling (see :func:`modern_period_freq`)."""
        return modern_period_freq(str(self.hf_dataset[0]["freq"]))

    @cached_property
    def season_length(self) -> int:
        """MASE's season length, as GIFT-Eval's ``evaluate_model`` derives it from the frequency."""
        return get_seasonality(freq_offset(self.freq).freqstr)

    @cached_property
    def target_dim(self) -> int:
        return target.shape[0] if len((target := self.hf_dataset[0]["target"]).shape) > 1 else 1

    @cached_property
    def past_feat_dynamic_real_dim(self) -> int:
        if "past_feat_dynamic_real" not in self.hf_dataset[0]:
            return 0
        past_feat_dynamic_real = self.hf_dataset[0]["past_feat_dynamic_real"]
        if len(past_feat_dynamic_real.shape) > 1:
            return past_feat_dynamic_real.shape[0]
        return 1

    @cached_property
    def windows(self) -> int:
        if "m4" in self.name:
            return 1
        w = math.ceil(TEST_SPLIT * self._min_series_length / self.prediction_length)
        return min(max(1, w), MAX_WINDOW)

    @cached_property
    def _min_series_length(self) -> int:
        if self.hf_dataset[0]["target"].ndim > 1:
            lengths = pc.list_value_length(pc.list_flatten(pc.list_slice(self.hf_dataset.data.column("target"), 0, 1)))
        else:
            lengths = pc.list_value_length(self.hf_dataset.data.column("target"))
        return min(lengths.to_numpy())

    @cached_property
    def sum_series_length(self) -> int:
        if self.hf_dataset[0]["target"].ndim > 1:
            lengths = pc.list_value_length(pc.list_flatten(self.hf_dataset.data.column("target")))
        else:
            lengths = pc.list_value_length(self.hf_dataset.data.column("target"))
        return sum(lengths.to_numpy())

    @property
    def training_dataset(self) -> TrainingDataset:
        training_dataset, _ = split(self.gluonts_dataset, offset=-self.prediction_length * (self.windows + 1))
        return training_dataset

    @property
    def validation_dataset(self) -> TrainingDataset:
        validation_dataset, _ = split(self.gluonts_dataset, offset=-self.prediction_length * self.windows)
        return validation_dataset

    @property
    def test_data(self) -> TestData:
        _, test_template = split(self.gluonts_dataset, offset=-self.prediction_length * self.windows)
        test_data = test_template.generate_instances(
            prediction_length=self.prediction_length,
            windows=self.windows,
            distance=self.prediction_length,
        )
        return test_data
