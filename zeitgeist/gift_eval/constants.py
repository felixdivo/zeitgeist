"""GIFT-Eval dataset name lists, the pretty-name map, and per-dataset metadata.

Copied verbatim from the upstream ``SalesforceAIResearch/gift-eval`` model notebooks
(the commented-out full ``short_datasets`` / ``med_long_datasets`` strings). These plus
the term rules define the 97 leaderboard configs.
"""

import json
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

SHORT_DATASETS = (
    "m4_yearly m4_quarterly m4_monthly m4_weekly m4_daily m4_hourly "
    "electricity/15T electricity/H electricity/D electricity/W "
    "solar/10T solar/H solar/D solar/W hospital covid_deaths "
    "us_births/D us_births/M us_births/W saugeenday/D saugeenday/M saugeenday/W "
    "temperature_rain_with_missing kdd_cup_2018_with_missing/H kdd_cup_2018_with_missing/D "
    "car_parts_with_missing restaurant hierarchical_sales/D hierarchical_sales/W "
    "LOOP_SEATTLE/5T LOOP_SEATTLE/H LOOP_SEATTLE/D SZ_TAXI/15T SZ_TAXI/H M_DENSE/H M_DENSE/D "
    "ett1/15T ett1/H ett1/D ett1/W ett2/15T ett2/H ett2/D ett2/W "
    "jena_weather/10T jena_weather/H jena_weather/D "
    "bitbrains_fast_storage/5T bitbrains_fast_storage/H bitbrains_rnd/5T bitbrains_rnd/H "
    "bizitobs_application bizitobs_service bizitobs_l2c/5T bizitobs_l2c/H"
)

MED_LONG_DATASETS = (
    "electricity/15T electricity/H solar/10T solar/H kdd_cup_2018_with_missing/H "
    "LOOP_SEATTLE/5T LOOP_SEATTLE/H SZ_TAXI/15T M_DENSE/H ett1/15T ett1/H ett2/15T ett2/H "
    "jena_weather/10T jena_weather/H bitbrains_fast_storage/5T bitbrains_rnd/5T "
    "bizitobs_application bizitobs_service bizitobs_l2c/5T bizitobs_l2c/H"
)

ALL_DATASETS = sorted(set(SHORT_DATASETS.split()) | set(MED_LONG_DATASETS.split()))

MED_LONG_DATASET_SET = set(MED_LONG_DATASETS.split())

# Curated 15-config default for `--datasets default`: the full 55-config ALL_DATASETS sweep
# is a 1.6 GB download and ~250k forecast instances, expensive enough that nobody actually ran
# it -- the real /gift_eval artifact in the wild has just 3 rows from an explicit
# `--datasets hospital,covid_deaths,m4_hourly`. This set instead deliberately spans dataset
# scale while staying cheap: ~32.4K instances, ~4 min on an idle GPU.
#
# Every entry is verified univariate AND covariate-free, so all 15 stay `comparable` under the
# default `include_noncomparable=False` and actually produce a row. That second half matters:
# `M_DENSE/D` looks like a fine small Transport config and is univariate, but carries
# `past_feat_dynamic_real` covariates, so `_evaluate_config` drops it and the "15" would
# quietly have been 14. Check both before adding anything here.
#
# Sizes measured via `zeitgeist.gift_eval.data.Dataset(name, term=Term.SHORT)` --
# `len(hf_dataset) * target_dim`, `sum_series_length`, `windows`; domains from
# `dataset_properties.json`. The `tier` column is exactly what `runner._scale_bucket` derives
# from `total obs` (< 100 K small, < 5 M medium, else large) and what lands in `/gift_eval`'s
# `scale` column, so this table and the report's table cannot drift apart. That gives
# 6 small / 6 medium / 3 large -- deliberately thin at the top, since instance count (and so
# GPU time) climbs with scale -- across six domains.
#
# | tier   | config                        | series | total obs | instances | domain      |
# |--------|-------------------------------|--------|-----------|-----------|-------------|
# | small  | us_births/D                   |      1 |     7.3 K |        20 | Healthcare  |
# | small  | saugeenday/D                  |      1 |    23.7 K |        20 | Nature      |
# | small  | solar/W                       |    137 |     7.1 K |       137 | Energy      |
# | small  | hierarchical_sales/W          |    118 |    30.7 K |       472 | Sales       |
# | small  | covid_deaths                  |    266 |    56.4 K |       266 | Healthcare  |
# | small  | hospital                      |    767 |    64.4 K |       767 | Healthcare  |
# | medium | SZ_TAXI/H                     |    156 |   116.1 K |       312 | Transport   |
# | medium | kdd_cup_2018_with_missing/D   |    270 |   122.8 K |       540 | Nature      |
# | medium | car_parts_with_missing        |   2674 |   136.4 K |      2674 | Sales       |
# | medium | m4_hourly                     |    414 |   373.4 K |       414 | Econ/Fin    |
# | medium | solar/H                       |    137 |    1.20 M |      2603 | Energy      |
# | medium | LOOP_SEATTLE/H                |    323 |    2.83 M |      6137 | Transport   |
# | large  | m4_daily                      |   4227 |   10.02 M |      4227 | Econ/Fin    |
# | large  | LOOP_SEATTLE/5T               |    323 |   33.95 M |      6460 | Transport   |
# | large  | electricity/15T               |    370 |   51.89 M |      7400 | Energy      |
DEFAULT_DATASETS = (
    "us_births/D",
    "saugeenday/D",
    "solar/W",
    "hierarchical_sales/W",
    "covid_deaths",
    "hospital",
    "SZ_TAXI/H",
    "kdd_cup_2018_with_missing/D",
    "car_parts_with_missing",
    "m4_hourly",
    "solar/H",
    "LOOP_SEATTLE/H",
    "m4_daily",
    "LOOP_SEATTLE/5T",
    "electricity/15T",
)

_unknown_defaults = sorted(set(DEFAULT_DATASETS) - set(ALL_DATASETS))
assert not _unknown_defaults, f"DEFAULT_DATASETS contains name(s) not in ALL_DATASETS: {_unknown_defaults}"
assert len(DEFAULT_DATASETS) == len(set(DEFAULT_DATASETS)), "DEFAULT_DATASETS has duplicate entries"
del _unknown_defaults


# Upstream: raw dataset key -> the key used in ``dataset_properties.json`` and the
# published results CSV.
PRETTY_NAMES = {
    "saugeenday": "saugeen",
    "temperature_rain_with_missing": "temperature_rain",
    "kdd_cup_2018_with_missing": "kdd_cup_2018",
    "car_parts_with_missing": "car_parts",
}


@dataclass(frozen=True)
class DatasetProperties:
    domain: str
    frequency: str
    num_variates: int


@cache
def load_dataset_properties() -> dict[str, DatasetProperties]:
    """Load the vendored ``dataset_properties.json`` (keyed by pretty name)."""
    raw = json.loads(files("zeitgeist.gift_eval").joinpath("dataset_properties.json").read_text())
    return {k: DatasetProperties(**v) for k, v in raw.items()}


def dataset_key(name: str) -> str:
    """Pretty key for a GIFT-Eval dataset name, e.g. ``LOOP_SEATTLE/H`` -> ``loop_seattle``."""
    head = name.split("/", 1)[0].lower()
    return PRETTY_NAMES.get(head, head)


def official_config_name(name: str, term: str) -> str:
    """Reconstruct the upstream ``ds_config`` string used as the results-CSV row key.

    Mirrors the upstream notebook exactly: ``f"{ds_key}/{ds_freq}/{term}"`` where the
    frequency token comes from the dataset name when it carries one (``.../15T``), else
    from ``dataset_properties.json``.
    """
    if "/" in name:
        head, freq = name.split("/", 1)
        key = PRETTY_NAMES.get(head.lower(), head.lower())
    else:
        key = PRETTY_NAMES.get(name.lower(), name.lower())
        freq = load_dataset_properties()[key].frequency
    return f"{key}/{freq}/{term}"
