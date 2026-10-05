"""Vendored GIFT-Eval loader + the SAE nCRPS-degradation runner.

See :mod:`zeitgeist.cli.features.gift_eval_degradation` for the ``gift-eval-degradation`` command.
"""

from zeitgeist.gift_eval.constants import ALL_DATASETS, MED_LONG_DATASETS, SHORT_DATASETS
from zeitgeist.gift_eval.data import Dataset, Term

__all__ = ["ALL_DATASETS", "MED_LONG_DATASETS", "SHORT_DATASETS", "Dataset", "Term"]
