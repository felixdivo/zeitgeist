"""The pipeline's own stage, ``run_positional``: its skip guard and what a real run records.

The orchestration (which stage gets what, the gift-eval guard, stage timing) is driven through the
CLI in ``test_cli_features_analyze.py``.
"""

from pathlib import Path

import numpy as np
from conftest import firing_totals, save_index, series_hit

from zeitgeist.features.pipeline import run_positional
from zeitgeist.features.positional import CONCENTRATION_THRESHOLD, EDGE_FRACTION
from zeitgeist.io import load_positional_profiles, read_group_attrs, save_positional_results

D_SAE = 8


def test_positional_skips_when_group_present(tmp_sae: Path) -> None:
    feature_ids = np.arange(D_SAE, dtype=np.int64)
    save_positional_results(
        tmp_sae,
        feature_ids=feature_ids,
        profiles=np.zeros((D_SAE, 4)),
        columns={
            "mean_position": np.zeros(D_SAE),
            "concentration": np.zeros(D_SAE),
            "peak_bin": np.zeros(D_SAE, dtype=np.int64),
            "position_class": np.array([""] * D_SAE, dtype=object),
        },
        attrs={"n_bins": 4},
    )
    before_ids, before_profiles, before_n_bins = load_positional_profiles(tmp_sae)

    # No firing index exists; only the skip-guard keeps this from raising.
    assert run_positional(tmp_sae, force=False) is False

    after_ids, after_profiles, after_n_bins = load_positional_profiles(tmp_sae)

    # The guard actually skipped -- the written group is untouched, not merely non-crashing.
    np.testing.assert_array_equal(before_ids, after_ids)
    np.testing.assert_array_equal(before_profiles, after_profiles)
    assert before_n_bins == after_n_bins


def test_positional_real_run_persists_class_thresholds(tmp_sae: Path) -> None:
    """A real (non-skipped) run stamps /positional's class-threshold attrs, not just n_bins --
    the values `classify_position` actually used, so a change to either constant would show up
    here instead of silently drifting from what /positional records."""
    live_ids = [1, 3]
    n_tokens, target_examples = 8, 2
    pattern = np.array([1.0, 0.0] * (n_tokens // 2), dtype=np.float32)
    hits = {fid: [series_hit(100 + fid * 10 + s, pattern) for s in range(target_examples)] for fid in live_ids}
    save_index(tmp_sae, hits, firing_totals(D_SAE, live_ids), target_examples=target_examples, n_tokens=n_tokens)

    assert run_positional(tmp_sae, force=False) is True

    attrs = read_group_attrs(tmp_sae, "positional")

    assert attrs["concentration_threshold"] == CONCENTRATION_THRESHOLD
    assert attrs["edge_fraction"] == EDGE_FRACTION
