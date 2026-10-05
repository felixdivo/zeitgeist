"""The scalar summaries derived from a feature's positional firing profile.

``positional_metrics`` reduces a firing-mass-vs-position profile to a mean position and a
concentration score; ``classify_position`` turns those two numbers into the "start"/"mid"/
"end"/"spread" label used in reports. Pinned against a delta profile and a uniform profile,
the two ends of the concentration scale.
"""

import numpy as np
import pytest

from zeitgeist.features.positional import classify_position, positional_metrics


@pytest.mark.parametrize(
    ("profile", "expected_mean", "expected_concentration", "expected_peak_bin"),
    [
        pytest.param(
            np.array([[0.0] * 9 + [1.0]]),
            0.95,  # center of last bin
            1.0,
            9,
            id="delta_profile_is_fully_concentrated",
        ),
        pytest.param(
            np.ones((1, 10)),
            0.5,
            0.0,
            0,
            id="uniform_profile_is_agnostic",
        ),
    ],
)
def test_positional_metrics(
    profile: np.ndarray, expected_mean: float, expected_concentration: float, expected_peak_bin: int
) -> None:
    mean_position, concentration, peak_bin = positional_metrics(profile)
    assert float(mean_position[0]) == pytest.approx(expected_mean, abs=1e-6)
    assert float(concentration[0]) == pytest.approx(expected_concentration, abs=1e-6)
    assert int(peak_bin[0]) == expected_peak_bin


def test_classify_position() -> None:
    mean = np.array([0.05, 0.5, 0.95, 0.95])
    conc = np.array([0.9, 0.9, 0.9, 0.05])
    cats = classify_position(mean, conc)
    assert list(cats) == ["start", "mid", "end", "spread"]
