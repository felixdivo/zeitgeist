import math
import warnings

import numpy as np
import pandas as pd

from zeitgeist.compare import radar
from zeitgeist.compare.radar import (
    _SLUG_ORDER,
    _radial_ticks,
    assign_layer_position,
    render_model_radar,
    render_model_radar_by_layer,
)
from zeitgeist.models.registry import adapter_class_for


def test_both_radar_layouts_render(tmp_path):
    frame = assign_layer_position(
        pd.DataFrame(
            {
                "model": ["amazon/chronos-2"] * 3 + ["google/timesfm-3.0-pytorch"] * 3 + ["NX-AI/TiRex-2"] * 3,
                "layer": [3.0, 7.0, 11.0, 3.0, 11.0, 19.0, 3.0, 7.0, 11.0],
            }
        )
    )
    rng = np.random.default_rng(0)
    for column in ("fraction_mono", "fraction_duo", "locality_hop0"):
        frame[column] = rng.uniform(0, 0.6, len(frame))
    frame.loc[0, "fraction_mono"] = math.nan
    for render, name in ((render_model_radar, "a.pdf"), (render_model_radar_by_layer, "b.pdf")):
        assert render(frame, tmp_path / name).stat().st_size > 0


def test_assign_layer_position_picks_default_blocks_and_drops_incomplete_models():
    frame = pd.DataFrame(
        {
            "model": ["amazon/chronos-2"] * 5 + ["google/timesfm-3.0-pytorch"] * 2 + ["ibm-research/flowstate"] * 3,
            # 1-based layers, i.e. 0-based blocks 0, 2, 6, 7, 10 / 2, 10 / 1, 3, 4.
            "layer": [1.0, 3.0, 7.0, 8.0, 11.0, 3.0, 11.0, 2.0, 4.0, 5.0],
        }
    )
    out = assign_layer_position(frame)
    assert list(out["slug"]) == ["chronos2"] * 3
    assert list(out["layer"]) == [3.0, 7.0, 11.0]
    assert list(out["layer_position"]) == ["early", "mid", "late"]


def test_radial_ticks_round_steps():
    np.testing.assert_allclose(_radial_ticks(0.442), [0.1, 0.2, 0.3, 0.4, 0.5])
    np.testing.assert_allclose(_radial_ticks(0.825), [0.2, 0.4, 0.6, 0.8, 1.0])
    np.testing.assert_allclose(_radial_ticks(0.307), [0.1, 0.2, 0.3, 0.4])
    ticks = _radial_ticks(0.05)
    assert len(ticks) >= 3 and math.isclose(ticks[-1], 0.05)


def _three_model_frame() -> pd.DataFrame:
    frame = assign_layer_position(
        pd.DataFrame(
            {
                "model": ["amazon/chronos-2"] * 3 + ["NX-AI/TiRex-2"] * 3 + ["google/timesfm-3.0-pytorch"] * 3,
                "layer": [3.0, 7.0, 11.0, 3.0, 7.0, 11.0, 3.0, 11.0, 19.0],
            }
        )
    )
    for column in ("fraction_mono", "fraction_duo", "locality_hop0"):
        frame[column] = np.linspace(0.1, 0.5, len(frame))
    return frame


def test_a_metric_no_checkpoint_measured_is_left_off_without_a_warning(tmp_path):
    """Regression: an all-NaN column warned in nanmax, then crashed in _radial_ticks(nan)."""
    frame = _three_model_frame()
    frame["locality_hop0"] = math.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for render, name in ((render_model_radar, "a.pdf"), (render_model_radar_by_layer, "b.pdf")):
            assert render(frame, tmp_path / name).stat().st_size > 0


def test_nothing_measured_writes_no_figure(tmp_path):
    frame = _three_model_frame()
    for column in ("fraction_mono", "fraction_duo", "locality_hop0"):
        frame[column] = math.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert render_model_radar(frame, tmp_path / "a.pdf") is None
        assert render_model_radar_by_layer(frame, tmp_path / "b.pdf") is None
    assert not list(tmp_path.iterdir())


def test_spokes_blocks_and_labels_come_from_the_adapter_registry():
    """The radar owns no model table: spoke order, labels and default blocks are the adapters' own.

    The expected values are the spelling the figure has always shown, so moving the tables onto
    the adapters changed no output.
    """
    expected = {
        "chronos2": ("Chronos-2", (2, 6, 10)),
        "chronos2_synth": ("Chronos-2 Synth", (2, 6, 10)),
        "chronos_bolt": ("Chronos-Bolt", (2, 6, 10)),
        "timesfm3": ("TimesFM 3", (2, 10, 18)),
        "toto2": ("Toto 2", (2, 24, 46)),
        "t0": ("T0", (1, 12, 22)),
        "tirex": ("TiRex", (2, 6, 10)),
        "tirex2": ("TiRex-2", (2, 6, 10)),
        "flowstate": ("FlowState", (1, 3, 4)),
        "ttm_r3": ("TTM R3", (0, 1, 2)),
    }
    assert list(_SLUG_ORDER) == list(expected)
    for slug, (display_name, blocks) in expected.items():
        adapter = adapter_class_for(slug)
        assert (adapter.display_name, adapter.default_blocks) == (display_name, blocks)


def test_write_model_radar_writes_the_csv_and_both_figures(tmp_path, monkeypatch):
    monkeypatch.setattr(radar, "baseline_frame", lambda root: _three_model_frame())
    frame, written = radar.write_model_radar(tmp_path, tmp_path / "out")
    assert (tmp_path / "out" / "metrics.csv").exists()
    assert [path.name for path in written] == ["model_radar.pdf", "model_radar_by_layer.pdf"]
    assert all(path.exists() for path in written)
    assert len(frame) == len(_three_model_frame())
