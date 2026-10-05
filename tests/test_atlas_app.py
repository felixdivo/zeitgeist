"""End-to-end Streamlit AppTest flows for the feature atlas app, against ``synthetic_analysis``.

Each test drives ``zeitgeist/atlas/app.py`` the way a browser would: it sets the same
``ZEITGEIST_ATLAS_GUI_CONFIG`` environment variable the CLI (``zeitgeist atlas``) sets, runs
the app with ``streamlit.testing.v1.AppTest``, interacts with widgets by key/label, and asserts on
rendered text and widget state -- not merely "no exception".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from atlas_data import (
    CONCEPT_BY_FEATURE,
    FACET_CLUSTER_PATCHES,
    FACET_GEOMETRICITY,
    FACET_SCOPE,
    LIVE_IDS,
    add_facets,
)
from streamlit.testing.v1 import AppTest

from zeitgeist.atlas.explorer import ANY, LOCAL_ANY, InteractiveAtlas
from zeitgeist.features.pipeline import run_positional
from zeitgeist.features.positional import POSITION_CLASSES
from zeitgeist.paths import REPO_ROOT

APP_PATH = REPO_ROOT / "zeitgeist" / "atlas" / "app.py"
SITE = "encoder_block_2"
FIRST, SECOND, THIRD = LIVE_IDS[:3]


def _token(feature_id: int) -> str:
    return f"{SITE}~{feature_id}"


# --------------------------------------------------------------------------- run helpers


def _settled(at: AppTest) -> AppTest:
    """Fail with the app's own exception messages if its last run raised; returns ``at``."""
    assert not at.exception, [str(exc) for exc in at.exception]
    return at


def _run(sae_path: Path, monkeypatch: pytest.MonkeyPatch, *, query: dict[str, str] | None = None) -> AppTest:
    monkeypatch.setenv("ZEITGEIST_ATLAS_GUI_CONFIG", json.dumps({"sae_path": str(sae_path), "seed": 0}))
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    for name, value in (query or {}).items():
        at.query_params[name] = value
    at.run()
    return _settled(at)


def _jump_to_feature(at: AppTest, feature_id: int) -> AppTest:
    at.selectbox(key="current_feature").set_value(_token(feature_id))
    at.run()
    return _settled(at)


def _select_rows(at: AppTest, rows: list[int]) -> AppTest:
    """Click table rows. AppTest cannot drive a dataframe selection, so this sets the widget's
    state the way the browser would report it."""
    (table,) = [frame for frame in at.dataframe if frame.key and frame.key.startswith("feature_table_")]
    at.session_state[table.key] = {"selection": {"rows": rows, "columns": [], "cells": []}}
    at.run()
    return _settled(at)


def _by_label(widgets: Any, label: str) -> Any:
    matches = [widget for widget in widgets if widget.label == label]
    assert len(matches) == 1, f"expected exactly one widget labeled {label!r}, found {len(matches)}"
    return matches[0]


def _metrics(at: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in at.metric}


def _feature_table(at: AppTest) -> Any:
    (table,) = [frame for frame in at.dataframe if frame.key and frame.key.startswith("feature_table_")]
    return table.value


# --------------------------------------------------------------------------- Page chrome


def test_page_has_a_title_no_view_switch_and_no_sidebar(
    synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    at = _run(synthetic_analysis, monkeypatch)
    assert [title.value for title in at.title] == ["Zeitgeist Atlas"]
    assert len(at.sidebar) == 0, "the page must not render any sidebar content"
    assert len(at.segmented_control) == 0, "the Explore/Compare switch is gone; the table selection decides"
    assert not at.expander, "no collapsed panels: filters are always visible, provenance lives in Help"


def test_provenance_is_only_in_the_help_tab(synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at = _run(synthetic_analysis, monkeypatch)
    help_tab = _by_label(at.tabs, "Help")
    assert any(sub.value == "Provenance" for sub in help_tab.subheader)
    assert any(str(synthetic_analysis) in str(frame.value.to_dict()) for frame in help_tab.dataframe)
    rows = dict(InteractiveAtlas(synthetic_analysis).provenance())
    assert rows["Model"] == "amazon/chronos-2"
    assert sum(str(synthetic_analysis) in str(frame.value.to_dict()) for frame in at.dataframe) == 1


# --------------------------------------------------------------------------- Table and filters


def test_table_ends_in_the_synthetic_shape_match_and_has_no_unlabeled_category(
    synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    at = _run(synthetic_analysis, monkeypatch)
    table = _feature_table(at)
    assert table.columns[-1] == "synthetic shape match"
    assert "Unlabeled" not in table.to_string()
    matched = table.dropna(subset=["synthetic shape match"])
    assert sorted(matched["feature ID"]) == sorted(CONCEPT_BY_FEATURE)
    assert not any(box.label in {"Feature source", "Known concept"} for box in at.selectbox)


def test_filter_bar_mirrors_the_report_browser(synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    add_facets(synthetic_analysis, feature_id=FIRST)
    at = _run(synthetic_analysis, monkeypatch)

    assert at.text_input(key="filter_query").label == "Search"
    assert at.selectbox(key="filter_geometricity").options == [ANY, FACET_GEOMETRICITY]
    assert at.selectbox(key="filter_scope").options == [ANY, LOCAL_ANY, FACET_SCOPE]
    assert not any(box.label == "Sort" for box in at.selectbox), "header clicks sort the table"
    assert at.selectbox(key="filter_frequency").value == "common + dense"
    # No Matryoshka/T-SAE partition and no input-max run in this fixture: those stay hidden.
    assert not any(box.label == "Latent group" for box in at.selectbox)
    assert not any(box.label == "has input-max" for box in at.checkbox)

    at.text_input(key="filter_query").set_value("weekly").run()  # the facet caption
    _settled(at)
    assert _feature_table(at)["feature ID"].tolist() == [FIRST]


def test_feature_search_survives_a_filter_change(synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Feature search keeps pointing at the feature the user picked even after the table's
    filters change underneath it (a new table identity with no selection)."""
    at = _jump_to_feature(_run(synthetic_analysis, monkeypatch), SECOND)
    at.text_input(key="filter_query").set_value(f"#{THIRD}").run()
    _settled(at)
    assert at.selectbox(key="current_feature").value == _token(SECOND)
    assert _metrics(at)["Feature ID"] == str(SECOND)


# --------------------------------------------------------------------------- Explore


def test_explore_shows_training_corpus_summary_and_examples(
    synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    at = _run(synthetic_analysis, monkeypatch)
    assert [tab.label for tab in at.tabs] == ["Summary", "Shape", "Help"]
    metrics = _metrics(at)
    assert metrics["Feature ID"] == str(FIRST)
    for label in ("Max activation", "Firing rate", "Frequency class"):
        assert metrics[label] != "—", label
    assert not any("AUROC" in label or "concept" in label.lower() for label in metrics)
    assert any(box.label == "Top-activation example" for box in at.selectbox)
    assert not any(radio.label == "Example set" for radio in at.radio)
    assert at.query_params["feature"] == [_token(FIRST)]


def test_selecting_one_row_explores_it(synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at = _select_rows(_run(synthetic_analysis, monkeypatch), [1])
    assert _metrics(at)["Feature ID"] == str(SECOND)
    assert at.selectbox(key="current_feature").value == _token(SECOND)


def test_facets_and_shape_tab_render(synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    add_facets(synthetic_analysis, feature_id=FIRST)
    at = _run(synthetic_analysis, monkeypatch)
    metrics = _metrics(at)
    assert metrics["Geometricity"] == FACET_GEOMETRICITY
    assert metrics["Locality scope"] == FACET_SCOPE
    assert any(f"{FACET_CLUSTER_PATCHES} patches in this cluster" in caption.value for caption in at.caption)


def test_summary_shows_position_affinity_and_its_profile(
    synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_positional(synthetic_analysis)
    at = _run(synthetic_analysis, monkeypatch)
    assert _metrics(at)["Position affinity"] in POSITION_CLASSES
    assert any(caption.value.startswith("Positional profile") for caption in at.caption)
    assert at.selectbox(key="filter_position").options[0] == ANY
    assert not any(m.label == "Spread" for m in at.metric)


def test_next_previous_step_the_same_selectbox_the_chart_reads(
    synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The buttons write the example selectbox's own key via `on_click`, so one click moves it."""
    at = _run(synthetic_analysis, monkeypatch)
    select_key = f"example_select_{_token(FIRST)}"
    before = at.selectbox(key=select_key).value
    at.button(key=f"next_{select_key}").click().run()
    _settled(at)
    after = at.selectbox(key=select_key)
    assert after.value == before + 1
    assert after.proto.set_value, "the example selectbox's new value was not pushed to the browser"


# --------------------------------------------------------------------------- Compare


def test_selecting_two_rows_compares_them(synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at = _select_rows(_run(synthetic_analysis, monkeypatch), [0, 2])
    assert [tab.label for tab in at.tabs] == ["Raw-time behavior", "Shapes"]
    assert any(sub.value == f"Feature {FIRST} vs feature {THIRD}" for sub in at.subheader)
    assert at.query_params["compare_a"] == [_token(FIRST)]
    assert "feature" not in at.query_params
    assert not any(tab.label == "Help" for tab in at.tabs)

    at = _select_rows(at, [2])  # back to one row: Explore that one
    assert _metrics(at)["Feature ID"] == str(THIRD)


def test_selecting_more_than_two_rows_compares_the_first_two(
    synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    at = _select_rows(_run(synthetic_analysis, monkeypatch), [0, 1, 2])
    assert any(sub.value == f"Feature {FIRST} vs feature {SECOND}" for sub in at.subheader)
    assert any("Only two features" in info.value for info in at.info)


def test_compare_deep_link_and_back_to_explore(synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    at = _run(synthetic_analysis, monkeypatch, query={"compare_a": _token(SECOND), "compare_b": _token(THIRD)})
    assert any(sub.value == f"Feature {SECOND} vs feature {THIRD}" for sub in at.subheader)
    at.toggle(key="compare_normalized").set_value(False).run()
    _settled(at)
    assert at.tabs[0].label == "Raw-time behavior"

    at.button(key="leave_compare").click().run()
    _settled(at)
    assert [tab.label for tab in at.tabs] == ["Summary", "Shape", "Help"]


def test_a_foreign_compare_link_falls_back_to_explore(
    synthetic_analysis: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    at = _run(synthetic_analysis, monkeypatch, query={"compare_a": "encoder_block_9~1", "compare_b": _token(THIRD)})
    assert [tab.label for tab in at.tabs] == ["Summary", "Shape", "Help"]
