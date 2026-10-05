"""Streamlit caption-study page: rate each caption of one feature against its real patches.

Launched by ``zeitgeist study rate``, which passes the study through the
``ZEITGEIST_STUDY_GUI_CONFIG`` environment variable. One feature per page: every captioned shape
cluster's phrase next to a sample of its member patches, then the feature's summary caption. The
rater scores each from 1 to 5, a low score needs a better alternative, and "Submit" writes the
whole feature at once (:class:`~zeitgeist.study.ratings.RatingStore`). Nothing else about the
feature is shown — no ID, no properties — so a rating rests on the captions and patches alone.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from zeitgeist.io.feature_analysis import read_root_provenance
from zeitgeist.study import GUI_CONFIG_ENV
from zeitgeist.study.items import FeatureItem, StaleClustersError, load_feature_item, rater_order, study_features
from zeitgeist.study.ratings import LOW_SCORE, SCORES, SUMMARY_TARGET, Rating, RatingError, RatingStore

LOGGER = logging.getLogger("zeitgeist.study")
GRID_COLUMNS = 6
SCORE_LABELS = {1: "1 · wrong", 2: "2 · poor", 3: "3 · partly", 4: "4 · good", 5: "5 · exact"}

INSTRUCTIONS = f"""
Each page shows one feature of a sparse autoencoder through the input **patches** that make it
fire: 16-step windows of time series from the corpus the model was probed on, each with its
offset and scale removed so only its shape remains. The patches are grouped into shape clusters,
and each cluster carries a **caption** describing its shape. The feature as a whole carries a
**summary** caption.

For every caption, score how well it describes the patches shown with it:

- **5 · exact**: it describes what the patches have in common, and nothing they lack.
- **4 · good**: accurate, with a minor omission or imprecision.
- **3 · partly**: some of it holds, some does not.
- **2 · poor**: it misses or misstates the main shape.
- **1 · wrong**: it describes something else.

A score of {LOW_SCORE} or lower needs a better **alternative** caption: write what you would have
said instead. Judge the summary against all the clusters above it together.
"""


def _runtime_config() -> dict[str, Any]:
    raw = os.environ.get(GUI_CONFIG_ENV)
    if raw is None:
        raise RuntimeError("Server configuration is absent")
    value = json.loads(raw)
    required = {"sae_path", "rater_id", "database", "n_features", "seed"}
    if not isinstance(value, dict) or not required <= value.keys():
        raise RuntimeError("Server configuration is invalid")
    return value


@st.cache_data(show_spinner=False)
def _study_order(sae_path: str, n_features: int, seed: int, rater_id: str) -> list[int]:
    return rater_order(study_features(Path(sae_path), n=n_features, seed=seed), rater_id, seed=seed)


@st.cache_data(show_spinner="Loading patches…", max_entries=16)
def _item(sae_path: str, feature_id: int, seed: int) -> FeatureItem:
    return load_feature_item(Path(sae_path), feature_id, seed=seed)


@st.cache_data(show_spinner=False)
def _sae_weights_sha256(sae_path: str) -> str:
    return str(read_root_provenance(Path(sae_path)).get("sae_weights_sha256", ""))


def patch_grid_figure(patches: np.ndarray) -> go.Figure:
    """Small multiples of ``patches`` on one shared y-axis, so the captions' values can be read off."""
    rows = max(1, math.ceil(len(patches) / GRID_COLUMNS))
    figure = make_subplots(
        rows=rows,
        cols=GRID_COLUMNS,
        shared_xaxes=True,
        shared_yaxes=True,
        horizontal_spacing=0.01,
        vertical_spacing=0.04,
    )
    steps = np.arange(patches.shape[1])
    for index, patch in enumerate(patches):
        figure.add_trace(
            go.Scatter(x=steps, y=patch, mode="lines", line={"width": 1.6, "color": "#1f77b4"}, hoverinfo="skip"),
            row=index // GRID_COLUMNS + 1,
            col=index % GRID_COLUMNS + 1,
        )
    finite = patches[np.isfinite(patches)]
    pad = 0.1 * float(np.ptp(finite)) if finite.size else 1.0
    figure.update_yaxes(range=[float(finite.min()) - pad, float(finite.max()) + pad] if finite.size else None)
    figure.update_xaxes(showticklabels=False)
    figure.update_layout(
        height=150 * rows + 20,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        showlegend=False,
    )
    return figure


def _rating_inputs(key: str, *, placeholder: str) -> tuple[int | None, str, str]:
    """The score radio plus the alternative and comment boxes of one caption."""
    score = st.radio(
        "Score",
        SCORES,
        index=None,
        horizontal=True,
        format_func=SCORE_LABELS.__getitem__,
        key=f"score_{key}",
    )
    alternative = st.text_input(
        f"Alternative caption (required for a score of {LOW_SCORE} or lower)", placeholder=placeholder, key=f"alt_{key}"
    )
    comment = st.text_input("Comment (optional)", key=f"comment_{key}")
    return score, alternative, comment


def _feature_form(item: FeatureItem) -> list[tuple[str, str, int | None, str, str]]:
    """Render one feature's captions and inputs; return ``(target, caption, score, alternative, comment)`` each."""
    answers = []
    for index, cluster in enumerate(item.clusters, start=1):
        with st.container(border=True):
            st.markdown(f"**Cluster {index}** · {cluster.fraction:.0%} of this feature's patches")
            st.markdown(f"> {cluster.caption}")
            st.plotly_chart(
                patch_grid_figure(cluster.patches),
                width="stretch",
                key=f"grid_{item.feature_id}_{cluster.label}",
                config={"displayModeBar": False, "staticPlot": True},
            )
            score, alternative, comment = _rating_inputs(
                f"{item.feature_id}_{cluster.label}", placeholder="Describe the shape these patches share."
            )
            answers.append((cluster.label, cluster.caption, score, alternative, comment))
    with st.container(border=True):
        st.markdown("**Summary caption** · for the feature as a whole, judged against all clusters above")
        st.markdown(f"> {item.title}")
        score, alternative, comment = _rating_inputs(
            f"{item.feature_id}_{SUMMARY_TARGET}", placeholder="Summarize what all the clusters above have in common."
        )
        answers.append((SUMMARY_TARGET, item.title, score, alternative, comment))
    return answers


def _ratings(answers: list[tuple[str, str, int | None, str, str]]) -> tuple[list[Rating], list[str]]:
    """Validated ratings, or the problems that keep the form from being submitted."""
    ratings, problems = [], []
    for position, (target, caption, score, alternative, comment) in enumerate(answers, start=1):
        name = "the summary" if target == SUMMARY_TARGET else f"cluster {position}"
        if score is None:
            problems.append(f"Score {name}.")
            continue
        try:
            ratings.append(Rating(target, caption, int(score), alternative, comment))
        except RatingError:
            problems.append(f"Give an alternative caption for {name} (scored {score}).")
    return ratings, problems


def main() -> None:
    st.set_page_config(page_title="Zeitgeist Caption Study", page_icon="📝", layout="wide")
    try:
        config = _runtime_config()
        sae_path, rater_id, seed = str(config["sae_path"]), str(config["rater_id"]), int(config["seed"])
        store = RatingStore(Path(config["database"]))
        order = _study_order(sae_path, int(config["n_features"]), seed, rater_id)
    except (KeyError, RuntimeError, OSError, ValueError):
        LOGGER.exception("study startup failed")
        st.error("The caption study could not be loaded. See the server traceback for the failing artifact.")
        st.stop()

    st.title("Caption study")
    with st.expander("Instructions", expanded=not store.completed_features(rater_id)):
        st.markdown(INSTRUCTIONS)
    done = store.completed_features(rater_id)
    pending = [feature_id for feature_id in order if feature_id not in done]
    st.progress(
        (len(order) - len(pending)) / max(1, len(order)),
        text=f"Rater {rater_id} · {len(order) - len(pending)} of {len(order)} features rated",
    )
    if not pending:
        st.success("Every feature of this study is rated. Thank you!")
        return

    feature_id = pending[0]
    try:
        item = _item(sae_path, feature_id, seed)
    except StaleClustersError as error:
        LOGGER.exception("stale clusters for feature %d", feature_id)
        st.error(str(error))
        st.stop()

    with st.form(f"feature_{feature_id}"):
        answers = _feature_form(item)
        submitted = st.form_submit_button("Submit and next", type="primary")
    if submitted:
        ratings, problems = _ratings(answers)
        if problems:
            st.error("\n".join(f"- {problem}" for problem in problems))
            return
        store.submit(rater_id, feature_id, ratings, sae_weights_sha256=_sae_weights_sha256(sae_path))
        st.rerun()


if __name__ == "__main__":
    main()
