"""Streamlit feature atlas: explore and compare one SAE's features.

Launched by ``zeitgeist atlas``, which passes the checkpoint through the
``ZEITGEIST_ATLAS_GUI_CONFIG`` environment variable. The page has no sidebar and no view switch:
a filter bar (the report shape browser's) narrows a feature table, and the table's selection picks
the view -- one row explores that feature, two compare them. Provenance lives in the Help tab. The
human caption study is a separate app (:mod:`zeitgeist.study.app`).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import pandas as pd
import streamlit as st

from zeitgeist.atlas import GUI_CONFIG_ENV
from zeitgeist.atlas.explorer import (
    ClusterShape,
    ExampleRecord,
    FeatureFilter,
    FeatureKey,
    FeatureRecord,
    InteractiveAtlas,
    cluster_shape_figure,
    comparison_figure,
    feature_figure,
    positional_profile_figure,
)

LOGGER = logging.getLogger("zeitgeist.atlas")
TITLE = "Zeitgeist Atlas"


def _runtime_config() -> dict[str, Any]:
    raw = os.environ.get(GUI_CONFIG_ENV)
    if raw is None:
        raise RuntimeError("Server configuration is absent")
    value = json.loads(raw)
    if not isinstance(value, dict) or not {"sae_path", "seed"} <= value.keys():
        raise RuntimeError("Server configuration is invalid")
    return value


@st.cache_resource(show_spinner="Indexing frozen feature metadata…")
def _load_interactive_atlas(sae_path: str, seed: int) -> InteractiveAtlas:
    return InteractiveAtlas(sae_path, seed=seed)


@st.cache_data(show_spinner=False, max_entries=96)
def _cached_example(_atlas: InteractiveAtlas, sae_path: str, feature_token: str, series_id: int, ordinal: int) -> Any:
    del sae_path
    return _atlas.load_example(_atlas.feature(feature_token), ExampleRecord(series_id, ordinal))


def _example_data(atlas: InteractiveAtlas, feature: FeatureRecord, example: ExampleRecord) -> Any:
    """One example's loaded series, through :func:`_cached_example`'s hashable-arguments cache key."""
    return _cached_example(atlas, str(atlas.sae_path), feature.key.token, example.series_id, example.ordinal)


def _query_value(name: str) -> str | None:
    value = st.query_params.get(name)
    if isinstance(value, list):
        return str(value[0]) if value else None
    return str(value) if value is not None else None


def _linked_feature(atlas: InteractiveAtlas, token: str | None) -> FeatureRecord | None:
    """The feature a deep-link token names, or ``None`` for a stale/foreign one.

    A token from a different site's atlas (a link pasted in from another checkpoint's session)
    is rejected rather than reinterpreted against *this* atlas's site, which would show an
    unrelated feature under the pasted-in label.
    """
    if not token:
        return None
    try:
        key = FeatureKey.from_token(token)
        return atlas.feature(key) if key.site == atlas.site else None
    except (KeyError, ValueError):
        return None


def _filter_bar(atlas: InteractiveAtlas) -> FeatureFilter:
    """The report shape browser's filter bar, one always-visible horizontal row in its order.

    Each select appears only when its pipeline stage has run for this SAE (no data, no filter).
    """
    options = atlas.filter_options()
    controls: list[tuple[str, float]] = [("query", 3.0)]
    controls += [(name, 1.4) for name in ("geometricity", "scope", "group", "position") if name in options]
    if "frequency" in options:
        controls.append(("frequency", 1.4))
    if atlas.has_input_max:
        controls.append(("input_max_only", 1.0))
    columns = dict(zip((name for name, _ in controls), st.columns([width for _, width in controls]), strict=True))
    values: dict[str, Any] = {
        "query": columns["query"].text_input(
            "Search", key="filter_query", placeholder="search id, caption, scope…", help="Matches ID, title, captions."
        ),
    }
    labels = {
        "geometricity": "Geometricity",
        "scope": "Locality scope",
        "group": "Latent group",
        "position": "Position affinity",
    }
    for name, label in labels.items():
        if name in options:
            values[name] = columns[name].selectbox(label, options[name], key=f"filter_{name}")
    if "frequency" in options:
        values["frequency"] = columns["frequency"].selectbox(
            "Frequency",
            options["frequency"],
            key="filter_frequency",
            help="Dead and rare latents fire too seldom to trust a per-latent read, so they are hidden by default.",
        )
    if "input_max_only" in columns:
        # Bottom-aligned with the selects beside it, which carry a label row above the widget.
        columns["input_max_only"].markdown("&nbsp;")
        values["input_max_only"] = columns["input_max_only"].checkbox("has input-max", key="filter_input_max_only")
    return FeatureFilter(**values)


def _feature_table(atlas: InteractiveAtlas) -> tuple[str, tuple[FeatureRecord, ...]]:
    """The filter bar, the feature table and the Feature search; returns the view and its features.

    The table's selection decides the view: one row explores it, two or more compare the first
    two. ``current_feature`` (the Feature search's Session State key) is what Explore shows and
    ``compare_tokens`` what Compare shows; a selection only writes them on the run it *changed*,
    since Streamlit resends a sticky selection on every later rerun and would otherwise snap back
    over a jump made meanwhile through the search box.
    """
    all_tokens = [row.key.token for row in atlas.features]
    if st.session_state.get("current_feature") not in set(all_tokens):
        linked = _linked_feature(atlas, _query_value("feature"))
        st.session_state["current_feature"] = linked.key.token if linked else all_tokens[0]
    if "compare_tokens" not in st.session_state:
        pair = [_linked_feature(atlas, _query_value(name)) for name in ("compare_a", "compare_b")]
        st.session_state["compare_tokens"] = (
            (pair[0].key.token, pair[1].key.token) if pair[0] and pair[1] and pair[0] != pair[1] else None
        )

    spec = _filter_bar(atlas)
    rows, hidden = atlas.filter(spec)
    note = f" · {hidden} more match outside the frequency filter" if hidden else ""
    st.caption(f"{len(rows)} features match{note}. Select one row to explore it, two to compare them.")
    selected_rows: tuple[int, ...] = ()
    if rows:
        table = atlas.feature_table(rows)
        # Keyed on the active filters: a filter change must get a brand-new table identity, or
        # Streamlit carries the previous selection's row *positions* over to a different table.
        table_key = f"feature_table_{hash(spec)}"
        event = st.dataframe(
            table.drop(columns=["feature"]),
            width="stretch",
            height=min(440, 38 + 35 * len(table)),
            hide_index=True,
            on_select="rerun",
            selection_mode="multi-row",
            key=table_key,
            column_config={
                "firing rate": st.column_config.NumberColumn(
                    format="%.2e", help="Fraction of probing-corpus tokens this latent fires on."
                ),
                "max activation": st.column_config.NumberColumn(
                    format="%.3g", help="Largest activation over the whole probing-corpus scan."
                ),
                "frequency class": st.column_config.TextColumn(
                    help="dead / rare / common / dense, cut from the firing rate."
                ),
                "geometricity": st.column_config.TextColumn(
                    help="How many distinct activating-patch shapes this feature responds to: mono / duo / poly."
                ),
                "activating patches": st.column_config.NumberColumn(
                    help="Activating patches the geometricity stage clustered for this feature."
                ),
                "position affinity": st.column_config.TextColumn(
                    help="Where in the series the feature fires: start / mid / end, or spread (position-agnostic)."
                ),
                "position concentration": st.column_config.NumberColumn(
                    format="%.2f",
                    help="1 - H(p)/ln(n) of the positional profile p over n token positions: 0 = uniform, 1 = one position.",
                ),
                "top-cluster share": st.column_config.NumberColumn(
                    format="percent",
                    help="Share of those patches in the largest shape cluster (the diverse leftover excluded).",
                ),
                "synthetic shape match": st.column_config.TextColumn(
                    help=(
                        "Secondary. The synthetic shape (from `zeitgeist gen-concepts`) this feature detects "
                        "best of all features, with its AUROC on the synthetic shapes corpus. Each shape names "
                        "only its single best feature; every other feature is blank. See Help."
                    )
                ),
            },
        )
        selected_rows = tuple(event.selection.rows)
        seen: dict[str, tuple[int, ...]] = st.session_state.setdefault("_seen_table_selections", {})
        if selected_rows != seen.get(table_key, ()):
            tokens = [str(table["feature"].iloc[index]) for index in selected_rows]
            if len(tokens) >= 2:
                st.session_state["compare_tokens"] = (tokens[0], tokens[1])
            else:
                st.session_state["compare_tokens"] = None
                if tokens:
                    st.session_state["current_feature"] = tokens[0]
        seen[table_key] = selected_rows
    else:
        st.info("No indexed features match these filters. The Feature search below still searches every feature.")

    compare = st.session_state["compare_tokens"]
    if compare is not None:
        if len(selected_rows) > 2:
            st.info("Only two features can be compared at once: comparing the first two selected rows.")
        st.query_params.pop("feature", None)
        st.query_params["compare_a"], st.query_params["compare_b"] = compare
        return "compare", tuple(atlas.feature(token) for token in compare)

    st.selectbox(
        "Feature",
        all_tokens,
        format_func=lambda token: atlas.feature(token).label,
        key="current_feature",
        help="Jump to any indexed feature by ID or title -- independent of the filters above.",
    )
    st.query_params.pop("compare_a", None)
    st.query_params.pop("compare_b", None)
    st.query_params["feature"] = st.session_state["current_feature"]
    return "explore", (atlas.feature(st.session_state["current_feature"]),)


def _summary_metrics(feature: FeatureRecord) -> None:
    # A wrapping row of content-width metrics rather than equal columns: a long value such as
    # "g0 [0:614] · temporal" would be truncated to "g0 [0:61" in a fixed column.
    with st.container(horizontal=True, wrap=True, gap="large"):
        for label, value, help_text in InteractiveAtlas.summary(feature):
            st.metric(label, value, help=help_text, width="content")


def _shape_tab(atlas: InteractiveAtlas, feature: FeatureRecord) -> None:
    """The activating-patch shape cluster(s) this feature responds to, ported from the report."""
    clusters = atlas.clusters(feature)
    if not clusters:
        if atlas.has_patch_cluster_data:
            st.caption("This feature has no activating-patch shape clusters (too few patches, or dead/rare).")
        else:
            st.caption("Patch-cluster shapes have not been computed for this SAE -- run `zeitgeist features analyze`.")
        return
    options = list(range(len(clusters)))

    def _cluster_label(index: int) -> str:
        cluster = clusters[index]
        name = "Unclustered (diverse)" if cluster.label == "diverse" else cluster.label
        return f"{name} · {cluster.fraction:.0%} of patches"

    index = (
        st.radio(
            "Shape cluster",
            options,
            format_func=_cluster_label,
            horizontal=True,
            key=f"cluster_{feature.key.token}",
        )
        if len(clusters) > 1
        else 0
    )
    cluster: ClusterShape = clusters[index]
    # The caption is what a reader came for, so it heads the cluster, above its shape.
    if cluster.caption:
        st.subheader(f"“{cluster.caption}”")
    st.caption(f"{cluster.n_patches} patches in this cluster · {cluster.fraction:.0%} of the feature's patches")
    st.plotly_chart(
        cluster_shape_figure(cluster),
        width="stretch",
        key=f"cluster_plot_{feature.key.token}_{index}",
        config={"displaylogo": False},
    )


def _help_tab(atlas: InteractiveAtlas) -> None:
    st.subheader("What am I looking at?")
    st.markdown(
        """
- Every number and example on this page is measured on the checkpoint's own probing corpus (the
  data `build-index` scanned), except the table's last column.
- The upper line is one raw series; the lower track is the selected feature's activation on it.
- One state is one model patch: a bounded span of raw samples.
- Select one table row to explore a feature, two to compare them.
- Activation alone does not establish forecast causality.
- Feature IDs are not aligned across SAE seeds.
"""
    )
    st.subheader("Compact glossary")
    st.markdown(
        """
- **SAE:** sparse autoencoder used to extract features.
- **Firing rate:** fraction of probing-corpus tokens on which the feature is active.
- **Synthetic shape match:** a secondary hint, from a separate corpus of synthetic series with
  planted shapes (`zeitgeist gen-concepts`). A feature's AUROC for a shape asks how well its
  per-series max activation separates series carrying that shape from all others (0.5 is chance).
  Each shape names only the single feature with the highest AUROC for it; every other feature is
  blank, including all features that never fire on the synthetic series (their AUROC is undefined).
"""
    )
    st.subheader("Provenance")
    rows = atlas.provenance()
    st.dataframe(
        {"": [label for label, _ in rows], "Value": [value for _, value in rows]},
        hide_index=True,
        width="stretch",
    )


def _example_view(atlas: InteractiveAtlas, feature: FeatureRecord) -> None:
    choices = atlas.examples(feature)
    if not choices:
        st.warning("No stored examples are available for this feature.")
    else:
        summaries = atlas.example_summaries(feature)
        select_key = f"example_select_{feature.key.token}"
        if st.session_state.get(select_key) not in range(len(choices)):
            st.session_state[select_key] = 0

        def _step_example(delta: int, *, select_key: str = select_key, count: int = len(choices)) -> None:
            # An `on_click` callback runs before the next script execution -- the one place a
            # value written to a widget's own key is actually honored.
            st.session_state[select_key] = max(0, min(count - 1, st.session_state[select_key] + delta))

        current = st.session_state[select_key]
        navigation = st.columns([1, 1, 5])
        navigation[0].button(
            "← Previous", disabled=current == 0, key=f"prev_{select_key}", on_click=_step_example, args=(-1,)
        )
        navigation[1].button(
            "Next →",
            disabled=current == len(choices) - 1,
            key=f"next_{select_key}",
            on_click=_step_example,
            args=(1,),
        )
        selected = navigation[2].selectbox(
            "Top-activation example",
            list(range(len(choices))),
            format_func=lambda index: (
                f"Example {index + 1} · max activation "
                f"{summaries[choices[index].series_id][0]:.3g} · "
                f"{summaries[choices[index].series_id][1]} active states"
            ),
            key=select_key,
        )
        example = choices[selected]
        try:
            data = _example_data(atlas, feature, example)
        except (OSError, KeyError):
            LOGGER.exception("failed to load example %s for feature %s", example.series_id, feature.key.token)
            st.error(
                "This example's raw series could not be loaded (the activation corpus is missing or "
                "unreadable). See the server log for the failing path."
            )
            return
        controls = st.columns(4)
        normalized = controls[0].toggle("Normalized", value=True, key=f"normalized_{feature.key.token}")
        show_boundaries = controls[1].toggle("Patch boundaries", value=True, key=f"patches_{feature.key.token}")
        show_strongest = controls[2].toggle("Strongest activation", value=True, key=f"strong_{feature.key.token}")
        local_crop = controls[3].toggle(
            "Show local crop",
            key=f"crop_{feature.key.token}",
            help="Zoom to a window around this example's strongest activation.",
        )
        x_range = None
        if local_crop and data.strongest_state is None:
            st.caption("This example never activates the feature; there is no strongest-activation window to crop to.")
        elif local_crop:
            center = data.strongest_raw_time
            x_range = (max(0.0, center - 96), min(len(data.raw_values) - 1.0, center + 96))
        st.plotly_chart(
            feature_figure(
                data,
                normalized=normalized,
                show_patch_boundaries=show_boundaries,
                show_strongest=show_strongest,
                x_range=x_range,
            ),
            width="stretch",
            key=f"feature_plot_{feature.key.token}_{example.series_id}_{normalized}",
            config={
                "displaylogo": False,
                "toImageButtonOptions": {"filename": "zeitgeist_feature_plot"},
                "scrollZoom": True,
            },
        )
    tabs = st.tabs(["Summary", "Shape", "Help"])
    with tabs[0]:
        st.subheader("Feature summary")
        if feature.caption_title:
            st.caption(feature.caption_title)
        _summary_metrics(feature)
        profile = atlas.positional_profile(feature)
        if profile is not None:
            st.caption(
                "Positional profile: the feature's activation averaged over its stored series and normalized "
                "to sum to 1, per token position. A position-agnostic feature sits on the dashed uniform line 1/n."
            )
            st.plotly_chart(
                positional_profile_figure(profile),
                width="stretch",
                key=f"positional_{feature.key.token}",
                config={"displaylogo": False},
            )
    with tabs[1]:
        _shape_tab(atlas, feature)
    with tabs[2]:
        _help_tab(atlas)


def _comparison_examples(
    atlas: InteractiveAtlas, left: FeatureRecord, right: FeatureRecord
) -> tuple[ExampleRecord, ExampleRecord]:
    """Each feature's strongest example, on one shared series whenever the firing index allows.

    The shared series is the strongest of the left feature's top examples that the right
    feature also has stored; a series the right feature has no stored activation on is never
    forced onto it, since nothing could be read for it.
    """
    left_examples, right_examples = atlas.examples(left), atlas.examples(right)
    if not left_examples or not right_examples:
        raise ValueError("Feature has no stored examples")
    right_stored = atlas.example_summaries(right)
    for example in left_examples:
        if example.series_id in right_stored:
            return example, ExampleRecord(example.series_id, 0)
    return left_examples[0], right_examples[0]


def _leave_compare() -> None:
    st.session_state["compare_tokens"] = None


def _compare(atlas: InteractiveAtlas, left: FeatureRecord, right: FeatureRecord) -> None:
    heading = st.columns([5, 1])
    heading[0].subheader(f"Feature {left.key.feature_id} vs feature {right.key.feature_id}")
    # The way out once a filter change has replaced the table (and with it the selection that
    # opened this comparison), so there is no selected row left to deselect.
    heading[1].button("Back to explore", key="leave_compare", on_click=_leave_compare)
    summaries = [InteractiveAtlas.summary(feature) for feature in (left, right)]
    st.dataframe(
        pd.DataFrame(
            {
                "": [label for label, _, _ in summaries[0]],
                "Feature A": [value for _, value, _ in summaries[0]],
                "Feature B": [
                    dict((label, value) for label, value, _ in summaries[1]).get(label, "—")
                    for label, _, _ in summaries[0]
                ],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    try:
        left_example, right_example = _comparison_examples(atlas, left, right)
        left_data = _example_data(atlas, left, left_example)
        right_data = _example_data(atlas, right, right_example)
    except ValueError:
        st.warning("At least one of these features has no stored examples to compare.")
        return
    except (OSError, KeyError):
        LOGGER.exception("failed to load a comparison example for %s / %s", left.key.token, right.key.token)
        st.error(
            "A comparison example's raw series could not be loaded (the activation corpus is missing "
            "or unreadable). See the server log for the failing path."
        )
        return
    tabs = st.tabs(["Raw-time behavior", "Shapes"])
    with tabs[0]:
        normalized = st.toggle("Normalized raw values", value=True, key="compare_normalized")
        st.plotly_chart(
            comparison_figure(left_data, right_data, normalized=normalized),
            width="stretch",
            key=f"comparison_{left.key.token}_{right.key.token}_{normalized}",
            config={"displaylogo": False, "scrollZoom": True},
        )
        if left_example.series_id == right_example.series_id:
            st.caption(f"Both panels use the same raw series ID: {left_example.series_id}.")
        else:
            st.caption("The two features share no stored series; each panel shows its own strongest example.")
    with tabs[1]:
        for column, feature, name in zip(st.columns(2), (left, right), ("A", "B"), strict=True):
            with column:
                st.caption(f"Feature {name}: {feature.label}")
                _shape_tab(atlas, feature)


def main() -> None:
    st.set_page_config(page_title=TITLE, page_icon="🔬", layout="wide", initial_sidebar_state="collapsed")
    st.title(TITLE)
    try:
        config = _runtime_config()
        atlas = _load_interactive_atlas(config["sae_path"], int(config["seed"]))
    except (KeyError, RuntimeError, OSError, ValueError):
        LOGGER.exception("atlas startup failed")
        st.error("The feature atlas could not be loaded. See the server traceback for the failing artifact.")
        st.stop()
    if not atlas.features:
        st.warning("This SAE has no indexed (fired) features.")
        return
    view, features = _feature_table(atlas)
    if view == "compare":
        _compare(atlas, *features)
    else:
        _example_view(atlas, features[0])


if __name__ == "__main__":
    main()
