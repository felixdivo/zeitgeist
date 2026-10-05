"""The interactive atlas explorer: feature index, filters and the synthetic-shape match."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from atlas_data import (
    CONCEPT_BY_FEATURE,
    FACET_CAPTION,
    FACET_CLUSTER,
    FACET_CLUSTER_PATCHES,
    FACET_ENVELOPE_HALF_WIDTH,
    FACET_GEOMETRICITY,
    FACET_MEDOID,
    FACET_SCOPE,
    LIVE_IDS,
    N_CORPUS,
    N_TOKENS,
    SERIES_LENGTH,
    add_facets,
)

from zeitgeist.atlas.explorer import (
    ANY,
    FREQUENCY_ALL,
    FREQUENCY_COMMON_DENSE,
    LOCAL_ANY,
    FeatureFilter,
    InteractiveAtlas,
    best_feature_per_shape,
)
from zeitgeist.features.pipeline import run_positional
from zeitgeist.features.positional import POSITION_CLASSES
from zeitgeist.io.feature_analysis import load_feature_properties, resolve_analysis_path


def test_each_synthetic_shape_names_only_its_single_best_feature() -> None:
    concept = ["", "sine", "sine", "spike", "sine", "spike", "trend"]
    auc = np.array([np.nan, 0.7, 0.9, 0.8, 0.9, 0.8, np.nan])
    # 2 and 4 tie on "sine": the lower ID wins. 3 and 5 tie on "spike" likewise. "trend"'s only
    # claimant has a NaN AUROC (never fired on the synthetic corpus), so nobody matches it.
    assert best_feature_per_shape([0, 1, 2, 3, 4, 5, 6], concept, auc) == {2: "sine", 3: "spike"}
    # Only the candidates are ranked: without 2, feature 4 is the best "sine".
    assert best_feature_per_shape([1, 4], concept, auc) == {4: "sine"}


def test_feature_table_puts_the_synthetic_match_last_and_reads_training_corpus_stats(
    synthetic_analysis: Path,
) -> None:
    explorer = InteractiveAtlas(synthetic_analysis)
    assert [row.key.feature_id for row in explorer.features] == list(LIVE_IDS)
    table = explorer.feature_table(explorer.features)
    assert table.columns[-1] == "synthetic shape match"
    assert not any("concept" in column for column in table.columns)
    by_id = table.set_index("feature ID")
    for feature_id, shape in CONCEPT_BY_FEATURE.items():
        assert by_id.loc[feature_id, "synthetic shape match"].startswith(f"{shape} (AUROC ")
    unmatched = [feature_id for feature_id in LIVE_IDS if feature_id not in CONCEPT_BY_FEATURE]
    assert by_id.loc[unmatched, "synthetic shape match"].isna().all()

    properties = load_feature_properties(resolve_analysis_path(synthetic_analysis)).set_index("feature_id")
    np.testing.assert_allclose(by_id["firing rate"], properties.loc[list(LIVE_IDS), "firing_rate"])
    np.testing.assert_allclose(by_id["max activation"], properties.loc[list(LIVE_IDS), "max_activation"])


def test_filter_defaults_to_common_and_dense_and_counts_what_it_hides(synthetic_analysis: Path) -> None:
    explorer = InteractiveAtlas(synthetic_analysis)
    rows, hidden = explorer.filter(FeatureFilter())
    expected = [row for row in explorer.features if row.frequency_class in {"common", "dense"}]
    assert rows == expected
    assert hidden == len(explorer.features) - len(expected)
    everything, hidden = explorer.filter(FeatureFilter(frequency=FREQUENCY_ALL))
    assert len(everything) == len(explorer.features) and hidden == 0
    assert explorer.filter_options()["frequency"][:2] == [FREQUENCY_COMMON_DENSE, FREQUENCY_ALL]


def test_filter_search_and_scope_follow_the_report_browser(synthetic_analysis: Path) -> None:
    add_facets(synthetic_analysis, feature_id=4)
    explorer = InteractiveAtlas(synthetic_analysis)
    spec = FeatureFilter(frequency=FREQUENCY_ALL)

    assert explorer.filter_options()["scope"] == [ANY, LOCAL_ANY, FACET_SCOPE]
    for query in ("#4", "weekly", FACET_SCOPE):
        rows, _ = explorer.filter(FeatureFilter(query=query, frequency=FREQUENCY_ALL))
        assert [row.key.feature_id for row in rows] == [4], query
    rows, _ = explorer.filter(FeatureFilter(scope=LOCAL_ANY, frequency=FREQUENCY_ALL))
    assert [row.key.feature_id for row in rows] == [4]
    rows, _ = explorer.filter(FeatureFilter(geometricity=FACET_GEOMETRICITY, frequency=FREQUENCY_ALL))
    assert [row.key.feature_id for row in rows] == [4]

    rows, _ = explorer.filter(spec)
    assert [row.key.feature_id for row in rows] == sorted(LIVE_IDS)
    # The report browser's sort keys are columns, so a header click sorts by them.
    table = explorer.feature_table(rows).set_index("feature ID")
    assert table.loc[4, "activating patches"] == FACET_CLUSTER_PATCHES
    assert table.loc[4, "top-cluster share"] == explorer.direct_feature(4).top_cluster_share > 0
    assert not explorer.has_input_max
    assert explorer.filter(FeatureFilter(input_max_only=True, frequency=FREQUENCY_ALL))[0] == []


def test_examples_are_top_activations_on_the_probing_corpus(synthetic_analysis: Path) -> None:
    explorer = InteractiveAtlas(synthetic_analysis)
    feature = explorer.features[0]
    examples = explorer.examples(feature)
    assert len(examples) == 6
    summaries = explorer.example_summaries(feature)
    assert {example.series_id for example in examples} <= set(summaries)
    maxima = [summaries[example.series_id][0] for example in examples]
    assert maxima == sorted(maxima, reverse=True) and maxima[0] > 0

    data = explorer.load_example(feature, examples[0])
    assert data.raw_values.shape == (SERIES_LENGTH,)
    assert data.state_activation.shape == (N_TOKENS,)
    assert 0 <= examples[0].series_id < N_CORPUS
    bounds = data.state_bounds
    covered = np.zeros(SERIES_LENGTH, dtype=np.int64)
    for start, end in bounds:
        covered[start:end] += 1
    assert (covered == 1).all(), "the states must tile the raw series exactly"


def test_explorer_new_facets_absent_by_default(synthetic_analysis: Path) -> None:
    """The synthetic fixture never runs measure-geometricity/measure-locality/caption-features,
    so those facets are absent -- but frequency_class is still derived from the firing counts
    ``build-index`` always writes (see zeitgeist.frequency)."""
    explorer = InteractiveAtlas(synthetic_analysis)
    for row in explorer.features:
        assert row.geometricity_label is None
        assert row.locality_scope is None
        assert row.latent_group is None
        assert row.caption_title is None
        assert row.frequency_class in {"common", "dense"}  # every fixture feature clears the firing floor
        assert row.n_patches == 0 and row.top_cluster_share == 0.0
    assert explorer.group_labels == ()
    assert explorer.has_patch_cluster_data is False
    assert set(explorer.filter_options()) == {"frequency"}
    assert explorer.clusters(explorer.features[0]) == ()
    assert isinstance(explorer.feature_table([]), pd.DataFrame)


def test_explorer_joins_geometricity_locality_caption_and_shape(synthetic_analysis: Path) -> None:
    """These columns are joined in from the same library functions the HTML report reads
    (``load_feature_properties``, ``load_patch_clusters``), not re-derived -- see explorer.py."""
    feature_id = 4
    add_facets(synthetic_analysis, feature_id=feature_id)

    explorer = InteractiveAtlas(synthetic_analysis)
    record = explorer.direct_feature(feature_id)
    assert record.geometricity_label == FACET_GEOMETRICITY
    assert record.locality_scope == FACET_SCOPE
    assert record.caption_title == FACET_CAPTION
    assert record.label == f"{feature_id} · {FACET_CAPTION}"
    assert record.n_patches == FACET_CLUSTER_PATCHES

    assert explorer.has_patch_cluster_data is True
    clusters = explorer.clusters(record)
    assert len(clusters) == 1
    assert clusters[0].label == FACET_CLUSTER
    assert clusters[0].n_patches == FACET_CLUSTER_PATCHES
    np.testing.assert_allclose(clusters[0].medoid, FACET_MEDOID)
    np.testing.assert_allclose(clusters[0].envelope_lo, FACET_MEDOID - FACET_ENVELOPE_HALF_WIDTH)
    np.testing.assert_allclose(clusters[0].envelope_hi, FACET_MEDOID + FACET_ENVELOPE_HALF_WIDTH)

    untouched = explorer.direct_feature(1)
    assert untouched.geometricity_label is None
    assert explorer.clusters(untouched) == ()
    summary = dict((label, value) for label, value, _ in explorer.summary(record))
    assert summary["Geometricity"] == FACET_GEOMETRICITY
    assert not math.isnan(float(summary["Max activation"]))


def test_position_affinity_joins_the_table_filters_and_summary(synthetic_analysis: Path) -> None:
    """Read from the real ``positional`` stage's output (``/positional`` + its /properties columns)."""
    run_positional(synthetic_analysis)
    explorer = InteractiveAtlas(synthetic_analysis)
    record = explorer.features[0]
    assert record.position_class in POSITION_CLASSES
    assert 0.0 <= record.mean_position <= 1.0 and 0.0 <= record.position_concentration <= 1.0

    profile = explorer.positional_profile(record)
    assert profile is not None and profile.shape == (N_TOKENS,)
    np.testing.assert_allclose(profile.sum(), 1.0)

    table = explorer.feature_table(explorer.features)
    assert {"position affinity", "position concentration"} <= set(table.columns)
    assert table.columns[-1] == "synthetic shape match"

    options = explorer.filter_options()["position"]
    assert options[0] == ANY and set(options[1:]) <= set(POSITION_CLASSES)
    rows, _ = explorer.filter(FeatureFilter(position=record.position_class, frequency=FREQUENCY_ALL))
    assert rows and all(row.position_class == record.position_class for row in rows)

    labels = [label for label, _, _ in explorer.summary(record)]
    assert {"Position affinity", "Mean position", "Position concentration"} <= set(labels)
