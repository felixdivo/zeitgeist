"""A miniature, structurally faithful ``feature_analysis.h5`` for the atlas and caption-study tests.

Not a test module and not a fixture file: ``conftest.py`` registers the ``synthetic_analysis``
fixture, which calls :func:`build_synthetic_analysis`. The module constants describe what the
build produces, so a test asserts against them rather than mirroring the numbers:

* live features :data:`LIVE_IDS` out of :data:`D_SAE`; the rest never fire;
* features in :data:`CONCEPT_BY_FEATURE` carry a known concept, the rest stay unlabeled;
* a :data:`N_CORPUS`-series corpus and a :data:`N_SYNTHETIC`-series labelled concept corpus, both
  :data:`SERIES_LENGTH` samples (:data:`N_TOKENS` patches of :data:`PATCH`) long.

The test modules also share the helpers below the fixture build: :func:`add_facets` (with its
``FACET_*`` constants) for the atlas and :func:`add_captions` for the caption study.

Imported by sibling test modules as ``import atlas_data`` (pytest puts ``tests/`` on ``sys.path``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from conftest import pack_examples, series_hit, write_cfg, write_patch_clusters

from zeitgeist.features.known_concepts import fingerprint_layout
from zeitgeist.io.activation_mask_index import create_activation_mask_group
from zeitgeist.io.corpus_scan import FiringTotals, SeriesHit
from zeitgeist.io.feature_analysis import resolve_analysis_path, upsert_properties_columns, write_group
from zeitgeist.io.feature_firing_index import save_feature_firing_index

D_SAE = 16
LIVE_IDS = (1, 3, 4, 7, 9, 12)
N_TOKENS = 64
PATCH = 16
SERIES_LENGTH = N_TOKENS * PATCH
N_CORPUS = 20
TARGET_EXAMPLES = 8
CONCEPT_NAMES = ("rising_trend", "peak_upward", "sine", "spike_positive")
# Sized by this corpus, not by the 14-concept one the real pipeline uses: a fixture that
# happened to match the production width would hide every hardcoded column offset.
FINGERPRINT_LAYOUT = fingerprint_layout(len(CONCEPT_NAMES))
FINGERPRINT_WIDTH = FINGERPRINT_LAYOUT["absolute_position"][1]
ACTIVE_FRACTION_COLUMN = FINGERPRINT_LAYOUT["active_fraction"][0]
SERIES_PER_CONCEPT = 7
N_SYNTHETIC = len(CONCEPT_NAMES) * SERIES_PER_CONCEPT
# Features 1 and 4 carry a known concept; the rest stay unlabeled.
CONCEPT_BY_FEATURE = {1: "sine", 4: "rising_trend"}

# What :func:`add_facets` layers onto one feature (the fixture itself carries none of these).
FACET_GEOMETRICITY = "mono"
FACET_SCOPE = "hop 1"
FACET_CAPTION = "weekly seasonality spike"
FACET_CLUSTER = "c0"
FACET_CLUSTER_PATCHES = 12
FACET_MEDOID = np.linspace(-1.0, 1.0, PATCH, dtype=np.float32)
FACET_ENVELOPE_HALF_WIDTH = 0.5


def write_corpus(path: Path) -> None:
    rng = np.random.default_rng(11)
    time = np.linspace(0, 6 * np.pi, SERIES_LENGTH, dtype=np.float32)
    series = np.stack(
        [np.sin(time * (index % 4 + 1)) + 0.1 * rng.standard_normal(SERIES_LENGTH) for index in range(N_CORPUS)]
    ).astype(np.float32)
    series[0, 5] = np.nan  # the GUI must tolerate missing values
    with h5py.File(path, "w") as file:
        file.create_dataset("model_input", data=series[:, None, :])


def write_synthetic(path: Path) -> None:
    rng = np.random.default_rng(12)
    series = rng.standard_normal((N_SYNTHETIC, SERIES_LENGTH)).astype(np.float32) * 0.1
    labels = np.repeat(np.arange(len(CONCEPT_NAMES), dtype=np.int64), SERIES_PER_CONCEPT)
    pattern_mask = np.zeros((N_SYNTHETIC, SERIES_LENGTH), dtype=np.int8)
    for row in range(N_SYNTHETIC):
        start = PATCH * (2 + row % 5)
        pattern_mask[row, start : start + 2 * PATCH] = 1
        series[row, start : start + 2 * PATCH] += 1.5
    with h5py.File(path, "w") as file:
        file.create_dataset("series", data=series)
        file.create_dataset("labels", data=labels)
        file.create_dataset("label_names", data=list(CONCEPT_NAMES), dtype=h5py.string_dtype())
        file.create_dataset("pattern_mask", data=pattern_mask)


def make_hits() -> dict[int, list[SeriesHit]]:
    """:data:`TARGET_EXAMPLES` firing series for each live feature, three active tokens apiece."""
    rng = np.random.default_rng(13)
    hits: dict[int, list[SeriesHit]] = {}
    for position, feature_id in enumerate(LIVE_IDS):
        rows = []
        for slot in range(TARGET_EXAMPLES):
            activation = np.zeros(N_TOKENS, dtype=np.float32)
            active = (position * 3 + slot * 5 + np.arange(3)) % N_TOKENS
            activation[active] = rng.uniform(0.5, 4.0, size=3).astype(np.float32)
            rows.append(series_hit((position * 2 + slot) % N_CORPUS, activation))
        hits[feature_id] = rows
    return hits


def write_known_concepts(analysis: Path, source: Path) -> None:
    rng = np.random.default_rng(14)
    live = np.array(LIVE_IDS, dtype=np.int64)
    fingerprint = rng.uniform(0, 1, size=(D_SAE, FINGERPRINT_WIDTH)).astype(np.float32)
    fingerprint[:, ACTIVE_FRACTION_COLUMN] = rng.uniform(0.01, 0.4, size=D_SAE)
    concept = np.array([CONCEPT_BY_FEATURE.get(index, "") for index in range(D_SAE)], dtype=object)
    concept_auc = np.full(D_SAE, np.nan)
    localization_auc = np.full(D_SAE, np.nan)
    average_precision = np.full(D_SAE, np.nan)
    for feature_id in LIVE_IDS:
        concept_auc[feature_id] = 0.5 + 0.02 * feature_id if feature_id in CONCEPT_BY_FEATURE else np.nan
        localization_auc[feature_id] = 0.6
        average_precision[feature_id] = 0.4
    fixed_example_ids = np.array(
        [[index * SERIES_PER_CONCEPT + slot for slot in range(6)] for index in range(len(CONCEPT_NAMES))],
        dtype=np.int64,
    )
    negative_example_ids = np.array(
        [[((index + 1) % len(CONCEPT_NAMES)) * SERIES_PER_CONCEPT + slot for slot in range(3)] for index in range(4)],
        dtype=np.int64,
    )
    fixed_activation = np.zeros((len(LIVE_IDS), 9, N_TOKENS), dtype=np.float32)
    for row in range(len(LIVE_IDS)):
        for slot in range(6):
            fixed_activation[row, slot, (row + slot) % N_TOKENS] = 1.0 + row + slot
    with h5py.File(analysis, "a") as file:
        write_group(
            file,
            "known_concepts",
            {
                "feature_ids": live,
                "fingerprint": fingerprint,
                "concept": concept,
                "concept_auc": concept_auc,
                "localization_auc": localization_auc,
                "concept_average_precision": average_precision,
                "fixed_example_ids": fixed_example_ids,
                "negative_example_ids": negative_example_ids,
                "fixed_example_activation": fixed_activation,
            },
            attrs={
                "source_path": str(source),
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "seed": 0,
                "concept_count": len(CONCEPT_NAMES),
                "concept_names": json.dumps(list(CONCEPT_NAMES)),
                "n_tokens": N_TOKENS,
                "patch_size": PATCH,
                "fingerprint_layout": json.dumps(FINGERPRINT_LAYOUT),
            },
        )


def write_activation_mask(analysis: Path, hits: dict[int, list[SeriesHit]]) -> None:
    with h5py.File(analysis, "a") as file:
        packed = create_activation_mask_group(
            file,
            n_features=D_SAE,
            n_patches=N_TOKENS,
            sample_ids=np.arange(N_CORPUS, dtype=np.int64),
            source_series_count=N_CORPUS,
            seed=42,
            requested_fraction=1.0,
        )
        mask = np.zeros((N_CORPUS, N_TOKENS, D_SAE), dtype=np.uint8)
        for feature_id, rows in hits.items():
            for hit in rows:
                mask[hit.series_id, hit.fired_mask, feature_id] = 1
        packed[:] = np.packbits(mask, axis=-1, bitorder="little")


def build_synthetic_analysis(root: Path) -> Path:
    """A tiny SAE checkpoint directory (``root/sae``) holding a complete ``feature_analysis.h5``.

    The corpus and the labelled concept corpus land beside it as ``root/corpus.hdf5`` and
    ``root/synthetic_timeseries.hdf5``.
    """
    corpus = root / "corpus.hdf5"
    source = root / "synthetic_timeseries.hdf5"
    write_corpus(corpus)
    write_synthetic(source)

    sae_path = root / "sae"
    sae_path.mkdir()
    # `cfg.json` is what the pipeline stages read from the checkpoint; the review GUI never
    # opens it, taking the same facts from the analysis file's root attrs stamped below.
    write_cfg(sae_path, d_in=8, d_sae=D_SAE, hook=None, model=None)

    hits = make_hits()
    # Spread over two decades of firing rate so the fixture exercises both sides of the frequency
    # threshold-derived columns, not just one.
    fired_tokens = np.zeros(D_SAE, dtype=np.int64)
    fired_tokens[list(LIVE_IDS)] = np.round(np.linspace(0.02, 0.2, len(LIVE_IDS)) * N_CORPUS * N_TOKENS).astype(
        np.int64
    )
    totals = FiringTotals(
        fired_tokens=fired_tokens,
        fired_series=np.minimum(fired_tokens, N_CORPUS),
        sum_activation=fired_tokens * 5.0,
        max_activation=(fired_tokens > 0) * 20.0,
        finite_tokens=N_CORPUS * N_TOKENS,
        finite_series=N_CORPUS,
    )
    analysis = save_feature_firing_index(
        pack_examples(hits, target_examples=TARGET_EXAMPLES, n_tokens=N_TOKENS),
        totals=totals,
        sae_path=sae_path,
        hdf5_path=corpus,
        activation_key="encoder_block_2",
        target_examples=TARGET_EXAMPLES,
        n_tokens=N_TOKENS,
    )
    write_known_concepts(analysis, source)
    write_activation_mask(analysis, hits)
    with h5py.File(analysis, "a") as file:
        file.attrs["git_commit"] = "0123456789ab"
        # What `build-index` stamps: the GUI reads all of this from here, never from the
        # checkpoint directory (no weight file is hashed, no cfg.json is opened).
        file.attrs["sae_weights_sha256"] = hashlib.sha256(b"").hexdigest()
        file.attrs["sae_architecture"] = "jumprelu"
        file.attrs["d_in"] = 8
        file.attrs["model_name"] = "amazon/chronos-2"
    return sae_path


def add_facets(sae_path: Path, *, feature_id: int) -> None:
    """Layer a geometricity, locality-scope and caption column and one shape cluster onto
    ``feature_id``, which the fixture (no ``measure-geometricity``/``measure-locality``/
    ``caption-features`` run) has none of, so a test can exercise those facets on their positive
    path too. Values: the ``FACET_*`` constants."""
    columns = {}
    for name, value in (
        ("geometricity_label", FACET_GEOMETRICITY),
        ("scope_label", FACET_SCOPE),
        ("caption_title", FACET_CAPTION),
    ):
        column = np.full(D_SAE, "", dtype=object)
        column[feature_id] = value
        columns[name] = column
    upsert_properties_columns(sae_path, columns)
    write_patch_clusters(
        sae_path,
        [feature_id],
        [FACET_CLUSTER],
        patch_size=PATCH,
        n_patches=FACET_CLUSTER_PATCHES,
        spread=0.3,
        medoids=FACET_MEDOID[None, :],
        envelope_lo=(FACET_MEDOID - FACET_ENVELOPE_HALF_WIDTH)[None, :],
        envelope_hi=(FACET_MEDOID + FACET_ENVELOPE_HALF_WIDTH)[None, :],
    )


# What :func:`add_captions` clusters with, and records on ``/patch_clusters`` as ``load_feature_item``
# reads it back. A 0.2 size floor makes feature 3 (6 + 2 patches) carry a "diverse" bucket.
CAPTION_CLUSTERING = {
    "patch_size": PATCH,
    "max_patches": 1000,
    "metric": "shift",
    "distance_threshold_factor": 0.8,
    "min_cluster_fraction": 0.2,
    "linkage_method": "average",
    "max_shift": 1,
}
DIVERSE_FEATURE = 3


def add_captions(sae_path: Path, *, feature_ids: tuple[int, ...] = LIVE_IDS) -> None:
    """Caption ``feature_ids`` the way ``measure-geometricity`` + ``caption-features`` leave them.

    The fixture's corpus gets the (zero) ``encoder_block_2`` activations a patch source opens, then
    each feature's activating patches are re-extracted and clustered with :data:`CAPTION_CLUSTERING`
    and stored as ``/patch_clusters`` -- the very computation the study re-runs, so the stored
    clusters match by construction. Every cluster (the diverse bucket too) is captioned
    ``"<cluster> caption"``; each feature gets ``caption_status`` ``ok`` and ``caption_title``
    ``"title <id>"``, every other feature an empty status.
    """
    from zeitgeist.atlas.examples import corpus_path
    from zeitgeist.clustering.patches import cluster_patches, open_patch_source
    from zeitgeist.io.feature_analysis import save_patch_clusters, upsert_patch_cluster_columns

    with h5py.File(corpus_path(resolve_analysis_path(sae_path)), "a") as file:
        if "encoder_block_2" not in file:
            file.create_dataset("encoder_block_2", data=np.zeros((N_CORPUS, N_TOKENS, 8), dtype=np.float32))
    knobs = {key: value for key, value in CAPTION_CLUSTERING.items() if key not in ("patch_size", "max_patches")}
    rows, shapes = [], []
    with open_patch_source(sae_path) as source:
        for feature_id in sorted(feature_ids):
            patches, metadata = source.patches_for(
                feature_id, patch_size=PATCH, max_patches=CAPTION_CLUSTERING["max_patches"]
            )
            summary, arrays = cluster_patches(feature_id, patches, metadata, **knobs).cluster_summary()
            rows.append(summary.assign(feature_ids=feature_id))
            shapes.append(arrays)
    table = pd.concat(rows, ignore_index=True)
    save_patch_clusters(
        sae_path,
        feature_ids=table["feature_ids"].to_numpy(),
        cluster=table["cluster"].tolist(),
        rank=table["rank"].to_numpy(),
        n_patches=table["n_patches"].to_numpy(),
        fraction=table["fraction"].to_numpy(),
        spread=table["spread"].to_numpy(),
        medoids=np.concatenate([arrays["medoids"] for arrays in shapes]),
        envelope_lo=np.concatenate([arrays["envelope_lo"] for arrays in shapes]),
        envelope_hi=np.concatenate([arrays["envelope_hi"] for arrays in shapes]),
        attrs=CAPTION_CLUSTERING,
    )
    captions = np.array([f"{cluster} caption" for cluster in table["cluster"]], dtype=object)
    upsert_patch_cluster_columns(sae_path, {"caption": captions})
    status, title = np.full(D_SAE, "", dtype=object), np.full(D_SAE, "", dtype=object)
    for feature_id in feature_ids:
        status[feature_id], title[feature_id] = "ok", f"title {feature_id}"
    upsert_properties_columns(sae_path, {"caption_status": status, "caption_title": title})
