"""Lazy numeric data access and Plotly figures for interactive atlas exploration.

Every per-feature number here describes the checkpoint's own probing corpus -- the one
``build-index`` scanned into ``/firing_index`` and ``/properties``. The one exception is the
synthetic-shape match (:func:`best_feature_per_shape`), read from ``/known_concepts`` and kept to a
single, clearly named column.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from zeitgeist.atlas import examples as example_store
from zeitgeist.features.latent_groups import read_latent_groups, true_architecture
from zeitgeist.features.positional import POSITION_CLASSES
from zeitgeist.features.summary import is_hop_scope, ordered_scope_labels
from zeitgeist.frequency import ANALYZED_CLASSES, FREQUENCY_CLASSES
from zeitgeist.io.feature_analysis import (
    FIRING_GROUP,
    INPUT_MAX_GROUP,
    group_exists,
    load_feature_properties,
    load_input_max_patches,
    load_patch_clusters,
    load_positional_profiles,
    open_analysis_for_read,
    read_group_attrs,
    read_root_provenance,
    resolve_analysis_path,
)
from zeitgeist.paths import layer_of_block_key

LOGGER = logging.getLogger("zeitgeist.atlas")

# The filter vocabulary of the report's shape browser (zeitgeist/features/shape_browser.py and
# report_assets/shape_browser.js), so the atlas and the report narrow a checkpoint the same way.
ANY = "any"
FREQUENCY_COMMON_DENSE = "common + dense"
FREQUENCY_ALL = "all"
LOCAL_ANY = "local (any hop)"


def best_feature_per_shape(features: Sequence[int], concept: Sequence[str], concept_auc: np.ndarray) -> dict[int, str]:
    """The one feature that matches each synthetic shape best, as ``{feature_id: shape}``.

    ``/known_concepts`` names every latent's best-scoring shape, with no floor -- so dozens of
    latents carry the same name at AUROCs down to chance. Only the strongest claimant of each shape
    keeps it here; the runners-up are unmatched. Candidates are ``features`` (the indexed ones),
    ranked by ``concept_auc`` (their AUROC on *their own* best shape, the only one stored), ties to
    the lower ID; a NaN AUROC never wins.
    """
    best: dict[str, tuple[float, int]] = {}
    for feature_id in sorted(features):
        shape, auc = concept[feature_id], float(concept_auc[feature_id])
        if not shape or not np.isfinite(auc):
            continue
        if shape not in best or auc > best[shape][0]:
            best[shape] = (auc, feature_id)
    return {feature_id: shape for shape, (_, feature_id) in best.items()}


@dataclass(frozen=True)
class FeatureKey:
    """Stable linkable identifier for one SAE feature."""

    site: str
    feature_id: int

    @property
    def token(self) -> str:
        return f"{self.site}~{self.feature_id}"

    @classmethod
    def from_token(cls, token: str) -> FeatureKey:
        site, feature_id = token.rsplit("~", 1)
        return cls(site, int(feature_id))


@dataclass(frozen=True)
class FeatureRecord:
    """Concise feature metadata assembled from the per-SAE analysis file."""

    key: FeatureKey
    model: str
    architecture: str
    max_activation: float
    firing_rate: float
    frequency_class: str | None
    geometricity_label: str | None
    locality_scope: str | None
    latent_group: str | None
    caption_title: str | None
    n_patches: int
    """Activating patches the geometricity stage clustered (0 when it never ran)."""
    top_cluster_share: float
    """Largest non-diverse shape cluster's share of those patches (0 when unclustered)."""
    has_input_max: bool
    position_class: str | None
    """Position affinity from the ``positional`` stage: start / mid / end / spread."""
    mean_position: float
    position_concentration: float
    synthetic_shape: str | None
    """The synthetic shape this feature is the single best match for, else ``None``."""
    synthetic_auroc: float | None

    @property
    def label(self) -> str:
        return f"{self.key.feature_id} · {self.caption_title}" if self.caption_title else str(self.key.feature_id)

    @property
    def synthetic_match(self) -> str | None:
        """The table's last column: ``"<shape> (AUROC 0.93)"`` for a shape's best feature."""
        if self.synthetic_shape is None:
            return None
        return f"{self.synthetic_shape} (AUROC {self.synthetic_auroc:.3f})"


@dataclass(frozen=True)
class FeatureFilter:
    """The report shape browser's filter bar, as one value (the defaults are the report's)."""

    query: str = ""
    geometricity: str = ANY
    scope: str = ANY
    group: str = ANY
    position: str = ANY
    frequency: str = FREQUENCY_COMMON_DENSE
    input_max_only: bool = False


@dataclass(frozen=True)
class ExampleRecord:
    """One top-activation example, referenced without loading arrays."""

    series_id: int
    ordinal: int

    @property
    def label(self) -> str:
        return f"Example {self.ordinal + 1}"


@dataclass(frozen=True)
class ExampleData:
    """Lazy numeric slice used by interactive plots.

    The model tokenizes a series into contiguous ``patch_size``-sample patches, so state
    *i* covers raw samples ``[i * patch_size, (i + 1) * patch_size)`` exactly — every plotted
    activation span is a truthful raw-time interval, not an approximation.
    """

    feature: FeatureRecord
    example: ExampleRecord
    raw_values: np.ndarray
    state_activation: np.ndarray
    patch_size: int
    active: np.ndarray
    strongest_state: int | None
    """The argmax state, or ``None`` when this example never activates the feature at all (a
    negative/zero-only activation vector) -- an all-zero argmax would otherwise silently point
    at state 0, drawing a "strongest activation" marker at the very start of a series that in
    fact never fires."""

    @property
    def state_x(self) -> np.ndarray:
        """Raw-time centre of each state's patch."""
        return np.arange(len(self.state_activation)) * self.patch_size + (self.patch_size - 1) / 2

    @property
    def state_bounds(self) -> np.ndarray:
        """``[start, end)`` raw-sample bounds of each state's patch."""
        starts = np.arange(len(self.state_activation)) * self.patch_size
        return np.stack([starts, starts + self.patch_size], axis=1)

    @property
    def strongest_raw_time(self) -> float | None:
        return None if self.strongest_state is None else float(self.state_x[self.strongest_state])

    def coverage_label(self, state: int) -> str:
        return f"raw samples {state * self.patch_size}-{(state + 1) * self.patch_size - 1}"


@dataclass(frozen=True)
class ClusterShape:
    """One activating-patch shape cluster from ``/patch_clusters``, for one feature.

    ``medoid``/``envelope_lo``/``envelope_hi`` are one ``patch_size``-sample raw-time series
    each; the envelope bounds are ``None`` when the analysis was built without them.
    """

    label: str
    fraction: float
    n_patches: int
    medoid: np.ndarray
    envelope_lo: np.ndarray | None
    envelope_hi: np.ndarray | None
    caption: str | None


class InteractiveAtlas:
    """Live index over one SAE's ``feature_analysis.h5``, read lazily example by example."""

    def __init__(self, sae_path: str | Path, *, seed: int = 0) -> None:
        self.sae_path = Path(sae_path).expanduser().resolve(strict=True)
        self.analysis = resolve_analysis_path(self.sae_path)
        self.seed = int(seed)
        root = self.root = read_root_provenance(self.analysis)
        self.site = str(root.get("activation_key", ""))
        # Not the root attr directly: sae-lens rewrites the inference export's own cfg to always
        # say "jumprelu" for a Matryoshka/T-SAE checkpoint (see `true_architecture`'s docstring),
        # and `sae_architecture` is written from that rewritten cfg at build-index time.
        try:
            self.architecture = true_architecture(self.sae_path)
        except OSError:
            self.architecture = str(root.get("sae_architecture", ""))
        self.model = str(root.get("model_name") or "unknown")
        self.n_states = int(read_group_attrs(self.analysis, FIRING_GROUP)["n_tokens"])
        self._clusters_by_feature = self._load_clusters()
        self._profiles = self._load_positional_profiles()
        # Reused by the same pipeline stages the HTML report reads (measure-locality,
        # measure-geometricity, caption-features, the Matryoshka/T-SAE group partition) rather
        # than re-derived; each column is simply absent when its stage never ran.
        properties = load_feature_properties(self.analysis)
        self._groups = read_latent_groups(self.sae_path, d_sae=len(properties))
        # Group order, not alphabetical: sorting "g0"/"g1"/"g10"/"g2" as strings would scramble it.
        self.group_labels: tuple[str, ...] = self._groups.labels if self._groups is not None else ()
        self._features = self._build_features(properties)
        self._feature_by_key = {row.key: row for row in self._features}
        self._haystack = {row.key: self._search_text(row) for row in self._features}
        LOGGER.info("indexed %d fired features from %s", len(self._features), self.analysis)

    def _build_features(self, properties: pd.DataFrame) -> tuple[FeatureRecord, ...]:
        with open_analysis_for_read(self.analysis) as (_, file):
            fired = [int(value) for value in file[FIRING_GROUP]["feature_ids"][:].tolist()]
            group = file["known_concepts"]
            concept = [example_store.decode(value) for value in group["concept"][:]]
            concept_auc = np.asarray(group["concept_auc"][:], dtype=np.float64)
        shape_of = best_feature_per_shape(fired, concept, concept_auc)

        ids = properties["feature_id"].to_numpy()

        def _text_by_id(column: str) -> dict[int, str]:
            if column not in properties:
                return {}
            values = properties[column].astype(str).to_numpy()
            return {int(fid): value for fid, value in zip(ids, values, strict=True) if value not in ("", "nan", "None")}

        def _number_by_id(column: str) -> dict[int, float]:
            if column not in properties:
                return {}
            return dict(zip(ids.tolist(), properties[column].to_numpy(dtype=np.float64).tolist(), strict=True))

        frequency_by_id = _text_by_id("frequency_class")
        geometricity_by_id = _text_by_id("geometricity_label")
        scope_by_id = _text_by_id("scope_label")
        position_by_id = _text_by_id("position_class")
        mean_position_by_id = _number_by_id("mean_position")
        concentration_by_id = _number_by_id("concentration")
        title_by_id = _text_by_id("caption_title")
        max_by_id = _number_by_id("max_activation")
        rate_by_id = _number_by_id("firing_rate")
        patches_by_id = _number_by_id("geometricity_n_patches")
        input_max_ids = self._input_max_ids()

        group_label_of: dict[int, str] = {}
        if self._groups is not None:
            for fid, group_index in zip(ids, self._groups.group_of(ids), strict=True):
                group_label_of[int(fid)] = self._groups.labels[int(group_index)]

        def _record(feature_id: int) -> FeatureRecord:
            clusters = self._clusters_by_feature.get(feature_id, ())
            n_patches = patches_by_id.get(feature_id, math.nan)
            if not np.isfinite(n_patches) or n_patches <= 0:
                n_patches = sum(cluster.n_patches for cluster in clusters)
            shape = shape_of.get(feature_id)
            return FeatureRecord(
                key=FeatureKey(self.site, feature_id),
                model=self.model,
                architecture=self.architecture,
                max_activation=max_by_id.get(feature_id, math.nan),
                firing_rate=rate_by_id.get(feature_id, math.nan),
                frequency_class=frequency_by_id.get(feature_id),
                geometricity_label=geometricity_by_id.get(feature_id),
                locality_scope=scope_by_id.get(feature_id),
                latent_group=group_label_of.get(feature_id),
                caption_title=title_by_id.get(feature_id),
                n_patches=int(n_patches),
                top_cluster_share=max(
                    (cluster.fraction for cluster in clusters if cluster.label != "diverse"), default=0.0
                ),
                has_input_max=feature_id in input_max_ids,
                position_class=position_by_id.get(feature_id),
                mean_position=mean_position_by_id.get(feature_id, math.nan),
                position_concentration=concentration_by_id.get(feature_id, math.nan),
                synthetic_shape=shape,
                synthetic_auroc=float(concept_auc[feature_id]) if shape else None,
            )

        return tuple(_record(feature_id) for feature_id in fired)

    def _input_max_ids(self) -> set[int]:
        """Features ``features input-max`` optimized a patch for (the report's "has input-max")."""
        if not group_exists(self.analysis, INPUT_MAX_GROUP):
            return set()
        table, _, _ = load_input_max_patches(self.analysis)
        column = "feature_ids" if "feature_ids" in table else "feature_id"
        return {int(value) for value in table[column].tolist()} if column in table else set()

    def _load_positional_profiles(self) -> dict[int, np.ndarray]:
        """Every feature's positional profile from ``/positional`` (empty when that stage never ran)."""
        if not group_exists(self.analysis, "positional"):
            return {}
        feature_ids, profiles, _ = load_positional_profiles(self.analysis)
        return {int(fid): np.asarray(row, dtype=np.float64) for fid, row in zip(feature_ids, profiles, strict=True)}

    def positional_profile(self, feature: FeatureRecord) -> np.ndarray | None:
        """Share of the feature's activation mass at each token position, or ``None`` if unmeasured."""
        return self._profiles.get(feature.key.feature_id)

    def _load_clusters(self) -> dict[int, tuple[ClusterShape, ...]]:
        """Every feature's activating-patch shape clusters from ``/patch_clusters``, by ID.

        Empty whenever ``measure-geometricity`` never ran on this SAE -- the Shape tab reads
        that as "nothing to show" rather than an error, same as every optional stage.
        """
        if not group_exists(self.analysis, "patch_clusters"):
            return {}
        table, shapes, _attrs = load_patch_clusters(self.analysis)
        medoids = shapes.get("medoids")
        envelope_lo = shapes.get("envelope_lo")
        envelope_hi = shapes.get("envelope_hi")
        fid_column = "feature_ids" if "feature_ids" in table else "feature_id"
        by_feature: dict[int, list[ClusterShape]] = {}
        for row in range(len(table)):
            fid = int(table[fid_column].iloc[row])
            caption = str(table["caption"].iloc[row]) if "caption" in table and table["caption"].iloc[row] else None
            by_feature.setdefault(fid, []).append(
                ClusterShape(
                    label=str(table["cluster"].iloc[row]),
                    fraction=float(table["fraction"].iloc[row]),
                    n_patches=int(table["n_patches"].iloc[row]),
                    medoid=np.asarray(medoids[row], dtype=np.float64) if medoids is not None else np.zeros(0),
                    envelope_lo=np.asarray(envelope_lo[row], dtype=np.float64) if envelope_lo is not None else None,
                    envelope_hi=np.asarray(envelope_hi[row], dtype=np.float64) if envelope_hi is not None else None,
                    caption=caption,
                )
            )
        return {
            # "diverse" is the catch-all bucket of patches that clustered with no shape in
            # particular -- always last, regardless of its share, so it reads as the leftover
            # it is rather than competing with genuine shape clusters on fraction alone.
            fid: tuple(sorted(rows, key=lambda cluster: (cluster.label == "diverse", -cluster.fraction)))
            for fid, rows in by_feature.items()
        }

    def _search_text(self, row: FeatureRecord) -> str:
        """What the search box matches: the report browser's haystack (ID, facets, title, captions)."""
        parts = [
            f"#{row.key.feature_id}",
            str(row.key.feature_id),
            row.geometricity_label or "",
            row.locality_scope or "",
            row.caption_title or "",
            row.frequency_class or "",
            row.position_class or "",
        ]
        for cluster in self.clusters(row):
            parts += [cluster.label, cluster.caption or ""]
        return " ".join(parts).lower()

    def clusters(self, feature: FeatureRecord) -> tuple[ClusterShape, ...]:
        """This feature's activating-patch shape clusters, largest share first."""
        return self._clusters_by_feature.get(feature.key.feature_id, ())

    @property
    def has_patch_cluster_data(self) -> bool:
        """Whether ``measure-geometricity`` ran on this SAE at all (some feature has clusters)."""
        return bool(self._clusters_by_feature)

    @property
    def has_input_max(self) -> bool:
        """Whether ``features input-max`` ran on this SAE at all."""
        return any(row.has_input_max for row in self.features)

    @property
    def features(self) -> tuple[FeatureRecord, ...]:
        return self._features

    def feature(self, key: FeatureKey | str) -> FeatureRecord:
        if isinstance(key, str):
            key = FeatureKey.from_token(key)
        return self._feature_by_key[key]

    def direct_feature(self, feature_id: int) -> FeatureRecord:
        """Look one feature up by raw ID, raising for dead latents the index never saw."""
        key = FeatureKey(self.site, int(feature_id))
        if key not in self._feature_by_key:
            raise ValueError(f"Feature {feature_id} is dead or outside the SAE dictionary")
        return self._feature_by_key[key]

    def filter_options(self) -> dict[str, list[str]]:
        """Each select filter's choices, its default first; a filter whose stage never ran is absent."""
        rows = self.features
        options: dict[str, list[str]] = {}
        geometricity = [label for label in ("mono", "duo", "poly") if any(r.geometricity_label == label for r in rows)]
        if geometricity:
            options["geometricity"] = [ANY, *geometricity]
        scopes = ordered_scope_labels({row.locality_scope for row in rows if row.locality_scope})
        if scopes:
            options["scope"] = [ANY, *([LOCAL_ANY] if any(map(is_hop_scope, scopes)) else []), *scopes]
        if self.group_labels:
            options["group"] = [ANY, *self.group_labels]
        positions = [name for name in POSITION_CLASSES if any(r.position_class == name for r in rows)]
        if positions:
            options["position"] = [ANY, *positions]
        present = [name for name in FREQUENCY_CLASSES if any(r.frequency_class == name for r in rows)]
        if present:
            options["frequency"] = [FREQUENCY_COMMON_DENSE, FREQUENCY_ALL, *present]
        return options

    def filter(self, spec: FeatureFilter) -> tuple[list[FeatureRecord], int]:
        """The rows passing ``spec``, in ID order, plus how many more match outside its frequency filter.

        The same semantics as the report's shape browser: frequency is the one filter whose
        exclusions are counted, since dead and rare latents are most of a real SAE and a search
        for one must say why it is not listed rather than come up blank. There is no sort option:
        the Streamlit table sorts by any column on a header click.
        """
        query = spec.query.strip().lower()

        def matches(row: FeatureRecord) -> bool:
            if spec.geometricity != ANY and row.geometricity_label != spec.geometricity:
                return False
            if spec.scope == LOCAL_ANY:
                if not (row.locality_scope and is_hop_scope(row.locality_scope)):
                    return False
            elif spec.scope != ANY and row.locality_scope != spec.scope:
                return False
            if spec.group != ANY and row.latent_group != spec.group:
                return False
            if spec.position != ANY and row.position_class != spec.position:
                return False
            if spec.input_max_only and not row.has_input_max:
                return False
            return not query or query in self._haystack[row.key]

        def frequency_excluded(row: FeatureRecord) -> bool:
            # No frequency class means build-index never classified it: don't filter on it.
            if spec.frequency == FREQUENCY_ALL or row.frequency_class is None:
                return False
            if spec.frequency == FREQUENCY_COMMON_DENSE:
                return row.frequency_class not in ANALYZED_CLASSES
            return row.frequency_class != spec.frequency

        kept: list[FeatureRecord] = []
        hidden = 0
        for row in self.features:
            if matches(row):
                if frequency_excluded(row):
                    hidden += 1
                else:
                    kept.append(row)
        kept.sort(key=lambda row: row.key.feature_id)
        return kept, hidden

    @staticmethod
    def feature_table(rows: Sequence[FeatureRecord]) -> pd.DataFrame:
        """One row per feature; the synthetic-shape match is deliberately the last column.

        The report browser's sort keys (activating patches, top-cluster share) are columns, so a
        header click sorts by them.
        """
        has_titles = any(row.caption_title for row in rows)
        has_geometricity = any(row.geometricity_label for row in rows)
        has_clusters = any(row.n_patches for row in rows)
        has_scope = any(row.locality_scope for row in rows)
        has_group = any(row.latent_group for row in rows)
        has_position = any(row.position_class for row in rows)
        return pd.DataFrame(
            [
                {
                    "feature": row.key.token,
                    "feature ID": row.key.feature_id,
                    **({"title": row.caption_title or "—"} if has_titles else {}),
                    "frequency class": row.frequency_class or "—",
                    "firing rate": row.firing_rate,
                    "max activation": row.max_activation,
                    **({"geometricity": row.geometricity_label or "—"} if has_geometricity else {}),
                    **(
                        {"activating patches": row.n_patches, "top-cluster share": row.top_cluster_share}
                        if has_clusters
                        else {}
                    ),
                    **({"locality scope": row.locality_scope or "—"} if has_scope else {}),
                    **({"latent group": row.latent_group or "—"} if has_group else {}),
                    **(
                        {
                            "position affinity": row.position_class or "—",
                            "position concentration": row.position_concentration,
                        }
                        if has_position
                        else {}
                    ),
                    "synthetic shape match": row.synthetic_match,
                }
                for row in rows
            ]
        )

    def examples(self, feature: FeatureRecord) -> tuple[ExampleRecord, ...]:
        """The feature's top-activation example IDs, without reading any series."""
        ids = example_store.top_example_series_ids(self.analysis, feature.key.feature_id)
        return tuple(ExampleRecord(int(value), index) for index, value in enumerate(ids.tolist()))

    def example_summaries(self, feature: FeatureRecord) -> dict[int, tuple[float, int]]:
        """``(max activation, active states)`` of every stored example, keyed by series ID."""
        activations = example_store.example_activations(self.analysis, feature.key.feature_id)
        return {
            sid: (float(np.nanmax(values)), int(np.count_nonzero(values > 0))) for sid, values in activations.items()
        }

    def load_example(self, feature: FeatureRecord, example: ExampleRecord) -> ExampleData:
        """Read one raw series and its activation vector."""
        activations = example_store.example_activations(self.analysis, feature.key.feature_id)
        grid = activations.get(int(example.series_id))
        if grid is None:
            raise KeyError(f"Example {example.series_id} is absent from feature {feature.key.feature_id}")
        raw = example_store.load_raw_series(self.analysis, int(example.series_id))
        state_activation = np.zeros(self.n_states, dtype=np.float32)
        state_activation[: len(grid)] = grid[: self.n_states]
        return ExampleData(
            feature=feature,
            example=example,
            raw_values=raw,
            state_activation=state_activation,
            # The corpus stores each series at the model's context length: n_states whole patches.
            patch_size=max(1, len(raw) // self.n_states),
            active=state_activation > 0,
            strongest_state=(int(np.nanargmax(state_activation)) if np.nanmax(state_activation) > 0 else None),
        )

    def provenance(self) -> list[tuple[str, str]]:
        """Where everything shown came from, as ``(label, value)`` rows read off the analysis file's root."""
        root = self.root
        site = str(root.get("activation_key", ""))
        try:
            layer = f"{layer_of_block_key(site)} ({site})"
        except ValueError:
            layer = site or "—"
        return [
            ("SAE checkpoint", str(self.sae_path)),
            ("Model", self.model),
            ("Layer", layer),
            ("SAE architecture", self.architecture or "—"),
            ("Probing data", str(root.get("probing_data") or "—")),
            ("Activation corpus", str(root.get("hdf5_path") or "—")),
            ("SAE weights sha256", str(root.get("sae_weights_sha256") or "—")),
            ("Analysis built at commit", str(root.get("git_commit") or "—")),
        ]

    @staticmethod
    def summary(feature: FeatureRecord) -> list[tuple[str, str, str]]:
        """The Summary tab's ``(label, value, help)`` metrics, all measured on the probing corpus."""
        rows = [
            ("Feature ID", str(feature.key.feature_id), "Index of this latent in the SAE dictionary."),
            (
                "Max activation",
                "—" if math.isnan(feature.max_activation) else f"{feature.max_activation:.3g}",
                "Largest activation over the whole probing-corpus scan.",
            ),
            (
                "Firing rate",
                "—" if math.isnan(feature.firing_rate) else f"{feature.firing_rate:.2e}",
                "Fraction of probing-corpus tokens this latent fires on.",
            ),
            (
                "Frequency class",
                feature.frequency_class or "—",
                "dead / rare / common / dense, cut from the firing rate.",
            ),
            (
                "Geometricity",
                feature.geometricity_label or "—",
                "Distinct activating-patch shapes this feature responds to: mono / duo / poly.",
            ),
            (
                "Locality scope",
                feature.locality_scope or "—",
                "Smallest preserved neighborhood (hop) around the activating patch that still makes this latent fire.",
            ),
        ]
        if feature.position_class is not None:
            rows += [
                (
                    "Position affinity",
                    feature.position_class,
                    "Where in the series the feature fires: start / mid / end, or spread when its position "
                    "concentration is below 0.15.",
                ),
                (
                    "Mean position",
                    f"{feature.mean_position:.2f}",
                    "Activation-weighted center of mass along the series: 0 = first token, 1 = last; 0.5 = centered.",
                ),
                (
                    "Position concentration",
                    f"{feature.position_concentration:.2f}",
                    "1 - H(p)/ln(n) of the positional profile p over n token positions: 0 = uniform, 1 = one position.",
                ),
            ]
        if feature.latent_group is not None:
            rows.append(
                ("Latent group", feature.latent_group, "This checkpoint's Matryoshka/T-SAE nested-prefix group.")
            )
        return rows


def feature_figure(
    data: ExampleData,
    *,
    normalized: bool = False,
    show_patch_boundaries: bool = True,
    show_strongest: bool = True,
    show_sequence_end: bool = True,
    x_range: tuple[float, float] | None = None,
) -> go.Figure:
    """Build the primary linked raw-series/activation Plotly view."""
    raw = np.asarray(data.raw_values, dtype=np.float32)
    if normalized:
        finite = raw[np.isfinite(raw)]
        mean = float(np.mean(finite)) if len(finite) else 0.0
        std = float(np.std(finite)) if len(finite) else 0.0
        raw = (raw - mean) / std if std > 0 else raw - mean
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.68, 0.32],
    )
    figure.add_trace(
        go.Scatter(
            x=np.arange(len(raw)),
            y=raw,
            mode="lines",
            name="Raw series",
            line={"color": "#2563eb", "width": 1.6},
            hovertemplate="Time %{x}<br>Raw value %{y:.5g}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    state_x = data.state_x
    custom = np.asarray(
        [
            [
                state,
                data.coverage_label(state),
                "patch activation",
                "active" if data.active[state] else "inactive",
            ]
            for state in range(len(state_x))
        ],
        dtype=object,
    )
    figure.add_trace(
        go.Bar(
            x=state_x,
            y=data.state_activation,
            width=data.patch_size * 0.82,
            name="SAE activation",
            marker_color=np.where(data.active, "#f59e0b", "#cbd5e1"),
            customdata=custom,
            hovertemplate=(
                "Time %{x:.0f}<br>Activation %{y:.5g}<br>State %{customdata[0]}"
                "<br>Coverage %{customdata[1]}<br>%{customdata[2]}"
                "<br>%{customdata[3]}<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )
    if show_patch_boundaries:
        boundaries = sorted({int(value) for value in data.state_bounds.reshape(-1) if 0 < value < len(raw)})
        for boundary in boundaries:
            figure.add_vline(
                x=boundary,
                line_width=0.5,
                line_color="rgba(100,116,139,0.25)",
                row=1,
                col=1,
            )
    if show_strongest and data.strongest_state is not None:
        figure.add_vline(
            x=data.strongest_raw_time,
            line_width=2,
            line_dash="dash",
            line_color="#dc2626",
            annotation_text="Strongest activation",
            row=2,
            col=1,
        )
    if show_sequence_end:
        figure.add_vline(
            x=len(raw) - 1,
            line_width=1,
            line_dash="dot",
            line_color="#475569",
        )
    figure.update_yaxes(
        title_text="Normalized value" if normalized else "Raw value",
        row=1,
        col=1,
    )
    figure.update_yaxes(title_text="SAE activation", rangemode="tozero", row=2, col=1)
    figure.update_xaxes(title_text="Raw time index", row=2, col=1)
    figure.update_xaxes(matches="x")
    if x_range is not None:
        figure.update_xaxes(range=list(x_range))
    figure.update_layout(
        height=650,
        hovermode="x unified",
        margin={"l": 55, "r": 20, "t": 35, "b": 45},
        legend={"orientation": "h", "y": 1.04},
        dragmode="zoom",
        template="plotly_white",
        # Plotly keeps a manual zoom/pan across re-renders that share the same `uirevision`,
        # *even when* the new figure asks for a different `x_range` -- so the crop state must be
        # part of the revision key, or toggling "Show local crop" after a manual zoom would look
        # like it does nothing.
        uirevision=f"{data.feature.key.token}:{data.example.series_id}:{'crop' if x_range is not None else 'full'}",
    )
    return figure


def comparison_figure(
    left: ExampleData,
    right: ExampleData,
    *,
    normalized: bool = False,
) -> go.Figure:
    """Build a compact side-by-side raw/activation comparison."""
    figure = make_subplots(
        rows=2,
        cols=2,
        shared_xaxes="columns",
        # Not shared_yaxes="rows": the two features almost never plot the same raw series (see
        # `_comparison_example`'s fallback), so sharing the y-scale flattens whichever panel
        # happens to have the smaller range.
        subplot_titles=(
            f"{left.feature.model} · feature {left.feature.key.feature_id}",
            f"{right.feature.model} · feature {right.feature.key.feature_id}",
        ),
        row_heights=[0.65, 0.35],
        vertical_spacing=0.1,
    )
    for column, data, color in (
        (1, left, "#2563eb"),
        (2, right, "#7c3aed"),
    ):
        raw = np.asarray(data.raw_values, dtype=np.float32)
        if normalized:
            std = float(np.nanstd(raw))
            raw = (raw - float(np.nanmean(raw))) / std if std > 0 else raw
        figure.add_trace(
            go.Scatter(
                x=np.arange(len(raw)),
                y=raw,
                mode="lines",
                name=f"Raw · {data.feature.model}",
                line={"color": color},
                hovertemplate="Time %{x}<br>Value %{y:.5g}<extra></extra>",
            ),
            row=1,
            col=column,
        )
        figure.add_trace(
            go.Scatter(
                x=data.state_x,
                y=data.state_activation,
                mode="lines+markers",
                name=f"Activation · feature {data.feature.key.feature_id}",
                line={"color": "#f59e0b"},
                hovertemplate="Time %{x}<br>Activation %{y:.5g}<extra></extra>",
            ),
            row=2,
            col=column,
        )
    figure.update_xaxes(matches="x")
    figure.update_yaxes(title_text="Normalized value" if normalized else "Raw value", row=1, col=1)
    figure.update_yaxes(rangemode="tozero", row=2, col=1)
    figure.update_yaxes(title_text="Activation", rangemode="tozero", row=2, col=2)
    figure.update_xaxes(title_text="Raw time index", row=2)
    figure.update_layout(
        height=620,
        hovermode="x unified",
        template="plotly_white",
        margin={"l": 55, "r": 20, "t": 65, "b": 45},
        legend={"orientation": "h", "y": -0.12},
        uirevision=f"compare:{left.feature.key.token}:{right.feature.key.token}",
    )
    return figure


def positional_profile_figure(profile: np.ndarray) -> go.Figure:
    """A feature's positional profile: its share of activation mass at each token position.

    The profile is the per-token activation averaged over the feature's stored series and
    L1-normalized (``features/positional.py``), so a position-agnostic feature sits on the dashed
    uniform line ``1/n``.
    """
    n_bins = len(profile)
    figure = go.Figure(
        go.Bar(
            x=np.arange(n_bins),
            y=profile,
            marker_color="#2563eb",
            name="Activation share",
            hovertemplate="Token %{x}<br>Share %{y:.3f}<extra></extra>",
        )
    )
    figure.add_hline(
        y=1 / max(1, n_bins),
        line_dash="dash",
        line_color="#475569",
        annotation_text="uniform 1/n",
        annotation_position="top right",
    )
    figure.update_layout(
        height=260,
        template="plotly_white",
        xaxis_title="Token position",
        yaxis_title="Share of activation",
        margin={"l": 55, "r": 15, "t": 25, "b": 45},
        showlegend=False,
    )
    return figure


def cluster_shape_figure(cluster: ClusterShape) -> go.Figure:
    """One activating-patch shape cluster: its medoid, with the min/max envelope band.

    Values are shape-normalized (~zero-mean, unit-variance patches), the same convention
    ``measure-geometricity`` clusters on and the report's shape browser plots — not raw units.
    """
    x = np.arange(len(cluster.medoid))
    figure = go.Figure()
    if cluster.envelope_lo is not None and cluster.envelope_hi is not None:
        figure.add_trace(
            go.Scatter(x=x, y=cluster.envelope_hi, mode="lines", line={"width": 0}, hoverinfo="skip", showlegend=False)
        )
        figure.add_trace(
            go.Scatter(
                x=x,
                y=cluster.envelope_lo,
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(37,99,235,0.15)",
                name="Min-max envelope",
                hoverinfo="skip",
            )
        )
    figure.add_trace(
        go.Scatter(
            x=x,
            y=cluster.medoid,
            mode="lines",
            name="Medoid",
            line={"color": "#2563eb", "width": 2},
            hovertemplate="Sample %{x}<br>Value %{y:.4g}<extra></extra>",
        )
    )
    figure.update_layout(
        height=320,
        template="plotly_white",
        hovermode="x unified",
        xaxis_title="Sample within patch",
        yaxis_title="Shape-normalized value",
        margin={"l": 55, "r": 15, "t": 25, "b": 45},
        legend={"orientation": "h", "y": 1.1},
    )
    return figure
