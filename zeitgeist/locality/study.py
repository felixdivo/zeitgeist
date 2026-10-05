"""Sweep and compare every way of deciding whether an SAE feature is "local".

The production stage (``zeitgeist features measure-locality``) answers one question with
one fixed recipe: perturb the context, ask whether the latent still fires, and call it
local if an exact one-sided binomial test rejects "it survives at most rho = 0.9 of the
perturbations" at level alpha = 0.05, at the feature's own number of examples (see
:func:`zeitgeist.locality.methods.binomial_local_decision`). The recipe it *used* to run -- a strong
sine modulation plus noise, uncorrected for instance norm, on examples taken in corpus
order -- labelled under 4% of ``batchtopk_encoder_block_2_6x_k8``'s common/dense features local,
surprisingly few for an SAE trained on the *third* encoder block, where features are
expected to be largely token-local. This module is why that recipe changed.

This module runs the same decision across the whole space of choices that recipe fixes,
so the answer can be attributed to a cause rather than to a default:

- **perturbation family** -- ``shuffle`` (permute the context patches), ``modulation``
  (inject a distance-ramped sine + noise), and ``hybrid`` (sample one of those two per copy);
- **strength** -- the modulation's amplitude and the steepness of its distance ramp;
- **readout** -- whether "survived" means the gate stayed open at all, or that the latent
  kept a given share of its clean activation;
- **neighborhood** -- how many patches around the firing patch are preserved;
- **attribution methods** -- input-gradient and attention profiles, which need no
  perturbation at all and yield an effective receptive field per feature.

The instance-norm correction is deliberately *not* one of these dimensions. The sweep that
introduced it settled the question -- an uncorrected perturbation moves the patch it was
asked to preserve -- so it is now unconditional in
:class:`zeitgeist.locality.perturbation.Perturbation` rather than a variant to compare against.

Results accumulate into one tidy frame and serialize into a single
``locality_sweep.h5`` next to the SAE, which :mod:`zeitgeist.locality.study_report`
renders.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sae_lens import SAE

from zeitgeist.data import ActivationHDF5Store
from zeitgeist.io import FeatureFiringIndex, block_id_from_activation_key, group_to_frame, mismatched_attrs
from zeitgeist.io.feature_analysis import frame_to_group, utc_now_iso
from zeitgeist.locality.measure import (
    DEFAULT_LOCALITY_SEED,
    FiringPairs,
    LocalityResult,
    PerturbationLocality,
    clean_activations,
    feature_rows,
    gather_firing_pairs,
    measure_locality,
    per_feature_mean,
)
from zeitgeist.locality.methods import (
    ALPHA,
    DEFAULT_EXAMPLES_PER_FEATURE,
    RHO,
    AttributionProfiles,
    measure_feature_locality_attention,
    measure_feature_locality_gradient,
)
from zeitgeist.locality.perturbation import (
    PERTURBATION_FAMILIES,
    PERTURBATION_RECIPE_REVISION,
    Perturbation,
    build_perturbation,
    perturbation_key,
)
from zeitgeist.models import ModelAdapter
from zeitgeist.report_html import CLUSTER_COLORS

logger = logging.getLogger("locality_study")

STUDY_FILENAME = "locality_sweep.h5"
SCHEMA_VERSION = 1

ATTRIBUTION_FAMILIES = ("gradient", "attention")

# One fixed color per perturbation/attribution family, from the repo's one qualitative palette,
# shared by the study report and the example gallery so a family reads as the same hue in both.
FAMILY_COLORS: dict[str, str] = dict(zip((*PERTURBATION_FAMILIES, *ATTRIBUTION_FAMILIES), CLUSTER_COLORS, strict=False))


@dataclass(frozen=True, slots=True)
class StudyVariant:
    """One named recipe in the sweep, and the perturbation it builds.

    A variant is a callable strategy rather than a registry entry: it carries the
    parameters that distinguish it and knows how to instantiate itself for a given patch
    size, so adding a configuration to the sweep means appending one of these, never
    touching the runner.
    """

    name: str
    family: str
    amplitude_frac: float = 1.0
    temperature: float = 1.0
    noise_frac: float = 0.1
    shuffle_weight: float = 0.5

    def __post_init__(self) -> None:
        if self.family not in PERTURBATION_FAMILIES + ATTRIBUTION_FAMILIES:
            raise ValueError(f"unknown family {self.family!r}")

    @property
    def is_perturbation(self) -> bool:
        return self.family in PERTURBATION_FAMILIES

    def build_perturbation(self, *, patch_size: int, rng: np.random.Generator) -> Perturbation:
        """Instantiate this variant's perturbation.

        A thin wrapper over :func:`zeitgeist.locality.perturbation.build_perturbation`, which is the
        one place a family name becomes an object -- the shipping stage builds through the
        same function, so a change here cannot move production's numbers and vice versa.
        """
        if not self.is_perturbation:
            raise ValueError(f"{self.family!r} is an attribution method, not a perturbation")
        return build_perturbation(
            self.family,
            patch_size=patch_size,
            rng=rng,
            amplitude_frac=self.amplitude_frac,
            temperature=self.temperature,
            noise_frac=self.noise_frac,
            shuffle_weight=self.shuffle_weight,
        )

    def describe(self) -> dict[str, object]:
        """Every field -- each one is a parameter of the recipe, so a new one is recorded the moment it exists."""
        return asdict(self)


def default_variant() -> StudyVariant:
    """The recipe ``zeitgeist features measure-locality`` runs today.

    Also the recipe it ran before this study: the sweep moved the default to ``shuffle`` and
    then back, so this doubles as the anchor every historical locality number was produced
    against. Note it is not reproducible bit-for-bit against the oldest of those numbers -- the
    instance-norm correction they lacked is now unconditional, which is the whole point.

    Kept in step with the CLI's own ``--perturbation`` default by
    ``tests/test_locality_study.py``.
    """
    return StudyVariant(name="modulation_a1.0_t1.0", family="modulation", amplitude_frac=1.0, temperature=1.0)


def core_variants() -> list[StudyVariant]:
    """One variant per family at the baseline strength, plus the attribution methods.

    This is the set the method-agreement question is answered on: it varies only which
    perturbation is applied, holding strength constant.
    """
    variants = [default_variant()]
    for family in PERTURBATION_FAMILIES:
        if family != "modulation":
            variants.append(StudyVariant(name=family, family=family))
    variants += [
        StudyVariant(name="gradient", family="gradient"),
        StudyVariant(name="attention", family="attention"),
    ]
    return variants


def strength_variants(
    amplitudes: Sequence[float] = (0.1, 0.25, 0.5, 1.0),
    temperatures: Sequence[float] = (0.25, 1.0, 4.0),
) -> list[StudyVariant]:
    """The modulation/hybrid strength grid.

    ``amplitude_frac`` is the actual "strength" knob: a dimensionless relative swing on the
    multiplicative channel, scaled by the series' own standard deviation on the additive
    channel. ``temperature`` only steepens the spatial ramp away from the kept patch (a larger
    value reaches full strength closer to it).
    """
    variants: list[StudyVariant] = []
    for amplitude in amplitudes:
        for temperature in temperatures:
            variants.append(
                StudyVariant(
                    name=f"modulation_a{amplitude}_t{temperature}",
                    family="modulation",
                    amplitude_frac=amplitude,
                    temperature=temperature,
                )
            )
        variants.append(StudyVariant(name=f"hybrid_a{amplitude}", family="hybrid", amplitude_frac=amplitude))
    return variants


def select_study_variants(names: Sequence[str], pool: Sequence[StudyVariant]) -> list[StudyVariant]:
    """Subset ``pool`` to ``names``, preserving the pool's order.

    This is how one sweep is split across several devices: each process runs a disjoint slice
    of the same pool into its own file, and :func:`merge_studies` stitches the slices back
    together. Raises ``ValueError`` naming the valid options if a name is not in the pool, so a
    typo fails at argument-parsing time rather than after an hour of compute.
    """
    by_name = {variant.name: variant for variant in pool}
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(f"unknown variant(s) {sorted(unknown)}; pool offers {sorted(by_name)}")
    wanted = set(names)
    return [variant for variant in pool if variant.name in wanted]


def merge_studies(paths: Sequence[str | Path]) -> StudyResults:
    """Concatenate shard studies that swept disjoint variants of one pool.

    The shards must agree on everything that makes their rows comparable -- the feature set and
    the decision parameters -- because the merged frame is analysed as if one process had
    produced it. A variant appearing in two shards is an error rather than a silent duplicate:
    it would double that variant's weight in every count and agreement statistic.
    """
    if not paths:
        raise ValueError("merge_studies needs at least one study path")
    shards = [(Path(path), load_study(path)) for path in paths]

    seen: dict[str, Path] = {}
    for path, results in shards:
        for name in results.features["variant"].astype(str).unique() if not results.features.empty else []:
            if name in seen:
                raise ValueError(f"variant {name!r} appears in both {seen[name]} and {path}")
            seen[name] = path

    reference_path, reference = shards[0]
    for path, results in shards[1:]:
        # Every spec parameter but the variant list -- the one thing shards are meant to split.
        keys = (set(results.spec) | set(reference.spec)) - {"variants"}
        for key in sorted(keys):
            if results.spec.get(key) != reference.spec.get(key):
                raise ValueError(
                    f"{path} has {key}={results.spec.get(key)!r} but {reference_path} has "
                    f"{reference.spec.get(key)!r}; shards must share the decision parameters"
                )
        if not results.features.empty and not reference.features.empty:
            ids = set(results.features["feature_id"].unique())
            reference_ids = set(reference.features["feature_id"].unique())
            if ids != reference_ids:
                raise ValueError(
                    f"{path} studied {len(ids)} features but {reference_path} studied "
                    f"{len(reference_ids)}; shards must share the feature set"
                )

    def _concat(name: str) -> pd.DataFrame:
        frames = [getattr(results, name) for _, results in shards if not getattr(results, name).empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    spec = dict(reference.spec)
    # Each shard's spec lists the variants its rows were computed under, so the merged list is
    # their concatenation -- descriptions, like every other study's spec, never bare names.
    spec["variants"] = [variant for _, results in shards for variant in results.spec.get("variants", [])]
    provenance = dict(reference.provenance)
    provenance["merged_from"] = json.dumps([str(path) for path, _ in shards])
    return StudyResults(features=_concat("features"), examples=_concat("examples"), spec=spec, provenance=provenance)


# StudySpec fields that say how the work is batched, not what is measured: left out of describe(),
# so neither the completeness check nor a resume treats re-batching as a different study.
_NOT_SPEC_PARAMETERS = frozenset({"batch_size", "attribution_batch_size"})


@dataclass(frozen=True, slots=True)
class StudySpec:
    """Everything that defines a study run."""

    variants: list[StudyVariant]
    hops: tuple[int, ...] = (0, 1, 2, 3)
    examples_per_feature: int = DEFAULT_EXAMPLES_PER_FEATURE
    # Spelled out rather than imported, to keep the study free of a CLI import.
    # This field said "corpus" long after the stage moved on, which only stayed invisible because
    # `compare locality-sweep` always passes the value through explicitly — a caller building a
    # spec directly got the superseded recipe.
    example_selection: str = "strongest"
    n_features: int | None = None
    ratio_tolerance: float = 0.5
    rho: float = RHO
    alpha: float = ALPHA
    seed: int = DEFAULT_LOCALITY_SEED
    batch_size: int = 256
    attribution_batch_size: int = 32
    store_examples: bool = True
    erf_coverage: float = 0.95

    def describe(self) -> dict[str, object]:
        """Every parameter field (all but :data:`_NOT_SPEC_PARAMETERS`), in its stored JSON form.

        Read off the dataclass, so a field added later is recorded -- and compared by
        :func:`spec_mismatches` -- without anyone remembering to list it here.
        """
        described = {
            spec_field.name: getattr(self, spec_field.name)
            for spec_field in fields(self)
            if spec_field.name not in _NOT_SPEC_PARAMETERS
        }
        described["hops"] = [int(hop) for hop in self.hops]
        described["variants"] = [variant.describe() for variant in self.variants]
        return described


def _described_variants(spec: Mapping[str, object]) -> dict[str, dict]:
    """``{name: description}`` of a stored spec's variants (bare names from an old merge are skipped)."""
    return {
        str(variant["name"]): dict(variant)
        for variant in spec.get("variants", []) or []
        if isinstance(variant, Mapping) and "name" in variant
    }


def spec_mismatches(stored: Mapping[str, object], spec: StudySpec, *, check_variants: bool = True) -> list[str]:
    """Why a study stored under ``stored`` (its ``spec_json``) does not answer ``spec`` -- empty if it does.

    Every parameter but the variant list must match exactly. Each of ``spec``'s variants must be
    stored under identical parameters; a stored variant ``spec`` did not ask for is no mismatch
    (``--only-variants`` on a finished full sweep is already answered). ``check_variants=False``
    compares the shared parameters only -- the question a resume asks before it looks at
    variants one by one.
    """
    requested = json.loads(json.dumps(spec.describe()))
    requested_variants = requested.pop("variants")
    reasons = mismatched_attrs(stored, requested)
    if check_variants:
        stored_variants = _described_variants(stored)
        reasons += [
            f"variant {variant['name']}: stored {stored_variants.get(variant['name'])!r} != requested {variant!r}"
            for variant in requested_variants
            if stored_variants.get(variant["name"]) != variant
        ]
    return reasons


@dataclass
class StudyResults:
    """Accumulated study output: one tidy per-feature frame plus per-example detail."""

    features: pd.DataFrame
    examples: pd.DataFrame
    spec: dict[str, object] = field(default_factory=dict)
    provenance: dict[str, object] = field(default_factory=dict)


def select_study_features(firing_index: FeatureFiringIndex, n_features: int | None) -> np.ndarray:
    """Pick the common/dense features to study, stratified by firing rate when subsampling.

    The pick is deterministic -- an evenly spaced slice of the firing-rate ranking -- so it
    takes no seed: the same index and ``n_features`` always give the same features.

    Taking the first N frequent ids would bias the sample toward whatever the id order
    correlates with, so a subsample is drawn evenly across the firing-rate ranking; the
    full set is used unchanged when ``n_features`` is ``None`` or covers everything.
    """
    # The common/dense cut from zeitgeist.frequency, the same population `measure-locality` and
    # `measure-geometricity` work on -- not the index's weaker "fired at least once" membership.
    frequent_ids = firing_index.frequent_ids
    if n_features is None or n_features >= len(frequent_ids):
        return frequent_ids
    rates = firing_index.firing_rates[frequent_ids]
    order = frequent_ids[np.argsort(rates, kind="stable")]
    picks = np.linspace(0, len(order) - 1, num=n_features).round().astype(int)
    return np.sort(order[np.unique(picks)])


def run_study(
    activation_store: ActivationHDF5Store,
    firing_index: FeatureFiringIndex,
    adapter: ModelAdapter,
    sae: SAE,
    *,
    spec: StudySpec,
    block_key: str,
    device: str,
    show_progress: bool = False,
    checkpoint_path: Path | None = None,
    resume: bool = True,
) -> StudyResults:
    """Run every variant in ``spec`` and return the accumulated results.

    Perturbation variants are measured once per ``(variant, hop)``; attribution variants
    are measured once in total, because a per-patch profile answers every hop at no extra
    cost. The clean (unperturbed) activations are computed once and shared by all
    perturbation variants -- they do not depend on the perturbation, and recomputing them
    would double the study's cost.

    A full sweep runs for hours, so with ``checkpoint_path`` the accumulated results are
    written after every variant: an interrupted run resumes from the last completed variant
    (unless ``resume`` is off), and a run still in progress can be read for partial results.
    A checkpoint is only resumed from if it was computed under this ``spec``'s parameters
    (:func:`spec_mismatches`); of its variants, one ``spec`` asks for under different
    parameters is recomputed, and the rest are kept with the description they were computed
    under -- the stored spec lists each variant actually in the rows, never the current request
    stamped onto older rows.
    """
    patch_size = adapter.patch_size
    n_patches = int(firing_index.n_tokens)
    feature_ids = select_study_features(firing_index, spec.n_features)
    logger.info("Studying %d features x %d examples", len(feature_ids), spec.examples_per_feature)

    pairs = gather_firing_pairs(
        activation_store,
        firing_index,
        feature_ids,
        spec.examples_per_feature,
        spec.example_selection,
    )
    logger.info("Gathered %d (feature, example) pairs", len(pairs))

    logger.info("Computing clean reference activations for %d pairs", len(pairs))
    clean_reference = clean_activations(
        pairs,
        adapter=adapter,
        sae=sae,
        block_key=block_key,
        device=device,
        batch_size=spec.batch_size,
        show_progress=show_progress,
    )

    feature_rows: list[pd.DataFrame] = []
    example_rows: list[pd.DataFrame] = []
    # name -> the description each variant in the rows was computed under, in row order.
    computed: dict[str, dict] = {}
    if checkpoint_path is not None and resume and Path(checkpoint_path).exists():
        computed, prior_features, prior_examples = _resumable(load_study(checkpoint_path), spec, checkpoint_path)
        feature_rows += [prior_features] if not prior_features.empty else []
        example_rows += [prior_examples] if not prior_examples.empty else []
        logger.info("Resuming from %s; %d variant(s) already done", checkpoint_path, len(computed))

    for variant in spec.variants:
        if variant.name in computed:
            logger.info("Skipping already-computed variant=%s", variant.name)
            continue
        if variant.is_perturbation:
            frames, examples = _run_perturbation_variant(
                variant,
                pairs=pairs,
                adapter=adapter,
                sae=sae,
                spec=spec,
                block_key=block_key,
                device=device,
                feature_ids=feature_ids,
                patch_size=patch_size,
                n_patches=n_patches,
                clean_reference=clean_reference,
                show_progress=show_progress,
            )
            feature_rows.extend(frames)
            example_rows.extend(examples)
        else:
            feature_rows.extend(
                _run_attribution_variant(
                    variant,
                    pairs=pairs,
                    adapter=adapter,
                    sae=sae,
                    spec=spec,
                    block_key=block_key,
                    device=device,
                    feature_ids=feature_ids,
                    show_progress=show_progress,
                )
            )
        computed[variant.name] = variant.describe()
        if checkpoint_path is not None:
            save_study(checkpoint_path, _assemble(feature_rows, example_rows, spec, computed), complete=False)

    return _assemble(feature_rows, example_rows, spec, computed)


def _resumable(prior: StudyResults, spec: StudySpec, path: Path) -> tuple[dict[str, dict], pd.DataFrame, pd.DataFrame]:
    """The part of a checkpointed study ``spec`` can resume from: ``(descriptions, features, examples)``.

    Nothing when the shared parameters differ -- every row would answer a different question.
    Otherwise every stored variant that ``spec`` does not ask for under *different* parameters,
    with the description it was computed under.
    """
    empty = ({}, pd.DataFrame(), pd.DataFrame())
    reasons = spec_mismatches(prior.spec, spec, check_variants=False)
    if reasons:
        logger.warning("Not resuming from %s, it was computed under a different spec: %s", path, "; ".join(reasons))
        return empty
    if prior.features.empty:
        return empty
    stored = _described_variants(prior.spec)
    requested = {variant.name: json.loads(json.dumps(variant.describe())) for variant in spec.variants}
    keep = {
        name: stored[name]
        for name in dict.fromkeys(prior.features["variant"].astype(str))
        if name in stored and requested.get(name, stored[name]) == stored[name]
    }
    dropped = sorted(set(prior.features["variant"].astype(str)) - set(keep))
    if dropped:
        logger.info("Recomputing variant(s) stored under other parameters: %s", ", ".join(dropped))

    def kept(frame: pd.DataFrame) -> pd.DataFrame:
        return frame[frame["variant"].astype(str).isin(keep)] if not frame.empty else frame

    return keep, kept(prior.features), kept(prior.examples)


def _assemble(
    feature_rows: list[pd.DataFrame],
    example_rows: list[pd.DataFrame],
    spec: StudySpec,
    computed: Mapping[str, dict],
) -> StudyResults:
    features = pd.concat(feature_rows, ignore_index=True) if feature_rows else pd.DataFrame()
    examples = pd.concat(example_rows, ignore_index=True) if example_rows else pd.DataFrame()
    # The spec's shared parameters are this run's (a resume only proceeds when they match), but
    # its variant list is what the rows hold, each under the parameters it was computed with.
    described = {**spec.describe(), "variants": list(computed.values())}
    return StudyResults(features=features, examples=examples, spec=described)


def _run_perturbation_variant(
    variant: StudyVariant,
    *,
    pairs: FiringPairs,
    adapter: ModelAdapter,
    sae: SAE,
    spec: StudySpec,
    block_key: str,
    device: str,
    feature_ids: np.ndarray,
    patch_size: int,
    n_patches: int,
    clean_reference: tuple[np.ndarray, np.ndarray],
    show_progress: bool,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    feature_frames: list[pd.DataFrame] = []
    example_frames: list[pd.DataFrame] = []
    # The narrowest preserved neighborhood, not literally 0 -- a sweep over e.g. --hops 1 --hops 2
    # never measures hop 0 at all, and storing nothing there emptied /examples and silently
    # dropped the report's whole marginality section. examples.build_example_gallery makes the same choice.
    smallest_hop = min(spec.hops)
    for hop in spec.hops:
        # One generator key per (variant, hop), keyed by the variant's *name* rather than
        # by anything about where the work runs, so a run is reproducible regardless of how
        # the variants are sharded across devices -- see perturbation.perturbation_key.
        seed_key = perturbation_key(spec.seed, variant.name, hop)
        perturbation = variant.build_perturbation(patch_size=patch_size, rng=np.random.default_rng(seed_key))
        method = PerturbationLocality(
            perturbation=perturbation,
            num_hops=hop,
            batch_size=spec.batch_size,
            # Both readouts come back from measure_locality; "fired" only names the primary one.
            readout="fired",
            ratio_tolerance=spec.ratio_tolerance,
            # Without this, measure_locality draws sequentially from one shared stream and a
            # feature's perturbation depends on its position among the pairs in this call --
            # see the L4 bug: default_variant()'s row then wasn't the stage's own realization,
            # and a --n-features subsample perturbed a shared feature differently than a full
            # sweep would.
            seed_key=seed_key,
        )
        logger.info("variant=%s hop=%d", variant.name, hop)
        result = measure_locality(
            pairs,
            adapter,
            method=method,
            feature_ids=feature_ids,
            n_patches=n_patches,
            sae=sae,
            block_key=block_key,
            device=device,
            rho=spec.rho,
            alpha=spec.alpha,
            clean_reference=clean_reference,
            show_progress=show_progress,
        )
        feature_frames.append(_summarize_perturbation(variant, hop, result))
        if spec.store_examples and hop == smallest_hop and result.details is not None:
            example_frames.append(_example_frame(variant, hop, result))
    return feature_frames, example_frames


def _nanmedian(values: np.ndarray, *, rows: bool = False) -> np.ndarray | float:
    """Median over the finite entries, ``nan`` for an all-NaN slice, and never a warning.

    ``np.errstate`` does not suppress ``np.nanmedian``'s "All-NaN slice encountered": that
    is a ``warnings.warn``, not an IEEE floating-point flag. Dropping the empty slices
    before reducing is both the fix and the honest answer. With ``rows`` the reduction runs
    per row of a 2-D array; otherwise it reduces the whole array to a scalar.
    """
    values = np.asarray(values, dtype=np.float64)
    defined = np.isfinite(values)
    if not rows:
        return float(np.median(values[defined])) if defined.any() else float("nan")
    populated = np.flatnonzero(defined.any(axis=1))
    out = np.full(len(values), np.nan, dtype=np.float64)
    if populated.size:
        out[populated] = np.nanmedian(values[populated], axis=1)
    return out


def per_feature_median(values: np.ndarray, pair_feature_ids: np.ndarray, feature_ids: np.ndarray) -> np.ndarray:
    """Median of each feature's finite per-pair ``values``, ``nan`` for a feature with none, aligned to ``feature_ids``.

    One ``groupby`` rather than a mask per feature (O(features x pairs)); pandas skips NaN and
    returns NaN for an all-NaN group without the warning ``np.nanmedian`` raises there.
    """
    values = pd.Series(np.asarray(values, dtype=np.float64))
    medians = values.groupby(np.asarray(pair_feature_ids, dtype=np.int64)).median()
    return medians.reindex(np.asarray(feature_ids, dtype=np.int64)).to_numpy(dtype=np.float64)


def _verdict(is_local: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """A stored verdict column: 1.0 local, 0.0 not local, ``nan`` where the feature was never measured.

    Float rather than bool because unmeasured is not non-local: a feature with no scored example
    for a readout (none indexed, or -- under the ratio readout -- none whose clean activation
    fired) has no verdict, and a ``False`` would count it as evidence of globality.
    """
    return np.where(measured, np.asarray(is_local, dtype=np.float32), np.float32(np.nan)).astype(np.float32)


def _summarize_perturbation(variant: StudyVariant, hop: int, result: LocalityResult) -> pd.DataFrame:
    """One ``(variant, hop)`` run as one row per feature, under both readouts.

    The counts, means and binomial verdicts are :func:`zeitgeist.locality.measure.measure_locality`'s
    own (its ``fired``/``ratio`` readouts), not re-derived here; only the per-feature median
    activation ratio is study-specific.
    """
    ids = result.feature_ids
    if result.details is not None:
        median_ratio = per_feature_median(_nanmedian(result.details.act_ratio, rows=True), result.pair_feature_ids, ids)
    else:
        median_ratio = np.full(len(ids), np.nan)
    fired, ratio = result.fired, result.ratio

    # shuffle has neither knob (PermutePatches ignores both); reporting the constructor's
    # default 1.0 would plant a meaningless point on the strength-sweep plots (_strength_figures
    # drops nan rows per knob, so this is also what keeps shuffle out of them).
    has_strength = variant.family != "shuffle"
    return pd.DataFrame(
        {
            "variant": variant.name,
            "family": variant.family,
            "amplitude_frac": np.float32(variant.amplitude_frac) if has_strength else np.float32(np.nan),
            "temperature": np.float32(variant.temperature) if has_strength else np.float32(np.nan),
            "hop": np.int16(hop),
            "feature_id": ids.astype(np.int64),
            # Every example is a "fired" trial (frac_still_fires is never undefined), so this
            # is the feature's example count; the ratio readout may score fewer.
            "n_examples": fired.example_counts,
            "frac_still_fires": fired.scores.astype(np.float32),
            "frac_activation_kept": ratio.scores.astype(np.float32),
            "median_act_ratio": median_ratio.astype(np.float32),
            "p_value_fired": fired.p_values,
            "p_value_ratio": ratio.p_values,
            "is_local_fired": _verdict(fired.is_local, fired.measured),
            "is_local_ratio": _verdict(ratio.is_local, ratio.measured),
            "is_local_erf": np.float32(np.nan),  # receptive-field verdict is attribution-only
            "attr_frac_within": np.float32(np.nan),
            "attr_erf_radius": np.float32(np.nan),
            "attr_mean_distance": np.float32(np.nan),
            "attr_entropy": np.float32(np.nan),
        }
    )


def _example_frame(variant: StudyVariant, hop: int, result: LocalityResult) -> pd.DataFrame:
    """Per-example detail, kept so survival can be related to how marginal a firing was."""
    scores = result.details
    return pd.DataFrame(
        {
            "variant": variant.name,
            "family": variant.family,
            "hop": np.int16(hop),
            "feature_id": result.pair_feature_ids.astype(np.int64),
            "clean_act": scores.clean_act.astype(np.float32),
            "clean_pre_act": scores.clean_pre_act.astype(np.float32),
            "act": scores.act[:, 0].astype(np.float32),
            "pre_act": scores.pre_act[:, 0].astype(np.float32),
            "fired": scores.fired[:, 0],
            # A copy the perturbation could not change at all (a constant series, say):
            # counted as a survival by the readout, but not evidence of locality.
            "unchanged": scores.unchanged[:, 0],
        }
    )


def _run_attribution_variant(
    variant: StudyVariant,
    *,
    pairs,
    adapter: ModelAdapter,
    sae: SAE,
    spec: StudySpec,
    block_key: str,
    device: str,
    feature_ids: np.ndarray,
    show_progress: bool,
) -> list[pd.DataFrame]:
    """Measure a gradient/attention profile once and read every hop off it.

    One row per entry of ``feature_ids`` -- the study's feature set, the same one the perturbation
    variants report on -- so every variant covers the same features (which :func:`merge_studies`
    requires of shards); a feature with no pairs gets ``nan`` throughout, verdicts included.
    """
    logger.info("variant=%s (attribution, all hops from one pass)", variant.name)
    if variant.family == "gradient":
        profiles = measure_feature_locality_gradient(
            pairs.signals,
            adapter=adapter,
            sae=sae,
            feature_ids=pairs.feature_ids,
            block_key=block_key,
            device=device,
            firing_tokens=pairs.firing_tokens,
            batch_size=spec.attribution_batch_size,
            show_progress=show_progress,
        )
    else:
        profiles = measure_feature_locality_attention(
            pairs.signals,
            adapter=adapter,
            firing_tokens=pairs.firing_tokens,
            device=device,
            n_layers=block_id_from_activation_key(block_key) + 1,
            rollout=True,
            batch_size=spec.attribution_batch_size,
            show_progress=show_progress,
        )

    feature_ids = np.asarray(feature_ids, dtype=np.int64)
    pair_ids = pairs.feature_ids
    # Hop-independent, so reduced once: the effective radius, mean distance and entropy.
    erf = per_feature_median(profiles.erf_radius(spec.erf_coverage), pair_ids, feature_ids)
    mean_distance, _ = per_feature_mean(profiles.mean_distance(), pair_ids, feature_ids)
    entropy, _ = per_feature_mean(profiles.entropy(), pair_ids, feature_ids)
    rows = feature_rows(pair_ids, feature_ids)
    n_examples = np.bincount(rows[rows >= 0], minlength=len(feature_ids)).astype(np.int64)
    measured = n_examples > 0

    frames: list[pd.DataFrame] = []
    for hop in spec.hops:
        within, _ = per_feature_mean(profiles.fraction_within(hop), pair_ids, feature_ids)
        within_local = _verdict(AttributionProfiles.is_local(within, rho=spec.rho), measured)
        frames.append(
            pd.DataFrame(
                {
                    "variant": variant.name,
                    "family": variant.family,
                    "amplitude_frac": np.float32(np.nan),
                    "temperature": np.float32(np.nan),
                    "hop": np.int16(hop),
                    "feature_id": feature_ids.astype(np.int64),
                    "n_examples": n_examples,
                    "frac_still_fires": np.float32(np.nan),
                    "frac_activation_kept": np.float32(np.nan),
                    "median_act_ratio": np.float32(np.nan),
                    "p_value_fired": np.float64(np.nan),
                    "p_value_ratio": np.float64(np.nan),
                    # The attribution analogue of "the latent still fires when only +/-hop is kept"
                    # is "at least rho of the attributed mass already lies inside +/-hop". Both
                    # readouts use it, so an attribution variant sits in the same columns as a
                    # perturbation one; ``is_local_erf`` is the stricter receptive-field statement.
                    "is_local_fired": within_local,
                    "is_local_ratio": within_local,
                    "is_local_erf": _verdict(AttributionProfiles.is_within_receptive_field(erf, hop), measured),
                    "attr_frac_within": within.astype(np.float32),
                    "attr_erf_radius": erf.astype(np.float32),
                    "attr_mean_distance": mean_distance.astype(np.float32),
                    "attr_entropy": entropy.astype(np.float32),
                }
            )
        )
    return frames


def save_study(path: Path, results: StudyResults, *, complete: bool = True) -> Path:
    """Write the whole study to one HDF5 file (``/features`` + ``/examples``).

    ``complete`` is recorded in the file's attrs. A mid-run checkpoint writes ``False`` so a
    later run can tell a partial file (resume it) from a finished one (leave it alone); it is
    otherwise a fully readable study that can be reported on as-is.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        for key, value in results.provenance.items():
            file.attrs[key] = value
        file.attrs["schema_version"] = SCHEMA_VERSION
        file.attrs["recipe_revision"] = PERTURBATION_RECIPE_REVISION
        file.attrs["complete"] = bool(complete)
        file.attrs["built_at"] = utc_now_iso()
        file.attrs["spec_json"] = json.dumps(results.spec)
        for name, frame in (("features", results.features), ("examples", results.examples)):
            if frame.empty:
                continue
            frame_to_group(file, name, frame, compressed=True)
    return path


def load_study(path: Path) -> StudyResults:
    """Read back a study written by :func:`save_study`."""
    with h5py.File(Path(path), "r") as file:
        frames = {}
        for name in ("features", "examples"):
            if name not in file:
                frames[name] = pd.DataFrame()
                continue
            frames[name] = group_to_frame(file[name])
        spec = json.loads(file.attrs.get("spec_json", "{}"))
        provenance = {key: value for key, value in file.attrs.items() if key != "spec_json"}
    return StudyResults(features=frames["features"], examples=frames["examples"], spec=spec, provenance=provenance)


def study_is_complete(path: str | Path, spec: StudySpec) -> bool:
    """True iff ``path`` holds a study that ran to completion, under the current perturbation recipe, for ``spec``.

    The first two checks read absence oppositely, deliberately. A missing ``complete`` predates
    checkpointing, when a file was only ever written once it had finished, so it means
    complete. A missing or stale ``recipe_revision`` means the study was built under
    semantics this codebase no longer has, which is the one thing ``complete`` must not
    paper over. Last, the stored ``spec_json`` must answer ``spec`` (:func:`spec_mismatches`):
    a finished study for other hops, features, seed or variants is not this one.
    """
    path = Path(path)
    if not path.exists():
        return False
    with h5py.File(path, "r") as file:
        if file.attrs.get("recipe_revision") != PERTURBATION_RECIPE_REVISION:
            return False
        if not bool(file.attrs.get("complete", True)):
            return False
        stored = json.loads(file.attrs.get("spec_json", "{}"))
    reasons = spec_mismatches(stored, spec)
    if reasons:
        logger.info(
            "%s holds a finished study for a different spec, so it is recomputed (wholly if a shared "
            "parameter differs, else just the differing variants): %s",
            path,
            "; ".join(reasons),
        )
    return not reasons


def resolve_study_path(sae_path: str | Path) -> Path:
    """``<SAE>/locality_sweep/locality_sweep.h5`` for an SAE directory, or the file itself."""
    path = Path(sae_path)
    if path.suffix == ".h5":
        return path
    return path / "locality_sweep" / STUDY_FILENAME


__all__ = [
    "ATTRIBUTION_FAMILIES",
    "FAMILY_COLORS",
    "PERTURBATION_FAMILIES",
    "STUDY_FILENAME",
    "StudyResults",
    "StudySpec",
    "StudyVariant",
    "core_variants",
    "default_variant",
    "load_study",
    "merge_studies",
    "resolve_study_path",
    "run_study",
    "save_study",
    "select_study_features",
    "select_study_variants",
    "spec_mismatches",
    "strength_variants",
    "study_is_complete",
]
