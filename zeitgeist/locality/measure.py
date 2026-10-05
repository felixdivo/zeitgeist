"""High-level orchestration for measuring SAE feature locality.

:func:`measure_locality` classifies a batch of features on already-gathered firing examples;
:func:`run_locality_measurement` is the production stage built on it -- the hop loop sharded
over one worker process per device, resumable, persisted as the ``/locality`` group.

The stage's defaults were revised over several rounds, each argued for by the sweep in
``docs/locality_measures.md`` and now documented at its own flag in
``zeitgeist features measure-locality``: the perturbation family (``modulation`` -> ``shuffle`` ->
back to ``modulation``, see ``--perturbation``), the example-selection policy (``corpus`` ->
``strongest``, see ``--example-selection``), and the instance-norm confound fix, which stopped
being a choice at all and is now unconditional in every
:class:`~zeitgeist.locality.perturbation.Perturbation` (see that class's docstring).
"""

import json
import logging
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from sae_lens import SAE

from zeitgeist.data import ActivationHDF5Store, extract_univariate_signal
from zeitgeist.features.summary import hop_scope_label
from zeitgeist.io import (
    FIRING_GROUP,
    NONLOCAL_SCOPE,
    SAE_WEIGHTS_FILENAME,
    FeatureFiringIndex,
    assert_inference_checkpoint,
    atomic_savez,
    group_exists,
    load_feature_firing_index,
    load_sae_cfg_json,
    load_sae_for_inference,
    read_group_attrs,
    read_sae_provenance,
    save_locality_results,
    stale_group_reasons,
)
from zeitgeist.io.feature_analysis import file_sha256, stamp_group_attrs
from zeitgeist.io.shards import load_part, next_attempt, part_file, part_paths, prepare_parts_dir, run_shards
from zeitgeist.locality.methods import (
    ALPHA,
    BETA,
    DEFAULT_CRITICAL_COUNT,
    DEFAULT_EXAMPLES_PER_FEATURE,
    RHO,
    RHO1,
    PerturbationScores,
    binomial_local_decision,
    measure_feature_locality_perturbation,
)
from zeitgeist.locality.perturbation import (
    PERTURBATION_RECIPE_REVISION,
    Perturbation,
    build_perturbation,
    perturbation_key,
)
from zeitgeist.models import ModelAdapter, adapter_class_for, load_adapter
from zeitgeist.saes.capture import run_signals_through_sae

logger = logging.getLogger(__name__)
# The stage's own progress lines log under the name `features analyze` and the CLI have always used.
_stage_logger = logging.getLogger("measure_locality")

Readout = Literal["fired", "ratio"]

# The perturbation seed every entry point defaults to -- `features analyze`'s shared --seed, which is
# what produced every stored /locality -- so a standalone `measure-locality` or `compare
# locality-sweep` run reproduces the pipeline's own realization unless told otherwise.
DEFAULT_LOCALITY_SEED = 42


@dataclass(frozen=True, slots=True)
class PerturbationLocality:
    """Configuration for locality measured by stability under perturbation.

    ``readout`` picks what counts as "the feature survived" on one perturbed copy:

    - ``"fired"``: the latent is still selected by the SAE's gate (activation > 0). This
      is the original criterion, and it is all-or-nothing -- a latent that fires only
      marginally on its own clean input (which is common: most indexed firing examples sit
      just above the JumpReLU threshold) flips to 0 on the slightest disturbance.
    - ``"ratio"``: the latent keeps at least ``ratio_tolerance`` of its clean activation.
      This grades the same event continuously and is far less sensitive to how marginal
      the chosen firing examples happen to be.

    Either way each copy is a Bernoulli trial, so the binomial test is unchanged.
    """

    perturbation: Perturbation
    n_perturbations: int = 1
    num_hops: int = 0
    batch_size: int = 256
    readout: Readout = "fired"
    ratio_tolerance: float = 0.5
    seed_key: Sequence[int] | None = None

    def __post_init__(self) -> None:
        if self.num_hops < 0:
            raise ValueError(f"num_hops must be non-negative, got {self.num_hops}")
        if self.readout not in ("fired", "ratio"):
            raise ValueError(f"readout must be 'fired' or 'ratio', got {self.readout!r}")


@dataclass(frozen=True, slots=True)
class ReadoutResult:
    """One readout's per-feature reduction of a perturbation run, aligned to the result's ``feature_ids``.

    ``example_counts`` is each feature's number of *scored* examples -- the ``n`` its binomial
    test actually ran at. Under the ratio readout that excludes examples whose clean activation
    was 0, for which the ratio is undefined rather than failed. ``scores`` is the mean per-example
    score and ``p_values`` the exact binomial p-value, both ``nan`` for a feature with no scored
    example; ``is_local`` is ``False`` there, so read it together with :attr:`measured`.
    """

    scores: np.ndarray
    example_counts: np.ndarray
    is_local: np.ndarray
    p_values: np.ndarray

    @property
    def measured(self) -> np.ndarray:
        """Features with at least one scored example -- the only ones ``is_local`` is a verdict for."""
        return self.example_counts > 0


@dataclass(frozen=True, slots=True)
class LocalityResult:
    """Per-feature locality results under both readouts, plus the underlying per-example scores.

    Both readouts are reduced from the same perturbed copies in one place, so a caller reporting
    them side by side (``compare locality-sweep``) reuses these numbers instead of re-deriving
    them; ``readout`` names the one the method asked for, which :attr:`scores`,
    :attr:`example_counts` and :attr:`categories` read from.
    """

    feature_ids: np.ndarray
    fired: ReadoutResult
    ratio: ReadoutResult
    readout: Readout
    pair_feature_ids: np.ndarray
    details: PerturbationScores | None = None

    @property
    def chosen(self) -> ReadoutResult:
        return self.fired if self.readout == "fired" else self.ratio

    @property
    def scores(self) -> np.ndarray:
        return self.chosen.scores

    @property
    def example_counts(self) -> np.ndarray:
        return self.chosen.example_counts

    @property
    def categories(self) -> np.ndarray:
        """``"local"``/``"global"`` per feature under the chosen readout, ``""`` where unmeasured."""
        chosen = self.chosen
        verdicts = np.where(chosen.is_local, "local", "global")
        return np.where(chosen.measured, verdicts, "").astype("<U8")


def feature_rows(pair_feature_ids: np.ndarray, feature_ids: np.ndarray) -> np.ndarray:
    """Each pair's row in ``feature_ids`` (``-1`` for a pair whose feature is not listed), in O(n log n)."""
    pair_feature_ids = np.asarray(pair_feature_ids, dtype=np.int64)
    feature_ids = np.asarray(feature_ids, dtype=np.int64)
    if not len(feature_ids):
        return np.full(len(pair_feature_ids), -1, dtype=np.int64)
    order = np.argsort(feature_ids, kind="stable")
    sorted_ids = feature_ids[order]
    position = np.minimum(np.searchsorted(sorted_ids, pair_feature_ids), len(sorted_ids) - 1)
    return np.where(sorted_ids[position] == pair_feature_ids, order[position], -1).astype(np.int64)


def per_feature_mean(
    values: np.ndarray, pair_feature_ids: np.ndarray, feature_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(mean, count)`` of each feature's finite per-pair ``values``; ``nan`` mean where the count is 0.

    One :func:`numpy.bincount` pass rather than a ``pair_feature_ids == feature_id`` scan per
    feature, which is O(features x pairs) and dominated the stage's bookkeeping on a full SAE.
    Non-finite values are not counted -- under the ratio readout they are the examples whose
    ratio is undefined, which are dropped rather than scored as failures.
    """
    rows = feature_rows(pair_feature_ids, feature_ids)
    values = np.asarray(values, dtype=np.float64)
    keep = (rows >= 0) & np.isfinite(values)
    n = len(feature_ids)
    counts = np.bincount(rows[keep], minlength=n).astype(np.int64)
    sums = np.bincount(rows[keep], weights=values[keep], minlength=n)
    means = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return means, counts


def _readout_result(
    pair_scores: np.ndarray,
    pair_feature_ids: np.ndarray,
    feature_ids: np.ndarray,
    *,
    n_perturbations: int,
    rho: float,
    alpha: float,
) -> ReadoutResult:
    """Reduce one readout's per-pair scores to per-feature means and binomial verdicts."""
    means, counts = per_feature_mean(pair_scores, pair_feature_ids, feature_ids)
    # Every scored example contributed n_perturbations Bernoulli trials.
    trials = counts * n_perturbations
    successes = np.rint(np.nan_to_num(means) * trials).astype(np.int64)
    is_local, p_values = binomial_local_decision(successes, trials, rho=rho, alpha=alpha)
    return ReadoutResult(scores=means.astype(np.float32), example_counts=counts, is_local=is_local, p_values=p_values)


@dataclass(frozen=True, slots=True)
class FiringPairs:
    """The ``(feature, firing example)`` pairs a locality measurement runs on.

    ``signals`` are the raw series, ``feature_ids`` the latent under test for each, and
    ``firing_tokens`` the token whose activation is read -- all in one flat, parallel
    order. The order is a deterministic function of the feature ids and the requested
    example count, so a caller sweeping several methods over the same features measures
    exactly the same examples every time and may cache per-pair work across runs.
    """

    signals: list[np.ndarray]
    feature_ids: np.ndarray
    firing_tokens: np.ndarray

    def __len__(self) -> int:
        return len(self.signals)


def gather_firing_pairs(
    activation_store: ActivationHDF5Store,
    firing_index: FeatureFiringIndex,
    feature_ids: list[int] | np.ndarray,
    examples_per_feature: int,
    example_selection: str = "corpus",
) -> FiringPairs:
    """Collect each feature's indexed firing examples and their raw series.

    The firing token of an example is the token where that feature activates most strongly
    in that series. Features the index has no examples for contribute no pairs.
    ``example_selection`` picks *which* of the stored examples are used when the index
    holds more than ``examples_per_feature`` of them; see :data:`zeitgeist.io.EXAMPLE_SELECTIONS`.
    """
    ids = np.asarray(feature_ids, dtype=np.int64)
    hits_by_feature = firing_index.hits_for_many(ids.tolist(), n=examples_per_feature, selection=example_selection)
    pair_feature_ids: list[int] = []
    signals: list[np.ndarray] = []
    firing_tokens: list[int] = []
    for feature_id in ids:
        for hit in hits_by_feature[int(feature_id)]:
            pair_feature_ids.append(int(feature_id))
            signals.append(extract_univariate_signal(activation_store.sig_ds, hit.series_id))
            firing_tokens.append(hit.peak_token)
    return FiringPairs(
        signals=signals,
        feature_ids=np.asarray(pair_feature_ids, dtype=np.int64),
        firing_tokens=np.asarray(firing_tokens, dtype=np.int64),
    )


def clean_activations(
    pairs: FiringPairs,
    *,
    adapter: ModelAdapter,
    sae: SAE,
    block_key: str,
    device: str,
    batch_size: int = 256,
    show_progress: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Activations of the *unperturbed* series, as ``(act, pre_act)`` per pair.

    The clean pass does not depend on the perturbation or on how much of the context a
    measurement preserves, so a caller sweeping hops or perturbation variants over the
    same pairs computes this once and passes it back as ``clean_reference`` -- which is
    half of the forward work when each pair contributes a single perturbed copy.

    It doubles as an end-to-end check: these pairs came out of the offline firing index
    *because* they fired, so a low re-fire rate means this readout and the index disagree.
    """
    acts, pre_acts = run_signals_through_sae(
        pairs.signals,
        adapter=adapter,
        sae=sae,
        feature_ids=pairs.feature_ids,
        firing_tokens=pairs.firing_tokens,
        block_key=block_key,
        device=device,
        batch_size=batch_size,
        show_progress=show_progress,
        return_pre_acts=True,
    )
    fired = float((acts > 0).mean()) if len(acts) else 1.0
    if fired < 0.99:
        logger.warning(
            "Only %.1f%% of indexed firing examples still fire on a clean re-run; "
            "the readout may not reproduce the firing index.",
            100 * fired,
        )
    return acts, pre_acts


def measure_locality(
    pairs: FiringPairs,
    adapter: ModelAdapter,
    *,
    method: PerturbationLocality,
    feature_ids: list[int] | np.ndarray,
    n_patches: int,
    sae: SAE,
    block_key: str,
    device: str = "cpu",
    rho: float = RHO,
    alpha: float = ALPHA,
    clean_reference: tuple[np.ndarray, np.ndarray] | None = None,
    show_progress: bool = False,
) -> LocalityResult:
    """Measure and classify locality for a collection of SAE features.

    ``pairs`` are the ``(feature, firing example)`` pairs to measure, from
    :func:`gather_firing_pairs`. They are taken rather than gathered here so that a caller
    sweeping several methods, hops or variants over the same features reads the corpus once
    and reuses the result; ``feature_ids`` lists the features to report on, including any the
    pairs have no examples for (they receive ``nan`` and an empty category).

    Every example is a Bernoulli trial, so the verdict comes from the exact one-sided
    binomial test evaluated at each feature's *own* number of scored examples (see
    :func:`zeitgeist.locality.methods.binomial_local_decision`) -- features with fewer
    indexed examples than requested are therefore tested at their true level rather than
    against a sample-size-specific fraction. There is no fraction threshold anywhere in
    this decision. Both readouts are reduced (``method.readout`` only picks which one
    :attr:`LocalityResult.categories` reports), since they cost nothing extra once the
    perturbed copies have been scored.

    The attribution methods (attention, gradient) deliberately do *not* run through here:
    they produce a full per-patch profile that answers every hop at once, so
    :mod:`zeitgeist.locality.study` calls them directly and reads the verdict off
    :class:`~zeitgeist.locality.methods.AttributionProfiles`.
    """
    ids = np.asarray(feature_ids, dtype=np.int64)
    signals, pair_ids, tokens = pairs.signals, pairs.feature_ids, pairs.firing_tokens
    details: PerturbationScores | None = None
    if signals:
        details = measure_feature_locality_perturbation(
            signals,
            perturbation=method.perturbation,
            keep_patches=keep_patch_windows(tokens, n_patches, method.num_hops),
            feature_ids=pair_ids,
            firing_tokens=tokens,
            n_perturbations=method.n_perturbations,
            adapter=adapter,
            sae=sae,
            block_key=block_key,
            device=device,
            batch_size=method.batch_size,
            show_progress=show_progress,
            clean_reference=clean_reference,
            seed_key=method.seed_key,
        )
        fired_scores = details.frac_still_fires
        ratio_scores = details.frac_ratio_above(method.ratio_tolerance)
        _warn_on_degenerate_series(details)
    else:
        fired_scores = ratio_scores = np.empty(0, dtype=np.float32)

    def reduce(pair_scores: np.ndarray) -> ReadoutResult:
        return _readout_result(pair_scores, pair_ids, ids, n_perturbations=method.n_perturbations, rho=rho, alpha=alpha)

    return LocalityResult(
        feature_ids=ids,
        fired=reduce(fired_scores),
        ratio=reduce(ratio_scores),
        readout=method.readout,
        pair_feature_ids=np.asarray(pair_ids, dtype=np.int64),
        details=details,
    )


def _warn_on_degenerate_series(details: PerturbationScores) -> None:
    """Report copies the perturbation could not actually change.

    A constant series has no variance for the modulation to scale by and nothing for the
    shuffle to reorder, so the perturbed copy comes back bit-identical and the latent
    "survives" it trivially. Left silent, those copies are counted as successes and can
    carry a feature over the binomial bar on no evidence at all.
    """
    share = float(details.unchanged.mean()) if details.unchanged.size else 0.0
    if share > 0:
        logger.warning(
            "%.2f%% of perturbed copies came back identical to their clean series "
            "(degenerate, e.g. constant, input): those copies are counted as survivals but "
            "are not evidence of locality.",
            100 * share,
        )


def keep_patch_windows(firing_tokens: np.ndarray, n_patches: int, num_hops: int) -> list[list[int]]:
    """Patch indices preserved around each firing token, in the block convention.

    Token ``t`` is ``signal[t * patch_size : (t + 1) * patch_size]`` -- see
    :mod:`zeitgeist.io.token_alignment`.
    """
    return [
        list(range(max(0, int(token) - num_hops), min(n_patches, int(token) + num_hops + 1))) for token in firing_tokens
    ]


# --- The production stage: sharded, resumable, persisted as /locality --------------------------

# LocalityConfig fields that say how the work was spread, not what was asked -- left out of
# run_parameters() so that re-batching never invalidates a stored answer.
_NOT_RUN_PARAMETERS = frozenset({"feature_batch_size", "model_batch_size"})


@dataclass(frozen=True, kw_only=True)
class LocalityConfig:
    """The knobs of one ``/locality`` measurement -- what it asks, and how big the batches are.

    ``model_id`` / ``inference_dtype`` left ``None`` are resolved by
    :func:`run_locality_measurement` -- the model from the SAE checkpoint's provenance, the dtype
    from that model's adapter -- before :meth:`run_parameters` is taken.

    The defaults are the pipeline's recipe -- what ``features analyze`` measures and
    ``features measure-locality``'s flags default to; why each is what it is lives at that flag.
    """

    max_hops: int = 3
    perturbation: str = "modulation"
    amplitude_frac: float = 1.0
    temperature: float = 1.0
    noise_frac: float = 0.1
    example_selection: str = "strongest"
    readout: str = "fired"
    ratio_tolerance: float = 0.5
    seed: int = DEFAULT_LOCALITY_SEED
    model_id: str | None = None
    inference_dtype: str | None = None
    feature_batch_size: int = 256
    model_batch_size: int = 512

    def run_parameters(self) -> dict[str, object]:
        """The knobs that decide what this run measures, in the form they are stored and compared in.

        Every field except :data:`_NOT_RUN_PARAMETERS`, read off the dataclass so a new knob is
        part of the staleness check the moment it is added. ``model_id``/``inference_dtype`` must
        be resolved first (see :func:`run_locality_measurement`): an unresolved ``None`` cannot be
        stored, and would never compare equal to a resolved stored value.

        These are the *request*, not the resolved perturbation: ``perturbation_json`` records what
        ``describe()`` made of it, but that needs the model's patch size and so is only knowable
        once a worker has loaded the pipeline -- far too late to decide whether to start one.

        Deliberately not everything in ``/locality``'s attrs: ``devices`` and ``model_batch_size``
        say how the work was spread, not what was asked, and re-running on two GPUs instead of one
        must not invalidate a stored answer. Since the seed is now keyed per
        ``(seed, perturbation, hop, feature)`` rather than per shard, that is true of the numbers too.

        The binomial design (``rho``/``alpha``/``rho1``/``beta``) is fixed rather than a field,
        but it decides every verdict, so it is part of the question. ``recipe_revision`` belongs
        here for the opposite reason the rest of this dict exists: the knobs can be
        byte-identical while what they mean underneath has changed, and no combination of them
        can express that on its own. What the run *read* -- which firing index, which SAE weights
        -- is not a knob either; :func:`locality_input_identity` adds it.
        """
        return {
            **{
                field.name: getattr(self, field.name) for field in fields(self) if field.name not in _NOT_RUN_PARAMETERS
            },
            "rho": RHO,
            "alpha": ALPHA,
            "rho1": RHO1,
            "beta": BETA,
            "recipe_revision": PERTURBATION_RECIPE_REVISION,
        }


# run_parameters keys added after /locality groups already existed on disk: the input identity
# (locality_input_identity) and the binomial design. A group that predates them is accepted once
# and stamped (``accept_absent`` in run_locality_measurement), so no checkpoint is re-measured for it.
_LATER_RUN_PARAMETERS = frozenset({"firing_index_built_at", "sae_weights_sha256", "rho", "alpha", "rho1", "beta"})


def locality_input_identity(sae_path: Path) -> dict[str, str]:
    """Which firing index and SAE weights a ``/locality`` measurement reads, for its staleness key.

    The knobs in :meth:`LocalityConfig.run_parameters` can be unchanged while the inputs beneath
    them are not: ``build-index --force`` rewrites ``/firing_index`` (a different example set, so
    different trials) and a retrained SAE replaces the weights in place. ``/firing_index``'s
    ``built_at`` changes on every rebuild, and the weights are pinned by content hash the same way
    ``build-index`` pins them (``""`` when either is absent).
    """
    weights_path = Path(sae_path) / SAE_WEIGHTS_FILENAME
    return {
        "firing_index_built_at": str(read_group_attrs(sae_path, FIRING_GROUP).get("built_at", "")),
        "sae_weights_sha256": file_sha256(weights_path) if weights_path.exists() else "",
    }


@dataclass(frozen=True)
class _WorkerConfig:
    worker_id: int
    device: str
    feature_ids: np.ndarray
    sae_path: str
    hdf5_path: str
    activation_key: str
    model_id: str
    inference_dtype: str
    feature_batch_size: int
    model_batch_size: int
    examples_per_feature: int
    seed: int
    max_hops: int
    part_path: str
    # Every part file an earlier attempt left behind, whichever worker (and device count) wrote
    # it: the worker resumes each of its features from the furthest-along row any of them holds.
    resume_from: tuple[str, ...]
    perturbation: str
    amplitude_frac: float
    temperature: float
    noise_frac: float
    example_selection: str
    readout: str
    ratio_tolerance: float
    # What this run is asking, in the form LocalityConfig.run_parameters and the /locality
    # staleness check compare it in -- stamped into every resume shard so a shard produced under
    # a different question (a crashed run's leftovers, or a --perturbation/--max-hops change) is
    # never silently resumed from. See _measure_worker.
    run_parameters_json: str


def _save_part(
    path: Path,
    feature_ids: np.ndarray,
    scopes: np.ndarray,
    scores: np.ndarray,
    example_counts: np.ndarray,
    done: np.ndarray,
    run_parameters_json: str,
) -> None:
    atomic_savez(
        path,
        feature_ids=feature_ids,
        scopes=scopes,
        scores=scores,
        example_counts=example_counts,
        done=done,
        run_parameters_json=np.asarray(run_parameters_json),
    )


def _resumed_state(
    resume_from: Sequence[Path], feature_ids: np.ndarray, max_hops: int, run_parameters_json: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(scopes, scores, example_counts, done)`` for ``feature_ids``, resumed from earlier shards.

    Rows are per feature, so a resume is indifferent to which shard wrote them -- a run restarted
    with another ``--devices`` count reuses every finished row rather than refusing the old
    layout. Where several shards hold a feature (an earlier resume carried it forward, then was
    interrupted), the one with the most hops measured wins. A shard stamped with other run
    parameters is ignored: its ``done`` cells would claim hops or a recipe this run never
    measured, and its ``scores`` may not even have this run's column count. ``done`` is tracked
    apart from ``scores`` because a feature the index holds no examples for scores nan however
    often it is measured, and would otherwise be re-measured on every resume.
    """
    n = len(feature_ids)
    scopes = np.full(n, -1, dtype=np.int8)
    scores = np.full((n, max_hops + 1), np.nan, dtype=np.float32)
    example_counts = np.zeros(n, dtype=np.int64)
    done = np.zeros((n, max_hops + 1), dtype=bool)
    row_of = {int(feature_id): row for row, feature_id in enumerate(feature_ids)}
    for path in resume_from:
        saved = load_part(path)
        if str(saved["run_parameters_json"]) != run_parameters_json:
            _stage_logger.warning("Discarding stale resume shard (different parameters): %s", path)
            continue
        saved_done = np.asarray(saved["done"], dtype=bool)
        for saved_row, feature_id in enumerate(np.asarray(saved["feature_ids"], dtype=np.int64)):
            row = row_of.get(int(feature_id))
            if row is None or saved_done[saved_row].sum() <= done[row].sum():
                continue
            scopes[row] = saved["scopes"][saved_row]
            scores[row] = saved["scores"][saved_row]
            example_counts[row] = saved["example_counts"][saved_row]
            done[row] = saved_done[saved_row]
    return scopes, scores, example_counts, done


def _measure_worker(config: _WorkerConfig) -> tuple[str, str]:
    # A spawned worker inherits none of the parent's logging setup, and logging's last-resort
    # handler drops INFO -- so without this the per-hop progress lines below would vanish.
    # A no-op wherever logging is already configured.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
    part_path = Path(config.part_path)
    scopes, scores, example_counts, done = _resumed_state(
        [Path(path) for path in config.resume_from], config.feature_ids, config.max_hops, config.run_parameters_json
    )

    adapter = load_adapter(config.model_id, device=config.device, dtype=getattr(torch, config.inference_dtype))
    sae, d_in, _, _ = load_sae_for_inference(Path(config.sae_path), config.device)
    patch_size = adapter.patch_size

    def build(*key: int) -> Perturbation:
        """This run's perturbation, drawn from a generator keyed by ``key``.

        Built through :func:`zeitgeist.locality.perturbation.build_perturbation` -- the same factory
        the comparison study uses -- so the shipping stage does not depend on the study.
        Every perturbation restores the series' moments itself (see
        :class:`zeitgeist.locality.perturbation.Perturbation`), so there is no correction policy to
        apply here and no way to run without one.
        """
        return build_perturbation(
            config.perturbation,
            patch_size=patch_size,
            rng=np.random.default_rng(list(key)),
            amplitude_frac=config.amplitude_frac,
            temperature=config.temperature,
            noise_frac=config.noise_frac,
        )

    # Built once purely to record what this run's perturbation looked like; every draw below
    # is re-keyed per (hop, feature) but shares the same describe()-relevant parameters.
    perturbation_json = json.dumps(build(config.seed).describe())
    n_hops = config.max_hops + 1

    with (
        load_feature_firing_index(config.sae_path) as firing_index,
        ActivationHDF5Store(
            Path(config.hdf5_path), activation_key=config.activation_key, signal_key="model_input"
        ).open() as activation_store,
    ):
        activation_store.check_activation_dim(d_in)
        for start in range(0, len(config.feature_ids), config.feature_batch_size):
            rows = np.arange(start, min(start + config.feature_batch_size, len(config.feature_ids)))
            if done[rows].all():
                continue  # fully measured by an earlier, interrupted run

            # Gathered once for the whole batch: neither the examples nor their clean
            # activations depend on how much context a hop preserves, and the clean pass is
            # half the forward work when each example contributes one perturbed copy.
            pairs = gather_firing_pairs(
                activation_store,
                firing_index,
                config.feature_ids[rows],
                config.examples_per_feature,
                config.example_selection,
            )
            clean_reference = clean_activations(
                pairs,
                adapter=adapter,
                sae=sae,
                block_key=config.activation_key,
                device=config.device,
                batch_size=config.model_batch_size,
            )

            for num_hops in range(n_hops):
                if done[rows, num_hops].all():
                    continue
                # Keyed by (seed, perturbation family, hop) and re-keyed per feature inside
                # measure_locality. Nothing about *where* this ran -- worker index, shard
                # size, batch position, whether the run is a resume -- enters the key, which
                # is what makes the same --seed reproduce across a different --devices count
                # and across an interrupted run.
                seed_key = perturbation_key(config.seed, config.perturbation, num_hops)
                method = PerturbationLocality(
                    perturbation=build(*seed_key),
                    num_hops=num_hops,
                    batch_size=config.model_batch_size,
                    readout=config.readout,
                    ratio_tolerance=config.ratio_tolerance,
                    seed_key=seed_key,
                )
                result = measure_locality(
                    pairs,
                    adapter,
                    method=method,
                    feature_ids=config.feature_ids[rows],
                    n_patches=firing_index.n_tokens,
                    sae=sae,
                    block_key=config.activation_key,
                    device=config.device,
                    rho=RHO,
                    alpha=ALPHA,
                    clean_reference=clean_reference,
                    show_progress=False,
                )
                scores[rows, num_hops] = result.scores
                example_counts[rows] = result.example_counts
                done[rows, num_hops] = True
                # Every feature is measured at every hop -- the scope is the *first* hop that
                # passed, so a later pass must not overwrite it.
                newly_local = rows[(result.categories == "local") & (scopes[rows] < 0)]
                scopes[newly_local] = num_hops
                _save_part(
                    part_path, config.feature_ids, scopes, scores, example_counts, done, config.run_parameters_json
                )
                _stage_logger.info(
                    "[worker %d %s] hop=%d features=%d/%d",
                    config.worker_id,
                    config.device,
                    num_hops,
                    rows[-1] + 1,
                    len(config.feature_ids),
                )
    # "Tested everywhere and never local" is the last scope; features the index had no
    # examples for were never classifiable at all and keep -1, which reads as an empty
    # scope label rather than as the widest one.
    scopes[(scopes < 0) & (example_counts > 0)] = config.max_hops + 1
    _save_part(part_path, config.feature_ids, scopes, scores, example_counts, done, config.run_parameters_json)
    return str(part_path), perturbation_json


def _merge_parts(part_files: Sequence[str], *, max_hops: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The workers' shard files as one ``(feature_ids, scopes, scores, example_counts)``, by feature id.

    No shard files (no common/dense latent, so no worker ran) is an empty result, not an error.
    """
    if not part_files:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int8),
            np.empty((0, max_hops + 1), dtype=np.float32),
            np.empty(0, dtype=np.int64),
        )
    merged_ids = []
    merged_scopes = []
    merged_scores = []
    merged_example_counts = []
    for part_path in part_files:
        part = load_part(Path(part_path))
        merged_ids.append(np.asarray(part["feature_ids"], dtype=np.int64))
        merged_scopes.append(np.asarray(part["scopes"], dtype=np.int8))
        merged_scores.append(np.asarray(part["scores"], dtype=np.float32))
        merged_example_counts.append(np.asarray(part["example_counts"], dtype=np.int64))
    feature_ids = np.concatenate(merged_ids)
    order = np.argsort(feature_ids)
    feature_ids = feature_ids[order]
    scopes = np.concatenate(merged_scopes)[order]
    scores = np.concatenate(merged_scores)[order]
    example_counts = np.concatenate(merged_example_counts)[order]
    return feature_ids, scopes, scores, example_counts


def run_locality_measurement(
    sae_path: Path,
    hdf5_path: Path,
    output_path: Path,
    config: LocalityConfig,
    *,
    devices: Sequence[str],
    force: bool = False,
) -> bool:
    """Measure hierarchical perturbation locality and write it as ``output_path``'s ``/locality``.

    The common/dense features are split across ``devices``, one worker process per device, each
    checkpointing into a ``*.locality.parts`` directory next to ``output_path``; the parent merges
    the shards and writes the HDF5 group once at the end. ``sae_path``, ``hdf5_path`` and
    ``output_path`` are taken as given (callers resolve them).

    Returns whether it actually did that work: ``False`` means the stored ``/locality`` already
    answered this exact question and was reused -- ``features analyze`` reads that to leave the
    earlier run's recorded timing and revision stamp alone.
    """
    parts_path = output_path.with_name(output_path.name + ".locality.parts")

    cfg_dict = load_sae_cfg_json(sae_path)
    assert_inference_checkpoint(cfg_dict)
    provenance = read_sae_provenance(cfg_dict)
    activation_key = provenance.activation_key
    # The checkpoint knows which model it was trained on; the config's model_id only overrides
    # that. This must be resolved *before* the run parameters are snapshotted below: they record
    # model_id, and a stored /locality carries the resolved id, so snapshotting None here would
    # make the staleness check re-measure on every bare re-run.
    model_id = config.model_id or provenance.model_name
    # Same reasoning for dtype: resolve --inference-dtype against the adapter's own default
    # (a class attribute, so this needs no model load) so /locality's attrs record what was
    # actually used, not "whatever the adapter defaults to on the day this ran".
    inference_dtype = config.inference_dtype or str(adapter_class_for(model_id).default_dtype).removeprefix("torch.")
    config = replace(config, model_id=model_id, inference_dtype=inference_dtype)

    # Computed once and reused for the /locality staleness check, every resume shard's stamp,
    # and the saved attrs, so there is exactly one notion of "what this run is asking" -- the
    # knobs, plus which firing index and SAE weights they are asked of.
    run_parameters = {**config.run_parameters(), **locality_input_identity(sae_path)}
    run_parameters_json = json.dumps(run_parameters, sort_keys=True)

    if group_exists(output_path, "locality") and not force:
        # Presence alone is not enough. Every knob in run_parameters changes what "local" means: the
        # sweep in ``docs/locality_measures.md`` moved the share called local by 15x across
        # perturbation strengths and by 6x across example-selection policies, so silently keeping
        # the previous answer for a changed question is how a re-run ends up reporting the old
        # recipe's numbers.
        # A group written before _LATER_RUN_PARAMETERS existed cannot say which index or weights it
        # read, but re-measuring every checkpoint to find out would cost a multi-GPU pass each: it is
        # taken as current once and stamped, after which the strict comparison applies.
        reasons = stale_group_reasons(output_path, "locality", run_parameters, accept_absent=_LATER_RUN_PARAMETERS)
        if not reasons:
            stored = read_group_attrs(output_path, "locality")
            stamp_group_attrs(
                output_path,
                "locality",
                {key: run_parameters[key] for key in _LATER_RUN_PARAMETERS if key not in stored},
            )
            _stage_logger.info("Locality results in %s already answer this question; reusing them.", output_path)
            return False
        _stage_logger.info("Rebuilding /locality in %s — %s.", output_path, "; ".join(reasons))
    if config.feature_batch_size <= 0:
        raise ValueError("--feature-batch-size must be positive")
    if config.model_batch_size <= 0:
        raise ValueError("--model-batch-size must be positive")
    if config.max_hops < 0:
        raise ValueError("--max-hops must be non-negative")
    # Only the resume shards are discarded on --force; the shared file's other groups
    # (firing index, mask, …) are left intact — save_locality_results replaces just /locality.
    # No directory stamp: every shard carries its own (`run_parameters_json`), checked in the worker.
    prepare_parts_dir(parts_path, force=force)
    # Each run writes its own attempt's shards and resumes from every earlier one, so a changed
    # --devices count reshards the unfinished work instead of wedging on the old layout.
    resume_from = tuple(str(path) for path in part_paths(parts_path))
    attempt = next_attempt(parts_path)

    with load_feature_firing_index(sae_path) as firing_index:
        # Frequency means one thing across the pipeline: the common-or-dense cut in
        # zeitgeist.frequency, which `measure-geometricity` also selects on. The index's own
        # membership is the weaker "fired at least once" (dead/rare/common/dense all included
        # except dead), a strict superset -- testing those extra (rare) latents would spend GPU
        # hours on ones every other stage has already set aside.
        frequent_ids = firing_index.frequent_ids
        d_sae = int(firing_index.d_sae)

    examples_per_feature, critical_count = DEFAULT_EXAMPLES_PER_FEATURE, DEFAULT_CRITICAL_COUNT
    shards = [shard.astype(np.int64) for shard in np.array_split(frequent_ids, len(devices)) if len(shard)]
    worker_configs = [
        _WorkerConfig(
            worker_id=worker_id,
            device=devices[worker_id],
            feature_ids=feature_ids,
            sae_path=str(sae_path),
            hdf5_path=str(hdf5_path),
            activation_key=activation_key,
            model_id=config.model_id,
            inference_dtype=config.inference_dtype,
            feature_batch_size=config.feature_batch_size,
            model_batch_size=config.model_batch_size,
            examples_per_feature=examples_per_feature,
            seed=config.seed,
            max_hops=config.max_hops,
            part_path=str(part_file(parts_path, worker_id, attempt)),
            resume_from=resume_from,
            perturbation=config.perturbation,
            amplitude_frac=config.amplitude_frac,
            temperature=config.temperature,
            noise_frac=config.noise_frac,
            example_selection=config.example_selection,
            readout=config.readout,
            ratio_tolerance=config.ratio_tolerance,
            run_parameters_json=run_parameters_json,
        )
        for worker_id, feature_ids in enumerate(shards)
    ]

    _stage_logger.info(
        "Classifying %d common/dense features across %d workers; K=%d, critical count=%d "
        "(each feature is tested at its own example count, not against K)",
        len(frequent_ids),
        len(worker_configs),
        examples_per_feature,
        critical_count,
    )
    for worker_config in worker_configs:
        max_pairs = len(worker_config.feature_ids) * examples_per_feature
        max_model_batches = (max_pairs + worker_config.model_batch_size - 1) // worker_config.model_batch_size
        _stage_logger.info(
            "Worker %d (%s): %d features, at most %d example pairs / %d model batches per hop",
            worker_config.worker_id,
            worker_config.device,
            len(worker_config.feature_ids),
            max_pairs,
            max_model_batches,
        )
    worker_results = run_shards(_measure_worker, worker_configs)
    part_files = [path for path, _ in worker_results]
    # Every worker shares the same perturbation parameters (they come from the config, not the
    # shard), so any one worker's description represents the whole run.
    perturbation_json = worker_results[0][1] if worker_results else "{}"

    feature_ids, scopes, scores, example_counts = _merge_parts(part_files, max_hops=config.max_hops)

    scope_labels = [hop_scope_label(hop) for hop in range(config.max_hops + 1)] + [NONLOCAL_SCOPE]
    save_locality_results(
        output_path,
        feature_ids=feature_ids,
        scope=scopes,
        scores=scores,
        d_sae=d_sae,
        scope_labels=scope_labels,
        sae_path=sae_path,
        hdf5_path=hdf5_path,
        activation_key=activation_key,
        example_counts=example_counts,
        attrs={
            # Everything run_parameters compares (rho/alpha/rho1/beta and the input identity
            # included), so a re-run can tell whether the stored answer is to this run's
            # question. Kept in one place rather than listed twice.
            **run_parameters,
            # K and its critical count size the experiment. They are NOT the bar a feature
            # is judged against: binomial_local_decision tests every feature at its own
            # number of scored examples (persisted per feature in /locality/example_counts),
            # which is what the 41-of-870 features with fewer indexed hits than K need.
            "examples_per_feature": examples_per_feature,
            "binomial_critical_count": critical_count,
            # How the work was spread, and what the perturbation resolved to once the model's
            # patch size was known — provenance, deliberately not part of the staleness check.
            "devices": json.dumps(list(devices)),
            "model_batch_size": config.model_batch_size,
            "perturbation_json": perturbation_json,
        },
    )
    _stage_logger.info("Saved locality results (/locality group) to %s", output_path)
    shutil.rmtree(parts_path)
    _stage_logger.info("Cleaned up temporary parts directory")
    return True
