"""Derive every feature property of a trained SAE in one pass, into one ``feature_analysis.h5``.

What ``zeitgeist features analyze`` runs: the per-SAE analysis pipeline in dependency order —
each step reusing the previous step's artifacts — writing everything into a single grouped HDF5
next to the SAE:

1. ``build-index``          → ``/firing_index`` + firing scalars in ``/properties``,
   ``/activation_mask`` (one corpus pass) and ``/known_concepts`` + ``known_concept*`` columns
   in ``/properties`` (one pass of the labelled synthetic concept corpus through the SAE's model +
   the SAE, skipped with a warning when that corpus is absent).
2. ``measure-locality``     → ``/locality`` + ``scope`` in ``/properties``.
3. ``measure-geometricity`` → geometricity columns in ``/properties`` + the ``/patch_clusters``
   table (per-cluster medoid, envelope, spread).
4. ``positional``           → ``/positional`` + positional columns in ``/properties``.
5. ``caption-features``     → caption columns in ``/properties`` + ``caption``/``caption_group``
   on ``/patch_clusters`` (opt-in ``with_captions``; LLM $). A pure consumer of step 3's
   clusters — no re-clustering, no corpus pass.
6. ``input-max``            → synthetic max-activating inputs into ``/input_max`` (opt-in
   ``with_input_max``; slow).
7. ``gift-eval-degradation``→ ``/gift_eval`` nCRPS-degradation summary (opt-in ``with_gift_eval``; GPU, slow).
8. ``report``               → ``<SAE>/report/report.html`` (+ ``report/supporting/``) consolidating
   everything above (always runs, last).

Each stage is the library call its own command makes, at that command's defaults except for what
:class:`AnalysisConfig` sets. The intrinsic steps (1-4) are cheap and always run; the heavy steps
are opt-in. Every step is idempotent *and says so*: a stage returns ``True`` when it did its work
and ``False`` when it found its artifact already answering this exact question (same parameters,
same scope) and reused it. So re-running resumes where it left off unless ``force`` — a bare
re-run is a no-op chain that ends in the report being re-rendered. Each stage's wall-clock time is
recorded into ``/timings`` and surfaced by the report; a stage that reports no work keeps whatever
timing its real run recorded, and only a run with real work in it re-stamps the file with today's
commit.

``max_features`` ``None`` means the whole SAE — it is shared by steps 3, 5 and 6 (geometricity,
captions, input-max), each of which scans/optimizes only common/dense features on its own, so
capping it is an opt-in size/cost control. Captioning in particular calls an LLM per feature, so
an uncapped ``with_captions`` run spends real money on every common/dense feature; the run logs
the feature scope before it starts so that is never a surprise.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from zeitgeist.features.captioning import run_captioning
from zeitgeist.features.geometricity import GeometricityConfig, run_geometricity
from zeitgeist.features.input_max import InputMaxConfig, run_input_maximization
from zeitgeist.features.report import build_report
from zeitgeist.io import (
    FEATURE_ANALYSIS_FILENAME,
    FIRING_GROUP,
    MASK_GROUP,
    get_d_sae,
    group_exists,
    load_feature_properties,
    load_sae_cfg_json,
    patch_size_for_sae,
    read_sae_provenance,
    read_timings,
    record_stage_timing,
    save_gift_eval_results,
    save_positional_results,
    scatter_column,
    stale_group_reasons,
    stamp_git_revision,
)
from zeitgeist.io.build_index import build_feature_index
from zeitgeist.io.corpus_scan import IndexScanConfig
from zeitgeist.jobs import default_workers
from zeitgeist.locality.measure import LocalityConfig, run_locality_measurement
from zeitgeist.paths import default_activation_corpus_path

logger = logging.getLogger("analyze_features")
console = Console()

# The knobs that decide which sweep /gift_eval answers -- stamped onto the group so a later run
# can tell whether it answers *this* run's question, exactly like every other stage's staleness
# guard. Without this, "default" and "all" (a ~4x wider, ~15x pricier sweep) were indistinguishable
# on disk: a presence-only guard treated either as "done" and nothing recorded which one it was.
_GIFT_EVAL_PARAM_ATTRS = ("gift_eval_datasets", "gift_eval_terms")


@dataclass(frozen=True, kw_only=True)
class AnalysisConfig:
    """One ``features analyze`` run.

    ``scan`` sizes build-index and carries the run's seed and single-GPU device (build-index,
    input-max, GIFT-Eval); ``devices`` are the locality workers, ``()`` meaning just that device.
    ``hdf5_path`` unset derives the corpus from the SAE's provenance, as build-index does.
    ``locality`` is the locality recipe (:class:`LocalityConfig`'s defaults are the pipeline's).
    """

    sae_path: Path
    scan: IndexScanConfig
    hdf5_path: Path | None = None
    devices: Sequence[str] = ()
    locality: LocalityConfig = field(default_factory=LocalityConfig)
    max_features: int | None = None
    with_captions: bool = False
    with_input_max: bool = False
    with_gift_eval: bool = False
    gift_eval_datasets: str = "default"
    gift_eval_terms: str = "short"
    gift_eval_skip_repro_check: bool = False
    force: bool = False


def run_positional(sae_path: Path, *, force: bool = False) -> bool:
    """Compute and persist per-feature positional fingerprints from the firing index.

    One bin per token position of the model's own grid, so every token maps to exactly one bin
    (Chronos-2, for one, patches a 1024-step context at 16 into 64 tokens). Returns whether it computed
    anything, or ``False`` when ``/positional`` was already there and was left untouched.
    """
    from zeitgeist.features.positional import (
        CONCENTRATION_THRESHOLD,
        EDGE_FRACTION,
        classify_position,
        feature_positional_profiles,
        positional_metrics,
    )
    from zeitgeist.io import load_feature_firing_index

    if not force and group_exists(sae_path, "positional"):
        logger.info("Skipping positional: /positional already present (use --force to rebuild).")
        return False

    with load_feature_firing_index(sae_path) as firing_index:
        d_sae = int(firing_index.d_sae)
        fired_ids = np.asarray(firing_index.feature_ids, dtype=np.int64)
        profiles = feature_positional_profiles(firing_index, fired_ids, firing_index.n_tokens)

    mean_position, concentration, peak_bin = positional_metrics(profiles)
    position_class = classify_position(mean_position, concentration)

    save_positional_results(
        sae_path,
        feature_ids=fired_ids,
        profiles=profiles,
        columns={
            "mean_position": scatter_column(d_sae, fired_ids, mean_position, fill=np.nan),
            "concentration": scatter_column(d_sae, fired_ids, concentration, fill=np.nan),
            "peak_bin": scatter_column(d_sae, fired_ids, peak_bin, fill=-1),
            "position_class": scatter_column(d_sae, fired_ids, position_class, fill=""),
        },
        attrs={
            "n_bins": int(profiles.shape[1]),
            "concentration_threshold": CONCENTRATION_THRESHOLD,
            "edge_fraction": EDGE_FRACTION,
        },
    )
    return True


def run_gift_eval(
    sae_path: Path, *, datasets: str, terms: str, device: str, skip_repro_check: bool, attrs: dict[str, object]
) -> bool:
    """Run the GIFT-Eval nCRPS-degradation sweep and fold its summary into ``/gift_eval``.

    Only ever reached when ``/gift_eval`` is missing, stale, or forced, so it always does its
    work — the ``True`` is the stage contract, not a claim it checked anything.
    """
    from zeitgeist.gift_eval.runner import (
        DegradationConfig,
        DegradationJob,
        parse_datasets,
        parse_terms,
        run_degradation,
    )

    run = DegradationConfig(
        datasets=parse_datasets(datasets), terms=parse_terms(terms), repro_check=not skip_repro_check
    )
    _, results, _ = run_degradation(DegradationJob(sae_path=sae_path, run=run, model_device=device))
    save_gift_eval_results(
        sae_path,
        per_config=results.per_config,
        aggregate=results.aggregate,
        warnings=results.warnings,
        attrs=attrs,
    )
    return True


def _summary_table(sae_path: Path) -> Table:
    frame = load_feature_properties(sae_path)
    table = Table(title="feature_analysis.h5", show_header=True, header_style="bold")
    table.add_column("group / column")
    table.add_column("present", justify="center")
    for group in (
        FIRING_GROUP,
        MASK_GROUP,
        "locality",
        "positional",
        "known_concepts",
        "patch_clusters",
        "captions",
        "input_max",
        "gift_eval",
    ):
        table.add_row(f"/{group}", "yes" if group_exists(sae_path, group) else "—")
    table.add_row(f"/properties ({len(frame)} features)", ", ".join(c for c in frame.columns if c != "feature_id"))
    return table


def run_analysis(cfg: AnalysisConfig) -> None:
    """Run every stage of the pipeline in order, then render the report (see the module docstring)."""
    sae_path = Path(cfg.sae_path).resolve()
    if cfg.hdf5_path is not None:
        hdf5_path = Path(cfg.hdf5_path).resolve()
    else:
        provenance = read_sae_provenance(load_sae_cfg_json(sae_path))
        hdf5_path = default_activation_corpus_path(provenance.model_name, provenance.activation_key).resolve()
    device = cfg.scan.device
    devices = list(cfg.devices) or [device]

    # Whether build-index actually rebuilt something this run (read off its own return value in
    # the loop below, once it has run). measure-locality, measure-geometricity and positional all
    # derive from /firing_index (and, for locality, the activation corpus scan): a rebuilt index
    # answers a different question than the one their own stored results were checked against, so
    # their *own* unchanged-parameters guard alone would wrongly call them still current -- see
    # the module docstring. A bare `bool` is coarser than strictly necessary (it also trips on a
    # known-concepts-only rebuild that leaves /firing_index untouched), but build_feature_index
    # exposes nothing finer, and re-deriving three cheap stages needlessly is a far smaller cost
    # than the alternative: three stages silently rendering their old answers under new firing
    # rates and scopes.
    upstream_rebuilt = False

    def downstream_force() -> bool:
        return cfg.force or upstream_rebuilt

    # Geometricity, captions and input-max cover the same features: the leading --max-features
    # slice, or (unset) the whole SAE -- each stage's own default, so unset reaches them as unset.
    capped = None if cfg.max_features is None else list(range(cfg.max_features))
    scope_desc = "the whole SAE" if cfg.max_features is None else f"feature IDs 0..{cfg.max_features - 1}"
    logger.info("Feature scope for geometricity/captions/input-max: %s", scope_desc)
    if cfg.with_captions:
        logger.warning(
            "Captioning is enabled for %s — every common/dense feature costs an LLM call (real money); see "
            "PRICES_USD_PER_MTOK in zeitgeist/features/captioning.py. Each stage logs its exact feature "
            "count before it starts.",
            scope_desc,
        )

    def geometricity() -> bool:
        # d_sae is read only now: build-index, the stage before, is what writes it.
        feature_ids = capped if capped is not None else list(range(get_d_sae(sae_path)))
        return run_geometricity(
            sae_path,
            feature_ids,
            GeometricityConfig(patch_size=patch_size_for_sae(sae_path)),
            workers=default_workers(),
            threads_per_worker=1,
            force=downstream_force(),
        )

    # (label, thunk). Intrinsic steps 1-4 always run; the heavy steps are opt-in. A thunk
    # returns whether its stage did real work.
    stages: list[tuple[str, Callable[[], bool]]] = [
        (
            "build-index",
            lambda: build_feature_index(sae_path, cfg.scan, hdf5_path=hdf5_path, force=cfg.force),
        ),
        (
            "measure-locality",
            lambda: run_locality_measurement(
                sae_path,
                hdf5_path,
                (sae_path / FEATURE_ANALYSIS_FILENAME).resolve(),
                cfg.locality,
                devices=devices,
                force=downstream_force(),
            ),
        ),
        ("measure-geometricity", geometricity),
        ("positional", lambda: run_positional(sae_path, force=downstream_force())),
    ]
    if cfg.with_captions:
        # Captioning keys on the medoid-shape hash, so an index rebuild re-buys only clusters
        # whose shapes changed; downstream_force() would re-buy every caption.
        stages.append(("caption-features", lambda: run_captioning(sae_path, feature_ids=capped, force=cfg.force)))
    if cfg.with_input_max:
        # The run's device matters as much here as in every sibling stage: without it input-max
        # would optimize on its own default GPU, not the one this run was pointed at.
        stages.append(
            (
                "input-max",
                lambda: run_input_maximization(
                    InputMaxConfig(sae_path=str(sae_path), device=device, feature_ids=capped, force=cfg.force)
                ),
            )
        )
    if cfg.with_gift_eval:
        gift_eval_params = {
            "gift_eval_datasets": str(cfg.gift_eval_datasets),
            "gift_eval_terms": str(cfg.gift_eval_terms),
        }
        gift_eval_stale = stale_group_reasons(sae_path, "gift_eval", gift_eval_params)
        if cfg.force or gift_eval_stale:
            if gift_eval_stale and not cfg.force:
                logger.info("Rebuilding /gift_eval -- %s.", "; ".join(gift_eval_stale))
            stages.append(
                (
                    "gift-eval-degradation",
                    lambda: run_gift_eval(
                        sae_path,
                        datasets=cfg.gift_eval_datasets,
                        terms=cfg.gift_eval_terms,
                        device=device,
                        skip_repro_check=cfg.gift_eval_skip_repro_check,
                        attrs=gift_eval_params,
                    ),
                )
            )
        else:
            logger.info(
                "Skipping gift-eval-degradation: /gift_eval already answers this question "
                "(datasets=%s, terms=%s; use --force to rebuild).",
                cfg.gift_eval_datasets,
                cfg.gift_eval_terms,
            )

    def render_report() -> bool:
        build_report(sae_path)
        return True  # re-rendered on every run, no-op chain included, so it always did work

    # The report always runs last so it can consolidate every stage above (including its timings).
    stages.append(("report", render_report))

    total = len(stages)
    any_stage_ran = False  # true once some stage reports real work, not just a no-op re-run
    for index, (label, thunk) in enumerate(stages, start=1):
        console.rule(f"[bold]Stage {index}/{total} — {label}")
        if label == "report" and any_stage_ran:
            # Relabel the file with today's code only when it actually reflects new work — a
            # bare re-run (every stage above reusing its artifact) must not overwrite the
            # commit that really produced these results.
            stamp_git_revision(sae_path)
        start = time.perf_counter()
        did_work = bool(thunk())
        elapsed = time.perf_counter() - start
        if label == "build-index" and did_work:
            # measure-locality, measure-geometricity and positional read this through
            # downstream_force(), each still to be called at this point in the loop.
            upstream_rebuilt = True
        extra = {"devices": f"{len(devices)}x GPU"} if label == "measure-locality" else {}
        try:
            if not did_work:
                if label in read_timings(sae_path):
                    logger.info("Stage %s reused its artifact; keeping its previously recorded timing.", label)
                else:
                    # Reused an artifact built before its cost was ever recorded: say so, rather
                    # than claiming the stage cost nothing.
                    logger.info("Stage %s reused its artifact; recording it as skipped.", label)
                    record_stage_timing(sae_path, label, elapsed, extra={**extra, "skipped": True})
            else:
                any_stage_ran = True
                record_stage_timing(sae_path, label, elapsed, extra=extra)
        except (OSError, ValueError) as exc:  # timing is best-effort, never fail the pipeline over it
            logger.warning("Could not record timing for stage %s: %s", label, exc)

    console.rule("[bold]Done")
    console.print(_summary_table(sae_path))
    console.print(f"Report: {sae_path / 'report' / 'report.html'}")
