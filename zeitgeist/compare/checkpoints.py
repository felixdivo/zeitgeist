"""Compare per-SAE report metrics across every trained checkpoint, one training axis at a time.

Discovers finished checkpoints (:func:`discover_checkpoints`), reads one training-configuration
value per checkpoint per axis (:data:`AXES`) and one latent-population summary per checkpoint
(:func:`zeitgeist.features.summary.summarize_latents`), assembles both into a tidy frame
(:func:`build_metrics_frame`), and renders one PDF per metric (:data:`METRICS`) plus the frame
itself as ``metrics.csv`` (:func:`render_comparison`). Plots never average across incomparable
runs: within one figure, every distinct combination of the *other* axes gets its own series (see
:func:`_series_assignment`).

An axis's *value* comes from the checkpoint's training ``cfg.json`` -- the one written next to the
weights that produced ``feature_analysis.h5``, not the smaller cfg sae-lens writes for the
``inference/`` export (which drops ``k`` and rewrites ``architecture`` to ``"jumprelu"``, the
threshold approximation inference runs with). Concretely that is ``sae_path.parent / "cfg.json"``
for a discovered ``.../<run>/final/inference`` or ``.../<run>/<snapshot>/inference`` directory.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator

from zeitgeist.features.summary import LatentSummary, hop_scope_label, summarize_latents
from zeitgeist.frequency import FREQUENCY_CLASSES
from zeitgeist.io import (
    load_feature_properties,
    read_properties_attrs,
    read_root_provenance,
    read_sae_provenance,
)
from zeitgeist.io.checkpoints import load_training_cfg
from zeitgeist.paths import DEFAULT_TRAINING_MIX, layer_of_block_key
from zeitgeist.report_html import (
    CLUSTER_COLORS,
    apply_plot_theme,
    architecture_display_name,
    data_mix_display_name,
    model_display_name,
)
from zeitgeist.saes.evaluation import load_core_metrics_json
from zeitgeist.saes.training.config import TrainConfig
from zeitgeist.saes.tsae import TSAETrainingSAEConfig

logger = logging.getLogger("checkpoint_comparison")

AxisKind = Literal["numeric", "categorical"]
MetricScale = Literal["share", "magnitude"]


def fmt_num(value: float) -> str:
    """``8`` not ``8.0``; ``1.5`` unchanged."""
    return f"{value:g}"


@dataclass(frozen=True)
class Axis:
    """One training-configuration dimension checkpoints can be compared along.

    ``extract`` reads the value from a checkpoint's training ``cfg.json`` and its ``sae_path``
    (most axes only need the former -- ``probing-data`` is the one that needs the latter, since
    that value lives in ``feature_analysis.h5``'s root attrs, not in ``cfg.json``);
    ``format_value`` renders it for a series legend (e.g. ``"k=8"``, ``"6x"``, ``"layer 3"``).
    Both are plain callables held as fields rather than a function/dict registry, so a new axis
    is one more entry in :data:`AXES`.

    ``architecture`` names the one SAE architecture a hyperparameter axis exists for (the T-SAE's
    contrastive loss knobs); ``extract`` returns NaN for every other architecture, meaning "not
    applicable" rather than "unknown".
    """

    name: str
    kind: AxisKind
    label: str
    extract: Callable[[dict, Path], float | str]
    format_value: Callable[[object], str]
    architecture: str | None = None


def _architecture_param(key: str, architecture: str) -> Callable[[dict, Path], float]:
    """Extractor for a hyperparameter only ``architecture`` has; NaN (not a KeyError) elsewhere."""

    def extract(cfg: dict, sae_path: Path) -> float:
        return float(cfg[key]) if cfg["architecture"] == architecture else math.nan

    return extract


AXES: tuple[Axis, ...] = (
    Axis(
        "layer",
        "numeric",
        "Layer",
        # 1-based, as a paper counts layers (zeitgeist.paths.layer_of_block_key): block n of the
        # activation key (encoder_block_0 ... encoder_block_11) is layer n + 1, and layer 0 is the
        # model input. Checkpoint directory names keep the 0-based block index; everything this
        # module renders, filters on or writes is the layer number.
        lambda cfg, sae_path: float(layer_of_block_key(read_sae_provenance(cfg).activation_key)),
        lambda v: f"layer {fmt_num(float(v))}",
    ),
    Axis(
        "expansion",
        "numeric",
        r"Expansion Factor $d_{\mathrm{SAE}} / d_{\mathrm{in}}$",
        lambda cfg, sae_path: float(cfg["d_sae"]) / float(cfg["d_in"]),
        lambda v: rf"{fmt_num(float(v))}$\times$",
    ),
    Axis(
        "k",
        "numeric",
        r"Active Latents per Token $k$",
        lambda cfg, sae_path: float(cfg["k"]),
        lambda v: f"k={fmt_num(float(v))}",
    ),
    Axis(
        "sae-type",
        "categorical",
        "SAE Architecture",
        lambda cfg, sae_path: str(cfg["architecture"]),
        lambda v: architecture_display_name(str(v)),
    ),
    Axis(
        "model",
        "categorical",
        "Base Model",
        lambda cfg, sae_path: read_sae_provenance(cfg).model_name,
        lambda v: model_display_name(str(v)),
    ),
    Axis(
        "data-mix",
        "categorical",
        "Training Data Mix",
        # Every checkpoint trained since 2026-09-17 stamps provenance unconditionally (see
        # zeitgeist.saes.training.config.common_sae_kwargs); checkpoints that predate that change
        # raise KeyError here and land a NaN (see build_metrics_frame), which is what keeps the
        # column out of _varying_axes and so out of every other axis's legend. Most pre-existing
        # checkpoints were backfilled from their wandb run's logged config by a since-removed,
        # one-off migration script (`git log --oneline -- scripts/backfill_checkpoint_metadata.py`);
        # a handful with no recoverable wandb run stay NaN permanently.
        lambda cfg, sae_path: str(cfg["metadata"]["training_data"]),
        lambda v: data_mix_display_name(str(v)),
    ),
    Axis(
        "steps",
        "numeric",
        "Training Steps",
        # Same provenance field as data-mix -- same KeyError/NaN silence for pre-provenance
        # checkpoints applies.
        lambda cfg, sae_path: float(cfg["metadata"]["total_training_steps"]),
        lambda v: f"{int(float(v)):,} steps",
    ),
    Axis(
        "probing-data",
        "categorical",
        "Probing Data",
        # Lives in feature_analysis.h5's root attrs, not in cfg.json -- the one axis that reads
        # sae_path rather than cfg. Every checkpoint stamps it since Part 2 of the probing-dataset
        # change; older ones raise KeyError here and land a NaN, same silence as data-mix/steps.
        # Most older ones were backfilled by a since-removed one-off script
        # (`git log --oneline -- scripts/backfill_probing_data.py`).
        lambda cfg, sae_path: str(read_root_provenance(sae_path)["probing_data"]),
        lambda v: data_mix_display_name(str(v)),
    ),
    # The T-SAE's temporal contrastive loss knobs. Without them as axes, a contrastive-sweep run is
    # indistinguishable from the baseline T-SAE at its layer on every other axis, and the two
    # silently collide into one plotted point.
    Axis(
        "contrastive-coef",
        "numeric",
        r"Contrastive Loss Weight $\lambda_\mathrm{temp}$",
        _architecture_param("contrastive_coefficient", "tsae"),
        lambda v: rf"$\lambda_\mathrm{{temp}}$={fmt_num(float(v))}",
        architecture="tsae",
    ),
    Axis(
        "temperature",
        "numeric",
        r"Contrastive Temperature $\tau$",
        _architecture_param("temperature", "tsae"),
        lambda v: rf"$\tau$={fmt_num(float(v))}",
        architecture="tsae",
    ),
)

AXES_BY_NAME: dict[str, Axis] = {axis.name: axis for axis in AXES}

#: The baseline SAE recipe every study branches off, as ``--filter``-style raw values: the
#: ``train`` defaults (:class:`TrainConfig`, :class:`TSAETrainingSAEConfig`) plus the T-SAE
#: architecture, which is the baseline *choice* rather than a code default. The base model and
#: layer are deliberately absent -- the recipe is trained on every layer of every model.
BASELINE_RECIPE: dict[str, str] = {
    "sae-type": "tsae",
    "expansion": fmt_num(TrainConfig.expansion_factor),
    "k": fmt_num(TrainConfig.k),
    "steps": fmt_num(TrainConfig.total_training_steps),
    "data-mix": DEFAULT_TRAINING_MIX,
    "contrastive-coef": fmt_num(TSAETrainingSAEConfig.contrastive_coefficient),
    "temperature": fmt_num(TSAETrainingSAEConfig.temperature),
}


@dataclass(frozen=True)
class Metric:
    """One figure: where its number comes from, how to label it, and how to scale its y axis.

    ``compute`` derives the value from the latent summary and returns NaN when the stage it
    depends on never ran, so that checkpoint's point is dropped from just this one figure -- never
    the whole checkpoint or the other metrics. It is ``None`` for a metric that is not a property
    of the latent population at all: the reconstruction errors come from ``sae_core_metrics.json``
    and :func:`build_metrics_frame` puts them straight into the row.

    ``scale`` picks the y-axis treatment, because these are not all the same kind of number: a
    share sits on a 0-1 scale, while a raw MSE is ~2.7e-3 and would vanish against it.
    """

    stem: str
    column: str
    y_label: str
    scale: MetricScale = "share"
    compute: Callable[[LatentSummary], float] | None = None


def _geometricity_ran(summary: LatentSummary) -> bool:
    return summary.n_geometricity_classified > 0


def _fraction_class(summary: LatentSummary, *, cls: str) -> float:
    """Share of latents in one :data:`zeitgeist.frequency.FREQUENCY_CLASSES` bucket."""
    n = getattr(summary, f"n_{cls}")
    return n / summary.n_latents if summary.n_latents else math.nan


def _fraction_geometric(summary: LatentSummary, *, labels: tuple[str, ...]) -> float:
    """Share of geometricity-classified latents labelled one of ``labels`` (``"mono"``/``"duo"``)."""
    # Denominator is the population geometricity actually classified, not n_frequent: see
    # LatentSummary.n_geometricity_classified. The two coincide once a checkpoint is re-scanned
    # under firing-count-based frequency classes, so this reads the same either way.
    if not _geometricity_ran(summary):
        return math.nan
    return sum(getattr(summary, label) for label in labels) / summary.n_geometricity_classified


def _locality_hop0(summary: LatentSummary) -> float:
    # Denominator is the population locality actually classified, not n_frequent -- same rationale
    # as the geometricity fractions above; see LatentSummary.n_locality_classified.
    denominator = summary.n_locality_classified
    if not denominator:
        return math.nan
    return summary.scope_counts.get(hop_scope_label(0), 0) / denominator


# No figure carries a title (see _render_metric_figure): a title that just restates the y_label
# is worse than no title, and every metric here is already fully named by its axis alone -- no
# threshold gloss, denominator aside, or population qualifier folded in, since render-and-look
# showed a long, rotated, mixed plain-text/mathtext y_label gets its top end clipped by
# matplotlib's tight-bbox calculation no matter how much padding is added; a short label is the
# fix, not a bigger margin.
METRICS: tuple[Metric, ...] = (
    *(
        Metric(
            f"fraction_{cls}",
            f"fraction_{cls}",
            f"Share of {cls.capitalize()} Features",
            compute=partial(_fraction_class, cls=cls),
        )
        for cls in FREQUENCY_CLASSES
    ),
    Metric("fvu", "fvu", "Reconstruction FVU", "magnitude"),
    Metric("mse", "mean_mse", "Reconstruction MSE per Token", "magnitude"),
    Metric(
        "fraction_mono",
        "fraction_mono",
        "Share of Mono-geometric Features",
        compute=partial(_fraction_geometric, labels=("mono",)),
    ),
    Metric(
        "fraction_duo",
        "fraction_duo",
        "Share of Duo-geometric Features",
        compute=partial(_fraction_geometric, labels=("duo",)),
    ),
    Metric(
        "fraction_mono_duo",
        "fraction_mono_duo",
        "Share of Mono+Duo-geometric Features",
        compute=partial(_fraction_geometric, labels=("mono", "duo")),
    ),
    Metric("locality_hop0", "locality_hop0", "Share of Features Local at Hop 0", compute=_locality_hop0),
)


@dataclass(frozen=True)
class HeadlineMetric:
    """One panel of the four-metric row every paper figure shares (model radar, study summaries)."""

    column: str
    title: str
    percent: bool


#: FVU = sum ||x - x_hat||^2 / sum ||x - mean(x)||^2 (null 1); the three shares are over their own
#: stage's classified latents (null 0) -- see :data:`METRICS` for the denominators.
HEADLINE_METRICS: tuple[HeadlineMetric, ...] = (
    HeadlineMetric("fvu", "Reconstruction FVU (↓)", percent=False),
    HeadlineMetric("fraction_mono", "Mono-geometric (%)", percent=True),
    HeadlineMetric("fraction_duo", "Duo-geometric (%)", percent=True),
    HeadlineMetric("locality_hop0", "Local at Hop 0 (%)", percent=True),
)

_RAW_COUNT_COLUMNS = (
    "n_latents",
    *(f"n_{cls}" for cls in FREQUENCY_CLASSES),
    "mono",
    "duo",
    "poly",
    "too_few_patches",
    "untestable",
)


#: A path component the comparison never descends into. ``_`` marks the pipeline's scratch and
#: staging trees, ``.`` the machinery's own (``.fp16-tmp``, ``.claude/worktrees``, ...) -- neither
#: holds experiments, and at depth both would otherwise arrive as extra checkpoints.
_SKIPPED_PREFIXES = ("_", ".")


def discover_checkpoints(root: Path) -> list[Path]:
    """Finished inference checkpoints anywhere under ``root``, as ``.../final/inference`` paths.

    Searches at **any depth**, because runs are not all siblings: a base model's fleet lives at
    ``<root>/<model>/<run>/final/inference``, one level deeper than the flat fleet at
    ``<root>/<run>/final/inference``. A one-level glob silently omitted the nested case, and that
    omission is invisible in the output -- the comparison simply came out smaller.

    Deliberately only matches the ``final`` export, skipping mid-training snapshots (e.g. a
    pre-anneal export of an already-included run). A snapshot is compared by passing it via
    ``--sae-path``, which *replaces* this discovery result rather than extending it -- so that call
    must list every directory wanted, this function's output included if any of it should stay.
    Any path component starting with one of :data:`_SKIPPED_PREFIXES` disqualifies a match, checked
    over the whole path below ``root`` rather than just the run directory -- at depth a scratch tree
    can sit above the run as easily as at it.
    """
    root = Path(root)
    found = set()
    for match in root.glob("**/final/inference/feature_analysis.h5"):
        # Everything between root and the fixed "final/inference/<file>" tail.
        above = match.relative_to(root).parts[:-3]
        if not any(part.startswith(_SKIPPED_PREFIXES) for part in above):
            found.add(match.parent)
    return sorted(found)


def checkpoint_name(sae_path: Path, root: Path | None = None) -> str:
    """A name for the checkpoint that stays unique within the compared set.

    Relative to ``root`` when given, minus the fixed trailing ``final/inference`` -- so the run
    directory's name alone suffices where the fleet is flat (``batchtopk_encoder_block_2_6x_k8``)
    and is qualified by whatever distinguishes it where it is not
    (``chronos_bolt/batchtopk_encoder_block_10_4x_k4``). Run *names* repeat across base models and
    across a nested study's arms by design -- the same recipe trained on different things -- so
    without this the frame would carry duplicate ``name`` values and legends would be ambiguous.

    For a mid-training snapshot (``.../<run>/<step>/inference``) the ``<step>`` is kept, so it never
    collides with the ``final`` export of the same run.
    """
    training_dir = sae_path.parent
    if root is not None:
        try:
            parts = sae_path.relative_to(root).parts[:-1]  # drop the trailing "inference"
        except ValueError:
            parts = ()  # an explicit --sae-path from outside root: fall back to the tail below
        if parts:
            return "/".join(parts[:-1] if training_dir.name == "final" else parts)
    run_dir = training_dir.parent
    if training_dir.name == "final":
        return run_dir.name
    return f"{run_dir.name}/{training_dir.name}"


def _extract_axis_values(cfg: dict, sae_path: Path) -> dict[str, object]:
    """Every axis's raw value read from one checkpoint's training ``cfg``, keyed by axis name.

    An axis this checkpoint can't answer (e.g. ``data-mix``/``steps`` on a checkpoint trained before
    provenance was stamped) is omitted from the returned dict -- callers decide what that means:
    leave the column out entirely (:func:`axis_values`) or land a NaN so every row still has it
    (:func:`build_metrics_frame`). That is the expected state of every legacy checkpoint, and this
    runs once per checkpoint in each of three passes, so it is one debug line per call rather than
    a warning per axis.
    """
    values: dict[str, object] = {}
    unreadable: list[str] = []
    for axis in AXES:
        try:
            values[axis.name] = axis.extract(cfg, sae_path)
        # FileNotFoundError covers "probing-data": its analysis file is expected to exist for
        # every discovered checkpoint, but a corpus scan and a report build write to separate
        # files, and the two can independently vanish or be mid-write.
        except (KeyError, ValueError, TypeError, FileNotFoundError) as exc:
            unreadable.append(f"{axis.name} ({type(exc).__name__}: {exc})")
    if unreadable:
        logger.debug("%s answers no value for: %s", sae_path, "; ".join(unreadable))
    return values


def axis_values(sae_paths: Sequence[Path]) -> dict[str, list[str]]:
    """Distinct, formatted values found for each axis across ``sae_paths`` -- for the no-``--axis`` listing."""
    values: dict[str, set] = {axis.name: set() for axis in AXES}
    for sae_path in sae_paths:
        try:
            cfg = load_training_cfg(sae_path)
        except FileNotFoundError:
            logger.warning("No training cfg.json for %s; skipping in axis listing", sae_path)
            continue
        for name, value in _extract_axis_values(cfg, sae_path).items():
            if not _axis_missing(value):
                values[name].add(value)
    formatted: dict[str, list[str]] = {}
    for axis in AXES:
        formatted[axis.name] = [axis.format_value(v) for v in sorted(values[axis.name])]
    return formatted


def parse_filters(specs: Sequence[str]) -> dict[str, list[str]]:
    """``["model=amazon/chronos-2", "k=8,16"]`` -> ``{"model": [...], "k": ["8", "16"]}``.

    One axis may appear only once; repeat values within an axis (comma-separated) OR together,
    while distinct axes AND together in :func:`filter_checkpoints`.
    """
    filters: dict[str, list[str]] = {}
    for spec in specs:
        axis_name, sep, values = spec.partition("=")
        if not sep or not values:
            raise ValueError(f"Invalid --filter {spec!r}; expected AXIS=VALUE[,VALUE...]")
        if axis_name not in AXES_BY_NAME:
            raise ValueError(f"Unknown axis {axis_name!r} in --filter; choose from {', '.join(AXES_BY_NAME)}")
        if axis_name in filters:
            raise ValueError(f"--filter {axis_name!r} given more than once; comma-separate its values instead")
        filters[axis_name] = [v.strip() for v in values.split(",")]
    return filters


def value_matches(axis: Axis, raw_value: object, wanted: Sequence[str]) -> bool:
    """Whether one checkpoint's raw axis value is among the ``--filter``-supplied strings.

    Matched against the *raw* cfg value -- a plain number for a numeric axis (``k=8``, not the
    axis-value listing's ``k=8``-with-label form; ``layer=3``, not ``layer 3``) -- so a value
    copied straight from ``cfg.json`` or typed by hand works, without reverse-engineering each
    axis's :attr:`Axis.format_value` string.
    """
    if _axis_missing(raw_value):
        return False
    if axis.kind == "numeric":
        try:
            return any(math.isclose(float(raw_value), float(w)) for w in wanted)
        except ValueError:
            return False
    return str(raw_value) in wanted


def filter_checkpoints(sae_paths: Sequence[Path], filters: Mapping[str, Sequence[str]]) -> list[Path]:
    """Keep only checkpoints whose cfg matches every filtered axis (see :func:`parse_filters`).

    A checkpoint missing an axis filtered on (NaN per :func:`_axis_missing`, e.g. ``steps`` on a
    checkpoint trained before 2026-09-17) or missing its ``cfg.json`` entirely is dropped rather
    than kept vacuously -- a filter narrows to what it names, not to "no opinion".
    """
    if not filters:
        return list(sae_paths)
    kept = []
    for sae_path in sae_paths:
        try:
            cfg = load_training_cfg(sae_path)
        except FileNotFoundError:
            logger.warning("No training cfg.json for %s; excluded by --filter", sae_path)
            continue
        extracted = _extract_axis_values(cfg, sae_path)
        if all(value_matches(AXES_BY_NAME[name], extracted.get(name), wanted) for name, wanted in filters.items()):
            kept.append(sae_path)
    return kept


def _reconstruction_summary(sae_path: Path) -> dict[str, float]:
    """``sae_core_metrics.json``'s summary block, or an empty dict when the SAE has none.

    That file is written by ``build-index``, not by ``features analyze``, so a checkpoint can have
    a complete ``feature_analysis.h5`` and no reconstruction numbers at all.
    """
    try:
        return dict(load_core_metrics_json(sae_path).summary)
    except (FileNotFoundError, OSError, ValueError, KeyError) as exc:
        logger.warning("No reconstruction metrics for %s: %s", sae_path, exc)
        return {}


def build_metrics_frame(sae_paths: Sequence[Path], root: Path | None = None) -> pd.DataFrame:
    """One row per checkpoint: name, every axis value, raw latent counts, and every metric.

    Also carries the frequency-class provenance (``firing_count_source``, ``firing_denominator_tokens``
    from :func:`zeitgeist.io.read_properties_attrs`) so a ``metrics.csv`` spanning both re-scanned
    and not-yet-migrated checkpoints stays readable -- these are not plotted, since they describe
    how a row's ``fraction_dead``/``fraction_rare``/``fraction_common``/``fraction_dense`` were
    measured rather than being metrics of their own.
    """
    rows: list[dict] = []
    for sae_path in sae_paths:
        row: dict[str, object] = {"name": checkpoint_name(sae_path, root), "sae_path": str(sae_path)}
        try:
            cfg = load_training_cfg(sae_path)
        except FileNotFoundError as exc:
            logger.warning("Skipping %s: %s", sae_path, exc)
            continue
        extracted = _extract_axis_values(cfg, sae_path)
        for axis in AXES:
            row[axis.name] = extracted.get(axis.name, math.nan)

        # `feature_analysis.h5` and `sae_core_metrics.json` are two separate files written by two
        # separate pipeline stages, so one being mid-write (an HDF5 lock -> OSError, e.g.
        # BlockingIOError) doesn't mean the other is unreadable too. Losing the latent-population
        # summary here should only blank the columns that summary feeds -- fvu/mse still come from
        # `_reconstruction_summary` below regardless of whether this block succeeded.
        summary: LatentSummary | None = None
        firing_attrs: dict[str, object] = {}
        try:
            summary = summarize_latents(load_feature_properties(sae_path), sae_path)
            firing_attrs = read_properties_attrs(sae_path)
        except OSError as exc:
            logger.warning("Latent-population metrics unavailable for %s (analysis file unreadable): %s", sae_path, exc)
        for column in _RAW_COUNT_COLUMNS:
            row[column] = getattr(summary, column) if summary is not None else math.nan
        row["firing_count_source"] = firing_attrs.get("firing_count_source", "")
        row["firing_denominator_tokens"] = firing_attrs.get("firing_denominator_tokens", math.nan)
        reconstruction = _reconstruction_summary(sae_path)
        for metric in METRICS:
            if metric.compute is not None:
                row[metric.column] = metric.compute(summary) if summary is not None else math.nan
            else:
                row[metric.column] = float(reconstruction.get(metric.column, math.nan))
        rows.append(row)
    return pd.DataFrame(rows)


def _varying_axes(frame: pd.DataFrame, axis_name: str) -> list[Axis]:
    """Axes other than ``axis_name`` that take more than one distinct value across ``frame``."""
    varying = []
    for axis in AXES:
        if axis.name == axis_name:
            continue
        if frame[axis.name].nunique(dropna=True) > 1:
            varying.append(axis)
    return varying


def _axis_missing(value: object) -> bool:
    """Whether an axis simply does not apply to this checkpoint.

    ``build_metrics_frame`` writes NaN for an axis whose field the checkpoint's cfg never stamped --
    ``steps`` and ``data-mix`` exist only on checkpoints trained since 2026-09-17 (see the
    ``data-mix`` axis above). That is a real "not applicable", not a value, so it must never be
    formatted or compared as one.
    """
    return value is None or (isinstance(value, float) and math.isnan(value))


def _series_sort_key(key: tuple) -> tuple:
    """Deterministic ordering for series keys that may be missing values or mix types.

    Two hazards, both of which only appear once an axis is populated for *some* checkpoints: a
    categorical axis's column then holds strings beside NaN floats, and sorting the raw tuples
    compares the two directly (``TypeError``) whenever the earlier positions tie. Ranking missing
    values last, and only comparing like with like, avoids both.
    """
    return tuple((1,) if _axis_missing(value) else (0, value) for value in key)


def _series_assignment(frame: pd.DataFrame, axis_name: str) -> tuple[pd.Series, dict[object, str]]:
    """A per-row series key, and that key's legend label -- only varying axes enter the label.

    If every other axis is constant across ``frame``, every row gets the same key and the label
    is ``""``, which the caller reads as "draw one unlabelled series". An axis that does not apply
    to a row (see :func:`_axis_missing`) is left out of that row's label rather than rendered as a
    missing value, so a fleet-wide comparison reads "layer 7, 4x" for an ordinary checkpoint and
    "layer 7, 4x, 78,125 steps" for a mix-study one, instead of "layer 7, 4x, nan steps".
    """
    varying = _varying_axes(frame, axis_name)
    if not varying:
        keys = pd.Series([""] * len(frame), index=frame.index)
        return keys, {"": ""}
    keys = frame[[a.name for a in varying]].apply(tuple, axis=1)
    labels = {
        key: ", ".join(
            axis.format_value(value) for axis, value in zip(varying, key, strict=True) if not _axis_missing(value)
        )
        for key in keys.unique()
    }
    return keys, labels


@dataclass(frozen=True)
class _SeriesStyle:
    """How one series is drawn: its hue plus the non-colour marks that disambiguate a palette wrap."""

    color: str
    linestyle: str
    marker: str
    hatch: str


#: Line/bar marks paired with each wrap of the six-hue house palette. A sweep routinely has more
#: series than :data:`~zeitgeist.report_html.CLUSTER_COLORS` has entries -- nine along ``--axis
#: layer`` and sixteen along ``--axis sae-type`` on today's checkpoints -- and colour alone then
#: stops identifying a series: two different runs get the same blue and the legend cannot be read
#: back onto the figure. Advancing a dash pattern + marker (lines) and a hatch (bars) on every wrap
#: keeps 6 x len(_SERIES_MARKS) series distinguishable while leaving the first six exactly as the
#: rest of the report draws them.
_SERIES_MARKS: tuple[tuple[str, str, str], ...] = (
    ("-", "o", ""),
    ("--", "s", "///"),
    (":", "^", "xxx"),
)


def _series_styles(series_labels: Sequence[str]) -> dict[str, _SeriesStyle]:
    """One :class:`_SeriesStyle` per label, assigned in the order the figure draws them."""
    palette = list(CLUSTER_COLORS)
    styles: dict[str, _SeriesStyle] = {}
    for i, label in enumerate(series_labels):
        linestyle, marker, hatch = _SERIES_MARKS[(i // len(palette)) % len(_SERIES_MARKS)]
        styles[label] = _SeriesStyle(palette[i % len(palette)], linestyle, marker, hatch)
    return styles


def style_fraction_axis(ax: Axes, values: pd.Series) -> None:
    """Zero-based, but only as tall as the data needs.

    Every metric here is a share, so the baseline stays pinned at zero -- starting a bar or a line
    partway up overstates how far apart two checkpoints are. The *ceiling* need not be 1.0 though:
    ``fraction_duo`` spans 0.10-0.24 across today's checkpoints, a seventh of a full-height panel,
    which flattens every difference the figure exists to show. Round the padded maximum up to the
    next tenth instead, never below 0.3 so a near-empty metric still reads as near-empty.
    """
    top = float(values.max()) if values.notna().any() else 1.0
    ax.set_ylim(0, min(1.05, max(0.3, math.ceil(top * 11) / 10)))


def style_magnitude_axis(ax: Axes, values: pd.Series) -> None:
    """Zero-based with plain headroom, for a quantity with no natural ceiling.

    A raw MSE is ~2.7e-3 here, so the share rule's 0.3 floor would flatten it to nothing.
    """
    top = float(values.max()) if values.notna().any() else 1.0
    ax.set_ylim(0, top * 1.12 if top > 0 else 1.0)


def cell_value(frame: pd.DataFrame, mask: pd.Series, column: str, *, cell: str) -> float:
    """The one plotted value for a (series, x-position) cell -- NaN if no checkpoint landed there.

    More than one checkpoint matching the same mask is a genuine collision: identical varying axes
    *and* identical x-value/category, which happens routinely when a config is accidentally re-run
    after a crash. Silently keeping only the first (the old behaviour) makes which checkpoint
    survives an artifact of discovery sort order rather than of correctness, and the dropped point
    still sits in metrics.csv, so the CSV and the PDF quietly disagree. Log it by name instead --
    the row isn't lost, only this one figure has to pick a single point to draw.
    """
    matches = frame.loc[mask]
    if matches.empty:
        return math.nan
    if len(matches) > 1:
        logger.warning(
            "Collision at %s (column %r): checkpoints %s all match -- plotting %s, dropping the rest here",
            cell,
            column,
            ", ".join(matches["name"]),
            matches["name"].iloc[0],
        )
    return matches[column].iloc[0]


def _render_metric_figure(frame: pd.DataFrame, axis: Axis, metric: Metric, path: Path) -> None:
    keys, labels = _series_assignment(frame, axis.name)
    show_legend = any(label for label in labels.values())
    # Order by the axis values themselves, not by their rendered label: sorting the strings puts
    # "layer 11" before "layer 2".
    ordered_keys = sorted(keys.unique(), key=_series_sort_key)
    styles = _series_styles([labels[key] for key in ordered_keys])

    fig, ax = plt.subplots(figsize=(6, 4))
    # apply_plot_theme() turns on figure.autolayout globally, but its tight_layout pass can't
    # place a legend that sits outside the axes (bbox_to_anchor below) or accommodate the rotated
    # bar-chart x labels, and warns on every save; bbox_inches="tight" on savefig already crops
    # around those correctly, so opt this figure out of the redundant, warning-prone autolayout
    # pass. set_layout_engine(None) would just defer back to the still-True autolayout rcParam
    # and change nothing -- the string "none" is what actually disables it.
    fig.set_layout_engine("none")
    if axis.kind == "numeric":
        # One point per (series, x) via cell_value, not a plain sort_values(axis.name) over every
        # matching row -- two checkpoints can share both a series key and an x value (e.g. the
        # block-sweep fleet and the training-data-mix study each training a "block 6" batchtopk at
        # matching step count), and plotting both draws a doubled/zigzagging point on one line
        # instead of the one-line-per-series the figure promises. Bar charts (below) already went
        # through cell_value for the same reason; lines just never did.
        unique_x = sorted(frame.loc[frame[axis.name].notna(), axis.name].unique())
        for key in ordered_keys:
            label = labels[key]
            style = styles[label]
            xs, ys = [], []
            for x in unique_x:
                mask = (keys == key) & (frame[axis.name] == x) & frame[metric.column].notna()
                if not mask.any():
                    continue
                value = cell_value(frame, mask, metric.column, cell=f"{axis.name}={x!r}, series={label!r}")
                if math.isnan(value):
                    continue
                xs.append(x)
                ys.append(value)
            if not xs:
                continue
            ax.plot(
                xs,
                ys,
                marker=style.marker,
                linestyle=style.linestyle,
                color=style.color,
                linewidth=1.8,
                markersize=5.5,
                # A white rim around each marker so two runs that land on nearly the same value
                # stay two countable points instead of one blob -- single-point series (a config
                # trained at only one value of this axis) are drawn *only* as a marker, so an
                # overlap there erases the whole series.
                markeredgecolor="white",
                markeredgewidth=0.6,
                label=label or None,
            )
        # Tick only where checkpoints actually exist: a default integer locator puts ticks at
        # k=5,7,9 or layer=3,4,5, which read as configurations that were trained and are missing.
        if 0 < len(unique_x) <= 12:
            ax.set_xticks(unique_x)
            ax.set_xticklabels([fmt_num(float(v)) for v in unique_x])
        elif unique_x and np.allclose(unique_x, np.round(unique_x)):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel(axis.label)
    else:
        categories = sorted(frame[axis.name].dropna().unique())
        series_keys = ordered_keys
        if len(categories) == 1 and len(series_keys) > 1:
            # One category and many series draws every checkpoint over a single tick, with all of
            # their identity in a legend as wide as the panel. Today that is both categorical axes:
            # every checkpoint is `batchtopk` on `amazon/chronos-2`. The series are the comparison,
            # so they become the x axis and the legend goes away -- an ordinary ranked bar chart.
            values = []
            for key in series_keys:
                mask = (keys == key) & frame[metric.column].notna()
                values.append(cell_value(frame, mask, metric.column, cell=f"series={labels[key]!r}"))
            positions = np.arange(len(series_keys))
            ax.bar(
                positions,
                values,
                width=0.72,
                color=[styles[labels[key]].color for key in series_keys],
                edgecolor="white",
                linewidth=0.5,
            )
            ax.set_xticks(positions)
            ax.set_xticklabels([labels[key] for key in series_keys], rotation=30, ha="right")
            ax.set_xlabel(f"{axis.label}: {categories[0]}")
            show_legend = False
        else:
            width = 0.8 / max(len(series_keys), 1)
            x = np.arange(len(categories))
            for i, key in enumerate(series_keys):
                style = styles[labels[key]]
                offsets = x - 0.4 + width * (i + 0.5)
                values = []
                for category in categories:
                    mask = (keys == key) & (frame[axis.name] == category) & frame[metric.column].notna()
                    cell = f"{axis.name}={category!r}, series={labels[key]!r}"
                    values.append(cell_value(frame, mask, metric.column, cell=cell))
                ax.bar(
                    offsets,
                    values,
                    width=width,
                    color=style.color,
                    hatch=style.hatch,
                    edgecolor="white",
                    linewidth=0.5,
                    label=labels[key] or None,
                )
            ax.set_xticks(x)
            # Categories here are full data-mix strings ("kernel_synth_1m+tsmixup_10m+..."), long
            # enough that horizontal labels overlap into an unreadable smear -- same fix as the
            # single-series branch above.
            ax.set_xticklabels([str(c) for c in categories], rotation=30, ha="right")
            ax.set_xlabel(axis.label)

    ax.set_ylabel(metric.y_label)
    if metric.scale == "magnitude":
        style_magnitude_axis(ax, frame[metric.column])
    else:
        style_fraction_axis(ax, frame[metric.column])
    if show_legend:
        # Past ~10 entries a single legend column is taller than the 4in axes it sits beside, so
        # the figure grows to fit the legend and the data panel shrinks against it; two columns
        # keep the legend roughly as tall as the plot.
        n_entries = sum(1 for label in labels.values() if label)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, ncol=1 if n_entries <= 10 else 2)
    # Tighter than report_html.py's implicit 0.1in default: no title above the axes and every
    # y_label short enough now that the tight bbox needs only a hairline margin, not a cushion.
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def resolve_output_dir(root: Path, axis: str, *, subset: bool = False) -> Path:
    """``<root>/comparisons/by-<axis>``, this command's one output folder per invocation.

    ``subset=True`` (any ``--filter`` given) writes under ``comparisons-subset/`` instead, so a
    filtered run never overwrites the unfiltered fleet-wide comparison at the same path.
    """
    base = "comparisons-subset" if subset else "comparisons"
    return Path(root) / base / f"by-{axis}"


def render_comparison(frame: pd.DataFrame, axis_name: str, output_dir: Path) -> list[Path]:
    """Write ``metrics.csv`` and one PDF per metric into ``output_dir``; returns every path written."""
    axis = AXES_BY_NAME[axis_name]
    output_dir.mkdir(parents=True, exist_ok=True)
    apply_plot_theme()

    written = []
    csv_path = output_dir / "metrics.csv"
    frame.to_csv(csv_path, index=False)
    written.append(csv_path)

    for metric in METRICS:
        path = output_dir / f"{metric.stem}.pdf"
        _render_metric_figure(frame, axis, metric, path)
        written.append(path)
    return written


__all__ = [
    "AXES",
    "METRICS",
    "Axis",
    "Metric",
    "axis_values",
    "build_metrics_frame",
    "checkpoint_name",
    "discover_checkpoints",
    "filter_checkpoints",
    "parse_filters",
    "render_comparison",
    "resolve_output_dir",
]
