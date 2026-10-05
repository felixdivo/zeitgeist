"""Generate the labelled synthetic "known concepts" corpus (``zeitgeist gen-concepts``).

Pure numpy + h5py (matplotlib only for the galleries), so generating the corpus never loads torch
or a model; the measurement that reads it is :mod:`zeitgeist.features.known_concepts`.

A parametrized, non-interactive port of the generation cell in ``notebooks/data/generate-synthetic-timeseries-dataset.ipynb`` (removed once
this covered everything it did). That notebook hard-asserted ``patch_length == 16``; this lifts
that assumption so the same 14 pattern families can be rendered at other patch lengths, needed for
models whose patches aren't 16 samples wide (TimesFM-3, TiRex-2 use 32; FlowState is pointwise,
patch length 1). This is the one generator of the corpus ``build-index --known-concepts-path``
defaults to (see :func:`known_concepts_path`): the two share the same directory and filename
convention, so they cannot disagree about where a given patch length's corpus lives.

Schema (identical across patch lengths, matching the notebook's HDF5 layout exactly):
    series        (N, series_length) f32
    labels        (N,) i64
    label_names   (n_patterns,) utf-8 strings
    pattern_mask  (N, series_length) i8      -- 1 where a pattern patch was inserted
    patch_slots   (N, max_pattern_patches_per_series) i16, -1 padded
File attrs: description, series_length, patch_length, config_json (the full generation config).

Patch-length-32 motif adjustments (see ``_spike_center_bounds`` / ``_spike_widths``): only the
spike patterns needed a change. Their center placement and width were originally chosen as
absolute sample counts tuned for a 16-sample patch (center in [3, 13), width in {3, 5}), which
at 32 samples would leave the spike a thin needle off in a corner. Both are now scaled
proportionally to ``patch_length`` (rounded, widths forced odd for symmetric falloff), and at
patch_length=16 they reduce to exactly the original bounds. The trend, peak, and oscillation
(sine/cosine) builders are unaffected: trends and peaks are defined over the whole patch via
``linspace``, and the oscillations are parametrized in cycles-per-patch, not samples, so both
already scale correctly with no change.

The patch-1 (pointwise) corpus is not "generated" in this sense — a one-sample motif is not a
meaningful shape. :func:`derive_pointwise_corpus` instead derives it verbatim from an existing
patch-16 corpus: the series and per-sample ``pattern_mask`` carry over unchanged (the mask is
already sample-resolution), only the ``patch_length`` attr and ``config_json`` change.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from zeitgeist.paths import REPO_ROOT

if TYPE_CHECKING:
    from matplotlib.axes import Axes  # matplotlib loads only when a gallery is plotted

#: The labelled concept corpus is generated per patch size (the motif mask is per sample, so the
#: same series are re-labelled for each grid), hence one file per patch size.
KNOWN_CONCEPTS_DIR = REPO_ROOT / "data" / "synthetic_timeseries"


def known_concepts_path(patch_length: int, series_length: int = 1024) -> Path:
    """Where the labelled synthetic concept corpus for ``patch_length`` lives.

    The one place this naming convention is spelled out -- both `zeitgeist gen-concepts` (the
    writer, :func:`save_dataset`) and `build-index` (the reader) go through this, so they
    cannot disagree about where the corpus for a given patch length is.
    """
    return KNOWN_CONCEPTS_DIR / f"synthetic_timeseries_patterns_len{series_length}_patch{int(patch_length)}.hdf5"


logger = logging.getLogger("gen_concepts")


@dataclass
class SyntheticDatasetConfig:
    series_length: int = 1024
    patch_length: int = 16

    # Main knob: number of samples per pattern class.
    samples_per_pattern: int = 512

    # How many pattern patches to insert into each series.
    min_pattern_patches_per_series: int = 1
    max_pattern_patches_per_series: int = 6

    # Background process.
    background_noise_std: float = 0.03
    background_drift_std: float = 0.01

    # Pattern amplitudes.
    trend_amplitude_range: tuple[float, float] = (0.35, 0.95)
    peak_amplitude_range: tuple[float, float] = (0.45, 1.25)
    flat_jitter_std: float = 0.015
    spike_amplitude_range: tuple[float, float] = (0.6, 1.4)
    snapback_amplitude_range: tuple[float, float] = (0.35, 1.0)
    oscillation_amplitude_range: tuple[float, float] = (0.25, 0.8)

    # Pattern scaling when inserted into the background.
    pattern_scale: float = 1.0

    # Visualization (only consulted when --plots is passed).
    patch_plot_examples_per_pattern: int = 8
    series_plot_examples_per_pattern: int = 4
    patch_figure_width_per_col: float = 1.5
    series_figure_width_per_col: float = 2.8
    figure_height_per_row: float = 1.6

    # Saving.
    output_dir: str = str(KNOWN_CONCEPTS_DIR)
    output_file: str = ""  # filled in from series_length/patch_length if left empty
    hdf5_compression: str = "gzip"
    hdf5_compression_opts: int = 4

    # Reproducibility.
    random_seed: int = 1

    def __post_init__(self) -> None:
        if not self.output_file:
            self.output_file = known_concepts_path(self.patch_length, self.series_length).name
        assert self.series_length % self.patch_length == 0
        assert self.samples_per_pattern > 0
        assert 1 <= self.min_pattern_patches_per_series <= self.max_pattern_patches_per_series


def resolve_output_dir(output_dir: str) -> Path:
    out_dir = Path(output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


# --------------------------------------------------------------------------------------
# Pattern primitives
# --------------------------------------------------------------------------------------


def _trend_patch(cfg: SyntheticDatasetConfig, rng: np.random.Generator, *, sign: float) -> np.ndarray:
    """A straight ramp across the patch, rising (``sign=1``) or lowering (``sign=-1``) by the drawn amplitude."""
    amp = rng.uniform(*cfg.trend_amplitude_range)
    start = rng.uniform(-0.15, 0.15)
    end = start + sign * amp
    return np.linspace(start, end, cfg.patch_length, dtype=np.float32)


def _peak_upward_patch(cfg: SyntheticDatasetConfig, rng: np.random.Generator) -> np.ndarray:
    amp = rng.uniform(*cfg.peak_amplitude_range)
    x = np.linspace(-1.0, 1.0, cfg.patch_length, dtype=np.float32)
    tri = 1.0 - np.abs(x)
    return (amp * tri).astype(np.float32)


def _peak_downward_patch(cfg: SyntheticDatasetConfig, rng: np.random.Generator) -> np.ndarray:
    return -_peak_upward_patch(cfg, rng)


def _spike_center_bounds(patch_length: int) -> tuple[int, int]:
    """Sample-index bounds for a spike's center, scaled from patch_length=16's (3, 13).

    Reduces to exactly (3, 13) at patch_length=16.
    """
    margin = max(1, round(3 * patch_length / 16))
    lo, hi = margin, patch_length - margin
    if hi <= lo:
        hi = lo + 1
    return lo, hi


def _spike_widths(patch_length: int) -> np.ndarray:
    """Spike width choices, scaled from patch_length=16's {3, 5} and forced odd (symmetric falloff).

    Reduces to exactly {3, 5} at patch_length=16.
    """
    scale = patch_length / 16
    widths = sorted({max(3, int(round(w * scale))) | 1 for w in (3, 5)})
    return np.array(widths, dtype=np.int64)


def _spike_positive_patch(cfg: SyntheticDatasetConfig, rng: np.random.Generator) -> np.ndarray:
    """A triangular spike ``width`` samples wide (all nonzero) on a lightly jittered flat patch."""
    amp = rng.uniform(*cfg.spike_amplitude_range)
    lo, hi = _spike_center_bounds(cfg.patch_length)
    center = int(rng.integers(lo, hi))
    width = int(rng.choice(_spike_widths(cfg.patch_length)))

    patch = rng.normal(0.0, cfg.flat_jitter_std * 0.5, size=cfg.patch_length).astype(np.float32)

    # The falloff reaches zero one sample *past* each edge, so a width-3 spike is 0.5, 1, 0.5 --
    # three raised samples, not the single one a falloff hitting zero *at* the edges left.
    half = width // 2
    for i in range(max(0, center - half), min(cfg.patch_length, center + half + 1)):
        patch[i] += amp * (1.0 - abs(i - center) / (half + 1))

    return patch.astype(np.float32)


def _spike_negative_patch(cfg: SyntheticDatasetConfig, rng: np.random.Generator) -> np.ndarray:
    return -_spike_positive_patch(cfg, rng)


def _oscillation_patch(
    cfg: SyntheticDatasetConfig, rng: np.random.Generator, *, cycles: int, phase: float, wave: np.ufunc
) -> np.ndarray:
    """``cycles`` whole periods of ``wave`` (``np.sin``/``np.cos``) across the patch, shifted by ``phase``."""
    amp = rng.uniform(*cfg.oscillation_amplitude_range)
    theta = np.linspace(0.0, 2.0 * np.pi * cycles, cfg.patch_length, endpoint=False, dtype=np.float32)
    return (amp * wave(theta + phase)).astype(np.float32)


#: The oscillation concepts: (cycles per patch, phase, wave) -- parametrized in cycles, not
#: samples, so they scale with the patch length unchanged.
_OSCILLATIONS: dict[str, tuple[int, float, np.ufunc]] = {
    "sine": (1, 0.0, np.sin),
    "cosine": (1, 0.0, np.cos),
    "sine_2": (2, 0.0, np.sin),
    "cosine_2": (2, 0.0, np.cos),
    "sine_shifted": (1, np.pi, np.sin),
    "cosine_shifted": (1, np.pi, np.cos),
    "sine_2_shifted": (2, np.pi, np.sin),
    "cosine_2_shifted": (2, np.pi, np.cos),
}

PATTERN_BUILDERS = {
    "rising_trend": partial(_trend_patch, sign=1.0),
    "lowering_trend": partial(_trend_patch, sign=-1.0),
    "peak_upward": _peak_upward_patch,
    "peak_downward": _peak_downward_patch,
    "spike_positive": _spike_positive_patch,
    "spike_negative": _spike_negative_patch,
    **{
        name: partial(_oscillation_patch, cycles=cycles, phase=phase, wave=wave)
        for name, (cycles, phase, wave) in _OSCILLATIONS.items()
    },
}

PATTERN_NAMES = list(PATTERN_BUILDERS.keys())


# --------------------------------------------------------------------------------------
# Dataset generation
# --------------------------------------------------------------------------------------


def _make_background(cfg: SyntheticDatasetConfig, rng: np.random.Generator) -> np.ndarray:
    series = rng.normal(0.0, cfg.background_noise_std, size=cfg.series_length).astype(np.float32)

    if cfg.background_drift_std > 0:
        drift = np.cumsum(rng.normal(0.0, cfg.background_drift_std, size=cfg.series_length)).astype(np.float32)
        drift = drift - drift.mean()
        series = series + drift

    return series.astype(np.float32)


def _insert_pattern_patches(
    series: np.ndarray,
    pattern_name: str,
    cfg: SyntheticDatasetConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_patch_slots = cfg.series_length // cfg.patch_length
    n_insert = int(rng.integers(cfg.min_pattern_patches_per_series, cfg.max_pattern_patches_per_series + 1))

    slots = np.sort(rng.choice(n_patch_slots, size=n_insert, replace=False))
    mask = np.zeros(cfg.series_length, dtype=np.int8)

    patch_builder = PATTERN_BUILDERS[pattern_name]

    for slot in slots:
        lo = int(slot * cfg.patch_length)
        hi = lo + cfg.patch_length
        patch = patch_builder(cfg, rng)
        series[lo:hi] = series[lo:hi] + cfg.pattern_scale * patch
        mask[lo:hi] = 1

    return series.astype(np.float32), mask, slots.astype(np.int16)


def generate_synthetic_pattern_dataset(cfg: SyntheticDatasetConfig) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(cfg.random_seed)

    n_patterns = len(PATTERN_NAMES)
    n_total = n_patterns * cfg.samples_per_pattern

    series = np.zeros((n_total, cfg.series_length), dtype=np.float32)
    labels = np.zeros(n_total, dtype=np.int64)
    pattern_mask = np.zeros((n_total, cfg.series_length), dtype=np.int8)
    patch_slots = np.full((n_total, cfg.max_pattern_patches_per_series), -1, dtype=np.int16)

    row = 0
    for label_id, pattern_name in enumerate(PATTERN_NAMES):
        for _ in range(cfg.samples_per_pattern):
            x = _make_background(cfg, rng)
            x, m, slots = _insert_pattern_patches(x, pattern_name, cfg, rng)

            series[row] = x
            labels[row] = label_id
            pattern_mask[row] = m
            patch_slots[row, : len(slots)] = slots
            row += 1

    # Shuffle after generation to avoid block ordering by class.
    perm = rng.permutation(n_total)

    return {
        "series": series[perm],
        "labels": labels[perm],
        "label_names": np.array(PATTERN_NAMES, dtype="<U32"),
        "pattern_mask": pattern_mask[perm],
        "patch_slots": patch_slots[perm],
    }


# --------------------------------------------------------------------------------------
# Saving / plotting / derivation
# --------------------------------------------------------------------------------------


def save_dataset(data: dict[str, np.ndarray], cfg: SyntheticDatasetConfig) -> Path:
    out_path = resolve_output_dir(cfg.output_dir) / cfg.output_file
    str_dtype = h5py.string_dtype(encoding="utf-8")

    with h5py.File(out_path, "w") as f:
        f.attrs["description"] = (
            f"Synthetic time-series pattern dataset (length={cfg.series_length}, patch={cfg.patch_length})"
        )
        f.attrs["series_length"] = int(cfg.series_length)
        f.attrs["patch_length"] = int(cfg.patch_length)
        f.attrs["config_json"] = json.dumps(asdict(cfg))

        f.create_dataset(
            "series", data=data["series"], compression=cfg.hdf5_compression, compression_opts=cfg.hdf5_compression_opts
        )
        f.create_dataset(
            "labels", data=data["labels"], compression=cfg.hdf5_compression, compression_opts=cfg.hdf5_compression_opts
        )
        f.create_dataset("label_names", data=data["label_names"].astype(object), dtype=str_dtype)
        f.create_dataset(
            "pattern_mask",
            data=data["pattern_mask"],
            compression=cfg.hdf5_compression,
            compression_opts=cfg.hdf5_compression_opts,
        )
        f.create_dataset(
            "patch_slots",
            data=data["patch_slots"],
            compression=cfg.hdf5_compression,
            compression_opts=cfg.hdf5_compression_opts,
        )

    logger.info("Saved dataset to: %s", out_path.resolve())
    return out_path


def _mask_spans(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate(([0], mask_1d.astype(np.int8), [0])))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    return list(zip(starts, ends, strict=True))


def _gallery(
    data: dict[str, np.ndarray],
    *,
    n_cols: int,
    width_per_col: float,
    height_per_row: float,
    seed: int,
    draw: Callable[[Axes, int, np.random.Generator], bool],
    label_kwargs: dict,
    out_path: Path,
) -> Path:
    """One row per pattern class, ``n_cols`` randomly chosen series of it per row, saved to ``out_path``.

    ``draw(ax, series_index, rng)`` fills one cell and returns whether it drew anything (an
    empty cell is switched off); it gets the gallery's ``rng`` so its own draws stay seeded.
    """
    import matplotlib.pyplot as plt

    from zeitgeist.report_html import title_case

    rng = np.random.default_rng(seed)
    y, label_names = data["labels"], data["label_names"]
    n_rows = len(label_names)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(width_per_col * n_cols, height_per_row * n_rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for row, pattern_name in enumerate(label_names):
        idx = np.where(y == row)[0]
        take = min(n_cols, idx.size)
        chosen = rng.choice(idx, size=take, replace=False) if idx.size else np.array([], dtype=int)
        for col in range(n_cols):
            ax = axes[row, col]
            if col >= take or not draw(ax, int(chosen[col]), rng):
                ax.axis("off")
                continue
            ax.set_ylim(-1.5, 1.5)
            ax.xaxis.grid(False)
            if col == 0:
                ax.set_ylabel(title_case(str(pattern_name).replace("_", " ")), **label_kwargs)
    plt.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_galleries(data: dict[str, np.ndarray], cfg: SyntheticDatasetConfig) -> tuple[Path, Path]:
    """Render the patch-zoom and full-series galleries, one row per pattern class."""
    from zeitgeist.report_html import CLUSTER_COLORS, apply_plot_theme

    apply_plot_theme()
    X, mask = data["series"], data["pattern_mask"]
    out_dir = resolve_output_dir(cfg.output_dir)
    suffix = f"len{cfg.series_length}_patch{cfg.patch_length}.pdf"

    def draw_patch(ax: Axes, i: int, rng: np.random.Generator) -> bool:
        spans = _mask_spans(mask[i])
        if not spans:
            return False
        lo, hi = spans[int(rng.integers(0, len(spans)))]
        patch = X[i, lo:hi]
        ax.plot(np.arange(patch.size), patch, color=CLUSTER_COLORS[0], lw=1.6)
        ax.axhline(0.0, color="0.7", lw=0.8, ls="--")
        ax.set_xlim(0, max(1, patch.size - 1))
        ax.tick_params(axis="both", labelsize=14)
        ax.set_xticks([0, cfg.patch_length - 1])
        return True

    def draw_series(ax: Axes, i: int, rng: np.random.Generator) -> bool:
        ax.plot(X[i], color="black", lw=1.0)
        ax.set_xlim(0, max(1, X.shape[1] - 1))
        for lo, hi in _mask_spans(mask[i]):
            ax.axvspan(lo, hi, color=CLUSTER_COLORS[1], alpha=0.22)
        return True

    patch_pdf_path = _gallery(
        data,
        n_cols=cfg.patch_plot_examples_per_pattern,
        width_per_col=cfg.patch_figure_width_per_col,
        height_per_row=cfg.figure_height_per_row,
        seed=cfg.random_seed + 2,
        draw=draw_patch,
        label_kwargs={"fontsize": 14},
        out_path=out_dir / f"synthetic_patch_zoom_gallery_{suffix}",
    )
    series_pdf_path = _gallery(
        data,
        n_cols=cfg.series_plot_examples_per_pattern,
        width_per_col=cfg.series_figure_width_per_col,
        height_per_row=cfg.figure_height_per_row,
        seed=cfg.random_seed + 1,
        draw=draw_series,
        label_kwargs={},
        out_path=out_dir / f"synthetic_series_gallery_{suffix}",
    )
    logger.info("Saved galleries to: %s, %s", patch_pdf_path, series_pdf_path)
    return patch_pdf_path, series_pdf_path


def generate_known_concepts_corpus(cfg: SyntheticDatasetConfig, *, plots: bool = False) -> Path:
    """Generate the corpus ``cfg`` describes and save it (plus, with ``plots``, its gallery PDFs).

    Returns the written HDF5 path, :func:`known_concepts_path` for the default output directory.
    """
    logger.info("Config: %s", cfg)
    data = generate_synthetic_pattern_dataset(cfg)
    logger.info("Generated series shape: %s, labels shape: %s", data["series"].shape, data["labels"].shape)
    out_path = save_dataset(data, cfg)
    if plots:
        plot_galleries(data, cfg)
    return out_path


def derive_pointwise_corpus(source_path: Path, output_dir: Path) -> Path:
    """Derive a patch_length=1 pointwise corpus from an existing patch-N corpus.

    For pointwise models (e.g. FlowState) whose "patch" is a single sample: the series and
    per-sample ``pattern_mask`` are unchanged (the mask is already stored at sample
    resolution), so this is a verbatim copy of every dataset. ``patch_slots`` is also copied
    verbatim and keeps its source patch-length semantics (there is no sample-level "slot"
    concept to recompute it into) — the source patch length is recorded in ``config_json``
    so this is discoverable rather than silently misleading.
    """
    with h5py.File(source_path, "r") as src:
        series_length = int(src.attrs["series_length"])
        source_patch_length = int(src.attrs["patch_length"])

        out_dir = resolve_output_dir(str(output_dir))
        out_path = out_dir / known_concepts_path(1, series_length).name

        with h5py.File(out_path, "w") as dst:
            for name in ("series", "labels", "label_names", "pattern_mask", "patch_slots"):
                src.copy(name, dst)
            dst.attrs["description"] = (
                f"Synthetic time-series pattern dataset (length={series_length}, patch=1; "
                f"derived from patch={source_patch_length} by treating every sample as its own patch)"
            )
            dst.attrs["series_length"] = series_length
            dst.attrs["patch_length"] = 1
            dst.attrs["config_json"] = json.dumps({"derived_from_patch_length": source_patch_length})

    logger.info("Derived pointwise corpus at: %s", out_path.resolve())
    return out_path
