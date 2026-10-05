"""Compare a linear probe on model activations against the single best SAE latent.

For each of the 14 synthetic concepts from ``zeitgeist gen-concepts``, this measures two ways of
reading the concept back out of a checkpoint:

- **Linear probe**: a logistic-regression probe fit directly on the model's raw activations at
  the SAE's block (the paper's baseline for "is the concept linearly represented at all").
- **SAE**: the single SAE latent whose firing (``z > 0``) best predicts the concept, with no
  threshold to tune -- the natural top-k readout. This is computed once per (layer, architecture)
  in ``architectures``, so the baseline fleet's T-SAE, BatchTopK and Matryoshka checkpoints are
  all compared side by side at every layer.

Both are trained on 80% of the corpus's series and scored on the held-out 20% (stratified by
concept), so a probe cannot simply memorize the training tokens. The linear probe doesn't depend
on any SAE, so it's fit once per layer and shared across every architecture compared at that layer.

:func:`run_concept_probes` writes, under ``out_dir``:
    ``concept_probing.csv``               -- one row per (layer, architecture, concept, method); also the cache.
    ``concept_probing_table.tex``         -- the paper table (per-layer and overall geometric means).
    ``concept_metrics_layer<L>.pdf``      -- one Precision/Recall/F1 figure per layer, every architecture vs. the probe.
    ``concept_metrics_all_layers.pdf``    -- the same panels, all layers stacked into one figure for direct comparison.
    ``concept_metrics_by_architecture.pdf`` -- each architecture's geometric mean across layers, vs. the probe.

Layers are numbered as in every comparison output (:func:`zeitgeist.paths.layer_of_block_key`):
1-based, so block ``n`` is layer ``n + 1``, and layer 0 is the model input (the residual stream
entering block 0). ``layers``, the CSV's ``layer`` column, the table and the file names all use
that number; only the checkpoint directory names keep the 0-based block index, which
``sae_template``'s ``{block}`` placeholder receives.

The CSV is a cache keyed by (layer, architecture): a re-run reuses the rows it already holds for
the requested layers and architectures, computes only the missing ones, and renders exactly what
was requested -- rows for other layers/architectures stay in the CSV for a later run but are not
drawn. ``force=True`` recomputes the requested rows. A CSV from before ``architectures`` existed
(no ``architecture`` column) is treated as stale and recomputed; one from before layers went
1-based (no ``schema_version`` column, ``layer`` holding the 0-based block) is converted in place.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from matplotlib.axes import Axes
from scipy import sparse
from scipy.stats import gmean
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from zeitgeist.features.known_concepts import ConceptCorpus, load_concept_corpus
from zeitgeist.features.known_concepts_generator import known_concepts_path
from zeitgeist.io import assert_inference_checkpoint, load_sae_cfg_json, load_sae_for_inference, read_sae_provenance
from zeitgeist.jobs import thread_limited_environment
from zeitgeist.models import ModelAdapter, load_adapter
from zeitgeist.paths import REPO_ROOT, block_key_of_layer, layer_of_block_key
from zeitgeist.report_html import CLUSTER_COLORS, apply_plot_theme, architecture_display_name, title_case
from zeitgeist.saes.capture import iter_block_activations

logger = logging.getLogger("compare_concept_probes")

_TEST_FRACTION = 0.2
_PROBE_C = 1.0
_PROBE_MAX_ITER = 1000
_PROBE_TOL = 1e-4
DEFAULT_WORKERS = 16  # liblinear is single-threaded, so this many probes fit truly in parallel.
_PROBE_METHOD = "Linear Probe"
_SAE_METHOD = "Single SAE Feature"
_NO_ARCHITECTURE = ""  # the "architecture" value on Linear Probe rows, which aren't SAE-specific.
_EPS = 1e-12
DEFAULT_ARCHITECTURES = ("tsae", "batchtopk", "matryoshka")
DEFAULT_LAYERS = (3, 7, 11)  # blocks 2, 6, 10: the early/mid/late default of every 12-block model
DEFAULT_SAE_TEMPLATE = "{arch}_layer{block}_4x_k4"
#: Stamped on every CSV row. 2 = ``layer`` is the 1-based layer number (0 = model input); a CSV
#: without the column predates it and holds the 0-based block index (see :func:`_read_cache`).
_SCHEMA_VERSION = 2
_METRICS = ("precision", "recall", "f1")
_COLUMNS = ("layer", "architecture", "concept", "method", "feature_id", *_METRICS, "schema_version")
_METRIC_TITLES = {"precision": "Precision", "recall": "Recall", "f1": "F1"}

_Series = list[tuple[str, pd.DataFrame]]


def _block_label(layer: int) -> str:
    """How a checkpoint directory spells ``layer``'s block: ``"2"`` for layer 3, ``"input"`` for layer 0."""
    return block_key_of_layer("block", layer).removeprefix("block_")


def _sae_path(model: str, data: str, sae_template: str, architecture: str, layer: int) -> Path:
    """``checkpoints/<model>-baseline-<data>/<sae_template.format(arch=..., block=...)>/final/inference``."""
    return (
        REPO_ROOT
        / "checkpoints"
        / f"{model}-baseline-{data}"
        / sae_template.format(arch=architecture, block=_block_label(layer))
        / "final"
        / "inference"
    )


def _capture_embeddings(corpus: ConceptCorpus, *, adapter: ModelAdapter, block_key: str, batch_size: int) -> np.ndarray:
    """Run every series through the model only, flattened over tokens: ``(n_series * n_tokens, d_in)`` float32.

    Raw activations at a block don't depend on which SAE architecture reads them, so this runs
    once per layer and is shared by every architecture ``_encode_fired`` is then called with.
    """
    corpus.check_patch_size(adapter, "--concepts-path")
    embed: np.ndarray | None = None
    for start, block_act in iter_block_activations(
        corpus.series,
        adapter=adapter,
        block_key=block_key,
        batch_size=batch_size,
        n_tokens=corpus.n_tokens,
        desc=f"Encoding ({block_key})",
    ):
        if embed is None:
            embed = np.empty((corpus.n_series * corpus.n_tokens, block_act.shape[-1]), dtype=np.float32)
        out_start = start * corpus.n_tokens
        out_end = out_start + len(block_act) * corpus.n_tokens
        embed[out_start:out_end] = block_act.reshape(-1, block_act.shape[-1]).numpy()
    assert embed is not None, "the concept corpus is empty"
    return embed


def _nonzero_coordinates(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``np.nonzero`` of a 2D bool array, ~4x faster when it is as sparse as a top-k firing mask.

    Scans the mask as 8-byte words first, so only the few words holding a ``True`` are looked at
    byte by byte; ``np.nonzero`` on the bytes themselves cost more than the dense copy this
    replaced (measured: 230 vs 60 ms per 8192 x 8192 chunk).
    """
    flat = np.ascontiguousarray(mask).reshape(-1)
    if flat.size % 8:
        return np.nonzero(mask)
    words = np.flatnonzero(flat.view(np.uint64))
    word_index, byte = np.nonzero(flat.reshape(-1, 8)[words])
    return np.divmod(words[word_index] * 8 + byte, mask.shape[1])


def _encode_fired(embed: np.ndarray, *, sae, device: str, chunk_size: int) -> sparse.csr_matrix:
    """``sae.encode`` over cached raw activations, chunked. Returns ``(n_tokens, d_sae)`` CSR (``z > 0`` as 1).

    Sparse because the latents are: a top-k SAE fires k of ``d_sae`` latents per token, so the
    dense bool matrix this used to be (~3 GB at d_sae 8k, 200k tokens -- twice over once split
    into train/test) held almost nothing but zeros. Measured on that size the CSR path peaks at
    0.6 GB instead of 3.4 GB and scores the 14 concepts in 0.04 s instead of 1.5 s, at the same
    build cost. No model forward pass is involved (that's ``_capture_embeddings``), so this is
    cheap enough to call once per architecture on the same cached ``embed``.
    """
    n_total = embed.shape[0]
    parts = []
    for start in range(0, n_total, chunk_size):
        chunk = torch.from_numpy(embed[start : start + chunk_size]).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            fired = (sae.encode(chunk) > 0).cpu().numpy()
        rows, cols = _nonzero_coordinates(fired)
        parts.append(sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=fired.shape))
    return sparse.vstack(parts, format="csr")


def _prf(tp: np.ndarray, predicted: np.ndarray, positives: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision/recall/F1, elementwise (broadcasting), 0 wherever a denominator is 0. Works on scalars or arrays."""
    tp, predicted, positives = np.broadcast_arrays(
        *(np.asarray(x, dtype=np.float64) for x in (tp, predicted, positives))
    )
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, positives, out=np.zeros_like(tp), where=positives > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1


def _best_single_features(
    fired_train: sparse.csr_matrix,
    fired_test: sparse.csr_matrix,
    targets: Sequence[tuple[np.ndarray, np.ndarray]],
) -> list[dict]:
    """Per concept, the training-F1-best latent's firing rule (``z_j > 0``), scored on the held-out tokens.

    ``targets`` is one ``(y_train, y_test)`` bool pair per concept. Every concept's per-latent
    true positives come out of one sparse product, ``fired_train.T @ Y_train``.
    """
    y_train = np.stack([y for y, _ in targets], axis=1)
    tp_train = np.asarray(fired_train.T @ y_train.astype(np.int32)).T  # (concepts, d_sae)
    fired_count_train = np.asarray(fired_train.sum(axis=0)).ravel()
    _, _, f1_train = _prf(tp_train, fired_count_train[None, :], y_train.sum(axis=0)[:, None])
    best = np.argmax(f1_train, axis=1)

    fired_test = fired_test.tocsc()
    results = []
    for concept, (_, y_test) in enumerate(targets):
        column = fired_test[:, int(best[concept])].toarray().ravel() > 0
        precision, recall, f1 = (
            float(x) for x in _prf(int((column & y_test).sum()), int(column.sum()), int(y_test.sum()))
        )
        results.append({"feature_id": int(best[concept]), "precision": precision, "recall": recall, "f1": f1})
    return results


def _fit_probe(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, seed: int) -> dict:
    clf = LogisticRegression(
        solver="liblinear",
        C=_PROBE_C,
        class_weight="balanced",
        fit_intercept=True,
        max_iter=_PROBE_MAX_ITER,
        tol=_PROBE_TOL,
        random_state=seed,
    )
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, pred, average="binary", zero_division=0)
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def _row(layer: int, architecture: str, concept: str, method: str, result: dict) -> dict:
    """One CSV row (:data:`_COLUMNS`); ``result`` holds the metrics, plus ``feature_id`` for an SAE row."""
    values = (layer, architecture, concept, method, result.get("feature_id", np.nan))
    return dict(zip(_COLUMNS, (*values, *(result[m] for m in _METRICS), _SCHEMA_VERSION), strict=True))


def _run_layer(
    layer: int,
    *,
    sae_paths: dict[str, Path],
    block_key: str,
    fit_probe: bool,
    corpus: ConceptCorpus,
    is_train_series: np.ndarray,
    adapter: ModelAdapter,
    device: str,
    batch_size: int,
    workers: int,
    seed: int,
) -> list[dict]:
    """The rows of one layer: the linear probe's if ``fit_probe``, and each SAE in ``sae_paths``'s."""
    logger.info("Layer %d: %s (%s%s)", layer, block_key, list(sae_paths), " + linear probe" if fit_probe else "")
    embed = _capture_embeddings(corpus, adapter=adapter, block_key=block_key, batch_size=batch_size)

    token_label = np.repeat(corpus.labels, corpus.n_tokens)
    token_motif = corpus.motif_mask.reshape(-1)
    is_train_token = np.repeat(is_train_series, corpus.n_tokens)
    label_train, label_test = token_label[is_train_token], token_label[~is_train_token]
    motif_train, motif_test = token_motif[is_train_token], token_motif[~is_train_token]
    concept_targets = [
        ((label_train == concept_id) & motif_train, (label_test == concept_id) & motif_test)
        for concept_id in range(len(corpus.label_names))
    ]

    rows = []
    if fit_probe:
        embed_train, embed_test = embed[is_train_token], embed[~is_train_token]
        logger.info("Layer %d: fitting %d linear probes (%d workers)", layer, len(concept_targets), workers)
        with thread_limited_environment(1):
            probe_results = Parallel(n_jobs=workers)(
                delayed(_fit_probe)(embed_train, y_train, embed_test, y_test, seed)
                for y_train, y_test in concept_targets
            )
        rows += [
            _row(layer, _NO_ARCHITECTURE, name, _PROBE_METHOD, result)
            for name, result in zip(corpus.label_names, probe_results, strict=True)
        ]

    chunk_size = batch_size * corpus.n_tokens
    for architecture, sae_path in sae_paths.items():
        sae, _, _, cfg_dict = load_sae_for_inference(sae_path, device)
        assert_inference_checkpoint(cfg_dict)
        fired = _encode_fired(embed, sae=sae, device=device, chunk_size=chunk_size)
        results = _best_single_features(fired[is_train_token], fired[~is_train_token], concept_targets)
        rows += [
            _row(layer, architecture, name, _SAE_METHOD, result)
            for name, result in zip(corpus.label_names, results, strict=True)
        ]
    return rows


def _geomean(values: np.ndarray) -> float:
    return float(gmean(np.clip(values, _EPS, None)))


def _write_latex_table(df: pd.DataFrame, layers: list[int], architectures: list[str], out_path: Path) -> None:
    n_groups = 1 + len(architectures)

    def metric_cells(method_df: pd.DataFrame) -> list[str]:
        return [f"{_geomean(method_df[metric].to_numpy()):.3f}" for metric in _METRICS]

    def row(label: str, sub: pd.DataFrame) -> str:
        cells = [label, *metric_cells(sub[sub["method"] == _PROBE_METHOD])]
        for architecture in architectures:
            method_df = sub[(sub["method"] == _SAE_METHOD) & (sub["architecture"] == architecture)]
            cells += metric_cells(method_df)
        return " & ".join(cells) + r" \\"

    body_rows = [row(str(layer), df[df["layer"] == layer]) for layer in layers]
    overall_row = row("Geometric mean", df)

    header_labels = [_PROBE_METHOD, *(architecture_display_name(a) for a in architectures)]
    header_row = " & ".join(["", *(rf"\multicolumn{{3}}{{c}}{{{label}}}" for label in header_labels)]) + r" \\"
    cmidrules = " ".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(n_groups))
    metric_header = "Layer & " + " & ".join(["Precision", "Recall", "F1"] * n_groups) + r" \\"
    col_spec = "l " + " ".join(["ccc"] * n_groups)

    latex = "\n".join(
        [
            rf"\begin{{tabular}}{{{col_spec}}}",
            r"    \toprule",
            f"    {header_row}",
            f"    {cmidrules}",
            f"    {metric_header}",
            r"    \midrule",
            *(f"    {r}" for r in body_rows),
            r"    \midrule",
            f"    {overall_row}",
            r"    \bottomrule",
            r"\end{tabular}",
            "",
        ]
    )
    out_path.write_text(latex)
    logger.info("Wrote LaTeX table: %s", out_path)


def _method_series(
    df: pd.DataFrame,
    architectures: list[str],
    per_concept: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    sae_suffix: str = " SAE",
) -> _Series:
    """One ``(label, per_concept(rows))`` entry per architecture's SAE, then the linear probe's.

    ``per_concept`` reduces a method's rows to one row per concept indexed by concept, with
    ``precision``/``recall``/``f1`` columns -- one bar group member per entry, in order.
    """
    sae_df = df[df["method"] == _SAE_METHOD]
    series = [
        (f"{architecture_display_name(a)}{sae_suffix}", per_concept(sae_df[sae_df["architecture"] == a]))
        for a in architectures
    ]
    series.append((_PROBE_METHOD, per_concept(df[df["method"] == _PROBE_METHOD])))
    return series


def _by_concept(rows: pd.DataFrame) -> pd.DataFrame:
    """One layer's rows of one method, indexed by concept (already one row per concept)."""
    return rows.set_index("concept")


def _geomean_by_concept(rows: pd.DataFrame) -> pd.DataFrame:
    """One method's rows across layers, geometric-meaned per concept (the table's "Geometric mean" row)."""
    return rows.groupby("concept")[list(_METRICS)].agg(_geomean)


def _draw_prf_panel(
    ax: Axes, series: _Series, metric: str, concept_order: list[str], *, tick_labels: bool, first_column: bool
) -> None:
    """One metric's horizontal grouped bars: one bar per ``series`` entry per concept, 0-1 x scale."""
    n_series = len(series)
    bar_height = 0.7 / n_series
    y = np.arange(len(concept_order))
    for i, (label, series_df) in enumerate(series):
        values = [series_df.loc[c, metric] for c in concept_order]
        offset = (i - (n_series - 1) / 2) * bar_height
        ax.barh(y + offset, values, height=bar_height, color=CLUSTER_COLORS[i % len(CLUSTER_COLORS)], label=label)
    # 1.05 (not 1.0) so a bar landing exactly at the ceiling doesn't sit flush against the
    # panel's right edge, indistinguishable from one that just falls short of it.
    ax.set_xlim(0.0, 1.05)
    ax.grid(axis="x", alpha=0.3)
    ticks = np.arange(0.0, 1.01, 0.2)
    ax.set_xticks(ticks)
    # Every panel but the first would otherwise print "0.0" right beside the previous panel's
    # "1.0", with `wspace` too small to fit both -- drop the redundant left tick.
    if tick_labels:
        ax.set_xticklabels(["" if t == 0.0 and not first_column else f"{t:.1f}" for t in ticks])
    else:
        ax.set_xticklabels([])
    # A tight, inverted range instead of invert_yaxis() -- its default 5% autoscale margin left
    # visible dead space above the first bar group and below the last one. Half the full group
    # span (bar_height * n_series) plus a small pad just clears the outermost bars.
    half_span = (bar_height * n_series) / 2 + 0.15
    ax.set_ylim(len(concept_order) - 1 + half_span, -half_span)


def _concept_labels(concept_order: list[str]) -> list[str]:
    return [title_case(c.replace("_", " ")) for c in concept_order]


def _render_grouped_metrics_figure(series: _Series, concept_order: list[str], out_path: Path) -> None:
    """Precision/Recall/F1 panels, each with one grouped horizontal bar per ``series`` entry."""
    apply_plot_theme()
    fig, axes = plt.subplots(
        1, 3, figsize=(9.5, 0.32 * len(concept_order) + 1.4), sharey=True, gridspec_kw={"wspace": 0.12}
    )
    # Placed by hand (subplots_adjust below); apply_plot_theme's autolayout could not place the
    # figure legend anyway and only warned on every save.
    fig.set_layout_engine("none")
    for panel_index, (ax, metric) in enumerate(zip(axes, _METRICS, strict=True)):
        _draw_prf_panel(ax, series, metric, concept_order, tick_labels=True, first_column=panel_index == 0)
        ax.set_title(title_case(_METRIC_TITLES[metric]))
    axes[0].set_yticks(np.arange(len(concept_order)))
    axes[0].set_yticklabels(_concept_labels(concept_order), fontsize=12)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(series),
        frameon=False,
        bbox_to_anchor=(0.5, 0.99),
        fontsize=12,
        handlelength=1.8,
    )
    fig.subplots_adjust(top=0.87)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    logger.info("Wrote figure: %s", out_path)


def _render_all_layers_figure(
    df: pd.DataFrame, layers: list[int], architectures: list[str], concept_order: list[str], out_path: Path
) -> None:
    """Every layer's Precision/Recall/F1 panels stacked into one figure, one row per layer.

    Kept alongside the per-layer PDFs, not a replacement for them -- this lets a reader compare
    layers directly in an appendix without flipping between files.
    """
    apply_plot_theme()
    n_layers = len(layers)
    row_height = 0.32 * len(concept_order) + 0.3
    fig_height = row_height * n_layers + 0.9  # +0.9in for the shared legend, titles, and x-axis ticks.
    fig, axes = plt.subplots(
        n_layers, 3, figsize=(9.5, fig_height), gridspec_kw={"wspace": 0.12, "hspace": 0.15}, squeeze=False
    )
    fig.set_layout_engine("none")  # placed by hand, as in _render_grouped_metrics_figure
    for row, layer in enumerate(layers):
        series = _method_series(df[df["layer"] == layer], architectures, _by_concept)
        for col, metric in enumerate(_METRICS):
            ax = axes[row, col]
            _draw_prf_panel(ax, series, metric, concept_order, tick_labels=row == n_layers - 1, first_column=col == 0)
            if row == 0:
                ax.set_title(title_case(_METRIC_TITLES[metric]))
            if col == 0:
                ax.set_yticks(np.arange(len(concept_order)))
                ax.set_yticklabels(_concept_labels(concept_order), fontsize=9)
                ax.set_ylabel(f"Layer {layer}", fontsize=12, labelpad=10)
            else:
                ax.set_yticks([])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        fontsize=12,
        handlelength=1.8,
    )
    fig.subplots_adjust(top=1.0 - 0.5 / fig_height)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    logger.info("Wrote figure: %s", out_path)


def _requested_units(layers: Sequence[int], architectures: Sequence[str]) -> list[tuple[int, str]]:
    """Every (layer, architecture) the request covers, the linear probe being architecture ``""``."""
    return [(layer, a) for layer in layers for a in (_NO_ARCHITECTURE, *architectures)]


def _units(df: pd.DataFrame) -> pd.Series:
    return pd.Series(list(zip(df["layer"], df["architecture"], strict=True)), index=df.index, dtype=object)


def _read_cache(csv_path: Path) -> pd.DataFrame | None:
    """The cached rows, with 1-based layers; ``None`` when there is no usable cache.

    A CSV with no ``schema_version`` column was written while ``layer`` still held the 0-based
    block index. Its rows are as valid as ever, so the column is converted rather than the
    (GPU-costly) probes recomputed, and the converted CSV is written back so this happens once.
    """
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    if "architecture" not in df.columns:
        logger.info("%s predates --architectures (no 'architecture' column); recomputing.", csv_path)
        return None
    # Empty-string "architecture" values on Linear Probe rows round-trip through CSV as NaN.
    df["architecture"] = df["architecture"].fillna(_NO_ARCHITECTURE)
    if "schema_version" not in df.columns:
        df["layer"] = [layer_of_block_key(f"block_{int(block)}") for block in df["layer"]]
        df["schema_version"] = _SCHEMA_VERSION
        df.to_csv(csv_path, index=False)
        logger.info("Converted %s from 0-based block indices to 1-based layer numbers.", csv_path)
    df["layer"] = df["layer"].astype(int)
    return df


def _compute_results(
    todo: dict[int, tuple[list[str], bool]],
    *,
    model: str,
    data: str,
    sae_template: str,
    architectures: list[str],
    concepts_path: Path | None,
    device: str,
    batch_size: int,
    workers: int,
    seed: int,
) -> pd.DataFrame:
    """The missing rows: per layer in ``todo``, the SAEs ``(architectures to compute, fit the probe?)``.

    Every requested architecture at a ``todo`` layer has its provenance read (a cfg.json, no
    weights), even one whose rows are cached: they must agree on the block they read, which is
    also the block the probe is fit on.
    """
    # Every (layer, architecture) must belong to the same model and actually sit at that layer:
    # read every SAE's provenance up front so a mismatched combination fails before any
    # (expensive) encoding starts.
    block_keys: dict[int, str] = {}
    model_names = set()
    for layer in todo:
        keys = {}
        for architecture in architectures:
            sae_path = _sae_path(model, data, sae_template, architecture, layer)
            provenance = read_sae_provenance(load_sae_cfg_json(sae_path))
            if layer_of_block_key(provenance.activation_key) != layer:
                raise ValueError(
                    f"{sae_path} reads {provenance.activation_key}, which is layer "
                    f"{layer_of_block_key(provenance.activation_key)}, not the requested layer {layer} "
                    "(layers are 1-based; 0 is the model input)."
                )
            keys[architecture] = provenance.activation_key
            model_names.add(provenance.model_name)
        if len(set(keys.values())) != 1:
            raise ValueError(f"Layer {layer}: architectures don't agree on which block they read: {keys}")
        block_keys[layer] = next(iter(keys.values()))
    if len(model_names) != 1:
        raise ValueError(f"--layers/--architectures span more than one model's SAEs: {sorted(model_names)}")
    model_name = model_names.pop()

    adapter = load_adapter(model_name, device=device)
    concepts_path = concepts_path or known_concepts_path(adapter.patch_size)
    if not concepts_path.exists():
        raise FileNotFoundError(
            f"No labelled concept corpus at {concepts_path}; generate it with "
            f"'uv run zeitgeist gen-concepts --patch-length {adapter.patch_size}'."
        )
    corpus = load_concept_corpus(concepts_path)
    logger.info(
        "Corpus: %s (%d series, %d concepts, %d tokens/series)",
        concepts_path,
        corpus.n_series,
        len(corpus.label_names),
        corpus.n_tokens,
    )

    series_idx = np.arange(corpus.n_series)
    train_idx, _ = train_test_split(series_idx, test_size=_TEST_FRACTION, stratify=corpus.labels, random_state=seed)
    is_train_series = np.zeros(corpus.n_series, dtype=bool)
    is_train_series[train_idx] = True

    rows: list[dict] = []
    for layer, (layer_architectures, fit_probe) in todo.items():
        rows.extend(
            _run_layer(
                layer,
                sae_paths={a: _sae_path(model, data, sae_template, a, layer) for a in layer_architectures},
                block_key=block_keys[layer],
                fit_probe=fit_probe,
                corpus=corpus,
                is_train_series=is_train_series,
                adapter=adapter,
                device=device,
                batch_size=batch_size,
                workers=workers,
                seed=seed,
            )
        )
    return pd.DataFrame(rows)


def run_concept_probes(
    *,
    model: str,
    data: str,
    architectures: Sequence[str],
    layers: Sequence[int],
    concepts_path: Path | None,
    out_dir: Path | None,
    device: str,
    batch_size: int,
    workers: int,
    seed: int,
    force: bool,
    sae_template: str = DEFAULT_SAE_TEMPLATE,
) -> None:
    """Score a linear probe and the best single SAE latent per concept, then write the table and figures.

    ``layers`` are 1-based layer numbers (0 = the model input; see the module docstring), and
    ``sae_template``'s ``{arch}``/``{block}`` placeholders receive each architecture and the
    0-based block index of each layer (``"input"`` for layer 0). Rows already in
    ``<out_dir>/concept_probing.csv`` for a requested (layer, architecture) are reused unless
    ``force``; only the missing ones are computed, and only the requested ones are rendered.
    ``concepts_path`` of ``None`` means the model's patch-size corpus; ``out_dir`` of ``None``
    means ``checkpoints/<model>-baseline-<data>/comparisons/concept_probing``.
    """
    layers = sorted(dict.fromkeys(int(layer) for layer in layers))
    architectures = list(dict.fromkeys(architectures))
    if any(layer < 0 for layer in layers):
        raise ValueError(f"Layers are 1-based with 0 as the model input; got {layers}")
    out_dir = (
        out_dir or REPO_ROOT / "checkpoints" / f"{model}-baseline-{data}" / "comparisons" / "concept_probing"
    ).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "concept_probing.csv"

    requested = _requested_units(layers, architectures)
    cached = _read_cache(csv_path)
    if cached is None:
        cached = pd.DataFrame(columns=list(_COLUMNS))
    elif force:
        cached = cached[~_units(cached).isin(requested)]
    have = set(_units(cached))
    missing = [unit for unit in requested if unit not in have]
    if missing:
        todo = {
            layer: ([a for a in architectures if (layer, a) in missing], (layer, _NO_ARCHITECTURE) in missing)
            for layer in dict.fromkeys(layer for layer, _ in missing)
        }
        logger.info("Computing %d of %d requested (layer, architecture) row sets", len(missing), len(requested))
        new = _compute_results(
            todo,
            model=model,
            data=data,
            sae_template=sae_template,
            architectures=architectures,
            concepts_path=concepts_path,
            device=device,
            batch_size=batch_size,
            workers=workers,
            seed=seed,
        )
        cached = new if cached.empty else pd.concat([cached, new], ignore_index=True)
        cached.to_csv(csv_path, index=False)
        logger.info("Wrote results: %s", csv_path)
    else:
        logger.info("Reusing cached results: %s (pass --force to recompute)", csv_path)

    df = cached[_units(cached).isin(requested)]
    # Concept order follows the corpus's own label order: rows are appended concept-by-concept,
    # so the first appearance of each name in the frame recovers it.
    concept_order = list(dict.fromkeys(df["concept"]))

    _write_latex_table(df, layers, architectures, out_dir / "concept_probing_table.tex")
    for layer in layers:
        series = _method_series(df[df["layer"] == layer], architectures, _by_concept)
        _render_grouped_metrics_figure(series, concept_order, out_dir / f"concept_metrics_layer{layer}.pdf")
    _render_all_layers_figure(df, layers, architectures, concept_order, out_dir / "concept_metrics_all_layers.pdf")
    # Every architecture geometric-meaned across layers, plus the linear probe as a reference
    # series (the same aggregate the LaTeX table's "Geometric mean" row reports) -- the "which
    # architecture wins overall" summary to go with the per-layer breakdown figures.
    _render_grouped_metrics_figure(
        _method_series(df, architectures, _geomean_by_concept, sae_suffix=""),
        concept_order,
        out_dir / "concept_metrics_by_architecture.pdf",
    )
