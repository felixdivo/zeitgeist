"""Optimize a synthetic maximally-activating input time series per SAE feature.

For each (feature, seed) the input series is optimized by gradient ascent on the feature's
pre-activation, straight through the frozen model and SAE, with an L2 term keeping the series
roughly unit-variance. What is kept is the single most-activating patch, shape-normalized the way
the ``/patch_clusters`` medoids are, in ``<SAE>/feature_analysis.h5`` ``/input_max``, plus one PDF
per (feature, seed) under ``<SAE>/exploration/input_maximization``.
:func:`run_input_maximization` is the resumable driver behind ``zeitgeist features input-max``.
"""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.axes import Axes
from matplotlib.colors import Normalize

from zeitgeist.clustering.patches import shape_normalize
from zeitgeist.features.known_concepts_generator import resolve_output_dir
from zeitgeist.io import (
    INPUT_MAX_GROUP,
    group_exists,
    load_inference_sae,
    load_input_max_patches,
    load_sae_cfg_json,
    mismatched_attrs,
    read_group_attrs,
    read_sae_provenance,
    save_input_max_patches,
    scatter_column,
    upsert_properties_columns,
)
from zeitgeist.io.checkpoints import SAE_WEIGHTS_FILENAME
from zeitgeist.io.feature_analysis import file_sha256, stamp_group_attrs
from zeitgeist.models import ModelAdapter, load_adapter
from zeitgeist.paths import resolve_sae_path
from zeitgeist.report_html import apply_plot_theme
from zeitgeist.saes.capture import ActivationCapture

logger = logging.getLogger("input_maximization")

DEFAULT_CONTEXT_LENGTH = 512
DEFAULT_STEPS = 400
DEFAULT_LR = 0.001
DEFAULT_L2_WEIGHT = 1e-3
DEFAULT_DPI = 140
# /input_max is rewritten whole, so this is a checkpoint interval, not a batch size: a few KB
# per feature makes rewriting cheap next to one feature's optimization.
SAVE_EVERY_FEATURES = 50


@dataclass(kw_only=True)
class InputMaxConfig:
    """One input-max run. The defaults are what ``features analyze --with-input-max`` runs and
    what ``features input-max``'s flags default to; ``feature_ids=None`` means every feature."""

    sae_path: str
    device: str
    model_id: str = ""  # filled from SAE provenance by run_input_maximization()
    block: str = ""  # filled from SAE provenance by run_input_maximization()
    output_dir: str | None = None
    feature_ids: list[int] | None = None
    context_length: int = DEFAULT_CONTEXT_LENGTH
    steps: int = DEFAULT_STEPS
    lr: float = DEFAULT_LR
    l2_weight: float = DEFAULT_L2_WEIGHT
    seeds: list[int] = field(default_factory=lambda: [0])
    create_folders: bool = False
    force: bool = False


class FeatureOptimizationResult(TypedDict):
    feature_id: int
    best_objective: float
    initial_series: np.ndarray
    series: np.ndarray
    feature_values: np.ndarray
    history: list[dict[str, float]]


def _capture_hidden(adapter: ModelAdapter, block: str, series: torch.Tensor) -> torch.Tensor:
    """Capture the hidden activations at ``block``, keeping the graph back to ``series``."""
    if series.ndim == 1:
        series = series[None, :]
    # detach=False keeps the autograd graph so gradients flow back to ``series``.
    # ActivationCapture drops the trailing structural tokens by default, leaving only the
    # context-patch tokens.
    with ActivationCapture(adapter, keys={block}, detach=False) as capture:
        adapter.encode(series)
    if not capture.captures[block]:
        raise RuntimeError(f"No activations captured for {block}")
    hidden = capture.captures[block][0]
    if not hidden.requires_grad:
        raise NotImplementedError(
            f"{adapter.name}: the captured activations are detached from the graph (its forward "
            "runs under torch.no_grad), so input maximization cannot optimize through it."
        )
    return hidden


def _feature_scores(
    sae,
    flat_hidden: torch.Tensor,
    feature_id: int,
) -> torch.Tensor:
    """The target feature's pre-activation at every token, as float32."""
    pre_relu_activations: torch.Tensor | None = None

    def hook(module, inputs, output):
        nonlocal pre_relu_activations
        pre_relu_activations = output

    handle = sae.hook_sae_acts_pre.register_forward_hook(hook)
    try:
        _ = sae.encode(flat_hidden.float())
    finally:
        handle.remove()
    if pre_relu_activations is None:
        raise RuntimeError("No pre-ReLU activations captured from SAE")
    return pre_relu_activations[:, feature_id].float()


def optimize_feature(
    *, adapter: ModelAdapter, sae, cfg: InputMaxConfig, feature_id: int, context_length: int, seed: int
) -> FeatureOptimizationResult:
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Create starting Time Series
    series = torch.randn(context_length, device=cfg.device, dtype=torch.float32)
    initial_series = series.detach().cpu().clone()
    series.requires_grad_(True)
    optimizer = torch.optim.Adam([series], lr=cfg.lr)

    history: list[dict[str, float]] = []
    best_objective = -float("inf")
    best_series: torch.Tensor | None = None
    best_feature_values: torch.Tensor | None = None

    for step in range(cfg.steps):
        optimizer.zero_grad(set_to_none=True)
        hidden = _capture_hidden(adapter, cfg.block, series)
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])

        # Get SAE Features
        feature_value = _feature_scores(sae, flat_hidden, feature_id)
        objective = feature_value.max()

        # Compute loss
        l2 = series.pow(2).mean()
        objective_loss = -objective
        l2_loss = torch.abs(l2 - 1)

        loss = objective_loss + cfg.l2_weight * l2_loss

        loss.backward()

        grad = series.grad
        if grad is None:
            raise RuntimeError("Expected optimized series to have gradients after backward().")
        # Already a per-timestep mean, so the plot shows it as is.
        grad_abs_mean = grad.detach().abs().mean().cpu().item()

        loss_value = float(loss.detach().cpu())

        objective_value = float(objective.detach().cpu())
        history.append(
            {
                "step": float(step),
                "objective": objective_value,
                "loss": loss_value,
                "objective_loss": float(objective_loss.detach().cpu()),
                "l2": float(l2.detach().cpu()),
                "l2_loss": float(l2_loss.detach().cpu()),
                "grad_abs_mean": grad_abs_mean,
            }
        )
        # Track the best series across training. This must happen before
        # optimizer.step(), which updates `series` in place -- snapshotting after it
        # would pair a post-step series with the pre-step objective and activations.
        if objective_value > best_objective:
            best_objective = objective_value
            best_series = series.detach().cpu().clone()
            best_feature_values = feature_value.detach().cpu().clone()

        optimizer.step()

    if best_series is None or best_feature_values is None:
        raise RuntimeError(f"Feature {feature_id} produced no finite objective values")

    return {
        "feature_id": feature_id,
        "best_objective": best_objective,
        "initial_series": initial_series.numpy(),
        "series": best_series.numpy(),
        "feature_values": best_feature_values.numpy(),
        "history": history,
    }


def _extract_patch(series: np.ndarray, feature_values: np.ndarray, patch_size: int) -> tuple[int, np.ndarray] | None:
    """The optimized series' most-activating patch, shape-normalized; ``None`` if it is incomplete.

    Deliberately the same recipe :func:`zeitgeist.clustering.patches.extract_activating_patches`
    applies to real series, so the result is directly comparable to the cluster medoids in
    ``/patch_clusters``: real patches are z-scored against their source series and then
    shape-normalized, while the optimized series is already roughly unit-variance thanks to the
    L2 term — after ``shape_normalize`` both are offset- and scale-free.
    """
    token_id = int(np.asarray(feature_values).reshape(-1).argmax())
    patch = np.asarray(series, dtype=np.float64)[token_id * patch_size : (token_id + 1) * patch_size]
    if patch.shape[0] != patch_size:
        return None
    return token_id, shape_normalize(patch[None, :])[0]


def _resolve_context_length(cfg: InputMaxConfig, adapter: ModelAdapter) -> tuple[int, int]:
    patch_size = int(adapter.patch_size)
    max_context = int(adapter.context_length)

    if cfg.context_length <= 0:
        raise ValueError(f"context_length must be > 0, got {cfg.context_length}")
    context_length = min(int(cfg.context_length), max_context)
    if context_length < cfg.context_length:
        logger.warning("Clipped context_length from %d to model maximum %d", cfg.context_length, context_length)
    return context_length, patch_size


def _save_feature_plot(
    *,
    image_path: Path,
    feature_id: int,
    block: str,
    best_objective: float,
    series_np: np.ndarray,
    feature_values_np: np.ndarray,
    patch_size: int,
    history: list[dict[str, float]],
) -> None:
    apply_plot_theme()
    steps = [row["step"] for row in history]
    objectives = [row["objective"] for row in history]
    losses = [row["loss"] for row in history]
    objective_losses = [row["objective_loss"] for row in history]
    l2_losses = [row["l2_loss"] for row in history]
    grad_abs_means = [row["grad_abs_mean"] for row in history]
    feature_values_np = np.asarray(feature_values_np, dtype=float).reshape(-1)

    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(2, 3, height_ratios=[2, 1])
    final_ax = fig.add_subplot(gs[0, :])
    loss_ax = fig.add_subplot(gs[1, 0])
    objective_ax = fig.add_subplot(gs[1, 1])
    gradient_ax = fig.add_subplot(gs[1, 2])

    feature_norm = Normalize(
        vmin=float(np.nanmin(feature_values_np)),
        vmax=float(np.nanmax(feature_values_np)),
    )
    feature_cmap = plt.colormaps["viridis"]

    loss_ax.plot(steps, losses, label="Total", linewidth=1.2)
    loss_ax.plot(steps, objective_losses, label="-Objective", linewidth=1.2)
    loss_ax.plot(steps, l2_losses, label="L2 Regularization", linewidth=1.2)
    loss_ax.set_title("Loss")
    loss_ax.set_xlabel("Step")
    loss_ax.set_ylabel("Loss")
    loss_ax.legend()

    objective_ax.plot(steps, objectives, linewidth=1.2)
    objective_ax.set_title("Objective")
    objective_ax.set_xlabel("Step")
    objective_ax.set_ylabel("Activation")

    gradient_ax.plot(steps, grad_abs_means, linewidth=1.2)
    gradient_ax.set_title("Mean Absolute Gradient")
    gradient_ax.set_xlabel("Step")
    gradient_ax.set_ylabel(r"$\frac{1}{T}\sum_t |\partial L / \partial x_t|$")

    _shade_token_background(
        final_ax,
        values=feature_values_np,
        series_length=len(series_np),
        patch_size=patch_size,
        cmap=feature_cmap,
        norm=feature_norm,
    )
    final_ax.plot(series_np, color="black", linewidth=1.2)
    final_ax.set_title("Final Time Series")
    final_ax.set_xlabel("Time")
    final_ax.set_ylabel("Value")

    fig.suptitle(
        f"Feature {feature_id}, Block {block} (Best Objective = {best_objective:.4g})",
        fontsize=11,
    )
    fig.colorbar(
        plt.cm.ScalarMappable(norm=feature_norm, cmap=feature_cmap),
        ax=final_ax,
        label="Target Feature Activation",
    )
    fig.tight_layout()
    fig.savefig(image_path, dpi=DEFAULT_DPI, bbox_inches="tight")  # dpi only bites rasterized artists
    plt.close(fig)


def _shade_token_background(
    ax: Axes,
    *,
    values: np.ndarray,
    series_length: int,
    patch_size: int,
    cmap,
    norm: Normalize,
) -> None:
    patch_size = max(1, int(patch_size))
    for token_index, value in enumerate(values):
        start = token_index * patch_size
        end = min(start + patch_size, series_length)
        if start >= series_length:
            break
        ax.axvspan(start, end, color=cmap(norm(float(value))), alpha=0.35, linewidth=0)


#: Which SAE checkpoint a stored ``/input_max`` was optimized through, beside the settings: the
#: hashes of its ``cfg.json`` and its weights, since a checkpoint retrained in place keeps its path.
#: (The firing index is not among them: input-max starts from noise and never reads it.)
_IDENTITY_KEYS = ("sae_cfg_sha256", "sae_weights_sha256")


def _sae_identity(sae_path: Path) -> dict[str, str]:
    """This checkpoint's `_IDENTITY_KEYS`; `""` for a file that is not there to hash."""
    files = {"sae_cfg_sha256": sae_path / "cfg.json", "sae_weights_sha256": sae_path / SAE_WEIGHTS_FILENAME}
    return {key: file_sha256(path) if path.exists() else "" for key, path in files.items()}


def _requested_settings(cfg: InputMaxConfig, sae_path: Path) -> dict[str, object]:
    """The optimization settings a stored ``/input_max`` must agree on before its rows may be reused.

    Stored as the group's attrs and compared against them on the next run. The context length
    is the *requested* one rather than the resolved one, so the check can be made before the
    pipeline (which is what clips it to the model maximum) is loaded -- the whole point is to
    decide without paying for a model load. ``model_id`` + ``block`` stand in for the patch
    size, which is the model's and so cannot differ while those two match; `_IDENTITY_KEYS` pin
    the SAE itself.
    """
    return {
        "requested_context_length": cfg.context_length,
        "steps": cfg.steps,
        "lr": cfg.lr,
        "l2_weight": cfg.l2_weight,
        "model_id": cfg.model_id,
        "block": cfg.block,
        **_sae_identity(sae_path),
    }


def _reusable_rows(sae_path: Path, cfg: InputMaxConfig) -> dict[str, np.ndarray]:
    """Rows of a stored ``/input_max`` that this run may keep, or ``{}`` if none may be.

    Optimizing one feature costs minutes of GPU, so a re-run must not redo what an earlier
    run at these same settings already did. Rows produced under different settings are not
    interchangeable with this run's, so they are dropped wholesale rather than mixed in.
    """
    if cfg.force or not group_exists(sae_path, INPUT_MAX_GROUP):
        return {}
    stored = read_group_attrs(sae_path, INPUT_MAX_GROUP)
    requested = _requested_settings(cfg, sae_path)
    # A group optimized before `_IDENTITY_KEYS` were recorded cannot say which SAE it came from; it
    # is taken at its word rather than re-optimized wholesale (minutes of GPU per feature), and
    # stamped with this checkpoint's identity, so the full check applies from the next run on.
    reasons = mismatched_attrs(stored, requested, accept_absent=_IDENTITY_KEYS)
    if reasons:
        logger.info("Ignoring the stored /%s: %s", INPUT_MAX_GROUP, "; ".join(reasons))
        return {}
    stamp_group_attrs(sae_path, INPUT_MAX_GROUP, {key: requested[key] for key in _IDENTITY_KEYS if key not in stored})
    table, patches, _ = load_input_max_patches(sae_path)
    return {
        "feature_ids": table["feature_ids"].to_numpy(dtype=np.int64),
        "seeds": table["seeds"].to_numpy(dtype=np.int32),
        "token_ids": table["token_ids"].to_numpy(dtype=np.int16),
        "best_objective": table["best_objective"].to_numpy(dtype=np.float32),
        "patches": np.asarray(patches, dtype=np.float32),
    }


@contextmanager
def _matmul_precision(precision: str) -> Iterator[None]:
    """``torch.set_float32_matmul_precision(precision)`` for the block, restored after it."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def run_input_maximization(cfg: InputMaxConfig) -> bool:
    """Optimize a synthetic maximally-activating input per (feature, seed).

    Returns whether it optimized anything: ``False`` means every requested (feature, seed)
    was already in ``/input_max`` at these settings, so not even the model was loaded --
    ``features analyze`` reads that to leave the earlier run's recorded timing and revision
    stamp alone.
    """
    sae_path = resolve_sae_path(cfg.sae_path)

    # cfg.json only -- reading the provenance and d_sae costs nothing, and both are needed to
    # decide whether there is any work left before a GPU is touched.
    sae_cfg = load_sae_cfg_json(sae_path)
    provenance = read_sae_provenance(sae_cfg)
    cfg.block = provenance.activation_key
    cfg.model_id = provenance.model_name
    logger.info("SAE provenance: block=%s model=%s", cfg.block, cfg.model_id)

    d_sae = int(sae_cfg["d_sae"])
    feature_ids = list(range(d_sae)) if cfg.feature_ids is None else list(cfg.feature_ids)
    kept = _reusable_rows(sae_path, cfg)
    done = set(zip(kept["feature_ids"].tolist(), kept["seeds"].tolist(), strict=True)) if kept else set()
    pending = [(fid, seed) for fid, seed in product(feature_ids, cfg.seeds) if (fid, seed) not in done]
    if not pending:
        logger.info(
            "All %d (feature, seed) pair(s) are already in /%s at these settings; nothing to do (pass --force).",
            len(feature_ids) * len(cfg.seeds),
            INPUT_MAX_GROUP,
        )
        return False
    if done:
        logger.info("Resuming: %d (feature, seed) pair(s) recovered from /%s", len(done), INPUT_MAX_GROUP)

    # Only now: a run with nothing to do must not create (or touch) an output directory.
    output_dir = resolve_output_dir(cfg.output_dir or str(sae_path / "exploration" / "input_maximization"))
    image_dir = output_dir / "images"

    # TF32 matmuls for the optimization's forward/backward passes, scoped to this run: setting it
    # process-wide would leak into every stage `features analyze` runs after this one.
    with _matmul_precision("high"):
        logger.info("Loading SAE: %s", sae_path)
        sae = load_inference_sae(sae_path, device=cfg.device)
        sae.threshold = torch.nn.Parameter(torch.tensor(0.0))
        sae.eval()
        for param in sae.parameters():
            param.requires_grad_(False)

        feature_width = max(4, len(str(d_sae - 1)))

        logger.info("Loading model: %s", cfg.model_id)
        adapter = load_adapter(cfg.model_id, device=cfg.device)

        context_length, patch_size = _resolve_context_length(cfg, adapter)
        logger.info(
            "Input length: context_length=%d, input_patch_size=%d",
            context_length,
            patch_size,
        )

        image_dir.mkdir(parents=True, exist_ok=True)
        config_path = output_dir / "config.json"
        with open(config_path, "w") as f:
            json.dump(
                {
                    **asdict(cfg),
                    "resolved_sae_path": str(sae_path),
                    "d_sae": d_sae,
                    "resolved_context_length": context_length,
                    "input_patch_size": patch_size,
                },
                f,
                indent=2,
            )

        logger.info(
            "Running input maximization for %d/%d feature(s), %d pending (feature, seed) pair(s); output=%s",
            len(feature_ids),
            d_sae,
            len(pending),
            output_dir,
        )
        # The optimized series is not persisted (the PDF already shows it); what is worth keeping is
        # the single patch that drove the activation, in the offset/scale-free form the
        # /patch_clusters medoids use, so a feature's synthetic optimum can be laid over the shapes
        # it actually fires on. One row per (feature, seed).
        # Seeded with whatever an earlier run at these settings already optimized, so a resumed
        # run rewrites the group whole without losing its rows.
        row_feature_ids: list[int] = kept["feature_ids"].tolist() if kept else []
        row_seeds: list[int] = kept["seeds"].tolist() if kept else []
        row_token_ids: list[int] = kept["token_ids"].tolist() if kept else []
        row_patches: list[np.ndarray] = list(kept["patches"]) if kept else []
        row_objectives: list[float] = kept["best_objective"].tolist() if kept else []
        input_max_attrs: dict[str, object] = {
            "patch_size": patch_size,
            "context_length": context_length,
            **_requested_settings(cfg, sae_path),
        }

        def save_patches() -> None:
            """Rewrite /input_max with every patch optimized so far."""
            if not row_patches:
                return
            save_input_max_patches(
                sae_path,
                feature_ids=np.asarray(row_feature_ids, dtype=np.int64),
                seeds=np.asarray(row_seeds, dtype=np.int32),
                token_ids=np.asarray(row_token_ids, dtype=np.int16),
                patches=np.asarray(row_patches, dtype=np.float32),
                best_objective=np.asarray(row_objectives, dtype=np.float32),
                attrs=input_max_attrs,
            )

        num_runs = len(pending)
        save_every = SAVE_EVERY_FEATURES * len(cfg.seeds)
        for idx, (feature_id, seed) in enumerate(pending, start=1):
            stem = f"feature_{feature_id:0{feature_width}d}"
            image_path = image_dir / f"{stem}_seed_{seed}.pdf"
            if cfg.create_folders:
                image_path = image_dir / stem / image_path.name
            image_path.parent.mkdir(parents=True, exist_ok=True)

            logger.info("[%d/%d] feature=%d optimizing, seed=%d", idx, num_runs, feature_id, seed)
            try:
                result = optimize_feature(
                    cfg=cfg, adapter=adapter, sae=sae, feature_id=feature_id, context_length=context_length, seed=seed
                )
                best_objective = float(result["best_objective"])
                _save_feature_plot(
                    image_path=image_path,
                    feature_id=feature_id,
                    block=cfg.block,
                    best_objective=best_objective,
                    series_np=result["series"],
                    feature_values_np=result["feature_values"],
                    patch_size=patch_size,
                    history=result["history"],
                )
                extracted = _extract_patch(result["series"], result["feature_values"], patch_size)
                if extracted is None:
                    logger.warning(
                        "[%d/%d] feature=%d seed=%d: peak token runs past the end of the series; not persisting a patch",
                        idx,
                        num_runs,
                        feature_id,
                        seed,
                    )
                else:
                    token_id, patch = extracted
                    row_feature_ids.append(feature_id)
                    row_seeds.append(seed)
                    row_token_ids.append(token_id)
                    row_patches.append(patch)
                    row_objectives.append(best_objective)
                logger.info(
                    "[%d/%d] feature=%d saved %s best_objective=%.6g",
                    idx,
                    num_runs,
                    feature_id,
                    image_path,
                    best_objective,
                )
            except Exception as exc:
                logger.exception("[%d/%d] feature=%d failed: %s", idx, num_runs, feature_id, exc)
                raise
            finally:
                if str(cfg.device).startswith("cuda"):
                    torch.cuda.empty_cache()
            if idx % save_every == 0:
                save_patches()

        save_patches()
    if row_patches:
        logger.info("Wrote %d input-max patch(es) to %s/feature_analysis.h5 (/input_max)", len(row_patches), sae_path)
        # Only when the analysis file already has a /properties table: input-max can legitimately
        # run on an SAE that was never indexed, and must not invent a table for one column.
        if group_exists(sae_path, "properties"):
            # Best over a feature's seeds; NaN objectives are skipped, as `max` skips them.
            best = pd.Series(row_objectives, index=row_feature_ids, dtype=float).groupby(level=0).max()
            column = scatter_column(d_sae, best.index.tolist(), best.tolist(), fill=np.nan)
            upsert_properties_columns(sae_path, {"input_max_objective": column})
            logger.info("Upserted input_max_objective into /properties")

    logger.info("Done. Images are in %s", image_dir)
    return True
