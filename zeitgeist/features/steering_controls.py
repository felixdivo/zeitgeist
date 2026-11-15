"""Train-only matched-norm activation baselines for bounded steering experiments.

Directions operate on the same final context token. Adding a direction preserves
the live hidden state, its SAE residual, and every unselected/structural token.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS, ModelAdapter


@dataclass
class Direction:
    unit: np.ndarray
    metadata: dict[str, Any]


def normalized_direction(vector: np.ndarray, **metadata: Any) -> Direction:
    vector = np.asarray(vector, dtype=np.float64)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("Direction must be a finite vector")
    norm = float(np.linalg.norm(vector))
    return Direction(
        (vector / norm if norm > 1e-12 else np.zeros_like(vector)).astype(np.float32),
        {**metadata, "original_norm": norm, "zero_direction": norm <= 1e-12},
    )


def decode_delta(sae, codes: torch.Tensor) -> torch.Tensor:
    """Decode a code displacement with decoder bias explicitly cancelled."""
    return sae.decode(codes) - sae.decode(torch.zeros_like(codes))


def fit_directions(
    control_hidden: np.ndarray,
    treated_hidden: np.ndarray,
    sae,
    *,
    ks: tuple[int, ...] = (1, 3),
    seed: int = 20261106,
    random_repeats: int = 3,
    isotropic_repeats: int = 1,
    pca_basis: np.ndarray | None = None,
    pca_singular_values: np.ndarray | None = None,
) -> tuple[dict[str, Direction], float]:
    """Fit positive-pair directions; return unit vectors and one raw-contrast scale.

    PCA is centered on exactly the train control+treated activations supplied to
    every method. Report both leading-variance PCs and PCs selected by absolute
    train-contrast projection; neither selection sees validation or test futures.
    Random decoder controls reuse the SAE coefficient magnitudes and support K.
    """
    control = np.asarray(control_hidden, dtype=np.float64)
    treated = np.asarray(treated_hidden, dtype=np.float64)
    if control.ndim != 2 or control.shape != treated.shape or len(control) < 2:
        raise ValueError("Need at least two aligned train pairs of hidden vectors")
    if not np.isfinite(control).all() or not np.isfinite(treated).all():
        raise ValueError("Train activations must be finite")
    if not ks or min(ks) < 1 or min(random_repeats, isotropic_repeats) < 0:
        raise ValueError("Invalid rank or random repeat count")
    parameter = next(sae.parameters())
    hidden = torch.as_tensor(np.concatenate((control, treated)), dtype=torch.float32, device=parameter.device)
    with torch.no_grad():
        codes = sae.encode(hidden)
        recon = sae.decode(codes).cpu().numpy().astype(np.float64)
        delta = (codes[len(control) :] - codes[: len(control)]).mean(dim=0)
        dense = decode_delta(sae, delta[None])[0].cpu().numpy()
    delta_np = delta.cpu().numpy()
    raw = (treated - control).mean(axis=0)
    residual = ((treated - recon[len(control) :]) - (control - recon[: len(control)])).mean(axis=0)
    directions = {
        "raw": normalized_direction(raw, family="raw", rank=None),
        "residual": normalized_direction(residual, family="residual", rank=None),
        "sae_full": normalized_direction(dense, family="sae", rank=len(delta_np)),
    }
    if pca_basis is None:
        centered = np.concatenate((control, treated))
        centered -= centered.mean(axis=0, keepdims=True)
        _, singular, pcs = np.linalg.svd(centered, full_matrices=False)
    else:
        pcs = np.asarray(pca_basis, dtype=np.float64)
        if pcs.ndim != 2 or pcs.shape[1] != control.shape[1] or not np.isfinite(pcs).all():
            raise ValueError("External PCA basis must align with hidden width")
        if pca_singular_values is None or len(pca_singular_values) != len(pcs):
            raise ValueError("External PCA basis requires aligned train singular values")
        singular = np.asarray(pca_singular_values, dtype=np.float64)
    projections = pcs @ raw
    contrast_order = np.argsort(-np.abs(projections), kind="stable")
    feature_order = np.argsort(-np.abs(delta_np), kind="stable")
    rng = np.random.default_rng(seed)
    for k in ks:
        if k > min(len(delta_np), len(pcs)):
            raise ValueError("Requested K exceeds SAE or train PCA dimensions")
        selected = feature_order[:k]
        sparse = torch.zeros_like(delta)
        sparse[selected.tolist()] = delta[selected.tolist()]
        with torch.no_grad():
            vector = decode_delta(sae, sparse[None])[0].cpu().numpy()
        directions[f"sae_k{k}"] = normalized_direction(
            vector, family="sae", rank=k, indices=selected.tolist(), coefficients=delta_np[selected].tolist()
        )
        for mode, indices in (("variance", np.arange(k)), ("contrast", contrast_order[:k])):
            vector = projections[indices] @ pcs[indices]
            directions[f"pca_{mode}_k{k}"] = normalized_direction(
                vector,
                family="pca",
                rank=k,
                selection=mode,
                indices=indices.tolist(),
                train_singular_values=singular[indices].tolist(),
                coefficients=projections[indices].tolist(),
            )
        for repeat in range(random_repeats):
            indices = rng.choice(len(delta_np), size=k, replace=False)
            random_codes = torch.zeros_like(delta)
            random_codes[indices.tolist()] = delta[selected.tolist()]
            with torch.no_grad():
                vector = decode_delta(sae, random_codes[None])[0].cpu().numpy()
            directions[f"random_decoder_k{k}_r{repeat}"] = normalized_direction(
                vector,
                family="random_decoder",
                rank=k,
                seed=seed,
                repeat=repeat,
                indices=indices.tolist(),
                coefficients=delta_np[selected].tolist(),
            )
    for repeat in range(isotropic_repeats):
        name = "random_isotropic" if isotropic_repeats == 1 else f"random_isotropic_r{repeat}"
        directions[name] = normalized_direction(
            rng.normal(size=control.shape[1]), family="random_isotropic", seed=seed, repeat=repeat
        )
    return directions, float(np.linalg.norm(raw))


def edit_hidden(
    hidden: torch.Tensor,
    direction: torch.Tensor,
    *,
    n_special: int,
    width: int = 1,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Add one shared vector per selected token; total series L2 is |alpha|*||d||.

    Width uses 1/sqrt(width) weights, so the injected series norm is width-invariant.
    """
    if hidden.ndim != 3 or direction.shape != (hidden.shape[-1],):
        raise ValueError("Hidden state and direction shapes disagree")
    end = hidden.shape[1] - n_special
    if n_special < 0 or not 1 <= width <= end or not np.isfinite(alpha):
        raise ValueError("Invalid edit window or gain")
    edited = hidden.clone()
    edited[:, end - width : end] += direction.to(hidden) * (float(alpha) / np.sqrt(width))
    return edited


def deletion_delta(sae, hidden: torch.Tensor, indices: list[int]) -> torch.Tensor:
    """Delete selected current codes without replacing the reconstruction residual."""
    shape = hidden.shape
    flat = hidden.reshape(-1, shape[-1]).float()
    codes = sae.encode(flat)
    selected = torch.zeros_like(codes)
    selected[:, indices] = codes[:, indices]
    return -decode_delta(sae, selected).reshape(shape)


def forecast_capture(
    adapter: ModelAdapter,
    contexts: np.ndarray,
    *,
    activation_key: str,
    horizon: int,
    quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return quantiles (batch,horizon,levels) and full aligned hidden states."""
    captures = []

    def hook(module, inputs, output):
        del module, inputs
        captures.append(adapter.hidden_from_output(output).detach().cpu().numpy().copy())

    handle = adapter.layer_module(activation_key).register_forward_hook(hook)
    try:
        with torch.no_grad():
            quantiles, _ = adapter.predict_quantiles(
                torch.as_tensor(contexts, dtype=torch.float32), horizon, quantile_levels
            )
    finally:
        handle.remove()
    if not captures or sum(len(capture) for capture in captures) != len(contexts):
        raise RuntimeError("Forecast hook must capture exactly one pass per series")
    return quantiles.detach().cpu().numpy(), np.concatenate(captures)


def forecast_edit(
    adapter: ModelAdapter,
    contexts: np.ndarray,
    *,
    activation_key: str,
    horizon: int,
    direction: np.ndarray | None = None,
    alpha: float = 1.0,
    width: int = 1,
    sae=None,
    delete_indices: list[int] | None = None,
    quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
    deletion_control_direction: np.ndarray | None = None,
    edit_diagnostics: list[dict[str, np.ndarray]] | None = None,
) -> np.ndarray:
    """Forecast with a live additive edit, or deletion of current selected codes."""
    if (direction is None) == (delete_indices is None):
        raise ValueError("Specify exactly one direction or feature deletion")
    n_special = adapter.n_special_for(horizon)
    seen = 0

    def hook(module, inputs, output):
        nonlocal seen
        del module, inputs
        hidden = adapter.hidden_from_output(output)
        seen += len(hidden)
        if delete_indices is None:
            edited = edit_hidden(hidden, torch.as_tensor(direction), n_special=n_special, width=width, alpha=alpha)
        else:
            if sae is None:
                raise ValueError("Feature deletion needs an SAE")
            end = hidden.shape[1] - n_special
            if not 1 <= width <= end:
                raise ValueError("Invalid deletion window")
            edited = hidden.clone()
            delta = deletion_delta(sae, hidden[:, end - width : end], delete_indices).to(hidden)
            if deletion_control_direction is not None:
                unit = torch.as_tensor(deletion_control_direction, device=hidden.device, dtype=hidden.dtype)
                if unit.shape != (hidden.shape[-1],) or not torch.allclose(
                    unit.norm(), unit.new_tensor(1.0), atol=1e-5
                ):
                    raise ValueError("Deletion control needs a unit vector matching model width")
                delta = delta.norm(dim=-1, keepdim=True) * unit
            edited[:, end - width : end] += delta
        if edit_diagnostics is not None:
            delta = (edited - hidden).float()
            edit_diagnostics.append(
                {
                    "series_l2": delta.flatten(1).norm(dim=1).detach().cpu().numpy(),
                    "per_token_l2": delta.norm(dim=-1).amax(dim=1).detach().cpu().numpy(),
                }
            )
        return adapter.with_hidden(output, edited)

    handle = adapter.layer_module(activation_key).register_forward_hook(hook)
    try:
        with torch.no_grad():
            quantiles, _ = adapter.predict_quantiles(
                torch.as_tensor(contexts, dtype=torch.float32), horizon, quantile_levels
            )
    finally:
        handle.remove()
    if seen != len(contexts):
        raise RuntimeError("Forecast edit must touch exactly one pass per series")
    return quantiles.detach().cpu().numpy()
