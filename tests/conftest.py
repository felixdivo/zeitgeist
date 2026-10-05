"""Shared fixtures and fakes for the test suite.

Kept small on purpose: a helper only lives here if it was duplicated (verbatim or near-verbatim)
across three or more test files, or — like ``synthetic_analysis`` — if it builds a miniature but
structurally faithful analysis file that several suites read. Fixture builders that differ in
what they populate per test stay local to their file: forcing those into one shape would hurt
readability for little gain.

The builders below (``write_cfg``, ``write_locality``, ``write_patch_clusters``,
``write_gift_eval``, ``totals_from_counts``) take the plumbing every call site repeats as
defaults and let a test override only what it asserts on; pass explicit values rather than
adding a second near-copy in a test file. The atlas-only synthetic analysis lives in
``atlas_data.py`` (its constants are importable there); only its fixture is registered here.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import click
import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from zeitgeist.io.corpus_scan import FiringBySource, FiringExamples, FiringTotals, SeriesHit
from zeitgeist.io.feature_analysis import (
    open_analysis_for_write,
    save_gift_eval_results,
    save_locality_results,
    save_patch_clusters,
    set_root_provenance,
)
from zeitgeist.io.feature_firing_index import save_feature_firing_index
from zeitgeist.models import ModelAdapter
from zeitgeist.saes.training.config import TrainConfig


class _FakeBlock(torch.nn.Module):
    """A layer module that returns ``(hidden, extra)``, like a T5 / TiRex / TimesFM block."""

    def forward(self, hidden: torch.Tensor):
        return (hidden, None)


def _series_mean_hidden(ids: torch.Tensor, n_tokens: int, d_model: int) -> torch.Tensor:
    """The default ``hidden_fn``: every value of a series' hidden state is that series' own mean."""
    return ids[:, None, None].expand(len(ids), n_tokens, d_model).clone()


class FakeAdapter(ModelAdapter):
    """A weightless :class:`ModelAdapter` for tests that need the capture machinery, not a model.

    ``_forward_for_capture`` fabricates each series' hidden state with ``hidden_fn(ids, n_tokens,
    d_model)``: ``ids`` is the ``(batch,)`` tensor of the series' means, ``n_tokens`` counts the
    structural tail too, and the result is ``(batch, n_tokens, d_model)``. The default puts the
    series' own mean in every value, so a captured row identifies which signal it came from; a
    test that must tell tokens or features apart passes its own. The hidden states are emitted in
    ``inner_batches``-sized sub-batches (``None``: all series in one) -- the pattern a model whose
    forward re-batches internally produces, and which the capture must reassemble in input order.

    ``n_special``, ``d_model``, ``patch_size`` and ``context_length`` override the class-level
    constants for one instance; ``allow_forecast=False`` makes ``predict_quantiles`` raise, for a
    test that asserts a pass needs activations only.
    """

    name = "fake"
    default_model_id = "fake/model"
    patch_size = 4
    context_length = 64
    d_model = 4
    n_layers = 3
    n_special = 2
    normalization = "none (test fake)"
    layer_key_prefix = "encoder_block"
    output_patch_size = 4

    def __init__(
        self,
        *,
        inner_batches: int | None = 1,
        n_tokens: int = 3,
        hidden_fn: Callable[[torch.Tensor, int, int], torch.Tensor] = _series_mean_hidden,
        n_special: int | None = None,
        d_model: int | None = None,
        patch_size: int | None = None,
        context_length: int | None = None,
        allow_forecast: bool = True,
    ):
        super().__init__(torch.nn.ModuleList(_FakeBlock() for _ in range(self.n_layers)), self.default_model_id)
        self.inner_batches = None if inner_batches is None else int(inner_batches)
        #: Context tokens the fake emits, before the structural tail.
        self.fake_context_tokens = int(n_tokens)
        self.hidden_fn = hidden_fn
        self.allow_forecast = allow_forecast
        for constant, value in (
            ("n_special", n_special),
            ("d_model", d_model),
            ("patch_size", patch_size),
            ("context_length", context_length),
        ):
            if value is not None:
                setattr(self, constant, int(value))

    @classmethod
    def _from_pretrained(cls, model_id, *, device, dtype) -> FakeAdapter:
        return cls()

    @property
    def _layers(self):
        return self.model

    def context_tokens(self, data_size: int) -> int:
        return self.fake_context_tokens

    def grid_length(self, data_size: int) -> int:
        return self.fake_context_tokens * self.patch_size

    def hidden_from_output(self, output):
        return output[0]

    def with_hidden(self, output, hidden):
        return (hidden, *tuple(output)[1:])

    def _forward_for_capture(self, context: torch.Tensor) -> None:
        ids = torch.nanmean(context, dim=1)
        tokens = self.fake_context_tokens + self.n_special
        size = max(len(ids), 1) if self.inner_batches is None else self.inner_batches
        for start in range(0, len(ids), size):
            hidden = self.hidden_fn(ids[start : start + size], tokens, self.d_model)
            for block in self._layers:
                block(hidden)

    def predict_quantiles(self, context, prediction_length, quantile_levels=(0.5,)):
        if not self.allow_forecast:
            raise AssertionError("this fake was built with allow_forecast=False; the pass must not forecast")
        batch = int(context.shape[0])
        quantiles = torch.zeros(batch, int(prediction_length), len(tuple(quantile_levels)))
        return quantiles, quantiles[..., 0]


@contextmanager
def sae_dir() -> Iterator[Path]:
    """A fresh, empty SAE directory backed by a temp dir.

    For ``unittest.TestCase`` tests, which can't take pytest fixtures as parameters. A
    pytest-native test takes the :func:`tmp_sae` fixture below as a parameter instead.
    """
    with tempfile.TemporaryDirectory() as tmp:
        sae = Path(tmp) / "sae"
        sae.mkdir()
        yield sae


class ReachedTheWork(RuntimeError):
    """Raised in place of the first expensive thing a stage does once its skip guard let it past."""


def parse_cli(command: click.Command, *argv: str) -> SimpleNamespace:
    """What a CLI leaf's Click ``command`` parses ``argv`` into, without running it.

    A usage error raises ``click.UsageError``. Attribute access, like the parsed values the
    callback receives as keyword arguments.
    """
    with command.make_context("zeitgeist", list(argv)) as ctx:
        return SimpleNamespace(**ctx.params)


@pytest.fixture
def tmp_sae(tmp_path: Path) -> Path:
    """A fresh, empty SAE directory for pytest-native (non-``TestCase``) tests."""
    sae = tmp_path / "sae"
    sae.mkdir()
    return sae


def write_activation_h5(
    path: Path,
    data: np.ndarray,
    *,
    key: str = "encoder_block_9",
    chunks: tuple[int, ...] | None = None,
    usable_tokens: bool | int | None = None,
    n_special: int | None = 0,
) -> int | None:
    """Write a ``(n_series, n_tokens, d_in)`` activation array to an HDF5 file at ``key``.

    ``usable_tokens=True`` derives the ``usable_tokens`` attr from ``data`` (count of NaN-free
    token rows) and returns it; an int sets it explicitly; ``None`` (the default) skips the attr
    entirely, for tests that don't read it back.

    ``n_special`` is the file's stored structural-token count: 0 (the default) is the current
    capture-time-dropped layout, a positive count a legacy dump's, ``None`` a legacy dump from
    before the attr existed.
    """
    if chunks is None:
        chunks = (min(2, data.shape[0]), *data.shape[1:])
    with h5py.File(path, "w") as h5:
        if n_special is not None:
            h5.attrs["n_special"] = int(n_special)
        ds = h5.create_dataset(key, data=data.astype(np.float32), chunks=chunks)
        if usable_tokens is True:
            usable_tokens = int((~np.isnan(data).any(axis=-1)).sum())
        if usable_tokens is not None:
            ds.attrs["usable_tokens"] = int(usable_tokens)
    return usable_tokens if isinstance(usable_tokens, int) else None


def write_cfg(
    sae: Path,
    *,
    d_in: int | None = 4,
    d_sae: int | None = 8,
    architecture: str | None = "jumprelu",
    hook: str | None = "encoder_block_9",
    model: str | None = "amazon/chronos-2",
    **extra: object,
) -> Path:
    """Write ``<sae>/cfg.json`` as a checkpoint's inference export has it; returns its path.

    ``hook``/``model`` fill ``metadata.hook_name``/``metadata.model_name``. Any argument that is
    ``None`` is left out of the file (both ``hook`` and ``model`` ``None`` drops ``metadata``), so
    a test can write just the keys the code under test reads. ``extra`` adds top-level keys
    (``k=8``, ``matryoshka_widths=[...]``) and may replace ``metadata`` outright. A training cfg
    one level above the inference export is ``write_cfg(sae.parent, ...)``.
    """
    metadata = {"hook_name": hook, "model_name": model}
    payload = {
        "d_in": d_in,
        "d_sae": d_sae,
        "architecture": architecture,
        "metadata": {key: value for key, value in metadata.items() if value is not None} or None,
        **extra,
    }
    path = Path(sae) / "cfg.json"
    path.write_text(json.dumps({key: value for key, value in payload.items() if value is not None}), encoding="utf-8")
    return path


class LinearFakeSAE:
    """Deterministic inference-SAE stand-in: ``encode(x) = x @ weight``.

    No nonlinearity, so output can be negative — tests that need firing semantics threshold the
    result at ``> 0`` themselves. Any linear encode rule (including per-feature scale-and-shift)
    can be expressed by choosing ``weight`` appropriately.
    """

    def __init__(self, weight: torch.Tensor):
        self._weight = weight
        self.d_in = int(weight.shape[0])
        self.d_sae = int(weight.shape[1])
        self.cfg = SimpleNamespace(d_in=self.d_in, d_sae=self.d_sae)  # where sae-lens 6 keeps them

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self._weight.to(x.device, x.dtype)


def series_hit(series_id: int, token_activation: np.ndarray) -> SeriesHit:
    """A ``SeriesHit`` whose fired/max/count fields are derived from ``token_activation`` the
    same way the real firing-index writer would (fired where > 0)."""
    token_activation = np.asarray(token_activation, dtype=np.float32)
    fired_mask = token_activation > 0
    return SeriesHit(
        series_id=int(series_id),
        token_activation=token_activation,
        fired_mask=fired_mask,
        max_activation=float(token_activation.max()),
        fired_token_count=int(fired_mask.sum()),
    )


def firing_totals(
    d_sae: int, live_ids: list[int], *, finite_tokens: int = 1000, finite_series: int = 100
) -> FiringTotals:
    """Totals where only ``live_ids`` fire (rate 0.5, mean 1.0, max 3.0); every other latent dead."""
    fired_tokens = np.zeros(d_sae, dtype=np.int64)
    fired_tokens[live_ids] = finite_tokens // 2
    fired_series = np.zeros(d_sae, dtype=np.int64)
    fired_series[live_ids] = finite_series // 2
    sum_activation = fired_tokens.astype(np.float64)  # mean-when-active == 1.0 for the live ones
    max_activation = np.zeros(d_sae, dtype=np.float64)
    max_activation[live_ids] = 3.0
    return FiringTotals(
        fired_tokens=fired_tokens,
        fired_series=fired_series,
        sum_activation=sum_activation,
        max_activation=max_activation,
        finite_tokens=finite_tokens,
        finite_series=finite_series,
    )


def totals_from_counts(counts: Sequence[int] | np.ndarray, *, finite_tokens: int, finite_series: int) -> FiringTotals:
    """Totals in which latent ``i`` fires on ``counts[i]`` tokens *and* series (mean activation 1.0,
    max 1.0 where it fires at all), over ``finite_tokens`` / ``finite_series`` finite ones.

    ``counts`` is not clipped to the denominators, so a test can exceed them on purpose (a "dense"
    latent fires in more tokens than there are series).
    """
    counts = np.asarray(counts, dtype=np.int64)
    return FiringTotals(
        fired_tokens=counts,
        fired_series=counts.copy(),
        sum_activation=counts.astype(np.float64),
        max_activation=(counts > 0).astype(np.float64),
        finite_tokens=finite_tokens,
        finite_series=finite_series,
    )


def pack_examples(
    hits_by_feature: dict[int, list[SeriesHit]], *, target_examples: int, n_tokens: int
) -> FiringExamples:
    """Pack per-feature hit lists into the fixed-width arrays the real reservoir hands the writer."""
    feature_ids = np.array(sorted(int(nid) for nid in hits_by_feature if hits_by_feature[nid]), dtype=np.int64)
    n_rows = int(feature_ids.shape[0])
    token_activation = np.zeros((n_rows, target_examples, n_tokens), dtype=np.float32)
    series_ids = np.full((n_rows, target_examples), -1, dtype=np.int64)
    hit_counts = np.zeros(n_rows, dtype=np.int64)
    for row, nid in enumerate(feature_ids.tolist()):
        hits = hits_by_feature[nid][:target_examples]
        hit_counts[row] = len(hits)
        for slot, hit in enumerate(hits):
            token_activation[row, slot] = np.asarray(hit.token_activation, dtype=np.float32)
            series_ids[row, slot] = int(hit.series_id)
    return FiringExamples(
        feature_ids=feature_ids,
        token_activation=token_activation,
        series_ids=series_ids,
        hit_counts=hit_counts,
    )


def save_index(
    sae_path: Path,
    hits_by_feature: dict[int, list[SeriesHit]],
    totals: FiringTotals,
    *,
    target_examples: int,
    n_tokens: int,
    hdf5_path: str | Path = "/data/corpus.hdf5",
    activation_key: str = "encoder_block_9",
    by_source: FiringBySource | None = None,
) -> Path:
    """A ``save_feature_firing_index`` call with the provenance plumbing these tests never vary."""
    return save_feature_firing_index(
        pack_examples(hits_by_feature, target_examples=target_examples, n_tokens=n_tokens),
        totals=totals,
        sae_path=sae_path,
        hdf5_path=hdf5_path,
        activation_key=activation_key,
        target_examples=target_examples,
        n_tokens=n_tokens,
        by_source=by_source,
    )


def write_locality(
    sae: Path,
    *,
    d_sae: int,
    scope_labels: Sequence[str],
    feature_ids: Sequence[int] | np.ndarray | None = None,
    scope: Sequence[int] | np.ndarray | None = None,
    scores: np.ndarray | int = 1,
    example_counts: np.ndarray | int | None = None,
    attrs: Mapping[str, object] | None = None,
    hdf5_path: str | Path = "/nonexistent/corpus.hdf5",
    activation_key: str = "encoder_block_2",
) -> Path:
    """A ``save_locality_results`` call with the provenance plumbing these tests never vary.

    Also stamps the root provenance first, via :func:`write_root_provenance`, as ``build-index``
    would have on a real file -- ``save_locality_results`` itself leaves the root alone -- so a
    fixture built from this looks like a real one. ``hdf5_path`` is deliberately nonexistent by
    default, so the raw-activation figures a report would draw from it are skipped rather than
    read. Defaults: every latent (``feature_ids``), all in scope 0 (``scope``), an all-zero score
    matrix (``scores``: an array, or the width of a zero one), no stored ``example_counts`` (an
    int repeats it for every feature) and ``attrs={"rho": 0.9, "alpha": 0.05}``, the
    binomial-test settings the report reads.
    """
    feature_ids = np.arange(d_sae) if feature_ids is None else np.asarray(feature_ids)
    n = len(feature_ids)
    if isinstance(scores, int):
        scores = np.zeros((n, scores), dtype=np.float32)
    if isinstance(example_counts, int):
        example_counts = np.full(n, example_counts, dtype=np.int64)
    write_root_provenance(sae, hdf5_path=hdf5_path, activation_key=activation_key)
    return save_locality_results(
        sae,
        feature_ids=feature_ids.astype(np.int64),
        scope=np.zeros(n, dtype=np.int8) if scope is None else np.asarray(scope, dtype=np.int8),
        scores=scores,
        d_sae=d_sae,
        scope_labels=scope_labels,
        sae_path=str(sae),
        hdf5_path=hdf5_path,
        activation_key=activation_key,
        attrs={"rho": 0.9, "alpha": 0.05} if attrs is None else attrs,
        example_counts=example_counts,
    )


def write_root_provenance(
    sae: Path,
    *,
    hdf5_path: str | Path = "/nonexistent/corpus.hdf5",
    sae_path: str | Path | None = None,
    activation_key: str = "encoder_block_2",
) -> None:
    """The root provenance ``build-index`` stamps, for a fixture that skips the index itself.

    ``hdf5_path`` defaults to the same nonexistent corpus as :func:`write_locality`, whose
    probing label then falls back to the stem ``"corpus"``; ``sae_path`` defaults to ``sae``.
    """
    with open_analysis_for_write(sae) as (_, file):
        set_root_provenance(
            file, sae_path=sae if sae_path is None else sae_path, hdf5_path=hdf5_path, activation_key=activation_key
        )


def write_patch_clusters(
    sae: Path,
    feature_ids: Sequence[int] | np.ndarray,
    clusters: Sequence[str] | None = None,
    *,
    patch_size: int = 16,
    n_patches: Sequence[int] | np.ndarray | int = 10,
    fraction: Sequence[float] | np.ndarray | float = 1.0,
    spread: Sequence[float] | np.ndarray | float = 0.5,
    medoids: np.ndarray | None = None,
    envelope_lo: np.ndarray | None = None,
    envelope_hi: np.ndarray | None = None,
    attrs: Mapping[str, object] | None = None,
) -> Path:
    """A ``save_patch_clusters`` call with stub values for whatever a test does not assert on.

    One row per entry of ``feature_ids``, which must group a feature's rows together; ``rank``
    counts up within each feature (``[0, 0, 1]`` gets ranks ``[0, 1, 0]``) and ``clusters`` default
    to ``"cluster <rank>"``. Each per-row column takes a scalar (repeated) or one value per row;
    ``medoids`` defaults to zeros of width ``patch_size``, and the envelope is written only when
    ``envelope_lo``/``envelope_hi`` are given. ``attrs`` default to ``{"patch_size": patch_size}``
    and are otherwise written exactly as passed.
    """
    feature_ids = np.asarray(feature_ids, dtype=np.int64)
    n = len(feature_ids)
    rank = np.zeros(n, dtype=np.int16)
    for row in range(1, n):
        if feature_ids[row] == feature_ids[row - 1]:
            rank[row] = rank[row - 1] + 1
    return save_patch_clusters(
        sae,
        feature_ids=feature_ids,
        cluster=[f"cluster {value}" for value in rank] if clusters is None else clusters,
        rank=rank,
        n_patches=np.broadcast_to(n_patches, (n,)),
        fraction=np.broadcast_to(fraction, (n,)),
        spread=np.broadcast_to(spread, (n,)),
        medoids=np.zeros((n, patch_size), dtype=np.float32) if medoids is None else medoids,
        envelope_lo=envelope_lo,
        envelope_hi=envelope_hi,
        attrs={"patch_size": patch_size} if attrs is None else attrs,
    )


def write_gift_eval(
    sae: Path,
    *,
    attrs: Mapping[str, object] | None = None,
    per_config: pd.DataFrame | None = None,
    aggregate: Mapping[str, object] | None = None,
    warnings: Sequence[str] = (),
) -> Path:
    """A ``save_gift_eval_results`` call; by default one comparable config and a placeholder
    aggregate (``geomean_crps_ratio`` 1.1), for tests that read only the group's attrs."""
    if per_config is None:
        per_config = pd.DataFrame({"config": ["m4_weekly/W/short"], "comparable": [True]})
    if aggregate is None:
        aggregate = {"comparable": {"geomean_crps_ratio": 1.1}}
    return save_gift_eval_results(sae, per_config=per_config, aggregate=aggregate, warnings=warnings, attrs=attrs)


@pytest.fixture
def synthetic_analysis(tmp_path: Path) -> Path:
    """A tiny SAE checkpoint directory holding a complete ``feature_analysis.h5`` (see ``atlas_data``)."""
    # Imported here, not at module level: atlas_data imports this module's helpers, and pytest
    # is still executing this file when it loads it.
    from atlas_data import build_synthetic_analysis

    return build_synthetic_analysis(tmp_path)


def _read_only(values: list[float]) -> np.ndarray:
    array = np.array(values, dtype=np.float32)
    array.flags.writeable = False
    return array


#: Two 10-token firing tracks (activation 2.0 where the latent fires) with opposite temporal
#: persistence, for tests of ``firing_persistence`` and the report figures built on it. Contiguous
#: runs fire on tokens 0-4: persistent (``phi`` > 0). Strict alternation is anti-persistent
#: (``phi`` < 0). Read-only, so a test cannot corrupt the copy the next one reads.
RUNS_TRACK = _read_only([2.0] * 5 + [0.0] * 5)
ALTERNATING_TRACK = _read_only([2.0, 0.0] * 5)


def train_config(**kwargs: object) -> TrainConfig:
    """A batchtopk ``TrainConfig`` over a placeholder HDF5 source; override only what a test asserts on."""
    return TrainConfig(
        hdf5_sources=[{"hdf5_path": "activations.h5", "hdf5_key": "encoder_block_9"}],
        architecture="batchtopk",
        **kwargs,
    )
