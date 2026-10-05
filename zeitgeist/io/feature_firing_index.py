"""Offline, on-disk record of how each SAE feature behaves on the activation corpus.

Two payloads, produced by the same corpus pass (``zeitgeist build-index``) and always
wanted together, land in the per-SAE ``feature_analysis.h5`` (see
:mod:`zeitgeist.io.feature_analysis`):

- the per-latent firing scalars — exact firing **counts** (token- and series-level),
  mean-when-active and max activation for *every* latent, dead ones included. These live in
  the file's ``/properties`` table, with the token count they were measured over stamped on the
  group. Rate and frequency class are derived from them on read (see :mod:`zeitgeist.frequency`),
  never stored, so re-cutting a threshold costs a re-render rather than a rebuild.
- the firing index proper — for each feature that fired at least once, a uniform random sample of
  up to ``target_examples`` series in which it fired, with the per-token activations. This is the
  bulky part; it lives in the ``/firing_index`` group.
- on a multi-source probing corpus, the token counts and max activations split by data-mix
  component (``/firing_by_source``, read with :func:`load_firing_by_source`).

**The sampling unit is the series.** A series is stored because the feature fired on at least
one of its patches, once, regardless of how many patches fired; the stored vector then covers
every token of that series. So the hits are an unbiased sample of the feature's *firing
series*, and emphatically not a sample of its *firing tokens* — see :class:`SeriesHit` for
what that does and does not license downstream. When a feature fired in more series than the
cap, ``hit_counts`` is the number **kept**; ``/properties/firing_series_count`` is the number that
existed, and ``/properties/firing_count`` the token-level total — both exact over the scanned
window.

Built once per SAE checkpoint by ``zeitgeist build-index`` and then loaded by notebooks in
place of re-scanning the activation corpus live.

The index deliberately over-collects: ``build-index`` stores up to ``target_examples``
(2000 in production) firing series per feature, while a downstream stage typically consumes
far fewer (``measure-locality`` uses the binomial test's 298). Which of the stored examples
a consumer gets is therefore a real choice, made with the ``selection`` argument of
:meth:`FeatureFiringIndex.hits_for` / :meth:`~FeatureFiringIndex.hits_for_many` -- see
:data:`EXAMPLE_SELECTIONS`.

Features that never fired are absent from the *index* half (though still present in the scalars).
:meth:`FeatureFiringIndex.hits_for` is strict about that (raises ``KeyError``), while
:meth:`FeatureFiringIndex.hits_for_many` is lenient (missing ids map to ``[]`` with a
warning), matching the "never fired -> empty list" contract of
:class:`zeitgeist.io.corpus_scan.FiringExamplesConsumer`.
"""

import logging
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path

import h5py
import numpy as np

from zeitgeist.frequency import firing_rate, is_frequent
from zeitgeist.io.corpus_scan import FiringBySource, FiringExamples, FiringTotals, SeriesHit
from zeitgeist.io.feature_analysis import (
    FIRING_BY_SOURCE_GROUP,
    FIRING_GROUP,
    FIRING_SERIES_ATTR,
    FIRING_SOURCE_ATTR,
    FIRING_TOKENS_ATTR,
    RETIRED_PROPERTY_COLUMNS,
    open_closing_on_error,
    resolve_analysis_path,
    rows_per_chunk,
    set_root_provenance,
    upsert_properties_columns,
    write_group,
)
from zeitgeist.paths import resolve_repo_path

logger = logging.getLogger(__name__)

#: How a consumer picks which of a feature's stored firing examples it receives.
#:
#: ``"corpus"`` keeps the historical behaviour: the first ``n`` hits in ascending series
#: order, which is an unbiased draw from the feature's firing distribution. That
#: distribution is dominated by barely-above-threshold firings, so a stage that asks how
#: robust a firing is ends up measuring the gate's margin as much as the property it
#: meant to probe (see :mod:`zeitgeist.locality.measure`).
#:
#: ``"strongest"`` takes the feature's top ``n`` firings by peak activation. It costs nothing
#: extra: the index already holds several times more hits than such a stage consumes, and
#: reading peaks is the same row read either way. It is deterministic, so repeated calls with
#: the same arguments return the same examples.
#:
#: A quantile band that ``n`` was then drawn from uniformly was tried, to keep a spread of
#: activation strengths, but the band can never be narrower than ``n`` and the index caps at
#: ``--target-examples`` hits per feature, so at any quantile tight enough to be interesting it
#: collapsed back to the top ``n`` anyway. The knob is gone rather than misleading.
EXAMPLE_SELECTIONS = ("corpus", "strongest")


def save_feature_firing_index(
    examples: FiringExamples,
    *,
    totals: FiringTotals,
    sae_path: str | Path,
    hdf5_path: str | Path,
    activation_key: str,
    target_examples: int,
    n_tokens: int,
    output_path: str | Path | None = None,
    extra_attrs: Mapping[str, object] | None = None,
    by_source: FiringBySource | None = None,
) -> Path:
    """Write a feature-firing index to HDF5 and return the output path.

    ``examples`` arrives already packed into the fixed-width, zero/``-1``-padded arrays this
    stores (padding starts at each row's ``hit_counts`` entry) -- the reservoir builds them in that
    layout, so nothing is repacked here. ``totals`` covers every latent regardless, including the
    ones that never fired and so have no row in ``/firing_index``.

    Args:
        examples: The sampled firing series, from
            :meth:`~zeitgeist.io.corpus_scan.FiringExamplesConsumer.examples`.
        totals: Exact per-latent firing counts over the scanned window, from
            :meth:`~zeitgeist.io.corpus_scan.FiringExamplesConsumer.totals`.
        sae_path: SAE checkpoint the index was built for (stored as provenance and used
            for the default ``output_path``).
        hdf5_path: Activation corpus that was scanned (provenance).
        activation_key: Activation dataset key that was scanned (provenance).
        target_examples: Per-feature cap; second dimension of the stored arrays.
        n_tokens: Number of tokens per series; last dimension of ``token_activation``.
        output_path: Explicit output file. Defaults to ``sae_path / feature_analysis.h5``
            (the firing examples go into its ``/firing_index`` group and the firing scalars
            into ``/properties``).
        extra_attrs: Additional attrs to stamp on the ``/firing_index`` group. ``build-index``
            records the scan parameters here so a later run can tell whether the stored index
            still answers the question being asked (see its staleness guard).
        by_source: The same scan's counts split by data-mix component, from
            :meth:`~zeitgeist.io.corpus_scan.FiringExamplesConsumer.by_source`, written as
            ``/firing_by_source`` (stamped with ``extra_attrs`` and this ``/firing_index``'s
            ``built_at``). ``None`` -- a single-source or legacy corpus -- removes any such group
            an earlier scan left, since it would no longer describe this index.

    Returns:
        The path the index was written to.
    """
    if target_examples <= 0:
        raise ValueError(f"target_examples must be > 0, got {target_examples}")
    if n_tokens <= 0:
        raise ValueError(f"n_tokens must be > 0, got {n_tokens}")

    d_sae = int(totals.fired_tokens.shape[0])
    feature_ids = np.asarray(examples.feature_ids, dtype=np.int64)
    if feature_ids.size and not 0 <= int(feature_ids.min()) <= int(feature_ids.max()) < d_sae:
        raise ValueError(f"Feature ids fall outside the d_sae={d_sae} covered by totals")
    n_rows = int(feature_ids.shape[0])
    if examples.token_activation.shape != (n_rows, target_examples, n_tokens):
        raise ValueError(
            f"token_activation has shape {examples.token_activation.shape}, "
            f"expected {(n_rows, target_examples, n_tokens)}"
        )
    if by_source is not None:
        n_sources = len(by_source.labels)
        if n_sources < 2:
            raise ValueError(f"/{FIRING_BY_SOURCE_GROUP} needs two or more sources, got {by_source.labels}")
        for name, array, shape in (
            ("fired_tokens", by_source.fired_tokens, (n_sources, d_sae)),
            ("max_activation", by_source.max_activation, (n_sources, d_sae)),
            ("finite_tokens", by_source.finite_tokens, (n_sources,)),
            ("finite_series", by_source.finite_series, (n_sources,)),
        ):
            if np.shape(array) != shape:
                raise ValueError(f"by_source.{name} has shape {np.shape(array)}, expected {shape}")

    out = resolve_analysis_path(output_path if output_path is not None else sae_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Chunk by feature: every consumer reads one feature at a time (``hits_for`` slices
    # ``[row, :count]``), so a chunk must not span features or each read decompresses its
    # neighbours too. Widen to several features only if one feature is too small to compress
    # well, which happens when ``target_examples`` is tiny.
    activation_rows = rows_per_chunk(target_examples * n_tokens * 4, n_rows)
    series_id_rows = rows_per_chunk(target_examples * 8, n_rows)

    with h5py.File(out, "a") as f:
        set_root_provenance(f, sae_path=sae_path, hdf5_path=hdf5_path, activation_key=activation_key)
        write_group(
            f,
            FIRING_GROUP,
            {
                "feature_ids": feature_ids,
                "hit_counts": np.asarray(examples.hit_counts, dtype=np.int64),
                "token_activation": np.asarray(examples.token_activation, dtype=np.float32),
                "series_ids": np.asarray(examples.series_ids, dtype=np.int64),
            },
            attrs={
                "target_examples": int(target_examples),
                "n_tokens": int(n_tokens),
                "scanned_series": int(totals.finite_series),
                "d_sae": d_sae,
                **(dict(extra_attrs) if extra_attrs else {}),
            },
            compressed=("token_activation", "series_ids"),
            chunks={
                "token_activation": (activation_rows, target_examples, n_tokens),
                "series_ids": (series_id_rows, target_examples),
            },
        )
        if by_source is not None:
            # Same scan, same identity: the scan parameters /firing_index carries, plus its own
            # build stamp, which is what lets a reader tell this group from one orphaned by a
            # later rebuild of the index that did not write it.
            write_group(
                f,
                FIRING_BY_SOURCE_GROUP,
                {
                    "labels": np.asarray(by_source.labels, dtype=object),
                    "firing_count": np.asarray(by_source.fired_tokens, dtype=np.int64),
                    "max_activation": np.asarray(by_source.max_activation, dtype=np.float64),
                    FIRING_TOKENS_ATTR: np.asarray(by_source.finite_tokens, dtype=np.int64),
                    FIRING_SERIES_ATTR: np.asarray(by_source.finite_series, dtype=np.int64),
                },
                attrs={
                    "d_sae": d_sae,
                    "scanned_series": int(totals.finite_series),
                    **(dict(extra_attrs) if extra_attrs else {}),
                    "firing_index_built_at": str(f[FIRING_GROUP].attrs["built_at"]),
                },
            )
        elif FIRING_BY_SOURCE_GROUP in f:
            del f[FIRING_BY_SOURCE_GROUP]

    # Per-latent firing scalars live only in /properties (the single scalar source of truth).
    # Counts, not rates: the denominators they are counted over are group attrs, and
    # ``load_feature_properties`` divides on read. See zeitgeist.frequency for why the frequency
    # class is a derived verdict rather than a stored column.
    per_feature_hit_count = np.zeros(d_sae, dtype=np.int64)
    per_feature_hit_count[feature_ids] = np.asarray(examples.hit_counts, dtype=np.int64)
    upsert_properties_columns(
        out,
        {
            "firing_count": np.asarray(totals.fired_tokens, dtype=np.int64),
            "firing_series_count": np.asarray(totals.fired_series, dtype=np.int64),
            "mean_activation": np.asarray(totals.mean_activation, dtype=np.float64),
            "max_activation": np.asarray(totals.max_activation, dtype=np.float64),
            "hit_count": per_feature_hit_count,
        },
        attrs={
            FIRING_TOKENS_ATTR: int(totals.finite_tokens),
            FIRING_SERIES_ATTR: int(totals.finite_series),
            FIRING_SOURCE_ATTR: "full_scan",
        },
        drop=RETIRED_PROPERTY_COLUMNS,
    )

    return out


class FeatureFiringIndex:
    """Read-only handle over a feature-firing index HDF5 file.

    ``feature_ids``/``hit_counts`` and the per-latent firing counts are held in
    memory (with an id->row lookup); the bulky ``token_activation``/``series_ids``
    datasets are read lazily per call. Mirrors the lifecycle of
    :class:`zeitgeist.data.hdf5.ActivationHDF5Store` (``close()`` plus context-manager
    support).
    """

    def __init__(self, file: h5py.File):
        self._file = file
        group = file[FIRING_GROUP]
        properties = file["properties"]
        self._group = group
        self._feature_ids = np.asarray(group["feature_ids"][:], dtype=np.int64)
        self._hit_counts = np.asarray(group["hit_counts"][:], dtype=np.int64)
        self._row_by_id = {int(nid): row for row, nid in enumerate(self._feature_ids.tolist())}

        self.firing_counts = np.asarray(properties["firing_count"][:], dtype=np.int64)
        self.firing_denominator = int(properties.attrs[FIRING_TOKENS_ATTR])
        self.max_activation = np.asarray(properties["max_activation"][:], dtype=np.float64)

        self.target_examples = int(group.attrs["target_examples"])
        self.n_tokens = int(group.attrs["n_tokens"])
        self.scanned_series = int(group.attrs["scanned_series"])
        self.sae_path = str(file.attrs["sae_path"])
        self.hdf5_path = str(resolve_repo_path(str(file.attrs["hdf5_path"])))
        self.activation_key = str(file.attrs["activation_key"])
        self.built_at = str(group.attrs.get("built_at", ""))

    @property
    def feature_ids(self) -> np.ndarray:
        """Sorted-ascending array of the feature ids that have examples stored here."""
        return self._feature_ids

    @property
    def hit_counts(self) -> np.ndarray:
        """Stored examples per entry of :attr:`feature_ids` (the kept count, capped at ``target_examples``)."""
        return self._hit_counts

    @property
    def d_sae(self) -> int:
        """Total number of latents in the SAE (every frequency class included)."""
        return int(self.firing_counts.shape[0])

    @property
    def firing_rates(self) -> np.ndarray:
        """Per-latent firing rate over all ``d_sae`` latents (never-firing ones are 0)."""
        return firing_rate(self.firing_counts, self.firing_denominator)

    @property
    def frequent_ids(self) -> np.ndarray:
        """Latent ids that fire often enough to be common or dense (:mod:`zeitgeist.frequency`)."""
        return np.flatnonzero(is_frequent(self.firing_counts, self.firing_denominator)).astype(np.int64)

    def _select_slots(self, row: int, count: int, n: int | None, selection: str) -> np.ndarray:
        """Which of ``row``'s ``count`` stored slots to return, per :data:`EXAMPLE_SELECTIONS`."""
        if selection not in EXAMPLE_SELECTIONS:
            raise ValueError(f"unknown selection {selection!r}; expected one of {EXAMPLE_SELECTIONS}")
        if n is None or int(n) >= count:
            return np.arange(count, dtype=np.int64)
        n = int(n)
        if selection == "corpus":
            return np.arange(n, dtype=np.int64)

        peaks = np.asarray(self._group["token_activation"][row, :count], dtype=np.float32).max(axis=1)
        strongest = np.argsort(-peaks, kind="stable")[:n]
        # Sorted back into series order so the returned hits stay ascending whichever policy
        # produced them.
        return np.sort(strongest).astype(np.int64)

    def _reconstruct_hits(self, row: int, slots: np.ndarray) -> list[SeriesHit]:
        if not len(slots):
            return []
        stop = int(slots[-1]) + 1
        token_acts = np.asarray(self._group["token_activation"][row, :stop], dtype=np.float32)
        series = np.asarray(self._group["series_ids"][row, :stop], dtype=np.int64)
        hits: list[SeriesHit] = []
        for slot in slots.tolist():
            token_activation = token_acts[slot].copy()
            fired_mask = token_activation > 0
            hits.append(
                SeriesHit(
                    series_id=int(series[slot]),
                    token_activation=token_activation,
                    fired_mask=fired_mask,
                    max_activation=float(token_activation.max()),
                    fired_token_count=int(fired_mask.sum()),
                )
            )
        return hits

    def hits_for(
        self,
        feature_id: int,
        n: int | None = None,
        selection: str = "corpus",
    ) -> list[SeriesHit]:
        """Return the stored firing examples for ``feature_id`` (strict).

        One hit is one *series* the feature fired in, sampled uniformly over the build window;
        it carries that series' activation at every token. Read :class:`SeriesHit` before
        aggregating over hits — per-series reductions are unbiased, pooling fired tokens
        across hits is not.

        Args:
            feature_id: Feature whose examples to fetch.
            n: If given, return only ``n`` of the stored examples.
            selection: Which ``n`` to return; see :data:`EXAMPLE_SELECTIONS`. The default
                ``"corpus"`` takes them in ascending ``series_id`` order, i.e. a
                corpus-ordered prefix of the stored uniform sample — fine as a subsample of
                series, but dominated by the feature's marginal firings, which is what
                ``"strongest"`` avoids.

        Raises:
            KeyError: If ``feature_id`` is not in the index (it was dead at build time).
            ValueError: If ``selection`` is not a known policy.
        """
        row = self._row_by_id.get(int(feature_id))
        if row is None:
            raise KeyError(
                f"Feature {feature_id} is not in the firing index (dead at build time). "
                f"Index covers {len(self._row_by_id)} live features."
            )
        slots = self._select_slots(row, int(self._hit_counts[row]), n, selection)
        return self._reconstruct_hits(row, slots)

    def hits_for_many(
        self,
        feature_ids: Iterable[int],
        n: int | None = None,
        selection: str = "corpus",
    ) -> dict[int, list[SeriesHit]]:
        """Return firing examples for many features (lenient).

        ``n`` and ``selection`` mean what they do in :meth:`hits_for`.
        Missing ids (dead at build time) map to ``[]`` with a :func:`warnings.warn`, matching
        the "never fired -> empty list" contract of :class:`zeitgeist.io.corpus_scan.FiringExamplesConsumer`.
        """
        result: dict[int, list[SeriesHit]] = {}
        missing: list[int] = []
        for nid in feature_ids:
            nid = int(nid)
            row = self._row_by_id.get(nid)
            if row is None:
                result[nid] = []
                missing.append(nid)
                continue
            slots = self._select_slots(row, int(self._hit_counts[row]), n, selection)
            result[nid] = self._reconstruct_hits(row, slots)
        if missing:
            warnings.warn(
                f"{len(missing)} feature id(s) absent from the firing index (dead at build time), "
                f"returned as empty lists: {missing[:10]}{'...' if len(missing) > 10 else ''}",
                stacklevel=2,
            )
        return result

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "FeatureFiringIndex":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def load_firing_by_source(sae_path_or_file: str | Path) -> FiringBySource | None:
    """The firing counts split by data-mix component (``/firing_by_source``), or ``None``.

    ``None`` whenever there is no split to read: no analysis file, no group (a single-source or
    legacy corpus, or a checkpoint indexed before the group existed -- it appears on the next
    ``build-index --force``), or a group whose ``firing_index_built_at`` is not the current
    ``/firing_index``'s ``built_at`` (the index was rebuilt by code that did not write it, so it
    describes another scan). Never raises for those, since every reader treats the split as optional.
    """
    path = resolve_analysis_path(sae_path_or_file)
    if not path.exists():
        return None
    with h5py.File(path, "r") as file:
        if FIRING_BY_SOURCE_GROUP not in file or FIRING_GROUP not in file:
            return None
        group = file[FIRING_BY_SOURCE_GROUP]
        index_built_at = str(file[FIRING_GROUP].attrs.get("built_at", ""))
        if str(group.attrs.get("firing_index_built_at", "")) != index_built_at:
            logger.warning(
                "Ignoring /%s in %s: it was built with another /%s than the current one.",
                FIRING_BY_SOURCE_GROUP,
                path,
                FIRING_GROUP,
            )
            return None
        return FiringBySource(
            labels=tuple(label.decode() if isinstance(label, bytes) else str(label) for label in group["labels"][:]),
            fired_tokens=np.asarray(group["firing_count"][:], dtype=np.int64),
            max_activation=np.asarray(group["max_activation"][:], dtype=np.float64),
            finite_tokens=np.asarray(group[FIRING_TOKENS_ATTR][:], dtype=np.int64),
            finite_series=np.asarray(group[FIRING_SERIES_ATTR][:], dtype=np.int64),
        )


def load_feature_firing_index(sae_path_or_file: str | Path) -> FeatureFiringIndex:
    """Open the firing index from a checkpoint's ``feature_analysis.h5``.

    Accepts either a directory (resolved to ``<dir>/feature_analysis.h5``) or a direct path
    to a ``.h5`` file, and reads its ``/firing_index`` + ``/properties`` groups.

    Raises:
        FileNotFoundError: If no analysis file or firing index is found, with a message
            pointing at ``zeitgeist build-index``.
    """
    index_path = resolve_analysis_path(sae_path_or_file)
    if not index_path.exists():
        raise FileNotFoundError(
            f"Missing feature analysis file: {index_path}. "
            "Build it with 'zeitgeist build-index' pointed at this SAE checkpoint."
        )

    with open_closing_on_error(index_path, "r") as file:
        if FIRING_GROUP not in file or "properties" not in file:
            raise FileNotFoundError(
                f"No firing index in {index_path}. Build it with 'zeitgeist build-index' pointed at this SAE checkpoint."
            )
        # Constructed inside the block as well: a file that has both groups but is missing a
        # dataset or attr (a truncated or half-written run) must not leak the open handle.
        return FeatureFiringIndex(file)
