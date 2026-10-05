"""One per-SAE analysis file: a single HDF5 with a group per property computation.

Every per-feature property the repo derives lands in ``<SAE>/feature_analysis.h5`` instead
of a scatter of separate files. Groups:

- ``/properties`` — the one per-feature scalar table (one dataset per column, length
  ``d_sae``, row ``i`` = latent ``i``). This is the single source of truth for every
  per-feature *scalar* (firing rate, scope, geometricity label, positional metrics, caption
  title/status, …); load it as a DataFrame with :func:`load_feature_properties`.
- ``/firing_index`` — the bulky per-feature firing *examples* (see
  :mod:`zeitgeist.io.feature_firing_index`).
- ``/activation_mask`` — the bit-packed firing bitmap (see
  :mod:`zeitgeist.io.activation_mask_index`).
- ``/firing_by_source`` — ``/properties``' firing count and max activation split by data-mix
  component, for a corpus mixing two or more sources (see
  :func:`zeitgeist.io.feature_firing_index.load_firing_by_source`).
- ``/locality`` — per-hop ``frac_still_fires`` scores.
- ``/positional`` — per-feature positional firing profiles.
- ``/patch_clusters`` — long/tidy per-(feature, shape-cluster) rows from the geometricity
  stage's activating-patch clustering; captioning later upserts a ``caption``/``caption_group``
  column onto the same rows instead of writing a parallel file.
- ``/captions`` — no datasets, only attrs: what the captioning pass billed (``usage_json``) and
  the settings it ran with (see :func:`save_caption_usage`).
- ``/input_max`` — per-(feature, seed) activation-maximization patches.
- ``/known_concepts`` — per-feature response to the labelled synthetic concept corpus:
  registered fingerprints, concept/localization AUCs and the fixed example tracks.
- ``/gift_eval`` — the SAE-level GIFT-Eval nCRPS-degradation table (one row per config) and
  its aggregate (see :func:`save_gift_eval_results`).
- ``/timings`` — no datasets, one JSON attr per pipeline stage: how long it took and when.

Each step (``build-index``, ``measure-locality``,
``measure-geometricity``, ``caption-features``, and the inline positional / known-concept
passes) writes its own group and/or upserts its scalar columns; nothing is duplicated across
files. The index's provenance (``sae_path``, ``hdf5_path``, ``activation_key``, written by
``build-index``) lives once in the file's root attrs; per-group parameters live on each group.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import pandas as pd

from zeitgeist.frequency import firing_rate, frequency_class
from zeitgeist.paths import git_revision, probing_data_of_corpus, to_repo_relative

logger = logging.getLogger(__name__)

FEATURE_ANALYSIS_FILENAME = "feature_analysis.h5"
PROPERTIES_GROUP = "properties"
#: The two bulky groups one ``build-index`` corpus pass writes. Named here, with every other group,
#: because the scan, both index loaders and the staleness guards all address them.
FIRING_GROUP = "firing_index"
MASK_GROUP = "activation_mask"
#: Written by the same pass as ``/firing_index`` (and only for a multi-source corpus), so it carries
#: that group's ``built_at`` as ``firing_index_built_at``; see ``save_feature_firing_index``.
FIRING_BY_SOURCE_GROUP = "firing_by_source"

# Attrs on /properties that turn its stored firing *counts* into rates. They are attrs rather than
# columns because they are per-SAE scalars, not per-latent ones, and storing the rate itself would
# duplicate the count. See zeitgeist.frequency.
FIRING_TOKENS_ATTR = "firing_denominator_tokens"
FIRING_SERIES_ATTR = "firing_denominator_series"
#: "full_scan" (exact, every token of the scanned window) or "activation_mask" (recovered from the
#: stored 10% bitmap, so Poisson-noisy at the rarest rates). Reports say which they are showing.
FIRING_SOURCE_ATTR = "firing_count_source"

# Columns /properties used to store and now derives on read. Upserts are per-column, so without
# naming them here a file written before the change would keep serving a stale, differently-defined
# rate to anything reading the group directly rather than through load_feature_properties.
# legacy: retire after every checkpoint's build-index has re-run since the rate became derived.
RETIRED_PROPERTY_COLUMNS = ("firing_rate", "is_live", "frequency_class")

#: Legacy ``geometricity_status`` value written by measure-geometricity for every latent that
#: wasn't live, back when "live" meant "common or dense" and everything else -- including today's
#: ``rare`` -- was lumped into "dead". Files written under that scheme need this relabelled on
#: read: see :func:`load_feature_properties`.
# legacy: retire after every checkpoint's measure-geometricity has re-run under the rare/dead split.
_LEGACY_DEAD_STATUS = "dead"
TIMINGS_GROUP = "timings"
PATCH_CLUSTERS_GROUP = "patch_clusters"
#: What ``/patch_clusters`` holds today: the 1-D row columns and the 2-D ``(n_rows, patch_size)``
#: shapes. A group written under an older schema can carry more (``jaggedness``, since removed),
#: which a reader that passes the table on -- the export -- filters out against these.
PATCH_CLUSTER_COLUMNS = (
    "feature_ids",
    "cluster",
    "rank",
    "n_patches",
    "fraction",
    "spread",
    "caption",
    "caption_group",
)
PATCH_CLUSTER_SHAPES = ("medoids", "envelope_lo", "envelope_hi")
INPUT_MAX_GROUP = "input_max"
KNOWN_CONCEPTS_GROUP = "known_concepts"
SCHEMA_VERSION = 1

# Chunk-sizing budget for the bulky compressed datasets. Chunks are the unit of
# decompression, so they trade read amplification (a slice pays for its whole chunk) against
# per-chunk overhead and Zstd's compression window. ~256 KiB keeps both acceptable.
CHUNK_TARGET_BYTES = 256 * 1024

# HDF5's default 1 MiB chunk cache is smaller than a single chunk here, so a dataset written
# in partial-chunk slices would decompress and recompress that chunk on every touch. Size the
# cache to hold the chunks in flight instead. ``rdcc_nslots`` should be a prime comfortably
# above the number of cached chunks.
RDCC_NBYTES = 64 * 1024 * 1024
RDCC_NSLOTS = 8191

#: `/firing_index`'s presence alone doesn't mean `build-index` finished -- the file is created
#: and filled incrementally over what can be hours, so a killed run leaves a real but partial
#: file. This attr is one of `_FIRING_PARAM_ATTRS` (build_index.py), stamped only once the corpus
#: pass that writes it completes; its presence is what "index done" actually means. Was
#: ``"eval_tokens"`` until the eval-pool liveness scan it came from was replaced by firing-count
#: frequency classification (``zeitgeist.frequency``) -- ``target_examples`` is written by both
#: the old and the current corpus-scan code, so it reads a file from either build the same way.
INDEX_PROVENANCE_MARKER = "target_examples"
#: Likewise for `/patch_clusters`: these are the shipping clustering parameters, so a report
#: rendered under a since-changed configuration reads as "stale" rather than "done".
REPORT_SHIPPING_ATTRS = {"metric": "shift", "distance_threshold_factor": 0.8}


def pipeline_completion(inference_dir: Path) -> tuple[str, str]:
    """``(index state, report state)`` for one inference export, read off what is actually on disk.

    Each state is one of ``"missing"``, ``"unreadable"``, ``"stale"`` or ``"done"``. Mere file
    existence is not enough for either: `feature_analysis.h5` is created and written
    incrementally, often over hours, so a process killed mid-run leaves a real but partial file
    that plain existence would misreport as finished -- this checks the provenance attrs that are
    stamped only when the writing pass actually completes.

    ``"unreadable"`` covers the ordinary case of a *live* build-index or analyze process holding
    the file open for writing right now, which is not evidence of corruption -- just of something
    currently working on it -- so a caller should treat it as "not done yet", not as an error.
    """
    analysis = inference_dir / FEATURE_ANALYSIS_FILENAME
    report = inference_dir / "report" / "report.html"
    if not analysis.exists():
        return "missing", "missing"
    try:
        with h5py.File(analysis, "r") as handle:
            index_attrs = dict(handle[FIRING_GROUP].attrs) if FIRING_GROUP in handle else {}
            cluster_attrs = dict(handle[PATCH_CLUSTERS_GROUP].attrs) if PATCH_CLUSTERS_GROUP in handle else {}
    except OSError:
        return "unreadable", "unreadable"

    if not index_attrs:
        index_state = "missing"
    elif INDEX_PROVENANCE_MARKER in index_attrs:
        index_state = "done"
    else:
        index_state = "stale"

    if not report.exists():
        report_state = "missing"
    elif not mismatched_attrs(cluster_attrs, REPORT_SHIPPING_ATTRS):
        report_state = "done"
    else:
        report_state = "stale"
    return index_state, report_state


def rows_per_chunk(row_bytes: int, n_rows: int) -> int:
    """How many leading-axis rows fit in one chunk, never splitting a row across chunks.

    A row here is the unit the dominant read asks for — one feature, one series. Keeping it
    whole is what makes that read cost a single chunk; the budget only decides how many rows
    to pack alongside it when a row is small.
    """
    return max(1, min(n_rows, CHUNK_TARGET_BYTES // max(row_bytes, 1)))


def resolve_analysis_path(sae_path_or_file: str | Path) -> Path:
    """Resolve a directory (SAE checkpoint) or an explicit ``.h5`` path to the analysis file."""
    path = Path(sae_path_or_file)
    return path if path.suffix == ".h5" else path / FEATURE_ANALYSIS_FILENAME


@contextmanager
def open_closing_on_error(path: str | Path, mode: str = "r", **kwargs: object) -> Iterator[h5py.File]:
    """Open an HDF5 file, closing it again if the ``with`` block raises -- but not otherwise.

    Every read-only index loader (:func:`zeitgeist.io.feature_firing_index.load_feature_firing_index`,
    :func:`zeitgeist.io.activation_mask_index.load_activation_mask_index`) opens a file and then
    reads several groups/datasets/attrs out of it before handing back a live handle wrapped in an
    index object. A file present but missing something it needs (a truncated or half-written run)
    then raises partway through, and if the open handle escaped with it, HDF5 refuses to reopen the
    file read-write for the life of the process -- precisely when rebuilding it is what the caller
    wants to do next. On the success path the handle must stay open (the caller keeps using it), so
    this is not a plain ``with h5py.File(...)``.
    """
    file = h5py.File(path, mode, **kwargs)
    try:
        yield file
    except BaseException:
        file.close()
        raise


def utc_now_iso() -> str:
    """The current UTC time as an ISO-8601 string -- the one spelling of every ``built_at``/``at`` stamp."""
    return datetime.now(UTC).isoformat()


def _string_dtype() -> np.dtype:
    return h5py.string_dtype(encoding="utf-8")


def _create_dataset(group: h5py.Group, name: str, value: np.ndarray, **kwargs: object) -> None:
    """Create dataset ``name`` in ``group`` from ``value``, coercing string-kind arrays to vlen utf-8.

    Handles ``U``/``S``/``O``-dtype arrays uniformly (``None`` mapped to ``""``, everything
    else stringified) — h5py has no conversion path for fixed-width ``U``/``S`` dtypes, but
    accepts object arrays of ``str`` as variable-length utf-8. Numeric arrays pass through as-is.
    """
    arr = np.asarray(value)
    if arr.dtype.kind in "OUS":
        arr = np.array(["" if v is None else str(v) for v in arr.tolist()], dtype=object)
        kwargs["dtype"] = _string_dtype()
    group.create_dataset(name, data=arr, **kwargs)


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's exact bytes, streamed (the inputs here are hundreds of MB)."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


#: The corpus dataset holding each series' raw model input -- the one part of a corpus the atlas
#: draws, and the one a regenerated corpus must reproduce row for row.
CORPUS_INPUT_KEY = "model_input"

#: Rows :func:`corpus_input_sha256` hashes: enough that a reordered or re-sourced corpus cannot
#: match by chance, few enough (~1 MB at 1024 float32 steps) to check on every open.
_FINGERPRINT_ROWS = 256


def corpus_input_sha256(hdf5_path: str | Path) -> str | None:
    """Fingerprint of a corpus's raw input series: their shape plus evenly spaced sample rows.

    Not a hash of every byte (the inputs alone are ~6 GB on the baseline corpus), but any
    regenerated corpus whose rows came out in another order, from another dataset revision or
    under another preprocessing differs on the sampled rows. ``None`` when the corpus is not
    reachable or holds no :data:`CORPUS_INPUT_KEY` (a test fixture).
    """
    path = Path(hdf5_path)
    if not path.exists():
        return None
    with h5py.File(path, "r") as corpus:
        if CORPUS_INPUT_KEY not in corpus:
            return None
        inputs = corpus[CORPUS_INPUT_KEY]
        rows = np.unique(np.linspace(0, max(len(inputs) - 1, 0), num=min(len(inputs), _FINGERPRINT_ROWS)).round())
        digest = hashlib.sha256(json.dumps([list(inputs.shape), str(inputs.dtype)]).encode())
        digest.update(np.ascontiguousarray(inputs[rows.astype(np.int64)]).tobytes())
    return digest.hexdigest()


def read_corpus_probing_metadata(hdf5_path: str | Path) -> tuple[str, str]:
    """The probing-dataset label and realized source list for an activation corpus.

    Reads the corpus's own ``probing_data``/``probing_sources`` root attrs -- stamped by
    :mod:`zeitgeist.data.dump` -- when the corpus file is reachable and carries
    them. Falls back to deriving the label from the filename via
    :func:`zeitgeist.paths.probing_data_of_corpus` otherwise: for a corpus dumped before those
    attrs existed, or one that has since been moved or deleted (the analysis file this feeds
    outlives the corpus it was built from). Every corpus that predates the attrs is a single
    kernel-synth source, so the source list falls back to a single-entry, weight-1.0 record
    naming that label.
    """
    path = Path(hdf5_path)
    if path.exists():
        with h5py.File(path, "r") as corpus:
            if "probing_data" in corpus.attrs:
                return str(corpus.attrs["probing_data"]), str(corpus.attrs.get("probing_sources", "[]"))
    # legacy: retire after every corpus is re-dumped with the probing_data attrs (and moved or
    # deleted corpora are no longer referenced by any analysis file being rebuilt).
    try:
        label = probing_data_of_corpus(path)
    except ValueError:
        # hdf5_path doesn't follow the corpus_path naming convention -- a test fixture, or a
        # corpus named outside this repo's tooling. Provenance stamping must never fail just
        # because a probing label couldn't be recovered, so fall back to the bare stem.
        label = path.stem
    return label, json.dumps([{"dataset": label, "weight": 1.0, "source": "chronos"}])


def set_root_provenance(
    file: h5py.File,
    *,
    sae_path: str | Path,
    hdf5_path: str | Path,
    activation_key: str,
    sae_weights_sha256: str | None = None,
    sae_architecture: str | None = None,
    d_in: int | None = None,
    model_name: str | None = None,
) -> None:
    """Stamp the index's provenance into the file's root attrs (``build-index`` is the only writer).

    ``sae_path`` and ``hdf5_path`` are stored repo-relative (:func:`zeitgeist.paths.to_repo_relative`,
    read back through :func:`zeitgeist.paths.resolve_repo_path`), so a published copy of the file
    finds its corpus in any checkout, and the same checkpoint or corpus reached through a
    relative path, a ``..`` or a symlink is recorded -- and later compared, by the build-index
    staleness guard -- as one spelling. ``corpus_input_sha256`` (:func:`corpus_input_sha256`) pins
    *which* rows that path held, so a regenerated corpus is checked rather than trusted. Only the
    stage that builds ``/firing_index`` stamps them: a later stage that read another spelling of
    the same corpus must not overwrite them (``/locality`` records what it consumed on its own
    group instead).

    The optional three describe the checkpoint rather than the corpus pass, and only the
    stage that loads the SAE knows them; they are left untouched by the later stages that
    re-stamp the rest. ``sae_weights_sha256`` pins *which* weights produced the file's
    contents (the path alone does not — checkpoints get overwritten). ``sae_architecture``
    and ``d_in`` are here so that a reader of the analysis file never has to open the
    checkpoint's ``cfg.json`` as a second source; ``d_sae`` is deliberately absent, since
    :func:`get_d_sae` already reads it from the groups that own it. ``model_name`` is the
    foundation model the activations came from (the SAE checkpoint's own provenance is the
    source of truth; this is the copy a reader of the analysis file alone can see).

    Also stamps ``probing_data``/``probing_sources`` -- which probing dataset (or weighted
    mixture) ``hdf5_path`` is, via :func:`read_corpus_probing_metadata`. The corpus is the single
    source of truth for this, never a flag passed in here, so every caller gets it for free from
    the ``hdf5_path`` it already has to pass.

    Also stamps ``git_commit`` (this repo's current short HEAD, ``+dirty`` if the working tree
    has uncommitted changes) whenever git is available, so the code that produced these
    artifacts is recorded alongside them. This only covers ``build-index``; see
    :func:`stamp_git_revision` for the catch-all the ``features analyze`` CLI calls once per run
    so a stage that doesn't touch root provenance (e.g. geometricity) still keeps it current.
    """
    file.attrs["schema_version"] = SCHEMA_VERSION
    # Resolved, so every spelling of one path is stored -- and compared by the build-index
    # staleness guard -- as one string, rather than a relative spelling reading as "another corpus".
    file.attrs["sae_path"] = to_repo_relative(sae_path)
    file.attrs["hdf5_path"] = to_repo_relative(hdf5_path)
    fingerprint = corpus_input_sha256(hdf5_path)
    if fingerprint is not None:
        file.attrs["corpus_input_sha256"] = fingerprint
    file.attrs["activation_key"] = str(activation_key)
    probing_data, probing_sources = read_corpus_probing_metadata(hdf5_path)
    file.attrs["probing_data"] = probing_data
    file.attrs["probing_sources"] = probing_sources
    if model_name is not None:
        # Which foundation model these activations came from -- the report, the locality stage
        # and anything else that has to load a model read it from here rather than a flag.
        file.attrs["model_name"] = str(model_name)
    if sae_weights_sha256 is not None:
        file.attrs["sae_weights_sha256"] = str(sae_weights_sha256)
    if sae_architecture is not None:
        file.attrs["sae_architecture"] = str(sae_architecture)
    if d_in is not None:
        file.attrs["d_in"] = int(d_in)
    revision = git_revision()
    if revision is not None:
        file.attrs["git_commit"] = revision


def stamp_root_attrs(sae_path_or_file: str | Path, attrs: Mapping[str, object]) -> None:
    """Upsert root attrs whose stored value differs from ``attrs`` -- attrs only, no data touched.

    The root-level :func:`stamp_group_attrs`: how a file accepted as current is brought up to
    today's spelling of its provenance (repo-relative paths, a newly recorded fingerprint)
    without a rebuild. Best-effort, since the file may be read-only to this user: a failure is
    logged, never raised. No-op when nothing differs.
    """
    path = resolve_analysis_path(sae_path_or_file)
    with open_analysis_for_read(path) as (_, file):
        stored = _decoded_attrs(file)
    changed = {key: value for key, value in attrs.items() if value is not None and stored.get(key) != value}
    if not changed:
        return
    try:
        with h5py.File(path, "r+") as file:
            file.attrs.update(changed)
    except OSError as exc:
        logger.warning("Could not restamp %s in %s: %s", ", ".join(sorted(changed)), path, exc)
        return
    logger.info("Restamped %s in %s (no data changed).", ", ".join(sorted(changed)), path)


def stamp_git_revision(sae_path_or_file: str | Path) -> Path:
    """Upsert just the ``git_commit`` root attr onto an already-existing analysis file.

    Meant to be called once per ``features analyze`` invocation, and only when at least one stage
    actually did new work — a bare no-op re-run (every stage reusing its existing artifact) must
    not relabel already-computed results with today's commit. No-ops (returns the path
    unchanged) when git is unavailable or the file doesn't exist yet.
    """
    path = resolve_analysis_path(sae_path_or_file)
    revision = git_revision()
    if revision is None or not path.exists():
        return path
    with open_analysis_for_write(path) as (_, file):
        file.attrs["git_commit"] = revision
    return path


def write_group(
    file: h5py.File,
    name: str,
    datasets: Mapping[str, np.ndarray],
    *,
    attrs: Mapping[str, object] | None = None,
    compressed: Sequence[str] = (),
    chunks: Mapping[str, tuple[int, ...]] | None = None,
) -> h5py.Group:
    """Replace group ``name`` in ``file`` with fresh datasets + attrs (idempotent per group).

    ``chunks`` overrides h5py's auto-chunking per dataset. Worth setting whenever a dataset's
    dominant read is a slice along one axis: auto-chunking spreads a chunk across the leading
    axis, so a single-row read decompresses every row in that chunk (see
    :func:`zeitgeist.io.feature_firing_index.save_feature_firing_index`).
    """
    if name in file:
        del file[name]
    group = file.create_group(name)
    for key, value in datasets.items():
        kwargs: dict[str, object] = dict(hdf5plugin.Zstd(clevel=5)) if key in compressed else {}
        if chunks and key in chunks:
            kwargs["chunks"] = tuple(chunks[key])
        _create_dataset(group, key, value, **kwargs)
    if attrs:
        group.attrs.update(attrs)
    group.attrs["built_at"] = utc_now_iso()
    return group


def frame_to_group(
    file: h5py.Group,
    name: str,
    frame: pd.DataFrame,
    *,
    attrs: Mapping[str, object] | None = None,
    compressed: bool = False,
) -> h5py.Group:
    """Replace group ``name`` with one dataset per column of ``frame`` -- the inverse of :func:`group_to_frame`.

    Object columns are stored as variable-length UTF-8 (see :func:`write_group`). The column order
    is recorded in a ``columns`` attr, because HDF5 iterates a group's members alphabetically and
    :func:`group_to_frame` would otherwise hand the columns back sorted. ``compressed`` Zstd-
    compresses every column, chunked along the rows -- worth it for a long table, overhead for a
    short one.
    """
    columns = [str(column) for column in frame.columns]
    chunk_rows = (rows_per_chunk(8, len(frame)),)
    return write_group(
        file,
        name,
        {column: frame[column].to_numpy() for column in columns},
        attrs={**(dict(attrs) if attrs else {}), "columns": json.dumps(columns)},
        compressed=columns if compressed and len(frame) else (),
        chunks={column: chunk_rows for column in columns} if compressed and len(frame) else None,
    )


@contextmanager
def open_analysis_for_write(sae_path_or_file: str | Path) -> Iterator[tuple[Path, h5py.File]]:
    """The analysis file open for append, with its directory made. Yields ``(path, file)``.

    Every stage's saver opens the file the same way -- resolve, ensure the directory, append --
    so a new one cannot forget the ``mkdir`` and fail only on a checkpoint whose directory does
    not exist yet.
    """
    path = resolve_analysis_path(sae_path_or_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "a") as file:
        yield path, file


@contextmanager
def open_analysis_for_read(sae_path_or_file: str | Path) -> Iterator[tuple[Path, h5py.File]]:
    """The analysis file open read-only. Yields ``(path, file)``; raises ``FileNotFoundError`` naming it if absent."""
    path = resolve_analysis_path(sae_path_or_file)
    if not path.exists():
        raise FileNotFoundError(f"Missing feature analysis file: {path}. Build it with 'zeitgeist features analyze'.")
    with h5py.File(path, "r") as file:
        yield path, file


@contextmanager
def _open_group(sae_path_or_file: str | Path, group: str, hint: str = "") -> Iterator[h5py.Group]:
    """One group of the analysis file, open read-only; raises ``FileNotFoundError`` if file or group is missing.

    ``hint`` says which stage writes the group, appended to the missing-group message.
    """
    with open_analysis_for_read(sae_path_or_file) as (path, file):
        if group not in file:
            raise FileNotFoundError(f"No /{group} group in {path}" + (f"; {hint}" if hint else "") + ".")
        yield file[group]


def group_exists(sae_path_or_file: str | Path, group: str) -> bool:
    """True iff the analysis file exists and already holds ``group``."""
    path = resolve_analysis_path(sae_path_or_file)
    if not path.exists():
        return False
    with h5py.File(path, "r") as file:
        return group in file


def delete_group(sae_path_or_file: str | Path, group: str) -> bool:
    """Remove ``group`` from the analysis file. Returns whether there was one to remove."""
    if not group_exists(sae_path_or_file, group):
        return False
    with open_analysis_for_write(sae_path_or_file) as (_, file):
        del file[group]
    return True


def get_d_sae(sae_path_or_file: str | Path) -> int:
    """Number of SAE latents recorded in the analysis file (live and dead)."""
    with open_analysis_for_read(sae_path_or_file) as (path, file):
        if PROPERTIES_GROUP in file and "d_sae" in file[PROPERTIES_GROUP].attrs:
            return int(file[PROPERTIES_GROUP].attrs["d_sae"])
        if FIRING_GROUP in file and "d_sae" in file[FIRING_GROUP].attrs:
            return int(file[FIRING_GROUP].attrs["d_sae"])
    raise ValueError(f"{path} records no d_sae yet; build the firing index first.")


def scatter_column(d_sae: int, ids: Sequence[int], values: Sequence, *, fill) -> np.ndarray:
    """Dense length-``d_sae`` column holding ``values`` at ``ids`` and ``fill`` everywhere else.

    Most per-feature steps cover only some latents, so this builds the dense column
    :func:`upsert_properties_columns` expects. The dtype follows ``fill``, matching that
    function's contract: ``""`` gives a string column, an integer gives ``int64`` (use ``-1``
    as the not-covered sentinel), and a float gives ``float64`` (use ``NaN``).
    """
    if isinstance(fill, str):
        column = np.array([fill] * d_sae, dtype=object)
    elif isinstance(fill, bool | np.bool_):
        column = np.full(d_sae, fill, dtype=bool)
    elif isinstance(fill, int | np.integer):
        column = np.full(d_sae, fill, dtype=np.int64)
    else:
        column = np.full(d_sae, fill, dtype=np.float64)

    ids = np.asarray(ids, dtype=np.int64)
    values = list(values)
    if len(ids) != len(values):
        raise ValueError(f"scatter_column got {len(ids)} ids but {len(values)} values")
    if len(ids):
        column[ids] = values
    return column


def upsert_properties_columns(
    sae_path_or_file: str | Path,
    columns: Mapping[str, np.ndarray],
    *,
    attrs: Mapping[str, object] | None = None,
    drop: Sequence[str] = (),
) -> Path:
    """Write/replace per-feature scalar columns in ``/properties`` (row ``i`` = latent ``i``).

    Every column must be length ``d_sae``; the first upsert fixes ``d_sae`` and later ones
    are checked against it. String/object columns are stored as variable-length UTF-8 (with
    ``None`` mapped to ``""``); numeric columns are stored as-is (use ``NaN`` / a sentinel
    for latents a step did not cover).

    ``attrs`` sets group-level scalars alongside them -- the firing denominators, which belong to
    the table as a whole rather than to any latent. ``drop`` removes columns outright; the firing
    writers use it to clear :data:`RETIRED_PROPERTY_COLUMNS` off files built before those columns
    became derived (legacy: retires with that constant).
    """
    if not columns:
        raise ValueError("upsert_properties_columns called with no columns")
    lengths = {int(np.asarray(v).shape[0]) for v in columns.values()}
    if len(lengths) != 1:
        raise ValueError(f"/properties columns must share one length, got {lengths}")
    (d_sae,) = lengths

    with open_analysis_for_write(sae_path_or_file) as (path, file):
        props = file.require_group(PROPERTIES_GROUP)
        existing = props.attrs.get("d_sae")
        if existing is not None and int(existing) != d_sae:
            raise ValueError(f"/properties has d_sae={int(existing)}, refusing to write length {d_sae}")
        props.attrs["d_sae"] = d_sae
        props.attrs.update(dict(attrs) if attrs else {})
        for name in drop:  # legacy: see RETIRED_PROPERTY_COLUMNS
            if name in props:
                del props[name]
        for name, value in columns.items():
            if name in props:
                del props[name]
            _create_dataset(props, name, value)
    return path


def group_to_frame(group: h5py.Group, skip: Sequence[str] = ()) -> pd.DataFrame:
    """Decode a group's 1-D datasets into a DataFrame (string columns decoded to ``str``).

    ``skip`` excludes datasets that don't belong in a DataFrame column (e.g. a group's 2-D
    per-row arrays like patch shapes) — the caller loads those separately, row-aligned to the
    returned frame. A group written by :func:`frame_to_group` comes back in its original column
    order (a column upserted since goes last); any other group's columns come back in HDF5's
    (alphabetical) order.
    """
    recorded = [name for name in json.loads(group.attrs.get("columns", "[]")) if name in group]
    names = [name for name in recorded + sorted(set(group) - set(recorded)) if name not in skip]
    return pd.DataFrame(
        {
            name: group[name].asstr()[:] if h5py.check_string_dtype(group[name].dtype) else group[name][:]
            for name in names
        }
    )


def load_feature_properties(sae_path_or_file: str | Path) -> pd.DataFrame:
    """Load the ``/properties`` scalar table as a DataFrame (adds a ``feature_id`` column).

    ``firing_rate`` and ``frequency_class`` are **derived here**, from the stored ``firing_count``
    and the denominators on the group, rather than read from disk: they are the only per-latent
    values that depend on a threshold, so re-cutting :data:`zeitgeist.frequency.COMMON_MIN_FIRING_RATE`
    re-renders reports instead of rebuilding every checkpoint, and no rate can drift out of step
    with the count it came from. Files built before firing counts existed simply lack both columns,
    and every consumer already guards for that.

    ``geometricity_status`` rows stamped ``"dead"`` by a version of measure-geometricity that
    treated every non-live latent that way (rather than splitting off ``rare``) are relabelled to
    ``"rare"`` here when the latent actually fired, so no checkpoint needs rebuilding for the
    rename either.
    """
    with _open_group(sae_path_or_file, PROPERTIES_GROUP, "run 'zeitgeist features analyze' first") as group:
        frame = group_to_frame(group)
        denominator_tokens = int(group.attrs.get(FIRING_TOKENS_ATTR, 0))
        denominator_series = int(group.attrs.get(FIRING_SERIES_ATTR, 0))
    frame.insert(0, "feature_id", np.arange(len(frame), dtype=np.int64))
    if "firing_count" in frame and denominator_tokens > 0:
        counts = frame["firing_count"].to_numpy(dtype=np.int64)
        frame["firing_rate"] = firing_rate(counts, denominator_tokens)
        frame["frequency_class"] = frequency_class(counts, denominator_tokens, denominator_series)
        if "geometricity_status" in frame:  # legacy: see _LEGACY_DEAD_STATUS
            legacy_dead = (frame["geometricity_status"] == _LEGACY_DEAD_STATUS) & (counts > 0)
            frame.loc[legacy_dead, "geometricity_status"] = "rare"
    return frame


def read_properties_attrs(sae_path_or_file: str | Path) -> dict[str, object]:
    """The ``/properties`` group attrs (firing denominators and count provenance), or ``{}``."""
    return read_group_attrs(sae_path_or_file, PROPERTIES_GROUP)


#: ``scope_label`` of a latent whose firing survives every tested hop, i.e. only the full series
#: preserves it. Stored verbatim in ``/locality`` attrs and ``/properties/scope_label``.
NONLOCAL_SCOPE = "nonlocal"


def save_locality_results(
    sae_path_or_file: str | Path,
    *,
    feature_ids: np.ndarray,
    scope: np.ndarray,
    scores: np.ndarray,
    d_sae: int,
    scope_labels: Sequence[str],
    sae_path: str | Path,
    hdf5_path: str | Path,
    activation_key: str,
    attrs: Mapping[str, object],
    example_counts: np.ndarray | None,
) -> Path:
    """Write the ``/locality`` group and upsert ``scope`` / ``scope_label`` into ``/properties``.

    ``sae_path``/``hdf5_path``/``activation_key`` -- what this measurement consumed -- are recorded
    on ``/locality`` itself, never on the file root: the root's copy is the index's provenance,
    which ``build-index`` alone writes and its staleness guard compares against.

    ``example_counts`` (per-feature indexed-example counts actually used) is written as
    ``/locality/example_counts`` when given (read back with :func:`load_locality_example_counts`);
    pass ``None`` to omit it (e.g. to reproduce a file built before this column existed).
    """
    feature_ids = np.asarray(feature_ids, dtype=np.int64)
    scope = np.asarray(scope, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float32)

    datasets: dict[str, np.ndarray] = {"feature_ids": feature_ids, "scope": scope, "scores": scores}
    if example_counts is not None:
        datasets["example_counts"] = np.asarray(example_counts, dtype=np.int64)

    consumed = {
        "sae_path": str(Path(sae_path).resolve()),
        "hdf5_path": str(Path(hdf5_path).resolve()),
        "activation_key": str(activation_key),
    }
    with open_analysis_for_write(sae_path_or_file) as (path, file):
        write_group(
            file,
            "locality",
            datasets,
            attrs={
                **consumed,
                **dict(attrs),
                "schema_version": SCHEMA_VERSION,
                "scope_labels": json.dumps(list(scope_labels)),
            },
        )

    labels = [scope_labels[v] if 0 <= v < len(scope_labels) else "" for v in scope.tolist()]
    upsert_properties_columns(
        path,
        {
            "scope": scatter_column(d_sae, feature_ids, scope, fill=-1),
            "scope_label": scatter_column(d_sae, feature_ids, labels, fill=""),
        },
    )
    return path


GIFT_EVAL_GROUP = "gift_eval"


def save_gift_eval_results(
    sae_path_or_file: str | Path,
    *,
    per_config: pd.DataFrame,
    aggregate: Mapping[str, object],
    warnings: Sequence[str] = (),
    attrs: Mapping[str, object] | None = None,
) -> Path:
    """Write the ``/gift_eval`` group: the per-config nCRPS-degradation table + its summary.

    This is an SAE-level result (not per-feature), so nothing is upserted into
    ``/properties``. The per-config frame is stored one dataset per column; ``aggregate``
    and ``warnings`` land as JSON attrs.
    """
    group_attrs: dict[str, object] = {
        **(dict(attrs) if attrs else {}),
        "schema_version": SCHEMA_VERSION,
        "aggregate_json": json.dumps(aggregate, default=str),
        "warnings_json": json.dumps(list(warnings)),
    }
    with open_analysis_for_write(sae_path_or_file) as (path, file):
        frame_to_group(file, GIFT_EVAL_GROUP, per_config, attrs=group_attrs)
    return path


def load_gift_eval_results(sae_path_or_file: str | Path) -> tuple[pd.DataFrame, dict]:
    """Load ``/gift_eval`` back as ``(per_config_frame, aggregate_dict)``."""
    hint = "run 'zeitgeist features analyze --with-gift-eval'"
    with _open_group(sae_path_or_file, GIFT_EVAL_GROUP, hint) as group:
        frame = group_to_frame(group)
        aggregate = json.loads(group.attrs.get("aggregate_json", "{}"))
    return frame, aggregate


def save_positional_results(
    sae_path_or_file: str | Path,
    *,
    feature_ids: np.ndarray,
    profiles: np.ndarray,
    columns: Mapping[str, np.ndarray],
    attrs: Mapping[str, object] | None = None,
) -> Path:
    """Write the ``/positional`` group (profiles) and upsert the positional scalar columns."""
    with open_analysis_for_write(sae_path_or_file) as (path, file):
        write_group(
            file,
            "positional",
            {
                "feature_ids": np.asarray(feature_ids, dtype=np.int64),
                "profiles": np.asarray(profiles, dtype=np.float64),
            },
            attrs=dict(attrs) if attrs else None,
        )
    upsert_properties_columns(path, columns)
    return path


def save_known_concepts(
    sae_path_or_file: str | Path,
    *,
    feature_ids: np.ndarray,
    fingerprint: np.ndarray,
    concept: Sequence[str],
    concept_auc: np.ndarray,
    concept_average_precision: np.ndarray,
    localization_auc: np.ndarray,
    fixed_example_ids: np.ndarray,
    negative_example_ids: np.ndarray,
    fixed_example_activation: np.ndarray,
    attrs: Mapping[str, object],
) -> Path:
    """Write the ``/known_concepts`` group: each latent's response to the labelled concept corpus.

    Three row semantics live side by side, as in ``/gift_eval``: the per-latent arrays are
    length ``d_sae`` (row *i* = latent *i*, dead latents included), the per-concept example
    tables are ``[concept_count, k]``, and ``fixed_example_activation`` has one row per *live*
    latent, aligned to ``feature_ids``. The bulky example tracks are Zstd-compressed and
    chunked so that reading one latent's tracks costs one chunk.
    """
    fingerprint = np.asarray(fingerprint, dtype=np.float32)
    fixed_example_activation = np.asarray(fixed_example_activation, dtype=np.float32)
    datasets: dict[str, np.ndarray] = {
        "feature_ids": np.asarray(feature_ids, dtype=np.int64),
        "fingerprint": fingerprint,
        "concept": np.asarray(list(concept), dtype=object),
        "concept_auc": np.asarray(concept_auc, dtype=np.float32),
        "concept_average_precision": np.asarray(concept_average_precision, dtype=np.float32),
        "localization_auc": np.asarray(localization_auc, dtype=np.float32),
        "fixed_example_ids": np.asarray(fixed_example_ids, dtype=np.int64),
        "negative_example_ids": np.asarray(negative_example_ids, dtype=np.int64),
        "fixed_example_activation": fixed_example_activation,
    }
    # One chunk holds whole rows only, so reading one latent never decompresses a neighbour's
    # half-row. A latent with no live rows at all (an SAE nothing fired on) gets neither.
    track_rows, *track_shape = fixed_example_activation.shape
    compressed = ["fingerprint"]
    chunks = {"fingerprint": (rows_per_chunk(fingerprint.shape[1] * 4, fingerprint.shape[0]), fingerprint.shape[1])}
    if track_rows:
        compressed.append("fixed_example_activation")
        chunks["fixed_example_activation"] = (
            rows_per_chunk(int(np.prod(track_shape)) * 4, track_rows),
            *track_shape,
        )

    with open_analysis_for_write(sae_path_or_file) as (path, file):
        write_group(
            file,
            KNOWN_CONCEPTS_GROUP,
            datasets,
            attrs={**dict(attrs), "schema_version": SCHEMA_VERSION},
            compressed=compressed,
            chunks=chunks,
        )
    return path


def save_caption_usage(
    sae_path_or_file: str | Path,
    usage_by_model: Mapping[str, Mapping[str, object]],
    *,
    config: Mapping[str, object] | None = None,
) -> Path:
    """Record what the LLM captioning pass billed, into the ``/captions`` group's attrs.

    ``usage_by_model`` is keyed by ``"<model> (<effort>)"``; each value carries the token
    counts and the dollar estimate for that model. It lives here rather than in ``/timings``
    because ``features analyze`` rewrites each stage's timing record (and its ``extra``) once
    the stage returns, which would clobber it.

    ``config`` (optional) is this run's own captioning parameters -- ``model``, ``effort``,
    ``max_clusters``, and the ``/patch_clusters`` clustering marker it captioned against --
    written as plain attrs alongside the usage record, so a reader (the report's Run
    configuration section) can show the exact settings a run used without re-deriving them.
    """
    with open_analysis_for_write(sae_path_or_file) as (path, file):
        group = file.require_group("captions")
        group.attrs["usage_json"] = json.dumps(dict(usage_by_model), default=str)
        if config:
            group.attrs.update(config)
    return path


def read_caption_usage(sae_path_or_file: str | Path) -> dict[str, dict]:
    """Read back :func:`save_caption_usage` (empty when the captioning stage never ran)."""
    raw = read_group_attrs(sae_path_or_file, "captions").get("usage_json")
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}


def _decode_attr(value: object) -> object:
    """Turn an HDF5 attr into a plain Python scalar/list (bytes → str, numpy → native)."""
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_decode_attr(v) for v in value.tolist()]
    return value


def _decoded_attrs(node: h5py.HLObject) -> dict[str, object]:
    """All of a file's or group's attrs as plain Python values (see :func:`_decode_attr`)."""
    return {key: _decode_attr(value) for key, value in node.attrs.items()}


def record_stage_timing(
    sae_path_or_file: str | Path,
    stage: str,
    seconds: float,
    *,
    extra: Mapping[str, object] | None = None,
) -> Path:
    """Record how long one pipeline ``stage`` took, into the ``/timings`` group.

    Each stage is one attr on the group (``stage`` → JSON ``{"seconds", "at", "extra"}``),
    so re-running a stage overwrites its own entry and leaves the others untouched. This is
    what the report reads to estimate "how much each section needed to be computed".
    """
    record = {"seconds": float(seconds), "at": utc_now_iso(), "extra": dict(extra) if extra else {}}
    with open_analysis_for_write(sae_path_or_file) as (path, file):
        file.require_group(TIMINGS_GROUP).attrs[stage] = json.dumps(record, default=str)
    return path


def read_timings(sae_path_or_file: str | Path) -> dict[str, dict]:
    """Read the ``/timings`` group as ``{stage: {"seconds", "at", "extra"}}`` (empty if absent)."""
    return {stage: json.loads(raw) for stage, raw in read_group_attrs(sae_path_or_file, TIMINGS_GROUP).items()}


def read_root_provenance(sae_path_or_file: str | Path) -> dict:
    """Read the shared root provenance attrs (sae_path, hdf5_path, activation_key, …)."""
    with open_analysis_for_read(sae_path_or_file) as (_, file):
        return _decoded_attrs(file)


def mismatched_attrs(
    stored: Mapping[str, object],
    requested: Mapping[str, object],
    *,
    skip: Collection[str] = (),
    accept_absent: Collection[str] = (),
) -> list[str]:
    """Which of ``requested`` the stored attrs disagree with, worded for a staleness log line.

    Every stage guards its stored group the same way -- compare what was recorded against what
    this run asked for, and rebuild when they differ -- so the comparison and its wording live
    here once. A knob in ``skip`` is left to the caller, for the cases where inequality is not
    the test (``measure-geometricity``'s ``n_features``, where a wider run subsumes a narrower).
    A knob in ``accept_absent`` matches when the group never recorded it at all -- the transition
    grace for a group written before that knob existed, which :func:`stamp_group_attrs` then
    records so the strict check applies from the next run on; stored with another value, it is
    still a mismatch.
    """
    return [
        f"{key}: stored {stored.get(key)!r} != requested {value!r}"
        for key, value in requested.items()
        if key not in skip and not (key in accept_absent and key not in stored) and stored.get(key) != value
    ]


def stamp_group_attrs(sae_path_or_file: str | Path, group: str, attrs: Mapping[str, object]) -> None:
    """Add ``attrs`` to an existing ``group`` in place -- attrs only, its datasets untouched.

    The other half of :func:`mismatched_attrs`' ``accept_absent``: a group accepted as current
    despite predating some knobs is stamped with the values it was just taken to have been built
    under. No-op when ``attrs`` is empty.
    """
    if not attrs:
        return
    path = resolve_analysis_path(sae_path_or_file)
    with h5py.File(path, "r+") as file:
        file[group].attrs.update(attrs)
    logger.info("/%s in %s predates %s; accepted as current and stamped.", group, path, ", ".join(sorted(attrs)))


def read_group_attrs(sae_path_or_file: str | Path, group: str) -> dict:
    """Read one group's attrs as plain Python values (empty dict if the file or group is absent)."""
    return read_root_and_group_attrs(sae_path_or_file, (group,))[1][group]


def stale_group_reasons(
    sae_path_or_file: str | Path,
    group: str,
    requested: Mapping[str, object],
    *,
    skip: Collection[str] = (),
    accept_absent: Collection[str] = (),
) -> list[str]:
    """Why ``group``'s stored attrs cannot answer ``requested`` -- empty means they can.

    :func:`mismatched_attrs` against the group's attrs, read fresh off the file; an absent group
    (or one with no attrs) is its own reason, ``no /<group>``, rather than one line per knob.
    """
    stored = read_group_attrs(sae_path_or_file, group)
    if not stored:
        return [f"no /{group}"]
    return mismatched_attrs(stored, requested, skip=skip, accept_absent=accept_absent)


def read_root_and_group_attrs(sae_path_or_file: str | Path, groups: Sequence[str]) -> tuple[dict, dict[str, dict]]:
    """Read the file's root attrs and several groups' attrs in a single open.

    :func:`read_root_provenance` and :func:`read_group_attrs` each open the file on their own; a
    check that needs root provenance plus more than one group's attrs in the same pass (the
    build-index staleness guard, which needs ``sae_weights_sha256``/``hdf5_path`` from the root
    alongside the scan-sizing attrs on two different groups) uses this instead so it costs one
    open, not three. Missing file or group reads back as ``{}``, same as the single-group helpers.
    """
    path = resolve_analysis_path(sae_path_or_file)
    if not path.exists():
        return {}, {group: {} for group in groups}
    with h5py.File(path, "r") as file:
        root = _decoded_attrs(file)
        per_group = {group: (_decoded_attrs(file[group]) if group in file else {}) for group in groups}
    return root, per_group


def load_positional_profiles(sae_path_or_file: str | Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Load ``/positional`` as ``(feature_ids, profiles, n_bins)`` for the report heatmap."""
    with _open_group(sae_path_or_file, "positional") as group:
        feature_ids = group["feature_ids"][:]
        profiles = group["profiles"][:]
        n_bins = int(group.attrs.get("n_bins", profiles.shape[1] if profiles.ndim == 2 else 0))
    return feature_ids, profiles, n_bins


def load_locality_scores(sae_path_or_file: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load ``/locality`` as ``(feature_ids, scope, scores, scope_labels)``."""
    with _open_group(sae_path_or_file, "locality") as group:
        feature_ids = group["feature_ids"][:]
        scope = group["scope"][:]
        scores = group["scores"][:]
        scope_labels = json.loads(group.attrs.get("scope_labels", "[]"))
    return feature_ids, scope, scores, list(scope_labels)


def save_patch_clusters(
    sae_path_or_file: str | Path,
    *,
    feature_ids: np.ndarray,
    cluster: Sequence[str],
    rank: np.ndarray,
    n_patches: np.ndarray,
    fraction: np.ndarray,
    spread: np.ndarray,
    medoids: np.ndarray,
    envelope_lo: np.ndarray | None = None,
    envelope_hi: np.ndarray | None = None,
    attrs: Mapping[str, object],
) -> Path:
    """Write the ``/patch_clusters`` group: one row per (feature_id, cluster), long/tidy layout.

    Rows should already be sorted by ``(feature_id, rank)``. A feature the geometricity stage
    did not cluster (dead, or too few patches) contributes zero rows here — its status lives
    in ``/properties/geometricity_status``, not duplicated in this group. ``caption`` and
    ``caption_group`` are created empty (``""``); the captioning stage fills them in later via
    :func:`upsert_patch_cluster_columns`. ``envelope_lo``/``envelope_hi`` are optional — pass
    both or neither; when omitted the group is written without them.
    """
    n = int(np.asarray(feature_ids).shape[0])
    datasets: dict[str, np.ndarray] = {
        "feature_ids": np.asarray(feature_ids, dtype=np.int64),
        "cluster": np.asarray(list(cluster)),
        "rank": np.asarray(rank, dtype=np.int16),
        "n_patches": np.asarray(n_patches, dtype=np.int32),
        "fraction": np.asarray(fraction, dtype=np.float32),
        "spread": np.asarray(spread, dtype=np.float32),
        "medoids": np.asarray(medoids, dtype=np.float32),
        "caption": np.full(n, "", dtype=object),
        "caption_group": np.full(n, "", dtype=object),
    }
    if envelope_lo is not None:
        datasets["envelope_lo"] = np.asarray(envelope_lo, dtype=np.float32)
    if envelope_hi is not None:
        datasets["envelope_hi"] = np.asarray(envelope_hi, dtype=np.float32)

    with open_analysis_for_write(sae_path_or_file) as (path, file):
        write_group(file, PATCH_CLUSTERS_GROUP, datasets, attrs={**dict(attrs), "schema_version": SCHEMA_VERSION})
    return path


def upsert_patch_cluster_columns(sae_path_or_file: str | Path, columns: Mapping[str, np.ndarray]) -> Path:
    """Write/replace row-aligned datasets inside an existing ``/patch_clusters`` group.

    The ``/properties`` idiom one level down: a later stage (captioning) adds its own column
    to an earlier stage's table instead of writing a parallel file. Every column must be
    length ``n_rows`` (the group's existing row count); refuses to *create* the group — run the
    geometricity stage (``zeitgeist features measure-geometricity``, which calls
    :func:`save_patch_clusters`) first.
    """
    if not columns:
        raise ValueError("upsert_patch_cluster_columns called with no columns")
    path = resolve_analysis_path(sae_path_or_file)
    if not group_exists(path, PATCH_CLUSTERS_GROUP):
        raise FileNotFoundError(
            f"No /{PATCH_CLUSTERS_GROUP} group in {path}; run 'zeitgeist features measure-geometricity' first."
        )
    with open_analysis_for_write(path) as (_, file):
        group = file[PATCH_CLUSTERS_GROUP]
        n_rows = int(group["feature_ids"].shape[0])
        for name, value in columns.items():
            arr = np.asarray(value)
            if arr.shape[0] != n_rows:
                raise ValueError(
                    f"/{PATCH_CLUSTERS_GROUP} has {n_rows} rows, refusing to write column {name!r} "
                    f"of length {arr.shape[0]}"
                )
            if name in group:
                del group[name]
            _create_dataset(group, name, arr)
    return path


def load_patch_clusters(sae_path_or_file: str | Path) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict]:
    """Load ``/patch_clusters`` as ``(table, shapes, attrs)``.

    ``table`` holds the 1-D columns; ``shapes`` maps whichever of ``"medoids"``,
    ``"envelope_lo"``, ``"envelope_hi"`` are present to ``(n_rows, patch_size)`` arrays
    row-aligned to ``table`` (2-D data does not belong in a DataFrame column); ``attrs``
    carries the clustering parameters.
    """
    with _open_group(sae_path_or_file, PATCH_CLUSTERS_GROUP) as group:
        shape_keys = [key for key in PATCH_CLUSTER_SHAPES if key in group]
        table = group_to_frame(group, skip=shape_keys)
        shapes = {key: group[key][:] for key in shape_keys}
        attrs = _decoded_attrs(group)
    return table, shapes, attrs


def save_input_max_patches(
    sae_path_or_file: str | Path,
    *,
    feature_ids: np.ndarray,
    seeds: np.ndarray,
    token_ids: np.ndarray,
    patches: np.ndarray,
    best_objective: np.ndarray,
    attrs: Mapping[str, object],
) -> Path:
    """Write the ``/input_max`` group: one row per (feature_id, seed) activation-maximization run."""
    datasets = {
        "feature_ids": np.asarray(feature_ids, dtype=np.int64),
        "seeds": np.asarray(seeds, dtype=np.int32),
        "token_ids": np.asarray(token_ids, dtype=np.int16),
        "best_objective": np.asarray(best_objective, dtype=np.float32),
        "patches": np.asarray(patches, dtype=np.float32),
    }
    with open_analysis_for_write(sae_path_or_file) as (path, file):
        write_group(file, INPUT_MAX_GROUP, datasets, attrs={**dict(attrs), "schema_version": SCHEMA_VERSION})
    return path


def load_input_max_patches(sae_path_or_file: str | Path) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Load ``/input_max`` as ``(table, patches, attrs)`` — ``patches`` is ``(n_rows, patch_size)``,
    row-aligned to ``table``.
    """
    with _open_group(sae_path_or_file, INPUT_MAX_GROUP) as group:
        table = group_to_frame(group, skip=("patches",))
        patches = group["patches"][:]
        attrs = _decoded_attrs(group)
    return table, patches, attrs


def load_locality_example_counts(sae_path_or_file: str | Path) -> np.ndarray | None:
    """Load ``/locality/example_counts`` (per-feature indexed-example counts used).

    Returns ``None`` for files written before this dataset existed, so a caller can fall
    back gracefully instead of failing on older analysis files.
    """
    with _open_group(sae_path_or_file, "locality") as group:
        if "example_counts" not in group:
            return None
        return group["example_counts"][:]
