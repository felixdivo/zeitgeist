"""A bounded, reproducible slice of the GIFT-Eval *pretraining* corpus, for SAE training.

The pretraining corpus is distinct from the GIFT-Eval benchmark that
:mod:`zeitgeist.gift_eval.download` fetches: ~975 GB across 152 real-world datasets
(traffic, energy, web, retail, climate, health, finance), against the benchmark's 1.6 GB.
Downloading it is out of the question, so this module streams a slice instead.

``Salesforce/GiftEvalPretrain`` publishes ``save_to_disk`` Arrow directories, which
``datasets`` can neither stream nor subset. :data:`PRETRAIN_REPO_ID` is a parquet mirror of
the same corpus with an identical shard layout, and parquet streams over HTTP range requests
— so taking a bounded number of rows reads a few row groups rather than whole shards.

Two properties matter for keeping load off the Hub and the network:

* the repo file listing is fetched **once**, at the pinned :data:`PRETRAIN_REVISION`, and
  cached in :data:`MANIFEST_PATH`, so later builds resolve without re-querying the API -- and
  a fresh checkout without that cache fetches the very same listing;
* the slice itself is one consolidated parquet file, rebuilt only when the parameters that
  defined it change.

Rows in the source are ``target: (n_dim, T)`` — unlike ``autogluon/chronos_datasets``, whose
targets are 1-D. Many datasets really are multivariate (``era5_1989`` is 45-dimensional), so
each row is exploded into ``n_dim`` univariate series. Series are truncated to their last
``max_context`` points because that is all Chronos-2 ever sees.
"""

import json
import logging
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi

from zeitgeist.paths import DEFAULT_SEED, REPO_ROOT

#: Parquet mirror of ``Salesforce/GiftEvalPretrain`` (same 152 datasets, same shard layout).
PRETRAIN_REPO_ID = "theforecastingcompany/GiftEvalPretrain"
#: The commit every subset was streamed from. Pinned in code, not just in the gitignored manifest
#: cache: the shard selection and row order follow from the listing, and a corpus's rows are
#: addressed by position, so a later push of the repo would reproduce a different corpus.
PRETRAIN_REVISION = "a48e0a0021b5d9624ea2e6cfb8ff11fec53fa6c7"

SUBSET_DIR = REPO_ROOT / "data" / "gift_eval"
MANIFEST_PATH = SUBSET_DIR / "pretrain_manifest.json"
DEFAULT_SUBSET_PATH = SUBSET_DIR / "pretrain_subset_2k.parquet"
#: A second, independently-cached slice at a higher per-dataset cap -- see :data:`PRETRAIN_VARIANTS`.
FIVE_K_SUBSET_PATH = SUBSET_DIR / "pretrain_subset_5k.parquet"

#: Chronos-2 truncates its input to ``context_length`` (8192) points, so storing more is waste.
DEFAULT_MAX_CONTEXT = 8192

#: Per-dataset ceiling on flattened series. Two jobs: it stops the handful of giants (era5,
#: cmip6, buildings_900k) from dominating the corpus, and it sets the corpus's overall scale.
#: That scale is what makes a source ``weight`` mean something -- sampling is proportional to
#: weight x token volume, so an unbounded slice here would reach ~1.5B tokens and swamp the
#: 64M/640M-token synthetic sources no matter what weight it carried. At 2,000 the slice lands
#: in the same order of magnitude as KernelSynth, and weight 1.0 buys it a modest share.
DEFAULT_MAX_SERIES_PER_DATASET = 2_000

DEFAULT_FRACTION = 0.20

#: Series shorter than one patch carry no token, and an empty one would break the embedder.
MIN_SERIES_LENGTH = 16

#: Rows buffered before a parquet flush. Caps peak memory at roughly
#: ``_FLUSH_SERIES * max_context * 4`` bytes (~65 MB at the defaults).
_FLUSH_SERIES = 2000

_METADATA_KEY = b"zeitgeist_gift_pretrain"

_SCHEMA = pa.schema(
    [
        pa.field("dataset_name", pa.string()),
        pa.field("item_id", pa.string()),
        pa.field("target", pa.list_(pa.float32())),
    ]
)

logger = logging.getLogger("gift_eval.pretrain")


def load_manifest(*, path: Path = MANIFEST_PATH) -> dict[str, Any]:
    """Return the repo listing at :data:`PRETRAIN_REVISION`: ``{"sha": ..., "files": {dataset: [shard, ...]}}``.

    The Hub API is queried only when the cache is absent or was taken at another revision
    (moving the pin is a code change, and the cache follows it); every other call reads the
    local JSON.
    """
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("sha") == PRETRAIN_REVISION:
            return cached
        logger.info("Cached listing is at %s, not the pinned %s; refetching.", cached.get("sha"), PRETRAIN_REVISION)

    logger.info("Fetching %s file listing at %s from the Hub (cached afterwards)", PRETRAIN_REPO_ID, PRETRAIN_REVISION)
    info = HfApi().dataset_info(PRETRAIN_REPO_ID, revision=PRETRAIN_REVISION, files_metadata=False)
    files: dict[str, list[str]] = {}
    for sibling in info.siblings:
        name = sibling.rfilename
        if not name.endswith(".parquet") or "/" not in name:
            continue
        files.setdefault(name.split("/", 1)[0], []).append(name)

    manifest = {
        "repo_id": PRETRAIN_REPO_ID,
        "sha": info.sha,
        "files": {dataset: sorted(shards) for dataset, shards in sorted(files.items())},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))
    logger.info("Cached listing of %d datasets to %s", len(manifest["files"]), path)
    return manifest


def select_shards(
    manifest: dict[str, Any],
    *,
    fraction: float = DEFAULT_FRACTION,
    seed: int = DEFAULT_SEED,
) -> dict[str, list[str]]:
    """Pick a seeded ``fraction`` of each dataset's shards, at least one per dataset.

    Sampling rather than taking the first shards matters: era5 and cmip6 shards are
    spatially contiguous, so the leading shards of those datasets are a biased slice of the
    globe. The draw is seeded per dataset, so the same ``(fraction, seed)`` always yields the
    same slice and a rebuild never re-downloads different bytes.
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    selected: dict[str, list[str]] = {}
    for dataset, shards in sorted(manifest["files"].items()):
        take = max(1, round(len(shards) * fraction))
        rng = np.random.default_rng([seed, *map(ord, dataset[:8])])
        picked = rng.choice(len(shards), size=min(take, len(shards)), replace=False)
        selected[dataset] = [shards[i] for i in sorted(picked.tolist())]
    return selected


def _flatten(target: Any, max_context: int) -> list[np.ndarray]:
    """Explode one ``(n_dim, T)`` row into univariate float32 series, newest ``max_context``."""
    arr = np.asarray(target, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        return []
    return [row[-max_context:] for row in arr if np.isfinite(row).sum() >= MIN_SERIES_LENGTH]


def _flush(
    writer: pq.ParquetWriter,
    schema: pa.Schema,
    dataset: str,
    rows: list[tuple[str, np.ndarray]],
) -> None:
    """Write buffered series for one dataset and clear the buffer."""
    if not rows:
        return
    writer.write_table(
        pa.Table.from_pydict(
            {
                "dataset_name": [dataset] * len(rows),
                "item_id": [item for item, _ in rows],
                "target": pa.array([series for _, series in rows], type=pa.list_(pa.float32())),
            },
            schema=schema,
        )
    )
    rows.clear()


def _build_params(fraction: float, seed: int, max_series_per_dataset: int, max_context: int) -> dict[str, Any]:
    return {
        "repo_id": PRETRAIN_REPO_ID,
        "fraction": fraction,
        "seed": seed,
        "max_series_per_dataset": max_series_per_dataset,
        "max_context": max_context,
    }


def _existing_params(path: Path) -> dict[str, Any] | None:
    """Build parameters recorded in the file footer, or ``None`` if it cannot be read.

    Any failure here — missing key, truncated file from an interrupted build, a parquet
    written by an older schema — just means "rebuild", so none of them are worth raising.
    """
    try:
        metadata = pq.read_schema(path).metadata or {}
        return json.loads(metadata[_METADATA_KEY])
    except Exception:
        return None


def build_pretrain_subset(
    *,
    fraction: float = DEFAULT_FRACTION,
    seed: int = DEFAULT_SEED,
    max_series_per_dataset: int = DEFAULT_MAX_SERIES_PER_DATASET,
    max_context: int = DEFAULT_MAX_CONTEXT,
    out_path: Path = DEFAULT_SUBSET_PATH,
    manifest_path: Path = MANIFEST_PATH,
) -> Path:
    """Stream a bounded slice of every pretraining dataset into one parquet file.

    Idempotent: a file already built with the same parameters is returned untouched, so this
    is safe to call on every training start. Only the sampled shards are streamed, and only
    until each dataset's series budget is met, so the download is bounded by rows consumed
    rather than by shard size.
    """
    params = _build_params(fraction, seed, max_series_per_dataset, max_context)
    if out_path.exists() and _existing_params(out_path) == params:
        logger.info("Reusing GIFT-Eval pretrain subset at %s", out_path)
        return out_path

    manifest = load_manifest(path=manifest_path)
    selected = select_shards(manifest, fraction=fraction, seed=seed)
    revision = manifest["sha"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")

    # Stamping the parameters onto the writer's schema records them in the file footer, so the
    # next call can recognise a matching build without re-reading (or rewriting) the data.
    schema = _SCHEMA.with_metadata({_METADATA_KEY: json.dumps(params).encode()})

    total_series = 0
    writer = pq.ParquetWriter(tmp_path, schema, compression="zstd")
    try:
        for position, (dataset, shards) in enumerate(selected.items(), start=1):
            buffer: list[tuple[str, np.ndarray]] = []
            taken = 0
            stream = datasets.load_dataset(
                PRETRAIN_REPO_ID,
                data_files={"train": shards},
                split="train",
                streaming=True,
                revision=revision,
            )
            for row in stream:
                for offset, series in enumerate(_flatten(row.get("target"), max_context)):
                    buffer.append((f"{row.get('item_id', '')}#{offset}", series))
                    taken += 1
                    if taken >= max_series_per_dataset:
                        break
                if len(buffer) >= _FLUSH_SERIES:
                    _flush(writer, schema, dataset, buffer)
                if taken >= max_series_per_dataset:
                    break
            _flush(writer, schema, dataset, buffer)

            total_series += taken
            logger.info(
                "[%3d/%3d] %-34s %2d shards -> %6d series (total %d)",
                position,
                len(selected),
                dataset,
                len(shards),
                taken,
                total_series,
            )
    finally:
        writer.close()

    tmp_path.replace(out_path)

    logger.info(
        "Built GIFT-Eval pretrain subset: %d series from %d datasets -> %s (%.1f GB)",
        total_series,
        len(selected),
        out_path,
        out_path.stat().st_size / 1e9,
    )
    return out_path


def load_pretrain_subset(
    path: Path = DEFAULT_SUBSET_PATH,
    **build_kwargs: Any,
) -> datasets.Dataset:
    """Map-style dataset with a 1-D float32 ``target``, (re)building the slice unless it matches.

    Always goes through :func:`build_pretrain_subset`, whose footer check is what makes a file
    built under other parameters (fraction, seed, cap, ``max_context``) a rebuild rather than a
    silent reuse; a matching file costs one footer read.

    Map-style rather than streaming on purpose: :class:`~zeitgeist.data.streaming.StreamingActivationBuffer`
    needs ``len()``, an index permutation and fancy indexing, none of which an ``IterableDataset``
    provides — and HF streaming re-downloads every epoch instead of caching.
    """
    build_pretrain_subset(out_path=path, **build_kwargs)
    return datasets.load_dataset("parquet", data_files=str(path), split="train").with_format("numpy")


#: Named, independently-cached slices of the pretraining corpus. Each keeps its own
#: ``out_path``, so building one never touches or invalidates another's cache -- unlike calling
#: :func:`build_pretrain_subset` with a bare ``max_series_per_dataset`` override and the default
#: ``out_path``, which would silently overwrite whichever variant happened to be cached there.
#: ``gift_eval_pretrain_2k`` is the original slice (already baked into several existing
#: checkpoints' training provenance under that name); ``gifteval_pretrain_subset_5k`` reads
#: deeper into the *same* seeded shard selection (same ``fraction``/``seed``) for a materially
#: larger corpus without touching new shards -- see the module-level cap comment above
#: :data:`DEFAULT_MAX_SERIES_PER_DATASET` for why the cap exists at all.
PRETRAIN_VARIANTS: dict[str, dict[str, Any]] = {
    "gift_eval_pretrain_2k": {
        "out_path": DEFAULT_SUBSET_PATH,
        "max_series_per_dataset": DEFAULT_MAX_SERIES_PER_DATASET,
    },
    "gifteval_pretrain_subset_5k": {
        "out_path": FIVE_K_SUBSET_PATH,
        "max_series_per_dataset": 5_000,
    },
}


def load_pretrain_variant(name: str) -> datasets.Dataset:
    """Load one of :data:`PRETRAIN_VARIANTS` by name -- the ``dataset`` a gift_pretrain
    :class:`~zeitgeist.data.sources.SeriesSourceSpec` names, not a source kind."""
    if name not in PRETRAIN_VARIANTS:
        raise ValueError(f"Unknown gift_pretrain variant {name!r}; known: {sorted(PRETRAIN_VARIANTS)}")
    params = PRETRAIN_VARIANTS[name]
    return load_pretrain_subset(path=params["out_path"], max_series_per_dataset=params["max_series_per_dataset"])
