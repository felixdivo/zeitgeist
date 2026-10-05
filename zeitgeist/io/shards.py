"""Resumable sharded work: a spawn process pool whose shards checkpoint into a directory of ``.npz`` parts.

``measure-geometricity`` and ``measure-locality`` both split a long, independent-per-item scan over
worker processes that each own one part file, rewrite it atomically as they go, and leave the parent
to merge whatever the parts hold once the pool drains -- so a crash costs one checkpoint interval and
a re-run picks up from the parts on disk. This module is the plumbing they share; what a part
*contains*, how a shard resumes from its own file and how the parts merge stay with each caller.

Parts live in a ``<artifact>.<stage>.parts`` directory next to the artifact they build, named
``worker_<id>.npz`` (a fixed sharding: locality's one shard per device) or
``<attempt>_worker_<id>.npz`` (a re-sharding on every resume: geometricity, where a resumed run may
use another worker count and so must not overwrite an earlier run's shards). Workers write their part
with :func:`zeitgeist.io.atomic_savez` and never the HDF5 file: while any worker holds it open the
parent could not reopen it read-write, so all HDF5 writing happens after the pool drains.
"""

import json
import multiprocessing as mp
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

#: Where :func:`prepare_parts_dir` records the parameters the shards inside were produced under.
STAMP_FILENAME = "params.json"

# How often the parent reports aggregate progress while the pool runs. Workers stay silent --
# with dozens of them, per-feature lines are unreadable interleaved spam -- so progress is read
# off the checkpointed part files instead, at most one line per interval.
PROGRESS_INTERVAL_SECONDS = 30.0


def prepare_parts_dir(parts_path: Path, stamp: Mapping[str, object] | None = None, *, force: bool = False) -> None:
    """Make (or reset) the resume directory, discarding shards produced under other parameters.

    ``stamp`` is what the shards inside are valid for, recorded next to them as ``params.json``:
    a directory whose stamp differs is wiped, so a re-run with changed settings cannot silently
    mix the two. Leave it ``None`` when each part carries its own validity stamp instead (locality's
    do). ``force`` wipes unconditionally; only this directory, never the artifact it feeds.
    """
    stamp_path = parts_path / STAMP_FILENAME
    stale = force or (stamp is not None and stamp_path.exists() and json.loads(stamp_path.read_text()) != dict(stamp))
    if stale and parts_path.exists():
        shutil.rmtree(parts_path)
    parts_path.mkdir(parents=True, exist_ok=True)
    for orphan in parts_path.glob(".*.tmp-*"):  # a worker terminated mid-atomic_savez; never read
        orphan.unlink()
    if stamp is not None:
        stamp_path.write_text(json.dumps(dict(stamp), sort_keys=True))


def part_file(parts_path: Path, worker_id: int, attempt: int | None = None) -> Path:
    """The part file of shard ``worker_id`` -- of run ``attempt`` when re-sharding on resume."""
    prefix = "" if attempt is None else f"{attempt:03d}_"
    return parts_path / f"{prefix}worker_{worker_id:02d}.npz"


def part_paths(parts_path: Path, attempt: int | None = None) -> list[Path]:
    """Every finished-or-partial part file, oldest attempt first, or just one attempt's."""
    return sorted(parts_path.glob("*.npz" if attempt is None else f"{attempt:03d}_*.npz"))


def next_attempt(parts_path: Path) -> int:
    """Attempt number for this run's part files, so a resume cannot overwrite older ones.

    Only for directories of ``<attempt>_worker_<id>.npz`` parts. Re-running with a different
    worker count reshards the remaining work, so part *files* must not be reused; giving each run
    its own attempt number keeps every earlier part readable and duplicate-free. A part without a
    numeric prefix (``worker_00.npz``, left by a run from before attempts were numbered) holds no
    attempt number to avoid and is skipped.
    """
    prefixes = (path.name.split("_", 1)[0] for path in part_paths(parts_path))
    attempts = [int(prefix) for prefix in prefixes if prefix.isdigit()]
    return max(attempts, default=-1) + 1


def load_part(path: Path) -> dict[str, np.ndarray]:
    """Read back a part file written with :func:`zeitgeist.io.atomic_savez`, every array in memory."""
    with np.load(path) as saved:
        return dict(saved)


def run_shards[C, R](
    worker: Callable[[C], R], configs: Sequence[C], *, on_progress: Callable[[int], None] | None = None
) -> list[R]:
    """Run ``worker(config)`` for every config, each in its own spawn-context process.

    Returns the workers' results in ``configs`` order, so what the parent builds from them does not
    depend on which shard happened to finish first. ``worker`` must be a top-level importable
    function (a spawned child re-imports it by name) and ``configs`` picklable. No configs is no
    work, not an error.

    The first crashed worker re-raises here *at once*: the other shards are cancelled and their
    processes terminated rather than waited for, which could take hours. Everything any shard
    checkpointed before then stays on disk for the next run, and a shard killed mid-write loses at
    most the item in flight -- :func:`zeitgeist.io.atomic_savez` replaces a part file whole or not
    at all.

    ``on_progress(n_running)`` is called while the pool runs, at most once per
    :data:`PROGRESS_INTERVAL_SECONDS` plus once at the end, since dozens of shards can finish within
    a second of each other and one line per finish would bury the rest of the log.
    """
    if not configs:
        return []
    executor = ProcessPoolExecutor(max_workers=len(configs), mp_context=mp.get_context("spawn"))
    try:
        futures = [executor.submit(worker, config) for config in configs]
        running = set(futures)
        last_reported = 0.0
        while running:
            done, running = wait(running, timeout=PROGRESS_INTERVAL_SECONDS, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()  # re-raise a worker crash
            if on_progress is None:
                continue
            if time.monotonic() - last_reported < PROGRESS_INTERVAL_SECONDS and running:
                continue
            last_reported = time.monotonic()
            on_progress(len(running))
    except BaseException:
        _abort(executor)
        raise
    executor.shutdown(wait=True)
    return [future.result() for future in futures]


def _abort(executor: ProcessPoolExecutor) -> None:
    """Cancel every pending shard and terminate the running ones, without waiting for them to finish."""
    # Private, but the only handle on the children short of Python 3.14's terminate_workers();
    # captured first because shutdown() drops it.
    processes = list((executor._processes or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    for process in processes:
        process.terminate()
    for process in processes:
        process.join(timeout=10)
