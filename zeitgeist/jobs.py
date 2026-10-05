"""Helpers for parallel jobs: core/thread caps and atomic file writes."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

# --- Cores and threads ----------------------------------------------------------------------

# Never default to more than this share of the cores, and say so loudly when someone asks for
# more: a full-core default would starve everything else on the machine.
MAX_CORE_FRACTION = 0.5

# Per-worker thread caps, exported into the environment the workers are spawned with. Measured
# on the geometricity workload the cap changes nothing (8 workers: 43.1 s unpinned vs 44.3 s
# pinned), and that is the point — the DTW hot loop (`tslearn.metrics.cdist_dtw` at its default
# `n_jobs=None`) is a plain Python loop over a non-parallel numba kernel, so it never wanted
# threads. Pinning is what makes that a guarantee rather than a property of today's tslearn:
# OpenBLAS and numba both size their pools from the *machine's* core count, so without it a
# future thread-using kernel would silently turn `--workers` into `--workers` x (core count)
# threads.
THREAD_LIMIT_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def default_workers() -> int:
    """Half the machine's cores (at least one) — see :data:`MAX_CORE_FRACTION`."""
    return max(1, int((os.cpu_count() or 1) * MAX_CORE_FRACTION))


@contextmanager
def thread_limited_environment(threads_per_worker: int) -> Iterator[None]:
    """Cap OpenMP/BLAS/numba pools in everything spawned inside the block.

    Set in the parent because the libraries read these at load time, which for a spawned child
    happens while it imports this module — before any code of ours could run there. Restored
    on the way out so a caller running several stages in one process (``features analyze``) is
    not left with a globally throttled environment.
    """
    previous = {name: os.environ.get(name) for name in THREAD_LIMIT_VARS}
    os.environ.update({name: str(threads_per_worker) for name in THREAD_LIMIT_VARS})
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _atomic_replace(path: Path, write_tmp: Callable[[Path], object]) -> None:
    """Fill a temp file next to ``path`` with ``write_tmp`` and ``os.replace`` it into place.

    ``Path.write_text`` truncates in place, so a kill mid-write leaves a half-written file behind.
    Writing to a temp file in the same directory and swapping it in with ``os.replace`` (atomic on
    the same filesystem) means a reader always sees either the old version or the complete new
    one. The temp name carries the pid so two writers of the same path never share one.
    """
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    write_tmp(tmp)
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` such that a reader never observes a truncated file."""
    _atomic_replace(path, lambda tmp: tmp.write_text(text))


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """:func:`atomic_write_text` for bytes -- e.g. a cache entry concurrent renders race to fill."""
    _atomic_replace(path, lambda tmp: tmp.write_bytes(data))
