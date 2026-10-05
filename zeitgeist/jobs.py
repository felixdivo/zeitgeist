"""Helpers for jobs sharing this box: core/thread caps, what the GPUs have free, and the shared
status board.

**GPUs.** The box's V100s are shared with a tenant outside this container, so "free" is the slack
that tenant leaves rather than the card's capacity. Anything that wants to place work on a GPU has
to ask nvidia-smi, and more than one scheduler here needs to.

**Status board.** More than one long-running job reports into `checkpoints/status.md`, so no
producer may write the whole thing: each gets its own **fragment** under
`checkpoints/status.d/<name>.md`, which is the authoritative copy and is never contended, and
`publish` splices that fragment into `status.md` between markers so readers see one file with every
producer's section. A producer that has been clobbered (e.g. by a filesystem hiccup between the read
and the write) simply re-splices its own section back in on its next publish; it never has to know
or restate what anyone else wrote.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

from zeitgeist.paths import SHARED_CHECKOUT

# --- Cores and threads ----------------------------------------------------------------------

# This code runs on shared machines. Never default to more than this share of the cores, and
# say so loudly when someone asks for more: a full-core default would starve everyone else.
MAX_CORE_FRACTION = 0.5

# Per-worker thread caps, exported into the environment the workers are spawned with. Measured
# on the geometricity workload the cap changes nothing (8 workers: 43.1 s unpinned vs 44.3 s pinned), and
# that is the point — the DTW hot loop (`tslearn.metrics.cdist_dtw` at its default
# `n_jobs=None`) is a plain Python loop over a non-parallel numba kernel, so it never wanted
# threads. Pinning is what makes that a guarantee rather than a property of today's tslearn:
# OpenBLAS and numba both size their pools from the *machine's* core count, so without it a
# future thread-using kernel would silently turn `--workers` into `--workers` x 96 threads.
THREAD_LIMIT_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


#: Concurrent CPU-only pipeline jobs one unattended producer may run: `scripts/pipeline_scheduler.py`'s
#: CPU lane (`build-index` on the Chronos encoders) and `scripts/rerender_reports.py`'s renders. It is
#: the job count, not a thread count -- each job also caps its own threads.
#: `build-index` does not fit in the ~2.3 GB the external GPU tenant leaves: it dies on its first GPU
#: op, before any large allocation, because a CUDA context plus cuBLAS workspaces already fill the
#: slack. On CPU it runs fine -- about an hour per checkpoint -- and costs no GPU at all, so the
#: scheduler runs it in its own lane, capped so the box stays usable for everyone else.
#: 2 was sized while 3-4 concurrent trainings were already the dominant CPU load (their own
#: data-generation workers), leaving little slack to share. All 7 plan.md trainings finished at
#: 13:17 UTC with none more queued, and load promptly fell to ~30 against a 250 ceiling with
#: only 2 index jobs running -- so 2 stopped being "the cap this box can take" and became "the cap
#: that made sense when something else was already using the box hard". The scheduler's load ceiling
#: still gates every launch regardless of this number, so raising it does not remove that
#: safety net -- it just lets the CPU lane actually use the capacity the ceiling allows.
#: Raised 6 -> 8 with the fleet mid-run (load avg 40-44 against the 576 ceiling, GPU-lane trainings
#: and the fp32 models' GPU-lane indexing both far below capacity too) once the CPU lane itself,
#: not overall box load, became the bottleneck: the architecture-sweep and steps-sweep additions
#: piled ~35 more build-index jobs onto a 6-slot queue, and chronos_bolt's index alone had already
#: waited 3+ hours behind it earlier in the same run. 8 jobs x the scheduler's 10 index threads = 80
#: threads, still comfortably under the 96 cores.
MAX_CPU_JOBS = 8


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


# --- GPUs -----------------------------------------------------------------------------------

#: An SAE training run holds roughly 3 GB, so a card is worth using well below its capacity. The
#: V100s here are shared with other tenants whose footprint varies (ask :func:`gpu_status`); this
#: is the slack below which what is left is not worth a job.
MIN_FREE_MIB = 2000

#: Inference batch size by the free memory available to it, largest first. Sizing to the
#: slack is what lets a job run on a card the tenant is already most of the way through.
BATCH_FOR_FREE = ((10000, 128), (5000, 64), (2000, 32))


def batch_size(free_mib: int) -> int:
    """The largest inference batch that fits in ``free_mib``."""
    for threshold, size in BATCH_FOR_FREE:
        if free_mib >= threshold:
            return size
    return 16


def gpu_status() -> list[tuple[int, int, int]]:
    """``(gpu index, free MiB, utilization percent)`` per card, richest first, in one nvidia-smi query.

    A card can report memory as free while still being fully compute-busy -- an external tenant's
    kernel running without much allocated memory -- so a caller placing a job should check both.
    Returns an empty list when nvidia-smi is missing or fails, and skips any row it cannot parse
    (nvidia-smi prints ``[N/A]`` for a card it cannot query), so a caller on a CPU-only box or with
    one sick card degrades to "fewer GPUs available" rather than crashing.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
    except OSError:  # nvidia-smi not installed
        return []
    rows = []
    for line in out.strip().splitlines():
        try:
            index, mib, percent = (int(part.strip()) for part in line.split(","))
        except ValueError:
            continue
        rows.append((index, mib, percent))
    return sorted(rows, key=lambda row: -row[1])


def free_memory() -> list[tuple[int, int]]:
    """``(gpu index, free MiB)``, richest first -- :func:`gpu_status` without the utilization."""
    return [(index, mib) for index, mib, _percent in gpu_status()]


def _atomic_replace(path: Path, write_tmp: Callable[[Path], object]) -> None:
    """Fill a temp file next to ``path`` with ``write_tmp`` and ``os.replace`` it into place.

    ``Path.write_text`` truncates in place, so a kill mid-write (the producers here run unattended
    for days) leaves a half-written file behind. Writing to a temp file in the same directory and
    swapping it in with ``os.replace`` (atomic on the same filesystem) means a reader always sees
    either the old version or the complete new one. The temp name carries the pid so two writers of
    the same path never share one.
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


CHECKPOINTS_ROOT = SHARED_CHECKOUT / "checkpoints"
STATUS_PATH = CHECKPOINTS_ROOT / "status.md"
FRAGMENT_DIR = CHECKPOINTS_ROOT / "status.d"


def _markers(name: str) -> tuple[str, str]:
    return f"<!-- {name}:begin -->", f"<!-- {name}:end -->"


def splice(document: str, name: str, body: str) -> str:
    """Replace ``name``'s marked section in ``document``, appending it if it is not there yet."""
    begin, end = _markers(name)
    section = f"{begin}\n{body.rstrip()}\n{end}"
    start = document.find(begin)
    stop = document.find(end)
    if start == -1 or stop == -1 or stop < start:
        return f"{document.rstrip()}\n\n{section}\n"
    return document[:start] + section + document[stop + len(end) :]


def publish(name: str, body: str) -> None:
    """Record ``name``'s section and splice it into `status.md`.

    The fragment is written first and is the copy that matters: if the splice below ever loses a
    write to a concurrent one despite the lock, the next publish restores this producer's section
    regardless.
    """
    stamped = f"{body.rstrip()}\n\n_Updated {datetime.now(UTC):%Y-%m-%d %H:%M:%S} UTC._"
    FRAGMENT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_text(FRAGMENT_DIR / f"{name}.md", stamped + "\n")

    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATUS_PATH.touch(exist_ok=True)
    # Held across the read and the write so two publishers cannot interleave. Every producer
    # publishes through here, but a writer that bypasses it (a human editing status.md by hand) or
    # a crash between the truncate and the write can still lose a section, which is why the
    # fragment above, not this file, is the source of truth.
    with STATUS_PATH.open("r+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            updated = splice(handle.read(), name, stamped)
            handle.seek(0)
            handle.write(updated)
            handle.truncate()
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class AlreadyRunning(RuntimeError):
    """Another process holds the single-instance lock a run-for-days producer asked for."""


def hold_single_instance_lock(path: Path) -> IO[str]:
    """Take an exclusive, non-blocking ``flock`` on ``path`` for as long as the returned handle lives.

    A run-for-days producer (``scripts/pipeline_scheduler.py``) keeps the handle for its whole
    lifetime, so a second copy started by mistake fails here instead of double-launching every job.
    The kernel drops the lock when the holder exits, however it exits, so a crash never leaves a
    stale lock behind. Raises :class:`AlreadyRunning` naming the holder's pid when it is taken.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.seek(0)
        holder = handle.read().strip() or "unknown"
        handle.close()
        raise AlreadyRunning(f"{path} is held by another process (pid {holder})") from None
    handle.seek(0)
    handle.truncate()
    handle.write(f"{os.getpid()}\n")
    handle.flush()
    return handle
