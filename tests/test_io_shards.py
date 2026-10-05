"""The resumable shard plumbing shared by ``measure-geometricity`` and ``measure-locality``.

Directory bookkeeping and part naming are plain file work and run in-process. `run_shards` spawns
real processes (importing this package pulls torch in, ~10 s per worker), so the interrupted-run
test below pays for exactly one pool: the crashed one. Its resume calls the worker function
directly -- the worker is the same code either way, and `test_features_geometricity.py`'s
`--workers 4` test covers a spawned pool that succeeds.
"""

import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from zeitgeist.io import atomic_savez
from zeitgeist.io.shards import (
    STAMP_FILENAME,
    load_part,
    next_attempt,
    part_file,
    part_paths,
    prepare_parts_dir,
    run_shards,
)

STAMP = {"steps": 3, "metric": "shift"}

#: How long a hung shard sleeps -- far longer than the crash takes to surface, so a parent that
#: waited for it instead of terminating it would fail the timing assertion below.
HANG_SECONDS = 600


@dataclass(frozen=True)
class _Shard:
    part_path: str
    items: tuple[int, ...]
    crash_after: int | None = None
    hang_after: int | None = None
    pid_path: str | None = None


def _square_worker(shard: _Shard) -> str:
    """Square each item, checkpointing after every one and resuming from its own part file.

    Top-level, like the real workers, so a spawned child can import it by name. ``crash_after``
    raises once that many items are done; ``hang_after`` instead records the process id and
    sleeps, a stand-in for a shard with hours of work left.
    """
    path = Path(shard.part_path)
    items: list[int] = []
    squares: list[int] = []
    if path.exists():
        saved = load_part(path)
        items, squares = saved["items"].tolist(), saved["squares"].tolist()
    for item in shard.items:
        if item in items:
            continue
        if shard.crash_after is not None and len(items) >= shard.crash_after:
            raise RuntimeError("simulated crash")
        if shard.hang_after is not None and len(items) >= shard.hang_after:
            Path(shard.pid_path).write_text(str(os.getpid()))
            time.sleep(HANG_SECONDS)
        items.append(item)
        squares.append(item * item)
        atomic_savez(path, items=np.array(items), squares=np.array(squares))
    return shard.part_path


def _merged(parts_path: Path) -> dict[int, int]:
    """Everything every part file holds, keyed by item -- the caller-side merge."""
    merged: dict[int, int] = {}
    for path in part_paths(parts_path):
        saved = load_part(path)
        merged.update(zip(saved["items"].tolist(), saved["squares"].tolist(), strict=True))
    return merged


def _attempt(parts_path: Path, items: list[int], n_workers: int, crash_after: int | None = None) -> list[_Shard]:
    """One attempt's shards: ``items`` split over ``n_workers``, each with a part file of this attempt."""
    attempt = next_attempt(parts_path)
    shards = [shard for shard in np.array_split(np.array(items, dtype=np.int64), n_workers) if len(shard)]
    return [
        _Shard(str(part_file(parts_path, worker_id, attempt)), tuple(int(x) for x in shard), crash_after)
        for worker_id, shard in enumerate(shards)
    ]


def test_stamp_change_or_force_discards_the_shards_but_a_matching_stamp_keeps_them(tmp_path: Path) -> None:
    parts_path = tmp_path / "a.h5.stage.parts"
    prepare_parts_dir(parts_path, STAMP)
    atomic_savez(part_file(parts_path, 0, 0), items=np.array([1]))

    prepare_parts_dir(parts_path, dict(STAMP))
    assert part_paths(parts_path) == [part_file(parts_path, 0, 0)]

    prepare_parts_dir(parts_path, {**STAMP, "steps": 4})
    assert part_paths(parts_path) == []

    atomic_savez(part_file(parts_path, 0, 0), items=np.array([1]))
    prepare_parts_dir(parts_path, {**STAMP, "steps": 4}, force=True)
    assert part_paths(parts_path) == []
    assert (parts_path / STAMP_FILENAME).exists()


def test_an_unstamped_directory_keeps_its_shards_and_writes_no_stamp(tmp_path: Path) -> None:
    parts_path = tmp_path / "nested" / "a.h5.stage.parts"
    prepare_parts_dir(parts_path)
    atomic_savez(part_file(parts_path, 1), items=np.array([1]))
    orphan = parts_path / ".worker_01.npz.tmp-4242"  # a worker terminated mid-write
    orphan.write_bytes(b"partial")

    prepare_parts_dir(parts_path)
    assert part_paths(parts_path) == [part_file(parts_path, 1)]
    assert not (parts_path / STAMP_FILENAME).exists()
    assert not orphan.exists()

    prepare_parts_dir(parts_path, force=True)
    assert part_paths(parts_path) == []


def test_part_names_and_attempts_keep_the_on_disk_layout(tmp_path: Path) -> None:
    # Half-finished runs from before the helper existed must still resume, so these names are a
    # contract, not an implementation detail.
    assert part_file(tmp_path, 3) == tmp_path / "worker_03.npz"
    assert part_file(tmp_path, 3, 12) == tmp_path / "012_worker_03.npz"

    assert next_attempt(tmp_path) == 0
    for attempt, worker_id in ((0, 0), (0, 1), (1, 0)):
        atomic_savez(part_file(tmp_path, worker_id, attempt), items=np.array([worker_id]))
    assert next_attempt(tmp_path) == 2
    assert [path.name for path in part_paths(tmp_path, attempt=1)] == ["001_worker_00.npz"]
    assert [path.name for path in part_paths(tmp_path)] == [
        "000_worker_00.npz",
        "000_worker_01.npz",
        "001_worker_00.npz",
    ]


def test_an_unnumbered_leftover_part_does_not_break_the_attempt_count(tmp_path: Path) -> None:
    """A ``worker_00.npz`` from before attempts were numbered used to crash ``int("worker")``."""
    atomic_savez(part_file(tmp_path, 0), items=np.array([0]))
    assert next_attempt(tmp_path) == 0
    atomic_savez(part_file(tmp_path, 1, 4), items=np.array([1]))
    assert next_attempt(tmp_path) == 5


def test_no_configs_is_no_work() -> None:
    assert run_shards(_square_worker, []) == []


def test_an_interrupted_run_resumes_to_the_uninterrupted_result(tmp_path: Path) -> None:
    items = list(range(12))
    parts_path = tmp_path / "a.h5.stage.parts"

    # First attempt: one spawned shard dies after two items while the other hangs after one. The
    # crash must re-raise in the parent at once -- not after the hung shard's hours of work -- and
    # take the hung shard's process down with it; what either finished before then is on disk.
    prepare_parts_dir(parts_path, STAMP)
    crashing, hanging = _attempt(parts_path, items, n_workers=2)
    pid_path = tmp_path / "hanging.pid"
    shards = [replace(crashing, crash_after=2), replace(hanging, hang_after=1, pid_path=str(pid_path))]
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_shards(_square_worker, shards)
    assert time.monotonic() - started < HANG_SECONDS / 4
    if pid_path.exists():  # else the hanging shard was terminated before it even got that far
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_path.read_text()), 0)
    finished = _merged(parts_path)
    assert {0, 1} <= finished.keys() <= {0, 1, 6}

    # Resume on a different worker count: the finished items are not redone, the rest are
    # resharded into fresh part files, and nothing is dropped or duplicated.
    prepare_parts_dir(parts_path, STAMP)
    pending = [item for item in items if item not in finished]
    assert len(pending) == len(items) - len(finished)
    for shard in _attempt(parts_path, pending, n_workers=3):
        _square_worker(shard)

    assert _merged(parts_path) == {item: item * item for item in items}
    assert sum(len(load_part(path)["items"]) for path in part_paths(parts_path)) == len(items)
    assert part_paths(parts_path, attempt=0)[0].name == "000_worker_00.npz"
    assert len(part_paths(parts_path, attempt=1)) == 3
