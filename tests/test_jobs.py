"""`zeitgeist.jobs`: the nvidia-smi reader, the single-instance lock, and the status board --
`checkpoints/status.md` is written by more than one producer, so republishing must not clobber
another producer's section.
"""

import subprocess
from pathlib import Path

import pytest

from zeitgeist import jobs


def _fake_nvidia_smi(monkeypatch: pytest.MonkeyPatch, stdout: str | None) -> None:
    """``subprocess.run`` answering like nvidia-smi with ``stdout``, or missing when ``None``."""

    def run(*args: object, **kwargs: object) -> subprocess.CompletedProcess:
        if stdout is None:
            raise FileNotFoundError("nvidia-smi")
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(jobs.subprocess, "run", run)


def test_gpu_status_without_nvidia_smi_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_nvidia_smi(monkeypatch, None)
    assert jobs.gpu_status() == []
    assert jobs.free_memory() == []


def test_gpu_status_skips_unreadable_rows_and_sorts_richest_first(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_nvidia_smi(monkeypatch, "0, 1000, 5\n1, [N/A], [N/A]\n2, 9000, 0\nnot a row\n")
    assert jobs.gpu_status() == [(2, 9000, 0), (0, 1000, 5)]
    assert jobs.free_memory() == [(2, 9000), (0, 1000)]


def test_single_instance_lock_refuses_a_second_holder(tmp_path: Path) -> None:
    lock = tmp_path / "logs" / "scheduler.lock"
    first = jobs.hold_single_instance_lock(lock)
    try:
        with pytest.raises(jobs.AlreadyRunning, match="pid"):
            jobs.hold_single_instance_lock(lock)
    finally:
        first.close()
    # Released with its holder: the next one gets it.
    jobs.hold_single_instance_lock(lock).close()


@pytest.fixture(autouse=True)
def _isolated_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test gets its own status.md/status.d, never the real checkpoints/ tree."""
    monkeypatch.setattr(jobs, "STATUS_PATH", tmp_path / "status.md")
    monkeypatch.setattr(jobs, "FRAGMENT_DIR", tmp_path / "status.d")


def test_publish_creates_the_file_and_a_fragment() -> None:
    jobs.publish("alice", "## Alice\n\nhello")

    assert "hello" in jobs.STATUS_PATH.read_text()
    assert "hello" in (jobs.FRAGMENT_DIR / "alice.md").read_text()


def test_two_producers_both_appear() -> None:
    jobs.publish("alice", "## Alice\n\nfirst")
    jobs.publish("bob", "## Bob\n\nsecond")

    document = jobs.STATUS_PATH.read_text()
    assert "first" in document
    assert "second" in document


def test_republishing_replaces_only_that_producers_section() -> None:
    jobs.publish("alice", "## Alice\n\nv1")
    jobs.publish("bob", "## Bob\n\nunchanged")
    jobs.publish("alice", "## Alice\n\nv2")

    document = jobs.STATUS_PATH.read_text()
    assert "v1" not in document
    assert "v2" in document
    assert "unchanged" in document


def test_atomic_writes_replace_the_file_whole_and_leave_no_temp(tmp_path: Path) -> None:
    target = tmp_path / "entry.bin"
    jobs.atomic_write_bytes(target, b"\x00\x01")
    jobs.atomic_write_bytes(target, b"\x02")
    assert target.read_bytes() == b"\x02"
    jobs.atomic_write_text(tmp_path / "note.md", "hello")
    assert (tmp_path / "note.md").read_text() == "hello"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["entry.bin", "note.md"]
