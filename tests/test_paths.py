from pathlib import Path

import pytest

from zeitgeist import paths
from zeitgeist.paths import block_of_corpus, corpus_path, resolve_repo_path, to_repo_relative


@pytest.fixture
def two_checkouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """This checkout (a worktree, say) and the shared one, as the two roots paths resolve under."""
    repo, shared = tmp_path / "worktree", tmp_path / "shared"
    for root in (repo, shared):
        (root / "data").mkdir(parents=True)
    monkeypatch.setattr(paths, "REPO_ROOT", repo)
    monkeypatch.setattr(paths, "SHARED_CHECKOUT", shared)
    monkeypatch.setattr(paths, "_PATH_ROOTS", (repo, shared))
    return repo, shared


def test_paths_are_stored_relative_to_either_checkout(two_checkouts: tuple[Path, Path], tmp_path: Path) -> None:
    repo, shared = two_checkouts
    assert to_repo_relative(repo / "data" / "a.hdf5") == "data/a.hdf5"
    assert to_repo_relative(shared / "data" / "b.hdf5") == "data/b.hdf5"
    outside = tmp_path / "elsewhere.hdf5"
    assert to_repo_relative(outside) == outside.as_posix()


def test_a_relative_path_resolves_here_then_in_the_shared_checkout(two_checkouts: tuple[Path, Path]) -> None:
    repo, shared = two_checkouts
    (shared / "data" / "corpus.hdf5").touch()
    assert resolve_repo_path("data/corpus.hdf5") == shared / "data" / "corpus.hdf5"
    (repo / "data" / "corpus.hdf5").touch()
    assert resolve_repo_path("data/corpus.hdf5") == repo / "data" / "corpus.hdf5"
    # Missing everywhere: named under this checkout, so the caller's error says where it looked.
    assert resolve_repo_path("data/absent.hdf5") == repo / "data" / "absent.hdf5"


def test_a_legacy_absolute_shared_path_is_rebased_when_missing(
    two_checkouts: tuple[Path, Path], tmp_path: Path
) -> None:
    """Files written before paths were stored relative spell the shared checkout's absolute
    path; a published copy opened in another checkout must still find its corpus there."""
    repo, shared = two_checkouts
    (repo / "data" / "corpus.hdf5").touch()
    legacy = shared / "data" / "corpus.hdf5"  # does not exist: this is another machine
    assert resolve_repo_path(str(legacy)) == repo / "data" / "corpus.hdf5"
    present = tmp_path / "present.hdf5"
    present.touch()
    assert resolve_repo_path(str(present)) == present


def test_block_of_corpus_chronos_encoder_prefix():
    path = corpus_path("data/chronos2", "training_corpus_kernel_synth_1m", "encoder_block_9")
    assert block_of_corpus(path) == "encoder_block_9"


def test_block_of_corpus_generic_prefix():
    path = corpus_path("data/timesfm3", "training_corpus_kernel_synth_1m", "block_6")
    assert block_of_corpus(path) == "block_6"


def test_block_of_corpus_rejects_unrecognized_stem():
    with pytest.raises(ValueError, match="No block name"):
        block_of_corpus("data/chronos2/training_corpus_kernel_synth_1m.hdf5")
