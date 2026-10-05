"""Repo-relative path helpers, shared across the library, CLI, and notebooks."""

import functools
import re
import subprocess
from pathlib import Path

_BLOCK_SUFFIX = re.compile(r"((?:encoder_)?block_(?:\d+|input))$")

_GIT_TIMEOUT_SECONDS = 5.0

#: Activation-key suffix of the residual stream *entering* the first block -- the embedded input,
#: before any block has touched it. ``<prefix>_input`` is layer 0; ``<prefix>_<n>`` is layer n+1.
INPUT_BLOCK_SUFFIX = "input"


def layer_of_block_key(key: str) -> int:
    """The 1-based layer number of an activation key: ``encoder_block_2`` → 3, ``block_input`` → 0.

    This is the single place the block-index ↔ layer-number convention lives. Checkpoint
    directories and activation keys keep the 0-based block index (``..._layer2`` is block 2);
    every comparison output and figure reports the 1-based layer, so the input to block 0 is
    layer 0 and block ``n`` is layer ``n + 1``.
    """
    suffix = key.rsplit("_", 1)[-1]
    if suffix == INPUT_BLOCK_SUFFIX:
        return 0
    if not suffix.isdigit():
        raise ValueError(f"Not an activation key: {key!r} (expected '<prefix>_<n>' or '<prefix>_input').")
    return int(suffix) + 1


def block_key_of_layer(prefix: str, layer: int) -> str:
    """Inverse of :func:`layer_of_block_key`: ``("encoder_block", 3)`` → ``encoder_block_2``, layer 0 → ``..._input``."""
    if layer < 0:
        raise ValueError(f"Layer numbers start at 0 (the model input); got {layer}.")
    return f"{prefix}_{INPUT_BLOCK_SUFFIX}" if layer == 0 else f"{prefix}_{layer - 1}"


#: Every corpus name carries this prefix; it says nothing that distinguishes one from another.
#: Shared by :func:`corpus_path`/:func:`probing_data_of_corpus` and the training-data label in
#: :mod:`zeitgeist.data.sources`, so a corpus filename and a checkpoint's ``training_data``
#: metadata strip the same prefix.
CORPUS_PREFIX = "training_corpus_"

#: The new baseline training/probing data mix: kernel-synth plus the 5k GIFT-Eval pretrain
#: subset, no tsmixup. Used as the default corpus both to train an SAE on and to build its
#: feature index/probe against, absent an explicit override.
DEFAULT_TRAINING_MIX = "kernel_synth_1m+gifteval_pretrain_subset_5k"

#: The one seed every stage defaults to (training, build-index sampling, the GIFT-Eval pretrain
#: subset, locality): a single number so "same seed" means the same thing across the pipeline.
DEFAULT_SEED = 42


def repo_root(start: Path | None = None) -> Path:
    """Return the repository root by walking up from ``start`` (default: cwd).

    The root is the first ancestor that contains both ``pyproject.toml`` and a
    ``zeitgeist/`` package directory. This is cwd-independent, so notebooks and
    scripts work regardless of which directory they were launched from.
    """
    start = (start or Path.cwd()).resolve()
    for path in (start, *start.parents):
        if (path / "pyproject.toml").exists() and (path / "zeitgeist").is_dir():
            return path
    raise RuntimeError(f"Could not find repo root from {start}")


REPO_ROOT = repo_root(Path(__file__))

#: Where ``gen-kernel-synth`` writes and where ``feature-intervention``/``gift_eval.forecasting``
#: read KernelSynth series from -- spelled once.
KERNEL_SYNTH_DIR = REPO_ROOT / "data" / "kernel_synth"


#: The shared checkout whose `checkpoints/` and `data/` every long-running producer works on.
#: Deliberately not :data:`REPO_ROOT`: that resolves from ``__file__``, so inside a worktree it
#: points at the worktree's own directory, which holds neither. The status board is the one file
#: every producer -- and every human -- reads, regardless of which checkout or worktree wrote to
#: it, and the unattended scripts must find the same corpora and checkpoints from anywhere, so the
#: path has to be the same absolute location for all of them.
SHARED_CHECKOUT = Path("/workspaces/zeitgeist")

#: Where a repo-relative stored path may live, in lookup order: this checkout, then the shared one
#: (a worktree's code reading the shared checkout's ``data/``/``checkpoints/``).
_PATH_ROOTS = tuple(dict.fromkeys((REPO_ROOT, SHARED_CHECKOUT)))


def to_repo_relative(path: str | Path) -> str:
    """POSIX path relative to the repo root, for storing in published checkpoint metadata.

    Relative to this checkout, else to :data:`SHARED_CHECKOUT` (a worktree writing about the
    shared ``data/``). Falls back to the absolute POSIX path when ``path`` lies outside both
    (e.g. a checkpoint saved to ``/tmp`` during a smoke test), since there's nothing safe to make
    it relative to. :func:`resolve_repo_path` is the inverse.
    """
    resolved = Path(path).resolve()
    for root in _PATH_ROOTS:
        try:
            return resolved.relative_to(root).as_posix()
        except ValueError:
            continue
    return resolved.as_posix()


def resolve_repo_path(stored: str | Path) -> Path:
    """The file a path stored by :func:`to_repo_relative` names, on this machine.

    A relative path is looked up under this checkout, then :data:`SHARED_CHECKOUT`, and names
    this checkout's copy when neither has it (so the caller's "missing" message shows where it
    looked). An absolute path is returned as is -- except one under :data:`SHARED_CHECKOUT` that
    does not exist here, which is rebased onto this checkout.
    """
    path = Path(stored)
    if path.is_absolute():
        if path.exists():
            return path
        # legacy: retire after every feature_analysis.h5 stores repo-relative paths (a bare
        # `features analyze` re-run restamps one). Files written before that spelled the shared
        # checkout's absolute paths, which a published copy elsewhere must still resolve.
        try:
            path = path.relative_to(SHARED_CHECKOUT)
        except ValueError:
            return path
    for root in _PATH_ROOTS:
        if (root / path).exists():
            return root / path
    return REPO_ROOT / path


def corpus_path(output_dir: str | Path, dataset: str, block: str) -> Path:
    """The activation-corpus filename convention: ``<dataset>_<block>.hdf5`` under ``output_dir``.

    ``dataset`` is an HF dataset config name (e.g. ``training_corpus_kernel_synth_1m``) and
    ``block`` an activation key (e.g. ``encoder_block_2``). This is the one place the
    convention is spelled out; :func:`block_of_corpus` recovers the block half from a path
    built by it.
    """
    return Path(output_dir) / f"{dataset}_{block}.hdf5"


def default_activation_corpus_path(model_id: str, activation_key: str) -> Path:
    """The ``DEFAULT_TRAINING_MIX`` corpus of a model + block: what training and probing default to."""
    # Deferred: the registry imports torch, which command listing must not pull in.
    from zeitgeist.models.registry import slug_for

    return corpus_path(REPO_ROOT / "data" / slug_for(model_id), CORPUS_PREFIX + DEFAULT_TRAINING_MIX, activation_key)


def block_of_corpus(path: str | Path) -> str:
    """Recover the ``block_<n>``/``encoder_block_<n>`` block name from a corpus path built by :func:`corpus_path`."""
    stem = Path(path).stem
    match = _BLOCK_SUFFIX.search(stem)
    if match is None:
        raise ValueError(f"No block name in corpus path stem {stem!r} (expected a trailing 'block_<n>').")
    return match.group(1)


def probing_data_of_corpus(path: str | Path) -> str:
    """Recover the ``+``-joined probing-data label from a corpus path built by :func:`corpus_path`.

    Corpora dumped before ``probing_data`` was stamped into their root attrs (see
    :func:`zeitgeist.io.feature_analysis.set_root_provenance`) carry the label only in their
    filename; this is the fallback a reader falls back to for those. Only a fallback -- a corpus
    with a stamped ``probing_data`` attr is the source of truth and this is never consulted for it.
    """
    stem = Path(path).stem
    match = _BLOCK_SUFFIX.search(stem)
    if match is None:
        raise ValueError(f"No block name in corpus path stem {stem!r} (expected a trailing 'block_<n>').")
    return stem[: match.start()].rstrip("_").removeprefix(CORPUS_PREFIX)


@functools.lru_cache
def git_revision(root: Path | None = None) -> str | None:
    """Short git HEAD revision for ``root`` (default: this file's repo), or ``None``.

    ``+dirty`` is appended when the working tree has uncommitted changes. Returns ``None`` —
    never raises — when git is not installed, ``root`` is not a git repository, or the calls
    otherwise fail; a subprocess is never allowed to hang (bounded by a timeout). Since
    ``REPO_ROOT`` resolves from ``__file__``, the default correctly reports the *calling
    worktree's* HEAD, not the main checkout's, when this runs from inside a worktree.
    """
    root = root or REPO_ROOT
    try:
        revision = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
        if revision.returncode != 0 or not revision.stdout.strip():
            return None
        result = revision.stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
        if status.returncode == 0 and status.stdout.strip():
            result += "+dirty"
        return result
    except (OSError, subprocess.SubprocessError):
        return None


def resolve_sae_path(sae_path: str | Path, repo_root: Path = REPO_ROOT) -> Path:
    """An SAE checkpoint directory as an absolute path, or ``FileNotFoundError``.

    Relative paths resolve against the repo root rather than the cwd, so a command run from a
    notebook or a subdirectory reaches the same checkpoint as one run from the repo root. Every
    command that takes ``--sae-path`` goes through this, so the "no such checkpoint" message is
    worded once.
    """
    resolved = Path(sae_path)
    if not resolved.is_absolute():
        resolved = (repo_root / resolved).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"SAE path does not exist: {resolved}")
    return resolved
