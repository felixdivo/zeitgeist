"""``build_feature_index``'s staleness guard: reached only indirectly by every pipeline run.

Presence of ``/firing_index`` + ``/activation_mask`` was never sufficient on its own. A re-run
with a different scan-sizing knob (``sample_fraction``, ``seed``, ...) must rebuild -- and so must
one whose *identity* changed: an SAE retrained in place at the same path (same scan-sizing knobs,
different weights) or a swapped corpus changes every number the stored groups hold without moving
any of those knobs, so a guard that compared only the knobs silently kept serving the discarded
weights' index as current. The decision is read off whether ``build_feature_index`` reaches its
first expensive step (loading the SAE), so none of this needs a real corpus scan or a real SAE.

The companion failure -- a rescan that finds a different live set must not leave a
``/known_concepts`` whose example rows are positionally misaligned with the new
``/firing_index/feature_ids`` -- is exercised directly against ``run_known_concepts``, the
function that owns the cleanup, in ``test_features_known_concepts.py``.
"""

from dataclasses import replace
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import pytest
from conftest import ReachedTheWork, write_activation_h5, write_cfg

from zeitgeist import paths
from zeitgeist.features import known_concepts
from zeitgeist.io import build_index, read_group_attrs, resolve_analysis_path
from zeitgeist.io.checkpoints import SAE_WEIGHTS_FILENAME
from zeitgeist.io.corpus_scan import IndexScanConfig
from zeitgeist.io.feature_analysis import (
    KNOWN_CONCEPTS_GROUP,
    corpus_input_sha256,
    file_sha256,
    set_root_provenance,
)

ACTIVATION_KEY = "encoder_block_9"
SCAN = IndexScanConfig(
    target_examples=2000, batch_series=256, start_series=0, end_series=None, sample_fraction=0.1, seed=7, device="cpu"
)


def _write_corpus(path: Path) -> Path:
    """A tiny activation corpus: all the guard needs is a file that reads as one."""
    write_activation_h5(path, np.zeros((2, 3, 4), dtype=np.float32))
    return path


def _fixture(sae: Path, scan: IndexScanConfig, *, weights: bytes | None = b"weights-v1") -> Path:
    """An SAE whose analysis file already holds every group, matching both ``scan`` and identity.

    Only the attrs the guard compares are written -- the datasets themselves are irrelevant to
    it, and building them for real would mean a corpus pass. ``/known_concepts`` holds just the
    settings attrs of a tiny concept corpus next to the SAE, and every run names that corpus
    explicitly, so the guard never looks at whatever ``data/synthetic_timeseries/`` holds in the
    checkout the test runs in. Root provenance
    (``sae_weights_sha256``, ``hdf5_path``, ``activation_key``) is stamped too: the guard compares
    it as well, so a fixture that left it unstamped would read as stale no matter what it built
    the groups with.
    """
    write_cfg(sae, hook=ACTIVATION_KEY)
    if weights is not None:
        (sae / SAE_WEIGHTS_FILENAME).write_bytes(weights)
    hdf5_path = _write_corpus((sae / "corpus.hdf5").resolve())

    params = build_index.scan_parameters(scan)
    sae_weights_sha256 = file_sha256(sae / SAE_WEIGHTS_FILENAME) if weights is not None else None
    with h5py.File(resolve_analysis_path(sae), "a") as file:
        set_root_provenance(
            file,
            sae_path=sae,
            hdf5_path=hdf5_path,
            activation_key=ACTIVATION_KEY,
            sae_weights_sha256=sae_weights_sha256,
        )
        firing = file.require_group("firing_index")
        firing.attrs.update({key: params[key] for key in build_index.FIRING_PARAM_ATTRS})
        mask = file.require_group("activation_mask")
        mask.attrs.update({stored: params[key] for key, stored in build_index.MASK_PARAM_ATTRS.items()})
        concepts = file.require_group(KNOWN_CONCEPTS_GROUP)
        concepts.attrs.update(known_concepts._known_concepts_settings(_concepts_path(sae), scan.seed))
    return hdf5_path


def _concepts_path(sae: Path) -> Path:
    """A one-attr concept corpus beside the SAE: the staleness check reads only ``patch_length``
    and the file's hash."""
    path = sae / "concepts.hdf5"
    if not path.exists():
        with h5py.File(path, "w") as file:
            file.attrs["patch_length"] = 16
    return path


def _run(sae: Path, hdf5_path: Path | None, scan: IndexScanConfig) -> bool:
    """``build_feature_index`` with the first expensive step replaced by a sentinel raise."""
    with mock.patch.object(build_index, "load_sae_with_provenance", side_effect=ReachedTheWork):
        return build_index.build_feature_index(sae, scan, hdf5_path=hdf5_path, concepts_path=_concepts_path(sae))


# --- the scan knobs are part of the staleness question ------------------------------------------


def test_reuses_groups_when_knobs_weights_and_corpus_are_unchanged(tmp_sae: Path) -> None:
    """Baseline: identical knobs, identical weights, identical corpus -- a genuine no-op."""
    hdf5_path = _fixture(tmp_sae, SCAN)
    before = read_group_attrs(tmp_sae, "activation_mask")

    assert _run(tmp_sae, hdf5_path, SCAN) is False

    assert read_group_attrs(tmp_sae, "activation_mask") == before


def test_a_mixture_corpus_does_not_make_an_index_without_the_split_stale(tmp_sae: Path) -> None:
    """``/firing_by_source`` is not part of the staleness question: an index built before it existed,
    on a corpus that could now be split, stays current -- the split arrives with ``--force`` only."""
    hdf5_path = _fixture(tmp_sae, SCAN)
    with h5py.File(hdf5_path, "a") as corpus:
        corpus.create_dataset("source_id", data=np.array([0, 1], dtype=np.int8))
        corpus.attrs["probing_sources"] = '[{"dataset": "a"}, {"dataset": "b"}]'

    assert _run(tmp_sae, hdf5_path, SCAN) is False

    with h5py.File(resolve_analysis_path(tmp_sae), "r") as file:
        assert "firing_by_source" not in file


@pytest.mark.parametrize(
    "changed",
    [
        {"sample_fraction": 0.5},
        {"seed": 1},
        {"target_examples": 13},
        {"end_series": 4},
        {"start_series": 2},
    ],
    ids=lambda changed: next(iter(changed)),
)
def test_rebuilds_when_a_scan_parameter_changes(tmp_sae: Path, changed: dict[str, object]) -> None:
    """Presence of both groups is not the question -- whether they answer *this* one is."""
    hdf5_path = _fixture(tmp_sae, SCAN)

    with pytest.raises(ReachedTheWork):
        _run(tmp_sae, hdf5_path, replace(SCAN, **changed))


# --- weights and corpus identity are part of it too -------------------------------------------


def test_rebuilds_when_the_sae_weights_change(tmp_sae: Path) -> None:
    """A checkpoint retrained in place at the same path must invalidate the cached index.

    Checkpoint *paths* get overwritten; only the weights hash the guard checks would catch
    this -- none of the scan-sizing knobs move.
    """
    hdf5_path = _fixture(tmp_sae, SCAN, weights=b"weights-v1")
    (tmp_sae / SAE_WEIGHTS_FILENAME).write_bytes(b"weights-v2-completely-different")

    with pytest.raises(ReachedTheWork):
        _run(tmp_sae, hdf5_path, SCAN)


def test_rebuilds_when_the_corpus_path_changes(tmp_sae: Path) -> None:
    """A different corpus asks a different question even with identical scan-sizing knobs."""
    _fixture(tmp_sae, SCAN)
    other_hdf5_path = _write_corpus((tmp_sae / "other_corpus.hdf5").resolve())

    with pytest.raises(ReachedTheWork):
        _run(tmp_sae, other_hdf5_path, SCAN)


def test_an_unresolved_path_to_the_same_corpus_is_still_the_same_corpus(tmp_sae: Path, monkeypatch) -> None:
    """The stored corpus path is resolved, so the comparison must resolve this run's path too --
    otherwise a relative (or the derived default) path to the very same file rebuilds every time."""
    hdf5_path = _fixture(tmp_sae, SCAN)
    monkeypatch.chdir(tmp_sae)

    assert _run(tmp_sae, Path(hdf5_path.name), SCAN) is False


def test_missing_hdf5_path_derives_from_sae_provenance(
    tmp_path: Path, tmp_sae: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Absent a corpus, build-index must resolve ``data/<model slug>/...<block>.hdf5`` from the SAE's
    own provenance rather than a hardcoded Chronos-2 block-9 default."""
    monkeypatch.setattr(paths, "REPO_ROOT", tmp_path)
    write_cfg(tmp_sae, hook="block_6", model="NX-AI/TiRex-2")
    (tmp_sae / SAE_WEIGHTS_FILENAME).write_bytes(b"weights")
    derived_hdf5_path = (
        tmp_path / "data" / "tirex2" / "training_corpus_kernel_synth_1m+gifteval_pretrain_subset_5k_block_6.hdf5"
    )
    derived_hdf5_path.parent.mkdir(parents=True)
    _write_corpus(derived_hdf5_path)

    with pytest.raises(ReachedTheWork):
        _run(tmp_sae, None, SCAN)


# --- portability: relative paths, the corpus fingerprint, a missing corpus ----------------------


def _write_inputs(path: Path, values: np.ndarray) -> None:
    with h5py.File(path, "a") as file:
        if "model_input" in file:
            del file["model_input"]
        file.create_dataset("model_input", data=values)


def test_a_legacy_file_is_accepted_and_restamped_portable(tmp_sae: Path, monkeypatch) -> None:
    """A file from before paths were stored relative (absolute ``hdf5_path``, no corpus
    fingerprint) answers the same question: reused, not rescanned, and restamped in place."""
    monkeypatch.setattr(paths, "_PATH_ROOTS", (tmp_sae.resolve(),))
    hdf5_path = _fixture(tmp_sae, SCAN)
    _write_inputs(hdf5_path, np.arange(24, dtype=np.float32).reshape(4, 1, 6))
    with h5py.File(resolve_analysis_path(tmp_sae), "a") as file:
        file.attrs["hdf5_path"] = str(hdf5_path)
        file.attrs.pop("corpus_input_sha256", None)

    assert _run(tmp_sae, hdf5_path, SCAN) is False

    with h5py.File(resolve_analysis_path(tmp_sae), "r") as file:
        assert file.attrs["hdf5_path"] == "corpus.hdf5"
        assert file.attrs["corpus_input_sha256"] == corpus_input_sha256(hdf5_path)


def test_rebuilds_when_a_regenerated_corpus_holds_other_rows(tmp_sae: Path) -> None:
    """Same path, same shape, rows in another order: a different corpus, so the index is stale."""
    hdf5_path = _fixture(tmp_sae, SCAN)
    values = np.arange(24, dtype=np.float32).reshape(4, 1, 6)
    _write_inputs(hdf5_path, values)
    with h5py.File(resolve_analysis_path(tmp_sae), "a") as file:
        file.attrs["corpus_input_sha256"] = corpus_input_sha256(hdf5_path)
    assert _run(tmp_sae, hdf5_path, SCAN) is False

    _write_inputs(hdf5_path, values[::-1].copy())
    with pytest.raises(ReachedTheWork):
        _run(tmp_sae, hdf5_path, SCAN)


def test_a_missing_corpus_keeps_the_stored_index(tmp_sae: Path) -> None:
    """A published analysis file travels without its corpus: the stored index stands (so the
    report can still render), while a run that must scan says the corpus is missing."""
    hdf5_path = _fixture(tmp_sae, SCAN)
    hdf5_path.unlink()

    assert _run(tmp_sae, hdf5_path, SCAN) is False
    with pytest.raises(FileNotFoundError, match="does not exist"):
        build_index.build_feature_index(tmp_sae, SCAN, hdf5_path=hdf5_path, force=True)


@pytest.mark.parametrize(
    "bad", [{"target_examples": 0}, {"batch_series": 0}, {"sample_fraction": 0.0}, {"sample_fraction": 1.5}]
)
def test_a_scan_config_rejects_sizes_that_scan_nothing(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=next(iter(bad))):
        replace(SCAN, **bad)
