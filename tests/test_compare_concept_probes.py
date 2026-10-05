"""The concept-probe comparison's bookkeeping: layer numbering, the cache, and the sparse scoring.

No model or SAE runs here: ``_compute_results`` (the GPU half) is replaced by a fake that fabricates
rows, so what is tested is which rows get computed, reused, converted and rendered.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from zeitgeist.compare import concept_probes
from zeitgeist.compare.concept_probes import (
    _PROBE_METHOD,
    _SAE_METHOD,
    _best_single_features,
    _block_label,
    _nonzero_coordinates,
    _prf,
    _read_cache,
    _row,
    _sae_path,
    run_concept_probes,
)

_CONCEPTS = ("rising", "spike")


def _rows(layer: int, architectures: list[str], *, fit_probe: bool = True) -> list[dict]:
    result = {"precision": 0.5, "recall": 0.25, "f1": 0.4, "feature_id": 3}
    rows = [_row(layer, "", c, _PROBE_METHOD, result) for c in _CONCEPTS] if fit_probe else []
    return rows + [_row(layer, a, c, _SAE_METHOD, result) for a in architectures for c in _CONCEPTS]


@pytest.fixture
def computed(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Replaces the GPU half with fabricated rows; records each call's ``todo``."""
    calls: list[dict] = []

    def fake(todo, **kwargs):
        calls.append(todo)
        rows = [r for layer, (archs, probe) in todo.items() for r in _rows(layer, archs, fit_probe=probe)]
        return pd.DataFrame(rows)

    monkeypatch.setattr(concept_probes, "_compute_results", fake)
    return calls


def _run(out_dir, layers, architectures, *, force: bool = False) -> None:
    run_concept_probes(
        model="chronos2",
        data="ks1m-gift5k",
        architectures=architectures,
        layers=layers,
        concepts_path=None,
        out_dir=out_dir,
        device="cpu",
        batch_size=4,
        workers=1,
        seed=0,
        force=force,
    )


def test_layers_map_to_the_block_the_checkpoint_directory_names() -> None:
    assert _block_label(3) == "2"
    assert _block_label(1) == "0"
    assert _block_label(0) == "input"
    assert _sae_path("m", "d", "{arch}_layer{block}_4x_k4", "tsae", 3).parts[-3] == "tsae_layer2_4x_k4"


def test_an_old_cache_is_converted_to_one_based_layers_once(tmp_path) -> None:
    """Old CSVs hold the 0-based block index and no schema marker; they convert in place, not recompute."""
    csv_path = tmp_path / "concept_probing.csv"
    old = pd.DataFrame(_rows(2, ["tsae"]) + _rows(6, ["tsae"])).drop(columns="schema_version")
    old.to_csv(csv_path, index=False)

    df = _read_cache(csv_path)
    assert sorted(df["layer"].unique()) == [3, 7]
    assert (pd.read_csv(csv_path)["layer"].unique() == [3, 7]).all()  # written back
    assert (_read_cache(csv_path)["layer"].unique() == [3, 7]).all()  # and not converted twice
    assert (df.loc[df["method"] == _PROBE_METHOD, "architecture"] == "").all()


def test_a_cache_without_architectures_is_stale(tmp_path) -> None:
    csv_path = tmp_path / "concept_probing.csv"
    pd.DataFrame(_rows(3, ["tsae"])).drop(columns="architecture").to_csv(csv_path, index=False)
    assert _read_cache(csv_path) is None


def test_only_the_missing_rows_are_computed_and_only_the_requested_ones_drawn(tmp_path, computed) -> None:
    """Regression: a cached CSV was reused wholesale and its layers/architectures overrode the request."""
    _run(tmp_path, [3, 7, 11], ["tsae", "batchtopk"])
    assert computed == [
        {3: (["tsae", "batchtopk"], True), 7: (["tsae", "batchtopk"], True), 11: (["tsae", "batchtopk"], True)}
    ]

    for pdf in tmp_path.glob("*.pdf"):
        pdf.unlink()
    _run(tmp_path, [3, 7], ["tsae"])
    assert len(computed) == 1  # everything requested was cached
    assert sorted(p.name for p in tmp_path.glob("concept_metrics_layer*.pdf")) == [
        "concept_metrics_layer3.pdf",
        "concept_metrics_layer7.pdf",
    ]
    table = (tmp_path / "concept_probing_table.tex").read_text()
    assert "BatchTopK" not in table and "\n    11 &" not in table

    _run(tmp_path, [0, 7], ["tsae", "matryoshka"])
    # Layer 0 (the model input) is new; at layer 7 only the new architecture is, so no probe refit.
    assert computed[-1] == {0: (["tsae", "matryoshka"], True), 7: (["matryoshka"], False)}
    cached = pd.read_csv(tmp_path / "concept_probing.csv")
    assert sorted(cached["layer"].unique()) == [0, 3, 7, 11]  # the cache keeps unrequested rows

    _run(tmp_path, [7], ["tsae"], force=True)
    assert computed[-1] == {7: (["tsae"], True)}
    cached = pd.read_csv(tmp_path / "concept_probing.csv").fillna({"architecture": ""})
    assert not cached.duplicated(["layer", "architecture", "concept", "method"]).any()


def test_nonzero_coordinates_match_numpy() -> None:
    rng = np.random.default_rng(0)
    for shape in ((16, 64), (5, 7)):  # word-aligned, and a size the 8-byte scan must fall back on
        mask = rng.random(shape) < 0.05
        rows, cols = _nonzero_coordinates(mask)
        expected_rows, expected_cols = np.nonzero(mask)
        np.testing.assert_array_equal(rows, expected_rows)
        np.testing.assert_array_equal(cols, expected_cols)


def test_best_single_features_matches_a_dense_brute_force() -> None:
    rng = np.random.default_rng(1)
    n_train, n_test, d_sae = 400, 100, 32
    dense_train = rng.random((n_train, d_sae)) < 0.1
    dense_test = rng.random((n_test, d_sae)) < 0.1
    targets = [(rng.random(n_train) < 0.2, rng.random(n_test) < 0.2) for _ in range(3)]
    # Plant a perfect detector for concept 0 so the argmax is not a coin flip.
    dense_train[:, 5], dense_test[:, 5] = targets[0][0], targets[0][1]

    results = _best_single_features(
        sparse.csr_matrix(dense_train.astype(np.int32)), sparse.csr_matrix(dense_test.astype(np.int32)), targets
    )
    for (y_train, y_test), result in zip(targets, results, strict=True):
        _, _, f1 = _prf(dense_train[y_train].sum(axis=0), dense_train.sum(axis=0), y_train.sum())
        best = int(np.argmax(f1))
        precision, recall, f1_test = _prf((dense_test[y_test, best]).sum(), dense_test[:, best].sum(), y_test.sum())
        assert result == {"feature_id": best, "precision": precision, "recall": recall, "f1": f1_test}
    assert results[0]["feature_id"] == 5 and results[0]["f1"] == 1.0
