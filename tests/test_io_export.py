"""``zeitgeist features export``: properties/patch_clusters bundle + optional activation map."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from conftest import write_cfg, write_patch_clusters

from zeitgeist.cli.features.export import main
from zeitgeist.io import upsert_patch_cluster_columns, upsert_properties_columns
from zeitgeist.io.export import (
    _discover_input_files,
    _load_series_file,
    _resolve_feature_ids,
    _SparseLatents,
    _write_sae_activations,
    export_activation_map,
)
from zeitgeist.io.feature_analysis import PATCH_CLUSTER_COLUMNS


def _write_cfg(sae: Path) -> None:
    """The export reads only ``metadata``; ``d_sae`` comes from the stored properties."""
    write_cfg(sae, d_in=None, d_sae=None, architecture=None, hook="encoder_block_2")


def test_export_without_patch_clusters(tmp_sae: Path) -> None:
    _write_cfg(tmp_sae)
    upsert_properties_columns(tmp_sae, {"firing_rate": np.array([0.1, 0.0, 0.3, 0.0], dtype=np.float64)})

    out_dir = tmp_sae / "export"
    main(["--sae-path", str(tmp_sae), "--out-dir", str(out_dir)])

    with h5py.File(out_dir / "feature_export.h5", "r") as f:
        assert f.attrs["d_sae"] == 4
        assert f.attrs["model_name"] == "amazon/chronos-2"
        assert f.attrs["activation_key"] == "encoder_block_2"
        assert f.attrs["n_features_with_clusters"] == 0
        assert "description" in f.attrs
        assert list(f["properties"]["feature_id"][:]) == [0, 1, 2, 3]
        np.testing.assert_allclose(f["properties"]["firing_rate"][:], [0.1, 0.0, 0.3, 0.0])
        assert "description" in f["properties"].attrs
        # No measure-geometricity run yet: the group exists (self-documenting) but is empty.
        assert set(f["patch_clusters"].keys()) == set()
        assert "description" in f["patch_clusters"].attrs
    # No --data-dir: no activation-map file written.
    assert not (out_dir / "sae_activations.h5").exists()


def test_export_includes_shapes_and_captions(tmp_sae: Path) -> None:
    _write_cfg(tmp_sae)
    upsert_properties_columns(tmp_sae, {"firing_rate": np.array([0.1, 0.2], dtype=np.float64)})
    write_patch_clusters(
        tmp_sae,
        feature_ids=[0, 0, 1],
        clusters=["cluster 1", "diverse", "cluster 1"],
        n_patches=[10, 2, 5],
        fraction=[0.8, 0.2, 1.0],
        spread=[0.3, 0.9, 0.4],
        envelope_lo=np.full((3, 16), -1.0),
        envelope_hi=np.full((3, 16), 1.0),
        attrs={"patch_size": 16, "metric": "dtw"},
    )
    upsert_patch_cluster_columns(tmp_sae, {"caption": np.array(["a spike", "", "a dip"], dtype=object)})
    # A group written before jaggedness was removed still carries it; the export must not.
    upsert_patch_cluster_columns(tmp_sae, {"jaggedness": np.array([0.1, 0.5, 0.2], dtype=np.float32)})

    out_dir = tmp_sae / "export"
    main(["--sae-path", str(tmp_sae), "--out-dir", str(out_dir)])

    with h5py.File(out_dir / "feature_export.h5", "r") as f:
        assert f.attrs["n_features_with_clusters"] == 2
        assert f.attrs["n_features_with_captions"] == 2  # features 0 and 1 each have >=1 caption
        clusters = f["patch_clusters"]
        assert set(clusters) == {*PATCH_CLUSTER_COLUMNS, "medoids", "envelope_lo", "envelope_hi"}
        assert list(clusters["feature_ids"][:]) == [0, 0, 1]
        assert clusters["medoids"].shape == (3, 16)
        assert [c.decode() if isinstance(c, bytes) else c for c in clusters["caption"][:]] == [
            "a spike",
            "",
            "a dip",
        ]
        clustering_json = json.loads(clusters.attrs["clustering_json"])
        assert clustering_json["patch_size"] == 16


def _write_series_file(path: Path, records: list[dict]) -> None:
    path.write_text(json.dumps(records))


class TestDiscoverInputFiles:
    def test_sorts_any_json_files_no_naming_convention(self, tmp_path: Path) -> None:
        for name in ["zeta.json", "alpha.json", "not_json.csv"]:
            (tmp_path / name).write_text("[]")
        assert [p.name for p in _discover_input_files(tmp_path)] == ["alpha.json", "zeta.json"]

    def test_raises_when_empty(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            _discover_input_files(tmp_path)


class TestLoadSeriesFile:
    def test_reads_signal_and_class(self, tmp_path: Path) -> None:
        path = tmp_path / "p1.json"
        _write_series_file(
            path,
            [{"signal": [1.0, 2.0, 3.0], "class": True}, {"signal": [4.0, 5.0, 6.0], "class": False}],
        )
        signals, labels = _load_series_file(path)
        assert len(signals) == 2
        np.testing.assert_allclose(signals[0], [1.0, 2.0, 3.0])
        assert list(labels) == [True, False]

    @pytest.mark.parametrize("label", ["no", 2, 1.0, None])
    def test_rejects_a_class_that_is_not_a_boolean(self, tmp_path: Path, label) -> None:
        """``bool("no")`` is True: a non-boolean class is refused, not silently coerced."""
        path = tmp_path / "p1.json"
        _write_series_file(path, [{"signal": [1.0], "class": True}, {"signal": [2.0], "class": label}])
        with pytest.raises(ValueError, match="'class' must be a boolean"):
            _load_series_file(path)

    def test_rejects_mismatched_lengths_within_file(self, tmp_path: Path) -> None:
        path = tmp_path / "p1.json"
        _write_series_file(path, [{"signal": [1.0, 2.0], "class": True}, {"signal": [1.0], "class": False}])
        with pytest.raises(ValueError, match="one signal length"):
            _load_series_file(path)


class TestResolveFeatureIds:
    def test_keep_all_bypasses_selection(self, tmp_sae: Path) -> None:
        ids, selection = _resolve_feature_ids(tmp_sae, d_sae=5, ever_fired=np.zeros(5, dtype=bool), keep_all=True)
        assert list(ids) == [0, 1, 2, 3, 4]
        assert selection == "all"

    def test_falls_back_to_fired_only_without_frequency_info(self, tmp_sae: Path) -> None:
        _write_cfg(tmp_sae)
        upsert_properties_columns(tmp_sae, {"firing_rate": np.zeros(4, dtype=np.float64)})
        ever_fired = np.array([False, True, False, True])
        ids, selection = _resolve_feature_ids(tmp_sae, d_sae=4, ever_fired=ever_fired, keep_all=False)
        assert list(ids) == [1, 3]
        assert selection == "export_fired_only"

    def test_unions_frequent_and_fired(self, tmp_sae: Path) -> None:
        _write_cfg(tmp_sae)
        upsert_properties_columns(
            tmp_sae,
            {
                "firing_count": np.array([10, 0, 0, 0], dtype=np.int64),
                "firing_rate": np.array([0.5, 0.0, 0.0, 0.0], dtype=np.float64),
                "frequency_class": np.array(["common", "dead", "dead", "dead"], dtype=object),
            },
        )
        ever_fired = np.array([False, False, True, False])
        ids, selection = _resolve_feature_ids(tmp_sae, d_sae=4, ever_fired=ever_fired, keep_all=False)
        assert list(ids) == [0, 2]
        assert selection == "sae_frequent_union_export_fired"


_D_SAE, _N_TOKENS, _NEVER_FIRES = 16, 5, 4


def _fake_latents(signal: np.ndarray) -> np.ndarray:
    """A sparse ``(n_tokens, d_sae)`` grid seeded by the signal: two of the first 12 latents per token."""
    rng = np.random.default_rng(int(signal[0]))
    latents = np.zeros((_N_TOKENS, _D_SAE), dtype=np.float32)
    for token in range(_N_TOKENS):
        latents[token, rng.choice(_D_SAE - _NEVER_FIRES, size=2, replace=False)] = rng.random(2) + 0.5
    return latents


def _fake_iter_sae_latents(signals, *, batch_size, **_):
    for start in range(0, len(signals), batch_size):
        yield start, np.stack([_fake_latents(signal) for signal in signals[start : start + batch_size]])


class _FakeSae:
    cfg = type("cfg", (), {"d_in": 3, "d_sae": _D_SAE})()

    def eval(self):
        return self


@pytest.mark.parametrize(("keep_all", "store_dtype"), [(False, np.float16), (True, np.float32)])
def test_activation_map_matches_the_dense_reference(tmp_path: Path, monkeypatch, keep_all, store_dtype) -> None:
    """The streamed export writes exactly what stacking every latent grid and slicing columns would."""
    sae = tmp_path / "sae"
    sae.mkdir()
    write_cfg(sae, d_in=3, d_sae=_D_SAE, hook="encoder_block_2")
    upsert_properties_columns(sae, {"mean_activation": np.zeros(_D_SAE)})  # no frequency info: fired-only
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    signals = [[float(i), 1.0, 2.0, 3.0] for i in range(23)]
    _write_series_file(data_dir / "a.json", [{"signal": s, "class": i % 2 == 0} for i, s in enumerate(signals[:10])])
    _write_series_file(data_dir / "b.json", [{"signal": s, "class": 1} for s in signals[10:]])

    monkeypatch.setattr("zeitgeist.io.checkpoints.load_inference_sae", lambda path, device: _FakeSae())
    monkeypatch.setattr("zeitgeist.io.export.load_adapter", lambda name, device: None)
    monkeypatch.setattr("zeitgeist.io.export.iter_sae_latents", _fake_iter_sae_latents)
    out_path = tmp_path / "sae_activations.h5"
    export_activation_map(
        sae, data_dir, out_path, device="cpu", batch_size=4, store_dtype=store_dtype, keep_all_features=keep_all
    )

    dense = np.stack([_fake_latents(np.asarray(s, dtype=np.float32)) for s in signals])
    kept = np.arange(_D_SAE) if keep_all else np.flatnonzero((dense != 0).any(axis=(0, 1)))
    assert keep_all or len(kept) == _D_SAE - _NEVER_FIRES
    with h5py.File(out_path, "r") as f:
        np.testing.assert_array_equal(f["feature_ids"][:], kept)
        stored = f["sae_activations"][:]
        assert stored.dtype == store_dtype
        np.testing.assert_array_equal(stored, dense[:, :, kept].astype(store_dtype))
        assert list(f["labels"][:]) == [i % 2 == 0 for i in range(10)] + [True] * 13
        assert list(f["source_file"].asstr()[:]) == ["a.json"] * 10 + ["b.json"] * 13
        assert f.attrs["n_tokens"] == _N_TOKENS
        assert f.attrs["d_sae"] == _D_SAE


class TestWriteSaeActivations:
    def test_writes_dataset_and_attrs(self, tmp_path: Path) -> None:
        out_path = tmp_path / "sae_activations.h5"
        activations = np.random.default_rng(0).random((3, 2, 14)).astype(np.float32)
        feature_ids = np.array([5, 9, 12, 13], dtype=np.int64)
        _write_sae_activations(
            out_path,
            latents=_SparseLatents.collect([activations[:2], activations[2:]], d_sae=14),
            feature_ids=feature_ids,
            store_dtype=np.float16,
            labels=np.array([True, False, True]),
            source_files=np.array(["a.json", "a.json", "b.json"], dtype=object),
            attrs={"model_name": "amazon/chronos-2", "feature_selection": "all"},
        )
        with h5py.File(out_path, "r") as f:
            assert f["sae_activations"].shape == (3, 2, 4)
            np.testing.assert_array_equal(f["sae_activations"][:], activations[:, :, feature_ids].astype(np.float16))
            assert list(f["feature_ids"][:]) == [5, 9, 12, 13]
            assert list(f["labels"][:]) == [True, False, True]
            assert [s.decode() for s in f["source_file"][:]] == ["a.json", "a.json", "b.json"]
            assert f.attrs["model_name"] == "amazon/chronos-2"
            assert "description" in f.attrs
