"""Unit tests for the GIFT-Eval pretraining slice. Offline: no Hub access, no real data."""

import json
from typing import ClassVar

import numpy as np
import pytest

from zeitgeist.gift_eval import pretrain


def _manifest(sizes: dict[str, int]) -> dict:
    return {
        "repo_id": pretrain.PRETRAIN_REPO_ID,
        "sha": "deadbeef",
        "files": {name: [f"{name}/train-{i:05d}.parquet" for i in range(n)] for name, n in sizes.items()},
    }


SIZES = {"tiny": 1, "small": 8, "big": 96, "huge": 127}


def test_select_shards_is_seeded_and_reproducible():
    manifest = _manifest(SIZES)
    first = pretrain.select_shards(manifest, fraction=0.2, seed=42)
    assert first == pretrain.select_shards(manifest, fraction=0.2, seed=42)
    assert first != pretrain.select_shards(manifest, fraction=0.2, seed=7)


def test_select_shards_covers_every_dataset_at_the_requested_fraction():
    selected = pretrain.select_shards(_manifest(SIZES), fraction=0.2, seed=42)
    assert set(selected) == set(SIZES)
    for name, count in SIZES.items():
        # Always at least one shard, so no dataset drops out of the corpus entirely.
        assert len(selected[name]) == max(1, round(count * 0.2))
        assert len(set(selected[name])) == len(selected[name])
        assert set(selected[name]) <= set(_manifest(SIZES)["files"][name])


def test_select_shards_spreads_across_a_large_dataset():
    # era5/cmip6 shards are spatially contiguous, so a leading-prefix slice would be biased.
    picked = pretrain.select_shards(_manifest({"big": 96}), fraction=0.2, seed=42)["big"]
    indices = sorted(int(name.split("-")[1].split(".")[0]) for name in picked)
    assert max(indices) > 48


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5])
def test_select_shards_rejects_out_of_range_fractions(fraction):
    with pytest.raises(ValueError, match="fraction"):
        pretrain.select_shards(_manifest(SIZES), fraction=fraction)


def test_flatten_explodes_multivariate_rows():
    target = np.arange(3 * 40, dtype=np.float32).reshape(3, 40)
    series = pretrain._flatten(target, max_context=8192)
    assert len(series) == 3
    assert all(s.ndim == 1 and s.dtype == np.float32 for s in series)
    np.testing.assert_array_equal(series[1], target[1])


def test_flatten_accepts_one_dimensional_targets():
    series = pretrain._flatten(np.arange(40, dtype=np.float32), max_context=8192)
    assert len(series) == 1 and series[0].shape == (40,)


def test_flatten_keeps_the_most_recent_context():
    series = pretrain._flatten(np.arange(100, dtype=np.float32)[None, :], max_context=16)
    assert series[0].shape == (16,)
    # The tail, not the head: Chronos-2 forecasts from the end of the series.
    np.testing.assert_array_equal(series[0], np.arange(84, 100, dtype=np.float32))


def test_flatten_drops_series_with_too_few_finite_points():
    short = np.arange(pretrain.MIN_SERIES_LENGTH - 1, dtype=np.float32)[None, :]
    assert pretrain._flatten(short, max_context=8192) == []

    mostly_nan = np.full((1, 100), np.nan, dtype=np.float32)
    mostly_nan[0, :4] = 1.0
    assert pretrain._flatten(mostly_nan, max_context=8192) == []


def test_flatten_keeps_series_with_some_missing_values():
    # Time series here are allowed to carry NaNs; only near-empty ones are useless.
    values = np.arange(100, dtype=np.float32)[None, :].copy()
    values[0, ::2] = np.nan
    assert len(pretrain._flatten(values, max_context=8192)) == 1


def test_load_manifest_caches_and_does_not_hit_the_hub_twice(tmp_path, monkeypatch):
    calls = []

    class _Sibling:
        def __init__(self, name):
            self.rfilename = name

    class _Info:
        sha = pretrain.PRETRAIN_REVISION
        siblings: ClassVar = [
            _Sibling("a/train-00000.parquet"),
            _Sibling("README.md"),
            _Sibling("b/train-00000.parquet"),
        ]

    class _Api:
        def dataset_info(self, *args, **kwargs):
            calls.append(kwargs.get("revision"))
            return _Info()

    monkeypatch.setattr(pretrain, "HfApi", _Api)
    path = tmp_path / "manifest.json"

    first = pretrain.load_manifest(path=path)
    assert calls == [pretrain.PRETRAIN_REVISION], "the listing is fetched at the pinned revision"
    assert set(first["files"]) == {"a", "b"}  # non-parquet entries are ignored

    second = pretrain.load_manifest(path=path)
    assert len(calls) == 1, "cached manifest must not re-query the Hub"
    assert second == first

    # A cache taken at another revision (the pin moved) is refetched at the pin, not trusted.
    path.write_text(json.dumps({**first, "sha": "cafe", "files": {"stale": []}}))
    third = pretrain.load_manifest(path=path)
    assert calls == [pretrain.PRETRAIN_REVISION] * 2
    assert third == first
    assert json.loads(path.read_text())["sha"] == pretrain.PRETRAIN_REVISION


def test_load_rebuilds_a_slice_built_under_other_parameters(tmp_path, monkeypatch):
    """A cached slice is reused only when its recorded parameters match; otherwise it is rebuilt."""
    streamed = []
    real_load_dataset = pretrain.datasets.load_dataset

    def _load_dataset(*args, streaming=False, **kwargs):
        if not streaming:
            return real_load_dataset(*args, **kwargs)  # reading the built parquet back
        streamed.append(kwargs["data_files"]["train"])
        return [{"item_id": f"row{i}", "target": np.arange(64, dtype=np.float32)[None, :]} for i in range(3)]

    monkeypatch.setattr(pretrain.datasets, "load_dataset", _load_dataset)
    monkeypatch.setattr(pretrain, "load_manifest", lambda **_: _manifest({"tiny": 1}))
    path = tmp_path / "slice.parquet"

    first = pretrain.load_pretrain_subset(path=path, max_context=32)
    assert len(streamed) == 1 and len(first) == 3 and len(first[0]["target"]) == 32

    pretrain.load_pretrain_subset(path=path, max_context=32)
    assert len(streamed) == 1, "a slice with matching parameters must be reused"

    second = pretrain.load_pretrain_subset(path=path, max_context=16)
    assert len(streamed) == 2, "a changed max_context must rebuild, not reuse the stale slice"
    assert len(second[0]["target"]) == 16


def test_pretrain_variants_are_named_and_capped_as_expected():
    assert set(pretrain.PRETRAIN_VARIANTS) == {"gift_eval_pretrain_2k", "gifteval_pretrain_subset_5k"}
    assert pretrain.PRETRAIN_VARIANTS["gift_eval_pretrain_2k"]["max_series_per_dataset"] == 2000
    assert pretrain.PRETRAIN_VARIANTS["gifteval_pretrain_subset_5k"]["max_series_per_dataset"] == 5000


def test_load_pretrain_variant_rejects_an_unknown_name():
    with pytest.raises(ValueError, match="nonexistent"):
        pretrain.load_pretrain_variant("nonexistent")
