"""``zeitgeist.data.streaming``: the token-volume accounting that sets the streaming source mixture,
and the buffer end to end on a fake adapter. Offline: fake datasets, no Hub access, no real data."""

import datasets
import numpy as np
import torch
from conftest import FakeAdapter

from zeitgeist.data import streaming
from zeitgeist.data.sources import SeriesSourceSpec


def _fake_dataset(lengths: list[int]) -> datasets.Dataset:
    """A map-style dataset of all-zero raw series of the given lengths."""
    return datasets.Dataset.from_dict({"target": [np.zeros(n, dtype=np.float32) for n in lengths]})


def test_token_scan_caps_each_series_at_the_model_context():
    # Chronos-2 reads only the last context_length points, so the 1M-point series counts the
    # same as an 8192-point one.
    longest, tokens = streaming._scan_series_tokens(_fake_dataset([1_000_000, 8192]), patch_size=16, max_context=8192)
    assert longest == 8192 // 16
    assert tokens == 2 * (8192 // 16)


def test_token_scan_counts_real_lengths_not_the_longest_series():
    """Heterogeneous corpora must not be billed at their longest series.

    GIFT-Eval pretrain mixes 28-point yearly series with 8192-point hourly ones. Charging
    every series the maximum would inflate its token volume, and with it its sampling
    probability against the fixed-length synthetic sources.
    """
    _, tokens = streaming._scan_series_tokens(_fake_dataset([16, 16, 8192]), patch_size=16, max_context=8192)
    assert tokens == 1 + 1 + 512
    # The coarse n_series * longest estimate this replaced would have said:
    assert tokens < 3 * 512


def _buffer(monkeypatch, corpora: dict[str, datasets.Dataset], specs: list[SeriesSourceSpec], **kwargs):
    monkeypatch.setattr(streaming, "load_source_dataset", lambda spec: corpora[spec.source])
    adapter = FakeAdapter(n_tokens=4, patch_size=4, context_length=64)
    return streaming.StreamingActivationBuffer(
        adapter, specs, "encoder_block_1", inference_batch_size=2, device="cpu", seed=0, **kwargs
    )


def test_source_probability_follows_real_token_volume(monkeypatch):
    """Two equally-weighted sources split the mixture by tokens, not by series count."""
    corpora = {
        "chronos": _fake_dataset([64] * 4),  # 4 x 16 tokens = 64
        "gift_pretrain": _fake_dataset([64] * 2),  # 2 x 16 tokens = 32
    }
    specs = [
        SeriesSourceSpec(dataset="training_corpus_kernel_synth_1m"),
        SeriesSourceSpec(dataset="gift_pretrain_variant", source="gift_pretrain"),
    ]
    with _buffer(monkeypatch, corpora, specs, train_batch_size_tokens=4) as buffer:
        assert [s.usable_tokens for s in buffer.source_stats] == [64, 32]
        np.testing.assert_allclose([s.probability for s in buffer.source_stats], [2 / 3, 1 / 3])


def test_streaming_buffer_yields_finite_batches_and_closes(monkeypatch):
    corpora = {"chronos": _fake_dataset([16, 12, 16])}
    with _buffer(monkeypatch, corpora, [SeriesSourceSpec(dataset="a")], train_batch_size_tokens=5) as buffer:
        batch = buffer.next_batch()
        assert batch.shape == (5, buffer.d_in) and batch.dtype == torch.float32
        assert torch.isfinite(batch).all()
        assert buffer.get_tokens(3).shape == (3, buffer.d_in)
    assert not any(t.is_alive() for t in buffer._bg_threads)
    assert not buffer._workers[0].capture._hooks
