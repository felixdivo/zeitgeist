"""One corpus pass, two consumers: firing examples + bit-packed activation mask."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import torch
from conftest import LinearFakeSAE, series_hit, write_activation_h5

from zeitgeist.io.activation_mask_index import create_activation_mask_group, sample_series_ids
from zeitgeist.io.corpus_scan import (
    ActivationMaskConsumer,
    FiringExamples,
    FiringExamplesConsumer,
    IndexScanConfig,
    ScanBatch,
    SeriesHit,
    build_firing_index_and_mask,
    corpus_sources,
    scan_corpus,
)
from zeitgeist.io.feature_firing_index import load_feature_firing_index, load_firing_by_source


def _latents_and_finite(data: np.ndarray, weight: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Reference: full (n_series, n_patches, d_sae) latents with non-finite patches zeroed."""
    finite = np.isfinite(data).all(axis=-1)
    flat = data.reshape(-1, data.shape[-1])
    out = np.zeros((flat.shape[0], int(weight.shape[1])), dtype=np.float32)
    ok = np.isfinite(flat).all(axis=-1)
    out[ok] = (torch.as_tensor(flat[ok], dtype=torch.float32) @ weight).numpy()
    return out.reshape(data.shape[0], data.shape[1], -1), finite


def _naive_firing(
    data: np.ndarray,
    weight: torch.Tensor,
    *,
    d_sae: int,
    start: int,
    end: int,
    target: int,
    seed: int,
) -> dict[int, list[SeriesHit]]:
    """Scalar, strictly sequential Algorithm R — the reference the vectorised consumer must match.

    Deliberately draws one float per replacement candidate in ascending series order, the same
    contract the consumer promises, so this also pins the batch-independence of the sample. Every
    latent in ``range(d_sae)`` is considered -- there is no liveness pre-filter any more, a latent
    that never fires simply ends up with an empty reservoir.
    """
    latents, finite = _latents_and_finite(data, weight)
    rng = np.random.default_rng(seed)
    reservoir: dict[int, list[SeriesHit]] = {n: [] for n in range(d_sae)}
    seen = dict.fromkeys(range(d_sae), 0)
    for s in range(start, end):
        for nid in range(d_sae):
            col = latents[s, :, nid]
            fired = (col > 0) & finite[s]
            if not fired.any():
                continue
            n = seen[nid]
            seen[nid] = n + 1
            hit = series_hit(s, col)
            if n < target:
                reservoir[nid].append(hit)
                continue
            slot = min(int(rng.random() * (n + 1)), n)
            if slot < target:
                reservoir[nid][slot] = hit
    return {nid: sorted(hits, key=lambda h: h.series_id) for nid, hits in reservoir.items()}


def _examples_to_hits(examples: FiringExamples, d_sae: int) -> dict[int, list[SeriesHit]]:
    """Unpack a :class:`FiringExamples` into the per-feature, series-id-sorted hit lists that
    ``_naive_firing`` produces, covering every latent in ``range(d_sae)`` (empty where never fired,
    since ``examples.feature_ids`` only carries latents that fired at least once)."""
    row_by_id = {int(nid): row for row, nid in enumerate(examples.feature_ids.tolist())}
    result: dict[int, list[SeriesHit]] = {}
    for nid in range(d_sae):
        row = row_by_id.get(nid)
        if row is None:
            result[nid] = []
            continue
        count = int(examples.hit_counts[row])
        hits = [
            series_hit(int(examples.series_ids[row, slot]), examples.token_activation[row, slot])
            for slot in range(count)
        ]
        result[nid] = sorted(hits, key=lambda h: h.series_id)
    return result


def _run_firing(sae, act_ds, *, d_sae, start, end, target, order, seed=0) -> FiringExamplesConsumer:
    consumer = FiringExamplesConsumer(
        d_sae=d_sae,
        start_series=start,
        end_series=end,
        target_examples=target,
        seed=seed,
    )
    scan_corpus(
        sae=sae,
        act_ds=act_ds,
        series_order=order,
        batch_series=3,
        device="cpu",
        consumers=[consumer],
        show_progress=False,
    )
    return consumer


def _run_mask(sae, act_ds, *, packed, sample, order, batch, extra_consumers=()) -> ActivationMaskConsumer:
    consumer = ActivationMaskConsumer(packed, source_series_ids=sample, n_features=sae.d_sae)
    scan_corpus(
        sae=sae,
        act_ds=act_ds,
        series_order=order,
        batch_series=batch,
        device="cpu",
        consumers=[consumer, *extra_consumers],
        show_progress=False,
    )
    return consumer


def _assert_hits_equal(got: dict[int, list[SeriesHit]], expected: dict[int, list[SeriesHit]]) -> None:
    assert got.keys() == expected.keys()
    for nid in expected:
        assert [h.series_id for h in got[nid]] == [h.series_id for h in expected[nid]], nid
        for a, b in zip(got[nid], expected[nid], strict=True):
            np.testing.assert_array_equal(a.token_activation, b.token_activation)
            np.testing.assert_array_equal(a.fired_mask, b.fired_mask)
            assert a.fired_token_count == b.fired_token_count
            assert a.max_activation == b.max_activation


class TestFiringExamplesConsumer(unittest.TestCase):
    def _fixture(self):
        # Deterministic: features are +1 on series [0,3) and [4,10), -1 elsewhere;
        # series 5 is all-NaN. feature j reads feature j-1 (identity weight, shifted);
        # feature 0 has an all-zero column -> dead.
        n_series, n_patches, d_in, d_sae = 16, 4, 3, 4
        data = np.full((n_series, n_patches, d_in), -1.0, dtype=np.float32)
        data[0:3] = 1.0
        data[4:10] = 1.0
        data[5] = np.nan
        weight = torch.zeros((d_in, d_sae), dtype=torch.float32)
        weight[0, 1] = 1.0
        weight[1, 2] = 1.0
        weight[2, 3] = 1.0
        return data, weight, n_series

    def _collect(self, data, weight, *, d_sae, n_series, target, seed=0, batch=3):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "acts.hdf5"
            write_activation_h5(path, data, key="act")
            with h5py.File(path, "r") as h5:
                return _run_firing(
                    LinearFakeSAE(weight),
                    h5["act"],
                    d_sae=d_sae,
                    start=0,
                    end=n_series,
                    target=target,
                    order=np.arange(n_series, dtype=np.int64),
                    seed=seed,
                )

    def test_below_cap_keeps_every_firing_series_and_skips_dead(self) -> None:
        data, weight, n_series = self._fixture()
        d_sae = int(weight.shape[1])

        consumer = self._collect(data, weight, d_sae=d_sae, n_series=n_series, target=100)

        expected = _naive_firing(data, weight, d_sae=d_sae, start=0, end=n_series, target=100, seed=0)
        examples = consumer.examples()
        totals = consumer.totals()

        # There is no liveness pre-filter any more: a latent that never fires simply gets no row
        # in `examples()`, but `totals()` still covers it, at 0.
        self.assertNotIn(0, examples.feature_ids.tolist())
        self.assertEqual(int(totals.fired_tokens[0]), 0)
        self.assertEqual(int(totals.fired_series[0]), 0)

        got = _examples_to_hits(examples, d_sae)
        self.assertEqual(got[0], [])  # dead feature
        _assert_hits_equal(got, expected)
        for nid in (1, 2, 3):
            # The 8 firing series, NaN series 5 absent; nothing is dropped below the cap.
            self.assertEqual([h.series_id for h in got[nid]], [0, 1, 2, 4, 6, 7, 8, 9])
        # A uniform sample needs the whole window, so there is no early exit any more.
        self.assertFalse(consumer.done)
        self.assertEqual(consumer.scanned_series, n_series)
        self.assertEqual(int(totals.fired_series[1]), 8)

    def test_at_cap_matches_sequential_reservoir(self) -> None:
        data, weight, n_series = self._fixture()
        d_sae = int(weight.shape[1])
        target = 6

        consumer = self._collect(data, weight, d_sae=d_sae, n_series=n_series, target=target, seed=11)

        expected = _naive_firing(data, weight, d_sae=d_sae, start=0, end=n_series, target=target, seed=11)
        got = _examples_to_hits(consumer.examples(), d_sae)
        _assert_hits_equal(got, expected)
        firing_series = {0, 1, 2, 4, 6, 7, 8, 9}
        totals = consumer.totals()
        for nid in (1, 2, 3):
            got_ids = [h.series_id for h in got[nid]]
            self.assertEqual(len(got_ids), target)
            self.assertEqual(got_ids, sorted(got_ids))
            self.assertTrue(set(got_ids) <= firing_series)
            self.assertEqual(int(totals.fired_series[nid]), 8)  # true count survives even though 6 are kept

    def test_sample_is_independent_of_batch_size(self) -> None:
        data, weight, n_series = self._fixture()
        d_sae = int(weight.shape[1])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "acts.hdf5"
            write_activation_h5(path, data, key="act")
            runs = []
            for batch in (1, 5, 16):
                with h5py.File(path, "r") as h5:
                    consumer = FiringExamplesConsumer(
                        d_sae=d_sae,
                        start_series=0,
                        end_series=n_series,
                        target_examples=6,
                        seed=3,
                    )
                    scan_corpus(
                        sae=LinearFakeSAE(weight),
                        act_ds=h5["act"],
                        series_order=np.arange(n_series, dtype=np.int64),
                        batch_series=batch,
                        device="cpu",
                        consumers=[consumer],
                        show_progress=False,
                    )
                    runs.append(_examples_to_hits(consumer.examples(), d_sae))

        for other in runs[1:]:
            _assert_hits_equal(other, runs[0])

    def test_different_seeds_select_different_series(self) -> None:
        data, weight, n_series = self._fixture()
        d_sae = int(weight.shape[1])
        kwargs = dict(d_sae=d_sae, n_series=n_series, target=3)

        def _series_ids(seed):
            examples = self._collect(data, weight, seed=seed, **kwargs).examples()
            return [h.series_id for h in _examples_to_hits(examples, d_sae)[1]]

        by_seed = {seed: _series_ids(seed) for seed in range(8)}
        self.assertEqual(by_seed[0], _series_ids(0))
        self.assertGreater(len({tuple(v) for v in by_seed.values()}), 1)

    def test_selection_is_uniform_over_firing_series(self) -> None:
        # One feature firing in every one of 40 series, reservoir of 5: each series should be
        # kept about 5/40 = 12.5% of the time. Driven through consume() in uneven batches so
        # the within-batch arrival arithmetic is exercised, not just the single-row path.
        n_series, n_patches, d_sae, target, trials = 40, 4, 1, 5, 4000
        latents = np.ones((n_series, n_patches, d_sae), dtype=np.float32)
        finite = np.ones((n_series, n_patches), dtype=bool)
        inputs = np.zeros((n_series, n_patches, 1), dtype=np.float32)
        ids = np.arange(n_series, dtype=np.int64)

        counts = np.zeros(n_series, dtype=np.int64)
        for seed in range(trials):
            consumer = FiringExamplesConsumer(
                d_sae=d_sae,
                start_series=0,
                end_series=n_series,
                target_examples=target,
                seed=seed,
            )
            for index, (start, stop) in enumerate(((0, 7), (7, 8), (8, 25), (25, 40))):
                consumer.consume(
                    ScanBatch(
                        ids=ids[start:stop],
                        inputs=inputs[start:stop],
                        latents=latents[start:stop],
                        finite=finite[start:stop],
                        index=index,
                    )
                )
            kept = [h.series_id for h in _examples_to_hits(consumer.examples(), d_sae)[0]]
            self.assertEqual(len(kept), target)
            counts[kept] += 1

        frequency = counts / trials
        self.assertTrue(
            np.all(np.abs(frequency - target / n_series) < 0.35 * (target / n_series)),
            f"non-uniform selection frequencies: {frequency}",
        )

    def test_ignores_series_outside_window(self) -> None:
        data, weight, n_series = self._fixture()
        d_sae = int(weight.shape[1])
        start, end = 4, 10

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "acts.hdf5"
            write_activation_h5(path, data, key="act")
            with h5py.File(path, "r") as h5:
                consumer = _run_firing(
                    LinearFakeSAE(weight),
                    h5["act"],
                    d_sae=d_sae,
                    start=start,
                    end=end,
                    target=100,
                    order=np.arange(n_series, dtype=np.int64),  # full corpus offered, window enforced by consumer
                )

        got = _examples_to_hits(consumer.examples(), d_sae)
        for nid in (1, 2, 3):
            for hit in got[nid]:
                self.assertTrue(start <= hit.series_id < end)


class TestSinglePassEqualsTwoPasses(unittest.TestCase):
    def test_one_scan_drives_both(self) -> None:
        n_series, n_patches, d_in, d_sae = 24, 4, 3, 8
        rng = np.random.default_rng(42)
        data = rng.standard_normal((n_series, n_patches, d_in)).astype(np.float32)
        data[3] = np.nan
        weight = rng.standard_normal((d_in, d_sae)).astype(np.float32)

        start, end, target = 0, n_series, 5
        sample = sample_series_ids(np.arange(start, end, dtype=np.int64), fraction=0.25, seed=7)
        union = np.union1d(sample, np.arange(start, end, dtype=np.int64))

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "acts.hdf5"
            write_activation_h5(src, data, key="act")

            # --- combined single pass ---
            with h5py.File(src, "r") as h5, h5py.File(Path(tmp) / "both.h5", "w") as fout:
                firing = FiringExamplesConsumer(
                    d_sae=d_sae,
                    start_series=start,
                    end_series=end,
                    target_examples=target,
                    seed=7,
                )
                packed_both = create_activation_mask_group(
                    fout,
                    n_features=d_sae,
                    n_patches=n_patches,
                    sample_ids=sample,
                    source_series_count=int(end - start),
                    seed=7,
                    requested_fraction=0.25,
                )
                _run_mask(
                    LinearFakeSAE(torch.from_numpy(weight)),
                    h5["act"],
                    packed=packed_both,
                    sample=sample,
                    order=union,
                    batch=4,
                    extra_consumers=[firing],
                )
                combined_hits = _examples_to_hits(firing.examples(), d_sae)
                combined_mask = packed_both[:].copy()

            # --- firing-only pass ---
            with h5py.File(src, "r") as h5:
                firing_only = _run_firing(
                    LinearFakeSAE(torch.from_numpy(weight)),
                    h5["act"],
                    d_sae=d_sae,
                    start=start,
                    end=end,
                    target=target,
                    order=np.arange(start, end, dtype=np.int64),
                    seed=7,
                )

            # --- mask-only pass ---
            with h5py.File(src, "r") as h5, h5py.File(Path(tmp) / "mask.h5", "w") as fout:
                packed_solo = create_activation_mask_group(
                    fout,
                    n_features=d_sae,
                    n_patches=n_patches,
                    sample_ids=sample,
                    source_series_count=int(end - start),
                    seed=7,
                    requested_fraction=0.25,
                )
                _run_mask(
                    LinearFakeSAE(torch.from_numpy(weight)),
                    h5["act"],
                    packed=packed_solo,
                    sample=sample,
                    order=sample,
                    batch=4,
                )
                solo_mask = packed_solo[:].copy()

        _assert_hits_equal(combined_hits, _examples_to_hits(firing_only.examples(), d_sae))
        np.testing.assert_array_equal(combined_mask, solo_mask)


class TestFiringIndexLoaderClosesOnMalformedFile(unittest.TestCase):
    """The scan's output half: loading an index whose groups are there but incomplete.

    ``load_feature_firing_index`` opens the file through
    ``zeitgeist.io.feature_analysis.open_closing_on_error`` and then reads ``/firing_index``
    *and* ``/properties`` out of it. A file missing one of the datasets or attrs it needs (a
    run killed mid-write) used to escape with the handle still open, after which HDF5 refuses
    to reopen the file read-write for the life of the process -- precisely when rebuilding it
    is what the caller wants to do next. This is the test that pins the shared helper itself;
    ``test_io_activation_mask_index.TestLoaderClosesOnMalformedFile`` only needs to pin that the
    other loader actually uses it.
    """

    def test_missing_properties_dataset_closes_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "feature_analysis.h5"
            with h5py.File(path, "w") as file:
                file.create_group("firing_index")
                file.create_group("properties")  # no firing_count / mean_activation / max_activation

            opened: list[h5py.File] = []
            real_file = h5py.File

            def _spy(*args, **kwargs):
                handle = real_file(*args, **kwargs)
                opened.append(handle)
                return handle

            with mock.patch.object(h5py, "File", side_effect=_spy), self.assertRaises(KeyError):
                load_feature_firing_index(path)

            self.assertTrue(opened)
            self.assertFalse(any(handle for handle in opened), "loader leaked an open HDF5 handle")


class TestSeriesHitPeakToken(unittest.TestCase):
    def test_peak_token_skips_nan(self) -> None:
        """``argmax`` alone would pick the NaN token, which compares as the maximum."""
        self.assertEqual(series_hit(0, [0.0, 2.0, 0.5]).peak_token, 1)
        self.assertEqual(series_hit(0, [np.nan, 0.5, 3.0, np.nan]).peak_token, 2)


# --------------------------------------------------------------------------------------------
# The per-data-mix-component split (/firing_by_source)
# --------------------------------------------------------------------------------------------

_LABELS = ("kernel_synth_1m", "gifteval_pretrain_subset_5k", "tsmixup_10m")


def _mixed_corpus() -> tuple[np.ndarray, torch.Tensor, np.ndarray]:
    """Random activations with NaN holes -- single patches, a partly-NaN patch and one all-NaN
    series -- under a signed linear encode, plus every row's source id across three sources."""
    rng = np.random.default_rng(3)
    n_series, n_patches, d_in, d_sae = 14, 5, 3, 6
    data = rng.normal(size=(n_series, n_patches, d_in)).astype(np.float32)
    data[2, 1] = np.nan  # a whole patch
    data[7, 3, 0] = np.nan  # one value is enough to make a patch unmeasured
    data[9] = np.nan  # a whole series
    weight = torch.as_tensor(rng.normal(size=(d_in, d_sae)), dtype=torch.float32)
    source_of = np.array([0, 1, 2, 0, 0, 1, 2, 2, 1, 0, 1, 0, 2, 1], dtype=np.int8)
    return data, weight, source_of


def _naive_by_source(data, weight, source_of, *, start: int, end: int, n_sources: int):
    """Reference split: masks the full latent tensor per source, the obvious and slow way."""
    latents, finite = _latents_and_finite(data, weight)
    fired = latents > 0
    in_window = np.zeros(len(data), dtype=bool)
    in_window[start:end] = True
    out = {"fired_tokens": [], "max_activation": [], "finite_tokens": [], "finite_series": []}
    for source in range(n_sources):
        rows = in_window & (source_of == source)
        out["fired_tokens"].append(fired[rows].sum(axis=(0, 1)))
        out["max_activation"].append(np.where(fired[rows], latents[rows], 0.0).max(axis=(0, 1), initial=0.0))
        out["finite_tokens"].append(int(finite[rows].sum()))
        out["finite_series"].append(int(rows.sum()))
    return {key: np.asarray(value) for key, value in out.items()}


class TestFiringBySource(unittest.TestCase):
    def _scan(self, data, weight, source_of, *, batch: int, start: int = 1, end: int = 13, with_sources: bool = True):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "acts.hdf5"
            write_activation_h5(path, data, key="act")
            consumer = FiringExamplesConsumer(
                d_sae=int(weight.shape[1]),
                start_series=start,
                end_series=end,
                target_examples=4,
                seed=0,
                source_of=source_of if with_sources else None,
                source_labels=_LABELS if with_sources else (),
            )
            with h5py.File(path, "r") as h5:
                scan_corpus(
                    sae=LinearFakeSAE(weight),
                    act_ds=h5["act"],
                    series_order=np.arange(len(data), dtype=np.int64),
                    batch_series=batch,
                    device="cpu",
                    consumers=[consumer],
                    show_progress=False,
                )
            return consumer

    def test_matches_a_naive_per_source_reference_over_the_window(self) -> None:
        data, weight, source_of = _mixed_corpus()
        expected = _naive_by_source(data, weight, source_of, start=1, end=13, n_sources=len(_LABELS))

        by_source = self._scan(data, weight, source_of, batch=4).by_source()

        assert by_source is not None
        self.assertEqual(by_source.labels, _LABELS)
        np.testing.assert_array_equal(by_source.fired_tokens, expected["fired_tokens"])
        np.testing.assert_allclose(by_source.max_activation, expected["max_activation"], rtol=1e-6)
        np.testing.assert_array_equal(by_source.finite_tokens, expected["finite_tokens"])
        np.testing.assert_array_equal(by_source.finite_series, expected["finite_series"])
        # The NaN holes are out of the denominators: 12 series x 5 patches, less the two dead patches
        # and the all-NaN series' five.
        self.assertEqual(int(by_source.finite_tokens.sum()), 12 * 5 - 2 - 5)

    def test_sources_add_up_to_the_whole_window_totals(self) -> None:
        data, weight, source_of = _mixed_corpus()
        consumer = self._scan(data, weight, source_of, batch=3)
        totals, by_source = consumer.totals(), consumer.by_source()

        assert by_source is not None
        np.testing.assert_array_equal(by_source.fired_tokens.sum(axis=0), totals.fired_tokens)
        np.testing.assert_array_equal(by_source.max_activation.max(axis=0), totals.max_activation)
        self.assertEqual(int(by_source.finite_tokens.sum()), totals.finite_tokens)
        self.assertEqual(int(by_source.finite_series.sum()), totals.finite_series)
        rates = by_source.firing_rates
        self.assertEqual(rates.shape, by_source.fired_tokens.shape)
        np.testing.assert_allclose(rates[0], by_source.fired_tokens[0] / by_source.finite_tokens[0])

    def test_split_is_independent_of_batch_size(self) -> None:
        data, weight, source_of = _mixed_corpus()
        reference = self._scan(data, weight, source_of, batch=1).by_source()
        for batch in (2, 5, 14):
            got = self._scan(data, weight, source_of, batch=batch).by_source()
            assert got is not None and reference is not None
            np.testing.assert_array_equal(got.fired_tokens, reference.fired_tokens)
            np.testing.assert_array_equal(got.max_activation, reference.max_activation)
            np.testing.assert_array_equal(got.finite_tokens, reference.finite_tokens)

    def test_no_sources_means_no_split_and_unchanged_totals(self) -> None:
        data, weight, source_of = _mixed_corpus()
        plain = self._scan(data, weight, source_of, batch=4, with_sources=False)
        split = self._scan(data, weight, source_of, batch=4)

        self.assertIsNone(plain.by_source())
        np.testing.assert_array_equal(plain.totals().fired_tokens, split.totals().fired_tokens)
        np.testing.assert_array_equal(plain.totals().max_activation, split.totals().max_activation)


def _probing_sources(*labels: str) -> str:
    return json.dumps([{"dataset": label, "source": "chronos", "weight": 1.0} for label in labels])


class TestCorpusSources(unittest.TestCase):
    def _corpus(self, tmp: str, *, source_id: np.ndarray | None, labels: tuple[str, ...] | None) -> h5py.File:
        path = Path(tmp) / "corpus.hdf5"
        with h5py.File(path, "w") as file:
            if source_id is not None:
                file.create_dataset("source_id", data=source_id)
            if labels is not None:
                file.attrs["probing_sources"] = _probing_sources(*labels)
        return h5py.File(path, "r")

    def test_a_mixture_corpus_yields_row_sources_and_labels(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            self._corpus(
                tmp, source_id=np.array([0, 1, 1, 0], dtype=np.int8), labels=("training_corpus_a", "b")
            ) as corpus,
        ):
            got = corpus_sources(corpus, 4)
        assert got is not None
        np.testing.assert_array_equal(got[0], [0, 1, 1, 0])
        self.assertEqual(got[1], ("a", "b"))  # the corpus prefix is stripped, as in sources_label

    def test_legacy_single_source_and_mismatched_corpora_yield_no_split(self) -> None:
        cases = {
            "legacy, no source_id": (None, None),
            "single source": (np.zeros(4, dtype=np.int8), ("a",)),
            "wrong length": (np.zeros(3, dtype=np.int8), ("a", "b")),
            "id out of range": (np.array([0, 1, 2, 0], dtype=np.int8), ("a", "b")),
        }
        for name, (source_id, labels) in cases.items():
            with (
                self.subTest(name),
                tempfile.TemporaryDirectory() as tmp,
                self._corpus(tmp, source_id=source_id, labels=labels) as corpus,
            ):
                self.assertIsNone(corpus_sources(corpus, 4))


class _NoMetrics:
    """Stands in for ``CoreMetricsConsumer`` (which needs a real SAE's decode) in an end-to-end scan."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    done = True

    def consume(self, batch: ScanBatch) -> None:  # pragma: no cover -- never called, it is done
        pass


class TestBuildIndexWritesFiringBySource(unittest.TestCase):
    """``build_firing_index_and_mask`` end to end on a tiny corpus, core metrics stubbed out."""

    def _build(self, tmp: Path, *, source_id: np.ndarray | None) -> Path:
        data, weight, _source_of = _mixed_corpus()
        corpus = tmp / "corpus.hdf5"
        write_activation_h5(corpus, data, key="encoder_block_9")
        if source_id is not None:
            with h5py.File(corpus, "a") as file:
                file.create_dataset("source_id", data=source_id)
                file.attrs["probing_sources"] = _probing_sources(*_LABELS)
        sae_path = tmp / "sae"
        sae_path.mkdir(exist_ok=True)
        output = sae_path / "feature_analysis.h5"
        config = IndexScanConfig(
            target_examples=4,
            batch_series=4,
            start_series=0,
            end_series=None,
            sample_fraction=0.5,
            seed=0,
            device="cpu",
        )
        with (
            mock.patch("zeitgeist.saes.evaluation.CoreMetricsConsumer", _NoMetrics),
            mock.patch("zeitgeist.io.corpus_scan._save_core_metrics"),
        ):
            build_firing_index_and_mask(
                config,
                sae=LinearFakeSAE(weight),
                d_in=int(weight.shape[0]),
                d_sae=int(weight.shape[1]),
                sae_path=sae_path,
                hdf5_path=corpus,
                activation_key="encoder_block_9",
                model_name="amazon/chronos-2",
                output_path=output,
                sae_weights_sha256=None,
                sae_architecture="jumprelu",
                firing_attrs={"target_examples": 4, "start_series": 0, "end_series": -1},
            )
        return output

    def test_a_mixture_corpus_gets_the_group_and_a_legacy_rebuild_drops_it(self) -> None:
        _data, _weight, source_of = _mixed_corpus()
        with tempfile.TemporaryDirectory() as tmp:
            output = self._build(Path(tmp), source_id=source_of)
            by_source = load_firing_by_source(output)
            assert by_source is not None
            self.assertEqual(by_source.labels, _LABELS)
            with h5py.File(output, "r") as file:
                np.testing.assert_array_equal(
                    file["firing_by_source/firing_count"][:].sum(axis=0), file["properties/firing_count"][:]
                )
                attrs = dict(file["firing_by_source"].attrs)
                self.assertEqual(attrs["firing_index_built_at"], file["firing_index"].attrs["built_at"])
                self.assertEqual(int(attrs["end_series"]), -1)

            # The same file rebuilt from a corpus that cannot be split: the old split must go.
            self._build(Path(tmp), source_id=None)
            with h5py.File(output, "r") as file:
                self.assertNotIn("firing_by_source", file)
            self.assertIsNone(load_firing_by_source(output))
