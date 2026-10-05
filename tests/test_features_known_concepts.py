"""The known-concept reduction, on a fabricated dictionary (no model, no GPU).

The pass's expensive half is a model + SAE forward; its interesting half is the reduction
that turns encoded batches into ``/known_concepts``. That half is pure
(:func:`reduce_known_concepts` consumes an iterator of :class:`ConceptBatch`), so a tiny
hand-built dictionary can pin down what the AUCs, the fingerprint and the fixed examples are
supposed to say — including for a latent that fires exactly on one concept's motif and for
one that never fires at all.

The orchestration lives in ``run_known_concepts``, the second half of
``zeitgeist build-index``; :class:`TestBuildIndexIntegration` drives it end to end against a
fake model adapter (conftest's ``FakeAdapter``) and a fake SAE, and :class:`TestSkipGuard`
pins the ways it declines to do any work at all (or, forced, deletes a now-misaligned group).
"""

import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import torch
from conftest import FakeAdapter, sae_dir, save_index, series_hit, totals_from_counts
from sklearn.metrics import roc_auc_score

from zeitgeist.features import known_concepts
from zeitgeist.features.known_concepts import (
    POSITION_BINS,
    RELATIVE_ORIGIN_BIN,
    ConceptBatch,
    KnownConceptArrays,
    KnownConceptScan,
    concept_auc_matrix,
    concept_example_ids,
    fingerprint_layout,
    reduce_known_concepts,
    relative_position_bins,
    run_known_concepts,
    stale_known_concepts_reasons,
)
from zeitgeist.io import (
    group_exists,
    load_feature_properties,
    read_group_attrs,
    resolve_analysis_path,
    upsert_properties_columns,
)
from zeitgeist.io.feature_analysis import KNOWN_CONCEPTS_GROUP, group_to_frame, save_known_concepts

_ARRAY_KEYS = ("feature_ids", "fingerprint", "fixed_example_ids", "negative_example_ids", "fixed_example_activation")


def load_known_concepts(sae: Path) -> tuple:
    """``/known_concepts`` as ``(per-latent table, the differently-shaped arrays, attrs)``."""
    with h5py.File(resolve_analysis_path(sae), "r") as file:
        group = file[KNOWN_CONCEPTS_GROUP]
        table = group_to_frame(group, skip=_ARRAY_KEYS)
        arrays = {key: group[key][:] for key in _ARRAY_KEYS}
    table.insert(0, "feature_id", np.arange(len(table), dtype=np.int64))
    return table, arrays, read_group_attrs(sae, KNOWN_CONCEPTS_GROUP)


D_SAE = 8
N_TOKENS = POSITION_BINS
CONCEPTS = ["rising", "falling", "spike", "dip"]
SERIES_PER_CONCEPT = 5
N_SERIES = len(CONCEPTS) * SERIES_PER_CONCEPT
SEED = 7

# Latent 0 is the honest concept detector, latent 7 never fires at all.
DETECTOR = 0
SILENT = 7
TARGET_CONCEPT = 2
FEATURE_IDS = np.array([0, 1, 2, 3], dtype=np.int64)


def _corpus(series_per_concept: int = SERIES_PER_CONCEPT) -> tuple[np.ndarray, np.ndarray]:
    """Labels (blocked by concept) and a two-token motif whose start walks across the series."""
    labels = np.repeat(np.arange(len(CONCEPTS), dtype=np.int64), series_per_concept)
    motif_mask = np.zeros((len(labels), N_TOKENS), dtype=bool)
    for series in range(len(labels)):
        start = 4 + 3 * (series % series_per_concept)
        motif_mask[series, start : start + 2] = True
    return labels, motif_mask


def _latents(labels: np.ndarray, motif_mask: np.ndarray) -> np.ndarray:
    """A dictionary where latent 0 fires only inside the motif of ``TARGET_CONCEPT``."""
    latents = np.zeros((len(labels), N_TOKENS, D_SAE), dtype=np.float32)
    on_concept = labels == TARGET_CONCEPT
    latents[on_concept, :, DETECTOR] = np.where(motif_mask[on_concept], 1.5, 0.0)
    # Latent 1 fires everywhere (a useless always-on latent), latent 2 only at token 0.
    latents[:, :, 1] = 0.25
    latents[:, 0, 2] = 2.0
    return latents


def _batches(latents: np.ndarray, labels: np.ndarray, motif_mask: np.ndarray, *, size: int = 6):
    for start in range(0, len(labels), size):
        rows = np.arange(start, min(start + size, len(labels)), dtype=np.int64)
        yield ConceptBatch(
            series_ids=rows,
            labels=labels[rows],
            motif_mask=motif_mask[rows],
            latents=latents[rows],
        )


def _reduce(**overrides) -> KnownConceptArrays:
    labels, motif_mask = _corpus()
    latents = _latents(labels, motif_mask)
    kwargs = dict(
        d_sae=D_SAE,
        n_series=N_SERIES,
        n_tokens=N_TOKENS,
        concept_names=CONCEPTS,
        feature_ids=FEATURE_IDS,
        seed=SEED,
        examples=2,
        negatives=1,
    )
    kwargs.update(overrides)
    return reduce_known_concepts(_batches(latents, labels, motif_mask), **kwargs)


class TestReduction(unittest.TestCase):
    def test_detector_latent_is_perfect_on_its_concept(self) -> None:
        arrays = _reduce()
        self.assertEqual(arrays.concept[DETECTOR], CONCEPTS[TARGET_CONCEPT])
        self.assertAlmostEqual(float(arrays.concept_auc[DETECTOR]), 1.0, places=6)
        self.assertAlmostEqual(float(arrays.concept_average_precision[DETECTOR]), 1.0, places=6)
        self.assertAlmostEqual(float(arrays.localization_auc[DETECTOR]), 1.0, places=6)

    def test_silent_latent_has_no_concept_and_nan_scores(self) -> None:
        arrays = _reduce()
        self.assertEqual(arrays.concept[SILENT], "")
        for column in (arrays.concept_auc, arrays.concept_average_precision, arrays.localization_auc):
            self.assertTrue(np.isnan(column[SILENT]))

    def test_always_on_latent_is_uninformative(self) -> None:
        """A latent that fires equally everywhere ties every series: AUC 0.5, localization 0.5."""
        arrays = _reduce()
        self.assertAlmostEqual(float(arrays.concept_auc[1]), 0.5, places=6)
        self.assertAlmostEqual(float(arrays.localization_auc[1]), 0.5, places=6)

    def test_shapes_and_dtypes(self) -> None:
        arrays = _reduce()
        width = len(CONCEPTS) + 2 * POSITION_BINS + 1
        self.assertEqual(arrays.fingerprint.shape, (D_SAE, width))
        self.assertEqual(arrays.fingerprint.dtype, np.float32)
        self.assertEqual(arrays.concept.shape, (D_SAE,))
        self.assertEqual(arrays.concept_auc.shape, (D_SAE,))
        self.assertEqual(arrays.fixed_example_ids.shape, (len(CONCEPTS), 2))
        self.assertEqual(arrays.negative_example_ids.shape, (len(CONCEPTS), 1))
        self.assertEqual(arrays.fixed_example_activation.shape, (len(FEATURE_IDS), 3, N_TOKENS))
        self.assertEqual(arrays.fixed_example_activation.dtype, np.float32)
        np.testing.assert_array_equal(arrays.feature_ids, FEATURE_IDS)

    def test_fingerprint_sections_sum_sensibly(self) -> None:
        arrays = _reduce()
        layout = fingerprint_layout(len(CONCEPTS))
        self.assertEqual(layout["absolute_position"][1], arrays.fingerprint.shape[1])

        concept_means = arrays.fingerprint[:, slice(*layout["concept_mean"])]
        # Latent 0 fires only on its concept: its mean activation elsewhere is exactly zero.
        self.assertGreater(concept_means[DETECTOR, TARGET_CONCEPT], 0)
        self.assertEqual(concept_means[DETECTOR].sum(), concept_means[DETECTOR, TARGET_CONCEPT])
        self.assertTrue((concept_means[SILENT] == 0).all())

        # Both position histograms are mass shares: 1 per firing latent, 0 for a silent one.
        for section in ("relative_position", "absolute_position"):
            block = arrays.fingerprint[:, slice(*layout[section])]
            np.testing.assert_allclose(block[DETECTOR].sum(), 1.0, atol=1e-5)
            self.assertEqual(block[SILENT].sum(), 0.0)

        # The motif is two tokens wide and starts at the origin bin, so the detector's whole
        # relative-position mass sits in the two bins at (and just after) the origin.
        relative = arrays.fingerprint[DETECTOR, slice(*layout["relative_position"])]
        np.testing.assert_allclose(relative[RELATIVE_ORIGIN_BIN : RELATIVE_ORIGIN_BIN + 2].sum(), 1.0, atol=1e-5)

        active = arrays.fingerprint[:, slice(*layout["active_fraction"])][:, 0]
        self.assertAlmostEqual(float(active[1]), 1.0, places=6)  # always-on latent
        self.assertAlmostEqual(float(active[2]), 1.0 / N_TOKENS, places=6)  # fires at token 0 only
        self.assertEqual(float(active[SILENT]), 0.0)

    def test_example_tracks_follow_the_best_concept(self) -> None:
        arrays = _reduce()
        row = int(np.flatnonzero(FEATURE_IDS == DETECTOR)[0])
        tracks = arrays.fixed_example_activation[row]
        self.assertTrue((tracks[:2] > 0).any(axis=1).all())  # the two positives fire
        self.assertEqual(tracks[2].max(), 0.0)  # the negative (another concept) does not

        labels, motif_mask = _corpus()
        for slot, series in enumerate(arrays.fixed_example_ids[TARGET_CONCEPT]):
            np.testing.assert_allclose(tracks[slot] > 0, motif_mask[series])
            self.assertEqual(labels[series], TARGET_CONCEPT)


class TestExampleDraw(unittest.TestCase):
    def test_deterministic_and_disjoint(self) -> None:
        labels, _ = _corpus()
        first = concept_example_ids(labels, concept_count=len(CONCEPTS), examples=2, negatives=1, seed=SEED)
        second = concept_example_ids(labels, concept_count=len(CONCEPTS), examples=2, negatives=1, seed=SEED)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

        other = concept_example_ids(labels, concept_count=len(CONCEPTS), examples=2, negatives=1, seed=SEED + 1)
        self.assertFalse(np.array_equal(first[0], other[0]))

        positive, negative = first
        for concept in range(len(CONCEPTS)):
            self.assertTrue((labels[positive[concept]] == concept).all())
            self.assertTrue((labels[negative[concept]] != concept).all())


class TestBuildingBlocks(unittest.TestCase):
    def test_relative_bins_centre_on_the_motif_start(self) -> None:
        motif_mask = np.zeros((2, N_TOKENS), dtype=bool)
        motif_mask[0, 10:12] = True
        bins = relative_position_bins(motif_mask)
        self.assertEqual(int(bins[0, 10]), RELATIVE_ORIGIN_BIN)
        self.assertEqual(int(bins[0, 11]), RELATIVE_ORIGIN_BIN + 1)
        self.assertEqual(int(bins[0, 9]), RELATIVE_ORIGIN_BIN - 1)
        self.assertEqual(int(bins[0, 0]), RELATIVE_ORIGIN_BIN - 10)
        self.assertEqual(int(bins[0].max()), POSITION_BINS - 1)  # clipped, not dropped
        self.assertTrue((bins[1] == -1).all())  # no motif at all

    def test_auc_matrix_matches_sklearn(self) -> None:
        generator = np.random.default_rng(0)
        labels, _ = _corpus()
        # Ties everywhere (a sparse SAE is mostly zeros) are exactly where mid-ranks matter.
        series_max = np.round(generator.random((N_SERIES, 3)), 1).astype(np.float32)
        series_max[:, 2] = 0.0
        matrix = concept_auc_matrix(series_max, labels, concept_count=len(CONCEPTS), feature_batch=2)
        self.assertEqual(matrix.shape, (3, len(CONCEPTS)))
        for feature in (0, 1):
            for concept in range(len(CONCEPTS)):
                expected = roc_auc_score(labels == concept, series_max[:, feature])
                self.assertAlmostEqual(float(matrix[feature, concept]), expected, places=5)
        self.assertTrue(np.isnan(matrix[2]).all())  # never fires -> undefined, not 0.5


def _save_known_concepts(sae: Path, arrays: KnownConceptArrays, attrs: dict[str, object] | None = None) -> None:
    """Persist ``arrays`` as ``/known_concepts``, the way a finished concept pass leaves them."""
    save_known_concepts(
        sae,
        feature_ids=arrays.feature_ids,
        fingerprint=arrays.fingerprint,
        concept=arrays.concept,
        concept_auc=arrays.concept_auc,
        concept_average_precision=arrays.concept_average_precision,
        localization_auc=arrays.localization_auc,
        fixed_example_ids=arrays.fixed_example_ids,
        negative_example_ids=arrays.negative_example_ids,
        fixed_example_activation=arrays.fixed_example_activation,
        attrs={"seed": SEED} if attrs is None else attrs,
    )


class TestPersistence(unittest.TestCase):
    def test_round_trip_through_the_analysis_file(self) -> None:
        arrays = _reduce()
        with sae_dir() as sae:
            _save_known_concepts(
                sae, arrays, {"seed": SEED, "concept_count": len(CONCEPTS), "n_tokens": N_TOKENS, "patch_size": 16}
            )
            self.assertTrue(group_exists(sae, "known_concepts"))

            table, stored, attrs = load_known_concepts(sae)
            self.assertEqual(list(table["feature_id"]), list(range(D_SAE)))
            self.assertEqual(table["concept"][DETECTOR], CONCEPTS[TARGET_CONCEPT])
            self.assertEqual(table["concept"][SILENT], "")
            self.assertTrue(np.isnan(table["concept_auc"][SILENT]))
            np.testing.assert_allclose(stored["fingerprint"], arrays.fingerprint)
            np.testing.assert_array_equal(stored["feature_ids"], arrays.feature_ids)
            np.testing.assert_array_equal(stored["fixed_example_ids"], arrays.fixed_example_ids)
            np.testing.assert_allclose(stored["fixed_example_activation"], arrays.fixed_example_activation)
            self.assertEqual(attrs["seed"], SEED)
            self.assertEqual(attrs["patch_size"], 16)

            # The scalar mirror the report and the feature browser read.
            upsert_properties_columns(
                sae,
                {
                    "known_concept": arrays.concept,
                    "known_concept_auc": arrays.concept_auc.astype(np.float64),
                    "known_localization_auc": arrays.localization_auc.astype(np.float64),
                },
            )
            frame = load_feature_properties(sae)
            self.assertEqual(frame["known_concept"][DETECTOR], CONCEPTS[TARGET_CONCEPT])
            self.assertEqual(frame["known_concept"][SILENT], "")
            self.assertAlmostEqual(frame["known_concept_auc"][DETECTOR], 1.0, places=6)


# --- build-index integration: the capture -> encode -> reduce -> persist half of the pass ---

BLOCK_KEY = "encoder_block_2"
PATCH_SIZE = 2
SERIES_LENGTH = N_TOKENS * PATCH_SIZE
# reduce_known_concepts defaults to 6 fixed examples per concept, so the integration corpus
# needs at least that many series per concept (the pure tests above override it to 2).
INTEGRATION_SERIES_PER_CONCEPT = 8


def _coordinate_hidden(ids: torch.Tensor, n_tokens: int, d_model: int) -> torch.Tensor:
    """Each token's (d_model=2) hidden state is ``(series id, token index)``.

    Each corpus series is filled with its own row id, so the captured activation carries the
    coordinates the fake SAE looks its latents up by -- which makes the encoded batches
    reaching the reduction exactly comparable to the fabricated dictionary.
    """
    tokens = torch.arange(n_tokens, dtype=torch.float32)
    return torch.stack([ids[:, None].expand(-1, n_tokens), tokens[None, :].expand(len(ids), -1)], dim=-1)


def _coordinate_adapter() -> FakeAdapter:
    """A fake model driven through the *real* ``ActivationCapture``, so the hook wiring is exercised too."""
    return FakeAdapter(
        n_tokens=N_TOKENS,
        n_special=0,
        d_model=2,
        patch_size=PATCH_SIZE,
        context_length=SERIES_LENGTH,
        inner_batches=None,
        hidden_fn=_coordinate_hidden,
        allow_forecast=False,  # the concept pass only needs activations
    )


class _LookupSAE:
    """``encode`` reads the fabricated dictionary at the ``(series, token)`` coordinates given."""

    def __init__(self, latents: np.ndarray) -> None:
        self._latents = latents

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        index = x.numpy().astype(np.int64)
        return torch.from_numpy(self._latents[index[:, 0], index[:, 1]])


def _write_concept_corpus(path: Path, labels: np.ndarray, motif_mask: np.ndarray) -> None:
    with h5py.File(path, "w") as handle:
        # Every sample of a series holds that series' row id (see _coordinate_hidden).
        handle["series"] = np.repeat(np.arange(len(labels), dtype=np.float32)[:, None], SERIES_LENGTH, axis=1)
        handle["labels"] = labels
        handle["label_names"] = np.array([name.encode() for name in CONCEPTS])
        handle["pattern_mask"] = np.repeat(motif_mask, PATCH_SIZE, axis=1).astype(np.uint8)
        handle.attrs["patch_length"] = PATCH_SIZE


def _write_firing_index(sae: Path) -> None:
    """A minimal ``/firing_index`` -- the concept pass only reads its ``feature_ids``."""
    fired_tokens = np.zeros(D_SAE, dtype=np.int64)
    fired_tokens[FEATURE_IDS] = N_TOKENS
    hit = series_hit(0, np.ones(N_TOKENS, dtype=np.float32))
    save_index(
        sae,
        {int(nid): [hit] for nid in FEATURE_IDS},
        totals_from_counts(fired_tokens, finite_tokens=N_TOKENS, finite_series=1),
        target_examples=1,
        n_tokens=N_TOKENS,
        hdf5_path=sae / "corpus.hdf5",
        activation_key=BLOCK_KEY,
    )


def _run_concept_pass(sae: Path, corpus: Path, sae_model: _LookupSAE | None = None, **kwargs) -> bool:
    """``run_known_concepts`` over ``corpus``; ``sae_model`` is only needed when a pass really runs."""
    return run_known_concepts(
        sae,
        sae=sae_model,
        d_sae=D_SAE,
        dataset_path=corpus,
        model_name="fake/chronos",
        activation_key=BLOCK_KEY,
        device="cpu",
        seed=SEED,
        **kwargs,
    )


class TestBuildIndexIntegration(unittest.TestCase):
    """``run_known_concepts`` end to end, on a fake Chronos pipeline and SAE."""

    def test_pass_writes_the_group_and_the_property_columns(self) -> None:
        labels, motif_mask = _corpus(INTEGRATION_SERIES_PER_CONCEPT)
        latents = _latents(labels, motif_mask)
        expected = reduce_known_concepts(
            _batches(latents, labels, motif_mask),
            d_sae=D_SAE,
            n_series=len(labels),
            n_tokens=N_TOKENS,
            concept_names=CONCEPTS,
            feature_ids=FEATURE_IDS,
            seed=SEED,
        )

        with sae_dir() as sae:
            corpus_path = sae.parent / "concepts.hdf5"
            _write_concept_corpus(corpus_path, labels, motif_mask)
            _write_firing_index(sae)

            with mock.patch.object(known_concepts, "load_adapter", return_value=_coordinate_adapter()):
                result = _run_concept_pass(
                    sae,
                    corpus_path,
                    _LookupSAE(latents),
                    batch_size=7,  # not a divisor of the corpus -> exercises the leftover batch
                )

            # Regression: the function used to fall off the end of its success path, returning
            # None instead of True -- masked at the one caller by treating None as "did work".
            self.assertIs(result, True)
            self.assertTrue(group_exists(sae, "known_concepts"))
            table, stored, attrs = load_known_concepts(sae)

            # The capture -> encode path delivered exactly the fabricated dictionary, so every
            # persisted array matches the pure reduction over the same latents.
            np.testing.assert_allclose(stored["fingerprint"], expected.fingerprint)
            np.testing.assert_allclose(stored["fixed_example_activation"], expected.fixed_example_activation)
            np.testing.assert_array_equal(stored["fixed_example_ids"], expected.fixed_example_ids)
            np.testing.assert_array_equal(stored["feature_ids"], FEATURE_IDS)
            self.assertEqual(table["concept"][DETECTOR], CONCEPTS[TARGET_CONCEPT])
            self.assertEqual(table["concept"][SILENT], "")
            self.assertAlmostEqual(float(table["concept_auc"][DETECTOR]), 1.0, places=6)
            self.assertAlmostEqual(float(table["localization_auc"][DETECTOR]), 1.0, places=6)

            self.assertEqual(attrs["n_series"], len(labels))
            self.assertEqual(attrs["patch_size"], PATCH_SIZE)
            self.assertEqual(attrs["concept_count"], len(CONCEPTS))
            self.assertEqual(attrs["seed"], SEED)

            frame = load_feature_properties(sae)
            self.assertEqual(frame["known_concept"][DETECTOR], CONCEPTS[TARGET_CONCEPT])
            self.assertAlmostEqual(frame["known_concept_auc"][DETECTOR], 1.0, places=6)
            self.assertAlmostEqual(frame["known_localization_auc"][DETECTOR], 1.0, places=6)


class TestSkipGuard(unittest.TestCase):
    """Both ways the concept pass declines to run -- neither may touch a model or the corpus."""

    def test_skips_when_group_present(self) -> None:
        """No corpus, no firing index, no model: only the guard keeps this from raising."""
        with sae_dir() as sae:
            _save_known_concepts(sae, _reduce())
            _run_concept_pass(sae, sae / "missing.hdf5")

    def test_missing_corpus_is_a_skip_not_a_crash(self) -> None:
        with sae_dir() as sae:
            _run_concept_pass(sae, sae / "missing.hdf5")
            self.assertFalse(group_exists(sae, "known_concepts"))

    def test_force_with_missing_corpus_deletes_the_stale_group(self) -> None:
        """A forced rebuild (what a rescan requests) that can't run must not skip in place.

        /known_concepts' example rows are aligned positionally to /firing_index/feature_ids: a
        rescan that finds a different live set and then has no corpus to rebuild the concept
        pass from must delete the old group rather than leave it silently misaligned behind
        (every consumer that joins the two, the atlas GUI among them, would attribute example
        tracks to the wrong latent).
        """
        with sae_dir() as sae:
            _save_known_concepts(sae, _reduce())
            self.assertTrue(group_exists(sae, "known_concepts"))

            result = _run_concept_pass(sae, sae / "missing.hdf5", force=True)

            self.assertFalse(result)
            self.assertFalse(group_exists(sae, "known_concepts"))


class TestStaleness(unittest.TestCase):
    """``stale_known_concepts_reasons``: the stored group is reused only for the same corpus and seed."""

    def _stored(self, sae: Path, corpus_path: Path, seed: int = SEED) -> None:
        _save_known_concepts(sae, _reduce(), known_concepts._known_concepts_settings(corpus_path, seed))

    def test_matching_corpus_and_seed_is_current(self) -> None:
        labels, motif_mask = _corpus()
        with sae_dir() as sae:
            corpus_path = sae.parent / "concepts.hdf5"
            _write_concept_corpus(corpus_path, labels, motif_mask)
            self._stored(sae, corpus_path)
            self.assertEqual(stale_known_concepts_reasons(sae, dataset_path=corpus_path, seed=SEED), [])

    def test_another_corpus_or_seed_is_stale(self) -> None:
        """Regression: only the group's existence was checked, so a new --known-concepts-path was ignored."""
        labels, motif_mask = _corpus()
        with sae_dir() as sae:
            corpus_path = sae.parent / "concepts.hdf5"
            other_path = sae.parent / "other.hdf5"
            _write_concept_corpus(corpus_path, labels, motif_mask)
            _write_concept_corpus(other_path, labels, np.roll(motif_mask, 1, axis=1))
            self._stored(sae, corpus_path)

            reasons = stale_known_concepts_reasons(sae, dataset_path=other_path, seed=SEED)
            self.assertEqual(len(reasons), 1)
            self.assertTrue(reasons[0].startswith("source_sha256"))
            reasons = stale_known_concepts_reasons(sae, dataset_path=corpus_path, seed=SEED + 1)
            self.assertEqual(len(reasons), 1)
            self.assertTrue(reasons[0].startswith("seed"))

    def test_missing_group_is_stale_but_missing_corpus_is_not(self) -> None:
        labels, motif_mask = _corpus()
        with sae_dir() as sae:
            corpus_path = sae.parent / "concepts.hdf5"
            _write_concept_corpus(corpus_path, labels, motif_mask)
            self.assertEqual(
                stale_known_concepts_reasons(sae, dataset_path=corpus_path, seed=SEED), ["no /known_concepts"]
            )
            self._stored(sae, corpus_path)
            self.assertEqual(stale_known_concepts_reasons(sae, dataset_path=sae / "missing.hdf5", seed=SEED), [])


class TestRelativePositionMass(unittest.TestCase):
    def test_scatter_add_matches_per_bin_dense_sums(self) -> None:
        """The nonzero scatter-add equals the dense per-bin sums it replaced, motif-less series excluded."""
        generator = np.random.default_rng(3)
        labels, motif_mask = _corpus()
        motif_mask[::4] = False  # some series without a motif: bin -1, no relative mass
        latents = np.where(
            generator.random((N_SERIES, N_TOKENS, D_SAE)) < 0.2, generator.random((N_SERIES, N_TOKENS, D_SAE)), 0.0
        ).astype(np.float32)
        scan = KnownConceptScan(d_sae=D_SAE, n_series=N_SERIES, n_tokens=N_TOKENS, concept_count=len(CONCEPTS))
        for batch in _batches(latents, labels, motif_mask):
            scan.add(batch)

        bins = relative_position_bins(motif_mask).reshape(-1)
        flat = latents.reshape(-1, D_SAE).astype(np.float64)
        expected = np.stack([flat[bins == b].sum(axis=0) for b in range(POSITION_BINS)])
        np.testing.assert_allclose(scan.relative_sum, expected, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
