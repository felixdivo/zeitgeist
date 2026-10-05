"""Round-trip tests for the merged ``feature_analysis.h5`` (groups + the /properties table)."""

import os
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from conftest import (
    firing_totals,
    sae_dir,
    save_index,
    series_hit,
    write_gift_eval,
    write_locality,
    write_patch_clusters,
    write_root_provenance,
)

from zeitgeist.io import (
    delete_group,
    frame_to_group,
    get_d_sae,
    group_exists,
    group_to_frame,
    load_feature_firing_index,
    load_feature_properties,
    load_gift_eval_results,
    load_input_max_patches,
    load_locality_scores,
    load_patch_clusters,
    pipeline_completion,
    read_group_attrs,
    read_root_provenance,
    read_timings,
    record_stage_timing,
    resolve_analysis_path,
    save_input_max_patches,
    save_locality_results,
    save_positional_results,
    scatter_column,
    stale_group_reasons,
    stamp_git_revision,
    upsert_patch_cluster_columns,
    upsert_properties_columns,
)
from zeitgeist.io.feature_analysis import open_analysis_for_write, read_corpus_probing_metadata, stamp_group_attrs
from zeitgeist.paths import git_revision


class TestPropertiesTable(unittest.TestCase):
    def test_upsert_and_load(self) -> None:
        with sae_dir() as sae:
            upsert_properties_columns(sae, {"firing_rate": np.arange(4, dtype=np.float64)})
            # A second upsert adds columns (numeric + string) without dropping the first.
            upsert_properties_columns(
                sae,
                {
                    "scope": np.array([0, 1, -1, 2], dtype=np.int64),
                    "label": np.array(["mono", "duo", "", None], dtype=object),
                },
            )
            self.assertEqual(get_d_sae(sae), 4)
            frame = load_feature_properties(sae)
            self.assertEqual(list(frame["feature_id"]), [0, 1, 2, 3])
            np.testing.assert_allclose(frame["firing_rate"], [0, 1, 2, 3])
            self.assertEqual(list(frame["scope"]), [0, 1, -1, 2])
            self.assertEqual(list(frame["label"]), ["mono", "duo", "", ""])


class TestScatterColumn(unittest.TestCase):
    """The dtype-per-fill contract four pipeline stages now depend on."""

    def test_fill_chooses_dtype_and_uncovered_rows_keep_the_sentinel(self) -> None:
        floats = scatter_column(5, [1, 3], [0.5, 1.5], fill=np.nan)
        self.assertEqual(floats.dtype, np.float64)
        self.assertTrue(np.isnan(floats[[0, 2, 4]]).all())
        self.assertEqual(floats[1], 0.5)

        ints = scatter_column(5, [0], [7], fill=-1)
        self.assertEqual(ints.dtype, np.int64)
        self.assertEqual(ints.tolist(), [7, -1, -1, -1, -1])

        strings = scatter_column(3, [2], ["local"], fill="")
        self.assertEqual(strings.tolist(), ["", "", "local"])

    def test_empty_ids_and_length_mismatch(self) -> None:
        self.assertEqual(scatter_column(3, [], [], fill=-1).tolist(), [-1, -1, -1])
        with self.assertRaises(ValueError):
            scatter_column(3, [0, 1], [1.0], fill=np.nan)


class TestGroupsCoexist(unittest.TestCase):
    def test_all_groups_in_one_file(self) -> None:
        d_sae = 8
        with sae_dir() as sae:
            save_index(
                sae,
                {2: [series_hit(0, [1.0, 0.0, 2.0, 0.0])], 5: [series_hit(1, [0.0, 3.0, 0.0, 0.0])]},
                firing_totals(d_sae, [2, 5]),
                activation_key="encoder_block_2",
                target_examples=4,
                n_tokens=4,
            )
            # Locality over the two live features.
            write_locality(
                sae,
                d_sae=d_sae,
                scope_labels=["hop 0", "hop 1", "nonlocal"],
                feature_ids=[2, 5],
                scope=[0, 2],
                scores=3,
                attrs={"max_hops": 1, "seed": 1},
            )
            # Positional scalars for the live features.
            full_mean = np.full(d_sae, np.nan)
            full_mean[[2, 5]] = [0.1, 0.9]
            save_positional_results(
                sae,
                feature_ids=np.array([2, 5], dtype=np.int64),
                profiles=np.zeros((2, 5), dtype=np.float64),
                columns={"mean_position": full_mean},
                attrs={"n_bins": 5},
            )

            for group in ("firing_index", "locality", "positional"):
                self.assertTrue(group_exists(sae, group), group)

            # The firing index still loads after the sibling groups were added.
            with load_feature_firing_index(sae) as index:
                np.testing.assert_array_equal(index.feature_ids, [2, 5])
                self.assertEqual(index.d_sae, d_sae)

            frame = load_feature_properties(sae)
            self.assertEqual(len(frame), d_sae)
            self.assertEqual(list(frame["scope"]), [-1, -1, 0, -1, -1, 2, -1, -1])
            self.assertEqual(frame["scope_label"][2], "hop 0")
            self.assertEqual(frame["scope_label"][5], "nonlocal")
            self.assertEqual(frame["scope_label"][0], "")
            self.assertAlmostEqual(frame["mean_position"][5], 0.9)
            self.assertEqual(
                list(frame["frequency_class"].astype(str)),
                ["dead", "dead", "dense", "dead", "dead", "dense", "dead", "dead"],
            )


_PATCH_SIZE = 4
_PATCH_CLUSTER_ATTRS = {
    "patch_size": _PATCH_SIZE,
    "metric": "dtw",
    "max_patches": 1000,
    "min_patches": 50,
    "min_cluster_fraction": 0.05,
    "outlier_mad_multiplier": 3.0,
    "linkage_method": "average",
    "distance_threshold_factor": 0.7,
    "n_features": 3,
}


def _build_patch_clusters(sae: Path) -> None:
    """Two clustered features (variable cluster counts, one with a "diverse" row) plus a
    third feature (id 2) the geometricity stage did not cluster at all (zero rows).
    """
    write_patch_clusters(
        sae,
        [0, 0, 1, 1],
        ["cluster 0", "cluster 1", "cluster 0", "diverse"],
        n_patches=[30, 10, 20, 5],
        fraction=[0.75, 0.25, 0.8, 0.2],
        spread=[1.0, 2.0, 3.0, 4.0],
        medoids=np.arange(4 * _PATCH_SIZE, dtype=np.float32).reshape(4, _PATCH_SIZE),
        envelope_lo=np.zeros((4, _PATCH_SIZE), dtype=np.float32),
        envelope_hi=np.ones((4, _PATCH_SIZE), dtype=np.float32),
        attrs=_PATCH_CLUSTER_ATTRS,
    )


class TestPatchClusters(unittest.TestCase):
    def test_envelope_optional(self) -> None:
        with sae_dir() as sae:
            write_patch_clusters(sae, [0], patch_size=_PATCH_SIZE)
            _table, shapes, _attrs = load_patch_clusters(sae)
            self.assertIn("medoids", shapes)
            self.assertNotIn("envelope_lo", shapes)
            self.assertNotIn("envelope_hi", shapes)

    def test_caption_upsert(self) -> None:
        with sae_dir() as sae:
            _build_patch_clusters(sae)
            upsert_patch_cluster_columns(
                sae,
                {
                    "caption": np.array(["a sharp spike", "a slow dip", "an upward trend", ""], dtype=object),
                    "caption_group": np.array(["shape", "shape", "shape", ""], dtype=object),
                },
            )
            table, _shapes, _attrs = load_patch_clusters(sae)
            self.assertEqual(list(table["caption"]), ["a sharp spike", "a slow dip", "an upward trend", ""])
            self.assertEqual(list(table["caption_group"]), ["shape", "shape", "shape", ""])
            # Other columns untouched by the upsert.
            self.assertEqual(list(table["cluster"]), ["cluster 0", "cluster 1", "cluster 0", "diverse"])

    def test_upsert_refuses_to_create_group(self) -> None:
        with sae_dir() as sae:
            with self.assertRaises(FileNotFoundError):
                upsert_patch_cluster_columns(sae, {"caption": np.array(["x"], dtype=object)})
            # No group (or even a file) was created by the refused upsert.
            self.assertFalse((sae / "feature_analysis.h5").exists())


class TestSaveLoadRoundTrips(unittest.TestCase):
    """Save -> ``group_exists`` -> load for each of the three simple result groups.

    Each case owns its own build+check pair (the assertions differ too much per group to
    collapse into one generic body), but they share the tmp-dir + ``group_exists`` boilerplate
    and run through one parametrized loop via ``subTest`` (pytest doesn't parametrize
    ``TestCase`` methods).
    """

    def _gift_eval(self, sae: Path) -> None:
        per_config = pd.DataFrame(
            {
                "config": ["m4_weekly/W/short", "hospital/M/short"],
                "comparable": [True, True],
                "rel_delta_pct": [1.5, 3.0],
                "sae_CRPS": [0.11, 0.22],
            }
        )
        aggregate = {"comparable": {"median_rel_delta_pct": 2.25, "geomean_crps_ratio": 1.02}}
        write_gift_eval(sae, per_config=per_config, aggregate=aggregate, warnings=["subset run"])

        frame, agg = load_gift_eval_results(sae)
        self.assertEqual(list(frame["config"]), ["m4_weekly/W/short", "hospital/M/short"])
        np.testing.assert_allclose(frame["rel_delta_pct"], [1.5, 3.0])
        self.assertEqual(agg["comparable"]["median_rel_delta_pct"], 2.25)

    def _patch_clusters(self, sae: Path) -> None:
        _build_patch_clusters(sae)
        table, shapes, attrs = load_patch_clusters(sae)

        # Variable cluster counts across features, sorted (feature_id, rank), with a
        # "diverse" row for feature 1.
        self.assertEqual(list(table["feature_ids"]), [0, 0, 1, 1])
        self.assertEqual(list(table["cluster"]), ["cluster 0", "cluster 1", "cluster 0", "diverse"])
        self.assertEqual(list(table["rank"]), [0, 1, 0, 1])

        # Feature 2 contributed zero rows (not clustered by the geometricity stage).
        self.assertNotIn(2, set(table["feature_ids"].tolist()))

        # caption / caption_group are created empty.
        self.assertEqual(list(table["caption"]), [""] * 4)
        self.assertEqual(list(table["caption_group"]), [""] * 4)

        # fraction sums to ~1 per feature.
        self.assertAlmostEqual(float(table.loc[table["feature_ids"] == 0, "fraction"].sum()), 1.0, places=5)
        self.assertAlmostEqual(float(table.loc[table["feature_ids"] == 1, "fraction"].sum()), 1.0, places=5)

        # 2-D shape arrays are row-aligned, not DataFrame columns.
        self.assertNotIn("medoids", table.columns)
        self.assertNotIn("envelope_lo", table.columns)
        self.assertEqual(shapes["medoids"].shape, (4, _PATCH_SIZE))
        self.assertEqual(shapes["envelope_lo"].shape, (4, _PATCH_SIZE))
        self.assertEqual(shapes["envelope_hi"].shape, (4, _PATCH_SIZE))

        # attrs round-trip.
        self.assertEqual(attrs["metric"], "dtw")
        self.assertAlmostEqual(attrs["min_cluster_fraction"], 0.05)
        self.assertEqual(attrs["patch_size"], _PATCH_SIZE)
        self.assertAlmostEqual(attrs["distance_threshold_factor"], 0.7)
        self.assertEqual(attrs["n_features"], 3)
        self.assertEqual(attrs["max_patches"], 1000)
        self.assertEqual(attrs["min_patches"], 50)
        self.assertAlmostEqual(attrs["outlier_mad_multiplier"], 3.0)
        self.assertEqual(attrs["linkage_method"], "average")
        self.assertEqual(attrs["schema_version"], 1)

    def _input_max(self, sae: Path) -> None:
        save_input_max_patches(
            sae,
            feature_ids=np.array([2, 2, 5], dtype=np.int64),
            seeds=np.array([0, 1, 0], dtype=np.int32),
            token_ids=np.array([3, 7, 1], dtype=np.int16),
            patches=np.arange(3 * _PATCH_SIZE, dtype=np.float32).reshape(3, _PATCH_SIZE),
            best_objective=np.array([0.9, 0.8, 0.95], dtype=np.float32),
            attrs={
                "patch_size": _PATCH_SIZE,
                "context_length": 512,
                "steps": 200,
                "lr": 0.01,
                "l2_weight": 1e-3,
                "model_id": "amazon/chronos-bolt-small",
                "block": "encoder_block_2",
            },
        )
        table, patches, attrs = load_input_max_patches(sae)

        self.assertEqual(list(table["feature_ids"]), [2, 2, 5])
        self.assertEqual(list(table["seeds"]), [0, 1, 0])
        self.assertEqual(list(table["token_ids"]), [3, 7, 1])
        np.testing.assert_allclose(table["best_objective"], [0.9, 0.8, 0.95], atol=1e-6)
        self.assertNotIn("patches", table.columns)
        self.assertEqual(patches.shape, (3, _PATCH_SIZE))
        np.testing.assert_allclose(patches[1], np.arange(_PATCH_SIZE, 2 * _PATCH_SIZE))

        self.assertEqual(attrs["context_length"], 512)
        self.assertEqual(attrs["model_id"], "amazon/chronos-bolt-small")
        self.assertEqual(attrs["block"], "encoder_block_2")
        self.assertEqual(attrs["steps"], 200)
        self.assertAlmostEqual(attrs["lr"], 0.01)
        self.assertEqual(attrs["schema_version"], 1)

    def test_round_trip(self) -> None:
        cases = [
            ("gift_eval", self._gift_eval),
            ("patch_clusters", self._patch_clusters),
            ("input_max", self._input_max),
        ]
        for group_name, build_and_check in cases:
            with self.subTest(group=group_name), tempfile.TemporaryDirectory() as tmp:
                sae = Path(tmp)
                build_and_check(sae)
                self.assertTrue(group_exists(sae, group_name))


class TestLengthMismatchRejected(unittest.TestCase):
    """``upsert_properties_columns`` and ``upsert_patch_cluster_columns`` both reject a new
    column whose length disagrees with the table they're upserting into."""

    def _seed_properties(self, sae: Path) -> None:
        upsert_properties_columns(sae, {"a": np.zeros(4)})

    def _seed_patch_clusters(self, sae: Path) -> None:
        _build_patch_clusters(sae)

    def test_length_mismatch_rejected(self) -> None:
        cases = [
            (upsert_properties_columns, self._seed_properties, {"b": np.zeros(5)}),
            (
                upsert_patch_cluster_columns,
                self._seed_patch_clusters,
                {"caption": np.array(["only one"], dtype=object)},
            ),
        ]
        for upsert_fn, seed_fn, bad_columns in cases:
            with self.subTest(upsert_fn=upsert_fn.__name__), tempfile.TemporaryDirectory() as tmp:
                sae = Path(tmp)
                seed_fn(sae)
                with self.assertRaises(ValueError):
                    upsert_fn(sae, bad_columns)


class TestGitRevision(unittest.TestCase):
    """``git_revision()`` never raises: it's either unavailable (``None``) or a short hex-ish
    revision, optionally ``+dirty``."""

    def test_returns_none_or_a_short_hex_revision(self) -> None:
        revision = git_revision()
        if revision is None:
            return  # acceptable per contract: git missing, not a repo, or the call failed
        base = revision.removesuffix("+dirty")
        self.assertEqual(len(base), 12)
        int(base, 16)  # raises ValueError if base isn't hex


class TestStampGitRevision(unittest.TestCase):
    """``stamp_git_revision`` is the catch-all the ``features analyze`` CLI calls once per run
    that did real work, so ``git_commit`` stays current even for stages that never call
    ``set_root_provenance`` themselves."""

    def test_stamps_git_commit_onto_an_existing_file(self) -> None:
        current = git_revision()
        if current is None:
            self.skipTest("git unavailable in this environment")
        with sae_dir() as sae:
            upsert_properties_columns(sae, {"a": np.zeros(2)})  # creates feature_analysis.h5
            returned = stamp_git_revision(sae)
            self.assertTrue(returned.exists())
            self.assertEqual(read_root_provenance(sae)["git_commit"], current)

    def test_noop_when_the_analysis_file_does_not_exist_yet(self) -> None:
        with sae_dir() as sae:
            returned = stamp_git_revision(sae)
            self.assertFalse(returned.exists())


def _stamp_root(sae: Path, *, sae_path: str | Path, hdf5_path: str | Path) -> dict:
    """Stamp the root the way build-index does; returns the root attrs as read back."""
    write_root_provenance(sae, sae_path=sae_path, hdf5_path=hdf5_path)
    return read_root_provenance(sae)


class TestSetRootProvenance(unittest.TestCase):
    """``set_root_provenance`` -- build-index's root stamp -- records one spelling per path, plus
    ``git_commit``; later stages leave it alone."""

    def test_stamps_git_commit(self) -> None:
        current = git_revision()
        if current is None:
            self.skipTest("git unavailable in this environment")
        with sae_dir() as sae:
            self.assertEqual(_stamp_root(sae, sae_path=sae, hdf5_path="/x/c.hdf5")["git_commit"], current)

    def test_stores_paths_resolved(self) -> None:
        """A relative or ``..``-laden spelling of a path is stored as the absolute path it names, so
        build-index's staleness guard never mistakes another spelling for another corpus."""
        with sae_dir() as sae:
            relative = Path(os.path.relpath(sae / "corpus.hdf5"))
            root = _stamp_root(sae, sae_path=sae / ".." / sae.name, hdf5_path=relative)
            self.assertEqual(root["sae_path"], str(sae.resolve()))
            self.assertEqual(root["hdf5_path"], str((sae / "corpus.hdf5").resolve()))

    def test_locality_results_leave_the_root_provenance_alone(self) -> None:
        """``/locality`` records what *it* consumed on its own group; rewriting the root would
        overwrite the index's provenance with whatever spelling the later stage was handed."""
        with sae_dir() as sae:
            before = _stamp_root(sae, sae_path=sae, hdf5_path="/data/corpus.hdf5")
            save_locality_results(
                sae,
                feature_ids=np.array([0]),
                scope=np.array([0]),
                scores=np.zeros((1, 1)),
                d_sae=2,
                scope_labels=["hop 0"],
                sae_path=sae,
                hdf5_path="/data/../data/other.hdf5",
                activation_key="encoder_block_2",
                attrs={"rho": 0.9},
                example_counts=None,
            )
            self.assertEqual(read_root_provenance(sae), before)
            locality = read_group_attrs(sae, "locality")
            self.assertEqual(locality["hdf5_path"], "/data/other.hdf5")
            self.assertEqual(locality["sae_path"], str(sae.resolve()))
            self.assertEqual(locality["activation_key"], "encoder_block_2")


class TestProbingMetadata(unittest.TestCase):
    """``set_root_provenance`` stamps ``probing_data``/``probing_sources`` from the corpus itself."""

    def test_reads_stamped_attrs_off_a_real_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "training_corpus_kernel_synth_1m+tsmixup_10m_encoder_block_6.hdf5"
            with h5py.File(corpus, "w") as f:
                f.attrs["probing_data"] = "kernel_synth_1m+tsmixup_10m"
                f.attrs["probing_sources"] = '[{"dataset": "a"}, {"dataset": "b"}]'
            label, sources = read_corpus_probing_metadata(corpus)
            self.assertEqual(label, "kernel_synth_1m+tsmixup_10m")
            self.assertEqual(sources, '[{"dataset": "a"}, {"dataset": "b"}]')

    def test_falls_back_to_the_filename_for_a_corpus_without_the_attrs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "training_corpus_kernel_synth_1m_encoder_block_6.hdf5"
            with h5py.File(corpus, "w"):
                pass  # no probing_data attr, like every corpus dumped before this change
            label, sources = read_corpus_probing_metadata(corpus)
            self.assertEqual(label, "kernel_synth_1m")
            self.assertIn('"dataset": "kernel_synth_1m"', sources)

    def test_falls_back_to_the_bare_stem_for_a_missing_or_unconventional_path(self) -> None:
        label, _ = read_corpus_probing_metadata("/nonexistent/some_corpus.hdf5")
        self.assertEqual(label, "some_corpus")

    def test_set_root_provenance_stamps_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "training_corpus_gift_pretrain_encoder_block_2.hdf5"
            with h5py.File(corpus, "w") as f:
                f.attrs["probing_data"] = "gift_pretrain"
                f.attrs["probing_sources"] = '[{"dataset": "gift_pretrain", "source": "gift_pretrain"}]'
            with sae_dir() as sae:
                provenance = _stamp_root(sae, sae_path=sae, hdf5_path=corpus)
                self.assertEqual(provenance["probing_data"], "gift_pretrain")
                self.assertIn("gift_pretrain", provenance["probing_sources"])


class TestGroupHelpers(unittest.TestCase):
    """The shared open/round-trip/delete plumbing every group's saver and loader goes through."""

    def test_frame_round_trips_in_column_order(self) -> None:
        frame = pd.DataFrame(
            {"zeta": [1, 2, 3], "label": ["a", "", "ç"], "alpha": [0.5, np.nan, 1.5], "flag": [True, False, True]}
        )
        with sae_dir() as sae:
            for compressed in (False, True):
                with open_analysis_for_write(sae) as (_, file):
                    frame_to_group(file, "table", frame, attrs={"note": "x"}, compressed=compressed)
                    file["table"].create_dataset("added", data=np.arange(3))
                with h5py.File(resolve_analysis_path(sae), "r") as file:
                    loaded = group_to_frame(file["table"])
                    self.assertEqual(file["table"].attrs["note"], "x")
                # Recorded order first; a column written since goes last rather than vanishing.
                self.assertEqual(list(loaded.columns), ["zeta", "label", "alpha", "flag", "added"])
                pd.testing.assert_frame_equal(loaded[frame.columns], frame, check_dtype=False)
                self.assertEqual(loaded["label"].tolist(), ["a", "", "ç"])

    def test_delete_group(self) -> None:
        with sae_dir() as sae:
            self.assertFalse(delete_group(sae, "properties"))  # no file yet
            upsert_properties_columns(sae, {"x": np.zeros(2)})
            self.assertTrue(delete_group(sae, "properties"))
            self.assertFalse(group_exists(sae, "properties"))
            self.assertFalse(delete_group(sae, "properties"))

    def test_loaders_name_the_missing_file_or_group(self) -> None:
        with sae_dir() as sae:
            with self.assertRaisesRegex(FileNotFoundError, "Missing feature analysis file"):
                load_locality_scores(sae)
            upsert_properties_columns(sae, {"x": np.zeros(2)})
            with self.assertRaisesRegex(FileNotFoundError, r"No /locality group"):
                load_locality_scores(sae)
            with self.assertRaisesRegex(FileNotFoundError, r"No /gift_eval group .*--with-gift-eval"):
                load_gift_eval_results(sae)

    def test_accept_absent_grace_then_stamp(self) -> None:
        """A knob the group never recorded passes under ``accept_absent``; once stamped, the strict
        check applies -- and a knob stored with another value is a mismatch either way."""
        requested = {"seed": 1, "identity": "abc"}
        with sae_dir() as sae:
            write_locality(sae, d_sae=2, scope_labels=["hop 0"], attrs={"seed": 1})
            self.assertEqual(len(stale_group_reasons(sae, "locality", requested)), 1)
            self.assertEqual(stale_group_reasons(sae, "locality", requested, accept_absent=["identity"]), [])
            mismatched = stale_group_reasons(sae, "locality", {**requested, "seed": 2}, accept_absent=["identity"])
            self.assertEqual(len(mismatched), 1)

            stamp_group_attrs(sae, "locality", {"identity": "abc"})
            self.assertEqual(stale_group_reasons(sae, "locality", requested), [])
            self.assertEqual(read_group_attrs(sae, "locality")["seed"], 1)  # the rest untouched
            reasons = stale_group_reasons(sae, "locality", {**requested, "identity": "xyz"}, accept_absent=["identity"])
            self.assertEqual(len(reasons), 1)

    def test_stage_timings_round_trip(self) -> None:
        with sae_dir() as sae:
            self.assertEqual(read_timings(sae), {})
            record_stage_timing(sae, "index", 1.5, extra={"n": 3})
            record_stage_timing(sae, "report", 0.25)
            timings = read_timings(sae)
            self.assertEqual(timings["index"]["seconds"], 1.5)
            self.assertEqual(timings["index"]["extra"], {"n": 3})
            self.assertEqual(set(timings), {"index", "report"})


class TestPipelineCompletion(unittest.TestCase):
    """``pipeline_completion`` gates "done" on the provenance attrs a stage stamps only when it
    actually finishes, not on file existence -- both files are created and filled incrementally,
    so a killed run leaves a real but partial one that existence alone would misreport."""

    def test_missing_when_feature_analysis_absent(self) -> None:
        with sae_dir() as sae:
            self.assertEqual(pipeline_completion(sae), ("missing", "missing"))

    def test_index_stale_without_the_provenance_marker(self) -> None:
        """A `/firing_index` group with no `target_examples` attr looks like a group written by
        something other than a finished `build-index` pass -- e.g. mid-write. The real writer
        (`save_feature_firing_index`) always stamps it, so this simulates the stale case directly
        rather than through it."""
        with sae_dir() as sae:
            path = resolve_analysis_path(sae)
            path.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(path, "w") as handle:
                group = handle.create_group("firing_index")
                group.attrs["d_sae"] = 2
            index_state, report_state = pipeline_completion(sae)
            self.assertEqual(index_state, "stale")
            self.assertEqual(report_state, "missing")

    @staticmethod
    def _seed_index(sae: Path, **cluster_attrs: object) -> None:
        """A one-feature firing index and, when ``cluster_attrs`` are given, a one-feature
        ``/patch_clusters`` stamped with exactly those attrs."""
        save_index(
            sae,
            {0: [series_hit(0, [1.0, 0.0])]},
            firing_totals(2, live_ids=[0]),
            target_examples=2,
            n_tokens=2,
        )
        if cluster_attrs:
            write_patch_clusters(sae, [0], patch_size=4, attrs=cluster_attrs)

    def test_index_done_with_the_provenance_marker(self) -> None:
        with sae_dir() as sae:
            self._seed_index(sae)
            self.assertEqual(pipeline_completion(sae)[0], "done")

    def test_report_done_only_with_html_and_shipping_cluster_attrs(self) -> None:
        with sae_dir() as sae:
            self._seed_index(sae, metric="shift", distance_threshold_factor=0.8)
            # No report.html yet -> still "missing", even though the h5-side attrs are right.
            self.assertEqual(pipeline_completion(sae)[1], "missing")

            report_dir = sae / "report"
            report_dir.mkdir()
            (report_dir / "report.html").write_text("<html></html>")
            self.assertEqual(pipeline_completion(sae)[1], "done")

    def test_report_stale_under_a_superseded_clustering_configuration(self) -> None:
        with sae_dir() as sae:
            self._seed_index(sae, metric="dtw", distance_threshold_factor=0.8)  # DTW-era, superseded
            report_dir = sae / "report"
            report_dir.mkdir()
            (report_dir / "report.html").write_text("<html></html>")
            self.assertEqual(pipeline_completion(sae)[1], "stale")

    def test_unreadable_while_a_writer_holds_the_file_open(self) -> None:
        """A truncated/mid-write file raises `OSError` on open -- exactly what happens while a
        live build-index or analyze process still holds it open for writing. That is not
        evidence of corruption, just of something currently working on it, so it must read as
        "not done yet" rather than crash the caller."""
        with sae_dir() as sae:
            (sae / "feature_analysis.h5").write_bytes(b"not a valid hdf5 file")
            self.assertEqual(pipeline_completion(sae), ("unreadable", "unreadable"))
