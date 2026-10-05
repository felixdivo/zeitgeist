"""Smoke test for the one-file HTML report built from a synthetic ``feature_analysis.h5``.

Builds a tiny analysis file (every group + a stub ``sae_core_metrics.json`` / ``cfg.json``) and
checks that ``build_report`` renders a self-contained document with a nav pane, embedded plots,
the GIFT-Eval + compute-cost sections, and a Debug section that points at the artifacts rather
than copying them. The Chronos embedding figures need the real SAE weights + corpus, which are
absent here, so they degrade to skipped.

``TestLlmCostTable`` covers the captioning token-usage table the report renders. ``supporting/`` holds
vector figures only; the tables behind them are read back with ``zeitgeist features dump``
(``test_cli_features_dump.py``).
"""

import itertools
import json
import os
import re
import tempfile
import unittest
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import h5py
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from conftest import (
    ALTERNATING_TRACK,
    RUNS_TRACK,
    firing_totals,
    sae_dir,
    save_index,
    series_hit,
    write_activation_h5,
    write_cfg,
    write_gift_eval,
    write_locality,
    write_patch_clusters,
)

from zeitgeist.features.captioning import _aggregate_usage
from zeitgeist.features.latent_groups import FrequentDecoder
from zeitgeist.features.report import (
    _PIE_LABEL_MIN_GAP,
    _cluster_count_ticks,
    _color_by_property,
    _config_html,
    _frame_scope_palette,
    _frequent_ranked,
    _gift_eval_block,
    _hop_response_figure,
    _llm_cost_html,
    _locality_recipe_note,
    _nanmax_rows,
    _patch_pearson_r,
    _pie_figure,
    _profile_order,
    _raw_activation_figure,
    _spread_label_positions,
    _survival_ecdf_figure,
    _too_few_patches_note,
    build_report,
)
from zeitgeist.io import (
    read_group_attrs,
    record_stage_timing,
    save_caption_usage,
    save_positional_results,
    upsert_properties_columns,
)
from zeitgeist.paths import git_revision
from zeitgeist.report_html import FigureSink
from zeitgeist.saes.evaluation import CORE_METRICS_SCHEMA_VERSION

D_SAE = 12
DEAD = [3, 7, 11]
PATCH_SIZE = 16


def _minimal_analysis(sae: Path, *, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """The ``/properties`` + ``/locality`` fixture prefix shared by the full-report fixture
    (``_build_analysis_file``) and the placeholder-report test below: frequency_class/live_ids
    derivation, the first ``/properties`` upsert, and ``/locality``. Returns ``(is_live,
    live_ids)`` -- ``is_live`` stays a plain boolean dead/frequent split for the fixture's own
    ``np.where(is_live, ...)`` construction below; only common (never dense) is written to disk.
    """
    firing_rate = rng.random(D_SAE)
    firing_rate[DEAD] = 0.0
    is_live = (firing_rate > 0).astype(np.uint8)
    live_ids = np.nonzero(is_live)[0].astype(np.int64)

    upsert_properties_columns(
        sae,
        {
            "firing_rate": firing_rate,
            "mean_activation": firing_rate * 2,
            "max_activation": firing_rate * 6,
            "frequency_class": np.where(is_live, "common", "dead").astype(object),
            "hit_count": (firing_rate * 100).astype(np.int64),
        },
    )

    # Locality: sets root provenance + /locality + scope columns. hdf5_path is intentionally
    # nonexistent so the raw-activation embedding figure is skipped rather than read.
    scope = (np.arange(len(live_ids)) % 5).astype(np.int8)
    write_locality(
        sae,
        d_sae=D_SAE,
        scope_labels=["hop 0", "hop 1", "hop 2", "hop 3", "nonlocal"],
        feature_ids=live_ids,
        scope=scope,
        scores=rng.random((len(live_ids), 4)).astype(np.float32),
        example_counts=50,
        attrs={"max_hops": 3, "seed": 42, "examples_per_feature": 50, "rho": 0.9, "alpha": 0.05},
    )
    return is_live, live_ids


def _build_analysis_file(sae: Path) -> tuple[int, int]:
    """Build the fixture; returns the two live feature IDs that carry ``/patch_clusters`` rows
    and on-disk caption records, so callers can assert on them without re-deriving live IDs."""
    rng = np.random.default_rng(0)
    is_live, live_ids = _minimal_analysis(sae, rng=rng)

    labels = np.array(["mono", "duo", "poly", "", "mono", "duo", "poly", "", "mono", "duo", "poly", ""], dtype=object)
    status = np.array(["ok" if labels[i] else "dead" for i in range(D_SAE)], dtype=object)
    n_clusters_by_label = {"mono": 1, "duo": 2, "poly": 3, "": -1}
    upsert_properties_columns(
        sae,
        {
            "geometricity_label": labels,
            "geometricity_status": status,
            "geometricity_n_patches": np.where(is_live, 80, -1).astype(np.int64),
            "geometricity_n_clusters": np.array([n_clusters_by_label[label] for label in labels], dtype=np.int64),
            "geometricity_top1_frac": np.where(is_live, 0.6, np.nan),
            "geometricity_top2_frac": np.where(is_live, 0.2, np.nan),
        },
    )

    caption_status = np.where(is_live, "ok", "").astype(object)
    upsert_properties_columns(
        sae,
        {
            "caption_title": np.where(is_live, "a smooth downward slope", "").astype(object),
            "caption_status": caption_status,
            "fraction_captioned": np.where(is_live, 0.7, np.nan),
            "fraction_uncaptioned": np.where(is_live, 0.2, np.nan),
            "fraction_diverse": np.where(is_live, 0.1, np.nan),
        },
    )

    full_mean = np.full(D_SAE, np.nan)
    full_conc = np.full(D_SAE, np.nan)
    full_peak = np.full(D_SAE, -1, dtype=np.int64)
    full_class = np.array([""] * D_SAE, dtype=object)
    full_mean[live_ids] = rng.random(len(live_ids))
    full_conc[live_ids] = rng.random(len(live_ids))
    full_peak[live_ids] = rng.integers(0, 50, len(live_ids))
    full_class[live_ids] = rng.choice(["start", "mid", "end", "spread"], len(live_ids))
    save_positional_results(
        sae,
        feature_ids=live_ids,
        profiles=rng.random((len(live_ids), 50)),
        columns={
            "mean_position": full_mean,
            "concentration": full_conc,
            "peak_bin": full_peak,
            "position_class": full_class,
        },
        attrs={"n_bins": 50},
    )

    write_gift_eval(
        sae,
        per_config=pd.DataFrame(
            {
                "config": ["m4_weekly/W/short", "hospital/M/short"],
                "comparable": [True, True],
                "baseline_CRPS": [0.10, 0.20],
                "sae_CRPS": [0.11, 0.22],
                "rel_delta_pct": [10.0, 10.0],
                # Bookkeeping columns the report table curates out; keep at least one here so
                # the test can assert it's actually dropped, not just absent from the fixture.
                "n_instances": [40, 25],
                "univariate_path": ["m4_weekly", "hospital"],
            }
        ),
        aggregate={
            "comparable": {"geomean_crps_ratio": 1.10, "median_rel_delta_pct": 10.0, "mean_rel_delta_pct": 10.0}
        },
        warnings=["ran a subset only"],
    )

    # /patch_clusters: the persisted per-cluster detail behind geometricity + captions, and what
    # the feature browser reads. Two live features, one carrying a real cluster + a leftover
    # "diverse" bucket, the other a single real cluster.
    feat_a, feat_b = int(live_ids[0]), int(live_ids[1])
    cluster_rng = np.random.default_rng(1)
    write_patch_clusters(
        sae,
        [feat_a, feat_a, feat_b],
        ["cluster 0", "diverse", "cluster 0"],
        patch_size=PATCH_SIZE,
        n_patches=[60, 20, 80],
        fraction=[0.75, 0.25, 1.0],
        spread=[0.5, 1.2, 0.6],
        medoids=cluster_rng.normal(size=(3, PATCH_SIZE)).astype(np.float32),
        envelope_lo=cluster_rng.normal(size=(3, PATCH_SIZE)).astype(np.float32) - 1,
        envelope_hi=cluster_rng.normal(size=(3, PATCH_SIZE)).astype(np.float32) + 1,
        attrs={"patch_size": PATCH_SIZE, "metric": "dtw", "distance_threshold_factor": 0.7},
    )

    # A couple of on-disk caption records; `zeitgeist features dump captions` consolidates these on demand.
    for fid in (feat_a, feat_b):
        caption_dir = sae / "exploration" / "feature_captions" / f"feature_{fid}"
        caption_dir.mkdir(parents=True, exist_ok=True)
        (caption_dir / "caption.json").write_text(
            json.dumps({"feature_id": fid, "status": "ok", "title": "a smooth downward slope", "clustering": "dtw@0.7"})
        )

    record_stage_timing(sae, "build-index", 12.0)
    record_stage_timing(sae, "measure-locality", 305.0, extra={"devices": "4x GPU"})
    return feat_a, feat_b


def _write_stub_metadata(sae: Path) -> None:
    """The inference export's ``cfg.json`` (always ``architecture: "jumprelu"``, and no ``k`` or
    ``matryoshka_widths``, exactly like a real checkpoint's -- see ``zeitgeist.features.latent_groups``'s
    module docstring) and a ``sae_core_metrics.json``. Not writing a *training* ``cfg.json`` one
    directory up (the default for every fixture here) is what makes a checkpoint ungrouped."""
    write_cfg(sae, d_in=6, d_sae=D_SAE, hook="encoder_block_2")
    (sae / "sae_core_metrics.json").write_text(
        json.dumps(
            {
                "schema_version": CORE_METRICS_SCHEMA_VERSION,
                "created_at_utc": "2026-01-01T00:00:00+00:00",
                "checkpoint_path": str(sae),
                "summary": {
                    "total_tokens": 1000,
                    "mean_mse": 0.1,
                    "fvu": 0.2,
                    "mean_cosine": 0.95,
                    "explained_variance": 0.8,
                    "mean_l0": 10.5,
                    "median_l0": 11,
                },
                "topk_fvu_curve": {"4": 0.5, "8": 0.3, "16": 0.2},
                "l0_histogram": {"counts": [1, 2, 3, 4, 3, 2, 1, 0, 1, 0], "bin_edges": list(range(11))},
            }
        )
    )


def _rendered(sae: Path, *, prebuilt: bool = False) -> str:
    """The report's HTML for ``sae``: the full fixture (``prebuilt=True``: the test already wrote a
    partial one), the stub metadata, then ``build_report``."""
    if not prebuilt:
        _build_analysis_file(sae)
    _write_stub_metadata(sae)
    return build_report(sae).read_text(encoding="utf-8")


class TestFeatureReport(unittest.TestCase):
    """Full `build_report()` integration tests: build a synthetic `feature_analysis.h5` end
    to end and check the rendered HTML page directly -- sections present, placeholders for
    stages that never ran, and specific rendered content/ordering."""

    def test_build_report(self) -> None:
        with sae_dir() as sae:
            html = _rendered(sae)

            # Input maximization was never run: its section is still present, as a placeholder
            # badge with the specific "how to enable it" note (not just the word "optional" or
            # the section title, both of which are present in every report regardless).
            self.assertIn("Input maximization", html)
            self.assertIn("optional · not run", html)
            self.assertIn("--with-input-max", html)

            # Self-contained document with a nav pane and inline plots.
            self.assertIn("Feature analysis report", html)
            self.assertIn("<nav>", html)
            self.assertIn("data:image/svg+xml;base64", html)

            # The probing-dataset identity is in the header table, derived from hdf5_path (here
            # a nonexistent fixture path, so it falls back to the bare filename stem "corpus").
            self.assertIn("probing data", html)
            self.assertIn("<td>corpus</td>", html)
            # Key sections rendered from the synthetic data. Reconstruction quality and frequency
            # are two consecutive sections; geometricity and captioning share one "Geometricity"
            # section (with a "Captioning" sub-heading).
            for expected in (
                "Reconstruction &amp; sparsity",  # title is html.escape()'d, so "&" -> "&amp;"
                "Frequency",
                "Forecasting degradation",
                "Geometricity",
                "Captioning",
                "Compute cost",
            ):
                self.assertIn(expected, html)

            # GIFT-Eval's per-config table is curated: bookkeeping columns dropped, useful ones kept.
            self.assertNotIn("n_instances", html)
            self.assertNotIn("univariate_path", html)
            self.assertIn("baseline_CRPS", html)

            # /patch_clusters is present, so the feature browser renders right after "Geometricity".
            self.assertIn("Feature browser", html)
            self.assertIn('id="shape-data"', html)

            # supporting/ holds lossless vector figure copies and nothing else: the report mirrors
            # no table, it points at `zeitgeist features dump` (see test_cli_features_dump.py).
            supporting = sae / "report" / "supporting"
            self.assertTrue(list(supporting.glob("*.pdf")))
            self.assertFalse(list(supporting.glob("*.png")))
            self.assertEqual({path.suffix for path in supporting.iterdir()}, {".pdf"})
            self.assertIn("zeitgeist features dump", html)

    def test_whole_sae_persistence_and_duplication_render_for_a_flat_sae(self) -> None:
        """``firing_persistence`` and ``feature_duplication`` are new whole-SAE figures every
        report gets -- flat BatchTopK checkpoints included, not just Matryoshka/T-SAE ones with a
        "Latent groups" section. This fixture has no training cfg one directory up (see
        ``_write_stub_metadata``), so it is exactly the ungrouped case: no "Latent groups" section
        at all, but both new figures still render.

        Real SAE weights are unavailable in this fixture (see the module docstring), so
        ``load_frequent_decoder`` is patched with a synthetic one -- the same treatment
        ``test_embedding_section_shows_raw_activations_before_feature_directions`` gives
        ``_feature_direction_figure``, which is *also* patched away here so that patching in a
        decoder doesn't newly exercise the slow real UMAP/t-SNE projection path.
        """
        with sae_dir() as sae:
            feat_a, feat_b = _build_analysis_file(sae)

            # /firing_index: feat_a fires in contiguous runs (persistent, phi > 0), feat_b on
            # strict alternation (anti-persistent, phi < 0) -- either is enough to make
            # `persistence_by_latent` return a finite statistic. `firing_totals` reproduces
            # `_minimal_analysis`'s own live/dead split exactly (nonzero counts for every id not
            # in DEAD, zero for DEAD), so this does not flip any latent's frequency verdict.
            live_ids = [i for i in range(D_SAE) if i not in DEAD]
            target_examples = 4
            hits = {
                feat_a: [series_hit(100 + s, RUNS_TRACK) for s in range(target_examples)],
                feat_b: [series_hit(200 + s, ALTERNATING_TRACK) for s in range(target_examples)],
            }
            save_index(
                sae,
                hits,
                firing_totals(D_SAE, live_ids),
                target_examples=target_examples,
                n_tokens=len(RUNS_TRACK),
                hdf5_path="/nonexistent/corpus.hdf5",
                activation_key="encoder_block_2",
            )

            synthetic = FrequentDecoder(
                ids=np.array(live_ids, dtype=np.int64),
                weights=np.random.default_rng(1).normal(size=(len(live_ids), 6)),
            )
            with (
                patch("zeitgeist.features.report._feature_direction_figure", return_value=None),
                patch("zeitgeist.features.report.load_frequent_decoder", return_value=synthetic),
            ):
                html = _rendered(sae, prebuilt=True)

            self.assertNotIn("Latent groups", html)
            self.assertIn("firing_persistence", html)
            self.assertIn("feature_duplication", html)

    def test_optional_stages_render_placeholders_when_absent(self) -> None:
        """A report from an analysis file without any opt-in stage still shows those sections."""
        with sae_dir() as sae:
            is_live, _live_ids = _minimal_analysis(sae, rng=np.random.default_rng(0))

            # Geometricity ran (so "Geometricity" renders) but captions did not — this is what
            # exercises the inline "captions: not run" note under that section's "Captioning"
            # sub-heading, as opposed to GIFT-Eval / input-max, which never ran at all and so stay
            # their own placeholders.
            upsert_properties_columns(
                sae,
                {
                    "geometricity_label": np.where(is_live, "mono", "").astype(object),
                    "geometricity_status": np.where(is_live, "ok", "dead").astype(object),
                },
            )

            html = _rendered(sae, prebuilt=True)
            for title in ("Forecasting degradation (GIFT-Eval)", "Geometricity", "Input maximization"):
                self.assertIn(title, html)
            # Input-max is the only whole-section placeholder; GIFT-Eval is an inline note inside
            # Reconstruction & sparsity (like captions inside Geometricity), so "optional · not
            # run" below is only exercised via input-max.
            self.assertIn("optional · not run", html)
            self.assertIn("--with-gift-eval", html)
            # ...but "Geometricity" itself rendered (geometricity ran), with a "Captioning"
            # sub-heading carrying the inline note rather than a standalone section.
            self.assertIn("Captioning", html)
            self.assertIn("--with-captions", html)

            # No /patch_clusters group in this fixture, so the browser is skipped outright — no
            # placeholder, unlike the whole-section opt-in stages above.
            self.assertNotIn("Feature browser", html)

    def test_gift_eval_is_folded_into_reconstruction(self) -> None:
        """GIFT-Eval is an inline ``<h3 id='gift-eval'>`` subsection inside "Reconstruction &
        sparsity" (see ``_gift_eval_block``): its heading lives inside the reconstruction
        ``<section>``, the bulky per-config table is collapsed behind ``<details>`` there, and the
        headline/warnings stay outside the ``<details>`` so a skimming reader still sees them."""
        with sae_dir() as sae:
            html = _rendered(sae)  # /gift_eval has a per-config table + a warning

            match = re.search(r"<section id='reconstruction'>(.*?)</section>", html, re.DOTALL)
            self.assertIsNotNone(match, "no <section id='reconstruction'> found")
            reconstruction_section = match.group(1)
            self.assertIn("<h3 id='gift-eval'>", reconstruction_section)

            details_match = re.search(r"<details>.*?</details>", reconstruction_section, re.DOTALL)
            self.assertIsNotNone(details_match, "per-config table should be wrapped in <details>")
            details_body = details_match.group(0)
            self.assertIn("baseline_CRPS", details_body)

            # The fixture's gift-eval warning ("ran a subset only") must stay visible outside the
            # collapsed table, not buried where a skimming reader would miss it.
            self.assertIn("<b>Warnings:</b>", reconstruction_section)
            self.assertNotIn("<b>Warnings:</b>", details_body)

    def test_embedding_section_shows_raw_activations_before_feature_directions(self) -> None:
        """The raw-Chronos-activation figure renders first, the SAE-directions figure second.

        The real SAE weights + activation corpus needed to actually compute either figure are
        absent from this fixture (see the module docstring), so both private figure builders are
        patched to return distinctive markers instead — this isolates the render order in
        ``build_report`` from whether either figure can compute at all.
        """
        with sae_dir() as sae:
            _minimal_analysis(sae, rng=np.random.default_rng(0))

            with (
                patch("zeitgeist.features.report._raw_activation_figure", return_value="<!--RAW-FIG-MARKER-->"),
                patch("zeitgeist.features.report._feature_direction_figure", return_value="<!--DIR-FIG-MARKER-->"),
            ):
                html = _rendered(sae, prebuilt=True)

            self.assertIn("<!--RAW-FIG-MARKER-->", html)
            self.assertIn("<!--DIR-FIG-MARKER-->", html)
            self.assertLess(
                html.index("<!--RAW-FIG-MARKER-->"),
                html.index("<!--DIR-FIG-MARKER-->"),
                "raw activations must render before SAE feature directions",
            )
            # The context prose mentions raw activations first. It names the model and width it
            # actually read, from the stub cfg.json, rather than a hardcoded Chronos-2.
            context_pos = html.index("Two views of the 6-d amazon/chronos-2 block-embedding space")
            raw_mention = html.index("raw token activations", context_pos)
            direction_mention = html.index("learned feature directions", context_pos)
            self.assertLess(raw_mention, direction_mention)

    def test_too_few_patches_cutoff_named_above_status_table(self) -> None:
        """The status table names its ``too_few_patches`` cutoff, reading the numbers from
        ``/patch_clusters``' attrs rather than hardcoding them."""
        with sae_dir() as sae:
            is_live, live_ids = _minimal_analysis(sae, rng=np.random.default_rng(0))
            upsert_properties_columns(
                sae,
                {
                    "geometricity_label": np.where(is_live, "mono", "").astype(object),
                    "geometricity_status": np.where(is_live, "ok", "too_few_patches").astype(object),
                },
            )
            write_patch_clusters(
                sae,
                [int(live_ids[0])],
                patch_size=PATCH_SIZE,
                n_patches=80,
                attrs={
                    "patch_size": PATCH_SIZE,
                    "metric": "dtw",
                    "min_patches": 50,
                    "max_patches": 1000,
                    "distance_threshold_factor": 0.7,
                },
            )

            html = _rendered(sae, prebuilt=True)
            self.assertIn("too_few_patches", html)
            self.assertIn("fewer than 50 activating patches", html)
            self.assertIn("at most 1000 patches per latent", html)
            self.assertIn("DTW", html)
            self.assertIn("0.7", html)

    def test_too_few_patches_note_falls_back_when_attrs_missing(self) -> None:
        """No ``/patch_clusters`` group (or one without ``min_patches``) renders no sentence at
        all, rather than a broken one — the status table's plain current wording."""
        with sae_dir() as sae:
            self.assertEqual(_too_few_patches_note(sae), "")

            write_patch_clusters(sae, [0], patch_size=PATCH_SIZE, attrs={"patch_size": PATCH_SIZE, "metric": "dtw"})
            # (no min_patches attr)
            self.assertEqual(_too_few_patches_note(sae), "")


class TestRawActivationFigureCache(unittest.TestCase):
    """The raw-activation embedding figure is cached once per corpus (beside it, or beside the
    report when the corpus directory is read-only), keyed on everything it depends on: the corpus
    (path, size, mtime), activation key, seed, sample size and figure version."""

    @staticmethod
    def _write_corpus(path: Path, *, n_series: int = 40, n_tokens: int = 8, d_in: int = 6, seed: int = 0) -> None:
        """A tiny real HDF5 corpus ``ActivationHDF5Store`` can open, in the LEGACY dump layout: no
        ``n_special`` attr and two trailing structural columns (the ``+2``) that the reader drops.
        Current dumps drop those at capture time."""
        rng = np.random.default_rng(seed)
        write_activation_h5(
            path, rng.standard_normal((n_series, n_tokens + 2, d_in)), key="encoder_block_2", n_special=None
        )

    @staticmethod
    def _stamp_provenance(sae: Path, *, hdf5_path: Path) -> None:
        """The minimal root attrs ``read_root_provenance`` (and so ``_raw_activation_figure``)
        needs -- writing them directly rather than through ``save_locality_results`` keeps this
        test from depending on locality's own (unrelated) required arrays."""
        with h5py.File(sae / "feature_analysis.h5", "a") as f:
            f.attrs["hdf5_path"] = str(hdf5_path)
            f.attrs["activation_key"] = "encoder_block_2"

    @staticmethod
    def _fake_embedding_figure(*_args, **_kwargs):
        """A real (tiny, cheap) figure ``sink.embed`` can savefig/close -- standing in for the
        real PCA/t-SNE/UMAP figure so this tests the cache plumbing, not sklearn/umap."""
        return plt.figure()

    @contextmanager
    def _setup(self) -> Iterator[tuple[Path, Path, FigureSink, object]]:
        with (
            tempfile.TemporaryDirectory() as tmp,
            sae_dir() as sae,
            patch("zeitgeist.features.report._embedding_figure", side_effect=self._fake_embedding_figure) as mock,
        ):
            corpus = Path(tmp) / "corpus.h5"
            self._write_corpus(corpus)
            self._stamp_provenance(sae, hdf5_path=corpus)
            yield corpus, sae, FigureSink(sae / "report" / "supporting"), mock

    @staticmethod
    def _entries(directory: Path) -> list[str]:
        return sorted(p.name for p in directory.glob("*embedding_raw_activations_*"))

    def test_a_second_checkpoint_on_the_same_corpus_reuses_the_shared_cache(self) -> None:
        with self._setup() as (corpus, sae_a, sink_a, mock), sae_dir() as sae_b:
            first = _raw_activation_figure(sae_a, seed=7, sink=sink_a)
            self.assertIsNotNone(first)
            self.assertEqual(mock.call_count, 1)
            shared = corpus.parent / ".report_cache"
            self.assertEqual(len(self._entries(shared)), 2)  # the figure's HTML and its PDF
            self.assertEqual(self._entries(sink_a.supporting_dir), [])  # nothing per report

            self._stamp_provenance(sae_b, hdf5_path=corpus)
            sink_b = FigureSink(sae_b / "report" / "supporting")
            second = _raw_activation_figure(sae_b, seed=7, sink=sink_b)
            self.assertEqual(mock.call_count, 1)  # a hit never rebuilds the figure
            self.assertEqual(first, second)
            self.assertTrue((sink_b.supporting_dir / "embedding_raw_activations.pdf").exists())

    def test_superseded_entries_are_replaced_including_old_key_files(self) -> None:
        with self._setup() as (corpus, sae, sink, mock):
            shared = corpus.parent / ".report_cache"
            shared.mkdir()
            for suffix in (".html", ".pdf"):  # an entry written under the pre-fix key scheme
                (shared / f"embedding_raw_activations_0123456789abcdef{suffix}").write_text("stale")
            _raw_activation_figure(sae, seed=1, sink=sink)
            self.assertIsNotNone(_raw_activation_figure(sae, seed=2, sink=sink))
            self.assertEqual(mock.call_count, 2)  # a different seed is not served the other's entry
            entries = self._entries(shared)
            self.assertEqual(len(entries), 2)
            self.assertNotIn("embedding_raw_activations_0123456789abcdef.html", entries)

    def test_a_rewritten_corpus_is_not_served_the_old_figure(self) -> None:
        with self._setup() as (corpus, sae, sink, mock):
            _raw_activation_figure(sae, seed=7, sink=sink)
            stat = corpus.stat()
            self._write_corpus(corpus, seed=1)
            os.utime(corpus, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
            _raw_activation_figure(sae, seed=7, sink=sink)
            self.assertEqual(mock.call_count, 2)

    def test_an_unwritable_corpus_directory_falls_back_to_the_report(self) -> None:
        with (
            self._setup() as (corpus, sae, sink, mock),
            patch("zeitgeist.features.report.os.access", return_value=False),
        ):
            first = _raw_activation_figure(sae, seed=7, sink=sink)
            self.assertFalse((corpus.parent / ".report_cache").exists())
            self.assertEqual(len(self._entries(sink.supporting_dir)), 1)  # the hidden HTML entry
            self.assertEqual(first, _raw_activation_figure(sae, seed=7, sink=sink))
            self.assertEqual(mock.call_count, 1)


class TestSpreadLabelPositions(unittest.TestCase):
    """Unit coverage for the pie-leader-label declutter helper behind ``_pie_figure``."""

    def test_empty_and_singleton_are_unchanged(self) -> None:
        self.assertEqual(_spread_label_positions([], 0.22), [])
        self.assertEqual(_spread_label_positions([0.5], 0.22), [0.5])

    def test_already_separated_input_is_unchanged(self) -> None:
        """Anchors already ``min_gap`` apart or further must not be nudged at all."""
        ys = [-0.9, -0.3, 0.1, 0.6, 0.95]
        out = _spread_label_positions(ys, 0.22)
        for original, adjusted in zip(ys, out, strict=True):
            self.assertAlmostEqual(original, adjusted, places=9)

    def test_tightly_clustered_input_spreads_to_at_least_min_gap(self) -> None:
        """The thing this helper exists to fix: labels stacked closer than ``min_gap`` must end up
        separated by at least that much once spread, or they render as one unreadable smear."""
        min_gap = 0.22
        ys = [0.01, 0.02, 0.0, 0.015, 0.005]
        out = _spread_label_positions(ys, min_gap)
        ordered = sorted(out)
        for a, b in itertools.pairwise(ordered):
            self.assertGreaterEqual(b - a, min_gap - 1e-9)

    def test_real_locality_scope_pie_anchors_get_separated(self) -> None:
        """The real case that motivates the helper: the locality-scope pie splits 96.1 / 2.1 / 1.0
        / 0.5 / 0.3 per cent, so the four small wedges' label anchors land within ~0.07 of each
        other on the unit circle (the last four values below) while the dominant wedge sits far
        away — every consecutive gap must still reach ``_PIE_LABEL_MIN_GAP`` after spreading."""
        ys = [-0.95, 0.90, 0.93, 0.95, 0.97]
        out = _spread_label_positions(ys, _PIE_LABEL_MIN_GAP)
        ordered = sorted(out)
        for a, b in itertools.pairwise(ordered):
            self.assertGreaterEqual(b - a, _PIE_LABEL_MIN_GAP - 1e-9)

    def test_input_order_is_preserved(self) -> None:
        """The i-th output corresponds to ``ys[i]`` — callers (``_pie_figure``) zip the result back
        against the original wedge labels by index, so the ranking of outputs must match the
        ranking of inputs even when spreading reorders who ends up closest to whom in value."""
        ys = [0.4, -0.8, 0.05, 0.05, -0.1]
        out = _spread_label_positions(ys, 0.22)
        rank_in = sorted(range(len(ys)), key=lambda i: ys[i])
        rank_out = sorted(range(len(out)), key=lambda i: out[i])
        self.assertEqual(rank_in, rank_out)

    def test_mean_is_preserved(self) -> None:
        """The spread block is re-centered on the anchors' original mean rather than left drifted
        off one end — otherwise the labels would walk progressively away from their wedges."""
        ys = [0.01, 0.02, 0.0, 0.015, 0.005, 0.9]
        out = _spread_label_positions(ys, 0.22)
        self.assertAlmostEqual(sum(out) / len(out), sum(ys) / len(ys), places=9)


@contextmanager
def _pie_axes() -> Iterator[plt.Axes]:
    """A fresh axes for one ``_pie_figure`` call; its figure is closed afterwards."""
    fig, ax = plt.subplots()
    try:
        yield ax
    finally:
        plt.close(fig)


class TestPieFigure(unittest.TestCase):
    """Unit coverage for the wedge-annotation helper shared by every pie chart in the report."""

    def test_pie_annotations_carry_count_and_percentage(self) -> None:
        """Every slice — however thin — must get a leader-line annotation naming its label, exact
        count, and percentage. This is the regression guard for a sliver silently losing its label,
        which is exactly what matplotlib's built-in ``autopct`` does once a wedge gets too thin to
        hold text (the real locality-scope pie has a 0.3% wedge that this class is named for)."""
        labels = ["mono", "duo", "other", "sliver"]
        values = [354, 114, 395, 3]  # real geometricity split + a deliberately tiny 4th category
        colors = ["#4C78A8", "#F58518", "#54A24B", "#B279A2"]
        total = sum(values)

        with _pie_axes() as ax:
            _pie_figure(ax, labels, values, colors)

            # ax.pie() itself leaves behind one empty Text per wedge (labels=None, autopct=None);
            # our leader-line labels are the non-empty Annotation artists layered on top of those.
            annotations = [t for t in ax.texts if t.get_text()]
            self.assertEqual(len(annotations), len(labels))  # one annotation per slice, none dropped
            percentages = []
            for label, count, annotation in zip(labels, values, annotations, strict=True):
                text = annotation.get_text()
                # The pie's leader labels are Title-Cased for display (see report_html.title_case),
                # so the label appears capitalized rather than verbatim.
                self.assertIn(label.capitalize(), text)
                self.assertIn(str(count), text)
                match = re.search(r"\(([\d.]+)%\)", text)
                self.assertIsNotNone(match, f"no percentage found in {text!r}")
                percentages.append(float(match.group(1)))
            self.assertAlmostEqual(sum(percentages), 100.0, delta=0.5)

            # The tiny slice (0.3% of the total) is the whole point: it must still be annotated.
            sliver_text = annotations[labels.index("sliver")].get_text()
            self.assertIn("Sliver", sliver_text)
            self.assertIn("3", sliver_text)
            self.assertIn(f"{100 * 3 / total:.1f}%", sliver_text)

    def test_a_negative_slice_is_dropped_and_percentages_still_sum_to_100(self) -> None:
        """A category can go negative -- e.g. ``_locality_figures`` splitting "too few examples"
        out of "nonlocal" by subtracting a count that (see ``TestUntestableNeverExceedsNonlocalBucket`` in ``test_features_summary.py``)
        should never exceed it, but if it ever did. The total must come from the positive slices
        actually drawn, not from summing the raw values before the negative one is dropped, or the
        remaining labels' percentages are inflated by a too-small denominator and no longer agree
        with the wedge geometry."""
        labels = ["hop 0", "nonlocal", "too few examples"]
        values = [80, -5, 25]  # the pathological case: a slice driven negative upstream
        colors = ["#4C78A8", "#F58518", "#B279A2"]

        with _pie_axes() as ax:
            _pie_figure(ax, labels, values, colors)
            annotations = [t.get_text() for t in ax.texts if t.get_text()]
            self.assertEqual(len(annotations), 2)  # the negative slice draws no wedge
            percentages = [float(re.search(r"\(([\d.]+)%\)", text).group(1)) for text in annotations]
            self.assertAlmostEqual(sum(percentages), 100.0, delta=0.5)

    def test_a_wedge_on_the_horizontal_still_draws(self) -> None:
        """Leader lines run horizontally out of the text, so a wedge whose mid-angle is itself
        horizontal used to hand matplotlib two parallel lines and raise ``Given lines do not
        intersect``. Two equal slices reach that, and so does any empty category once the
        categories are reindexed to a fixed order — which is how every pie here is built."""
        for values in ([1, 1], [9, 0, 0, 3], [5, 0, 5]):
            with self.subTest(values=values), _pie_axes() as ax:
                _pie_figure(ax, [f"c{i}" for i in range(len(values))], values, ["#4C78A8"] * len(values))
                annotated = [t.get_text() for t in ax.texts if t.get_text()]
                # An empty category has no wedge to point at, so it is dropped rather than
                # labelled "— 0 (0.0%)".
                self.assertEqual(len(annotated), sum(1 for v in values if v))


class TestFrequentRanked(unittest.TestCase):
    """Unit coverage for the dead-latent filter behind the firing-rank figure."""

    def test_frequent_ranked_excludes_dead(self) -> None:
        """Regression guard for the wide firing-rank figure quietly re-admitting dead latents:
        ``_frequent_ranked`` must drop exact-zero and NaN firing rates and keep only genuinely
        firing ones (its no-``frequency_class`` fallback), sorted busiest-first."""
        frame = pd.DataFrame(
            {
                "feature_id": [0, 1, 2, 3, 4, 5],
                "firing_rate": [0.5, 0.0, np.nan, 0.02, 0.0, 0.9],
            }
        )
        ranked = _frequent_ranked(frame)
        self.assertEqual(list(ranked["feature_id"]), [5, 0, 3])
        self.assertEqual(list(ranked["firing_rate"]), [0.9, 0.5, 0.02])


class TestSurvivalEcdfCaption(unittest.TestCase):
    """The caption under the survival ECDF must describe the curve drawn beside it.

    The curve is built from the latents with a finite score; the caption used to divide by
    *every* latent and score an unmeasured one as a failure (``nan >= bar`` is ``False``), so on a
    half-measured SAE the two disagreed by a factor of two -- and the caption then editorialized
    on its own wrong number.
    """

    @staticmethod
    def _caption(scores: np.ndarray, bars: np.ndarray | None, n: int = 10) -> str:
        """``n`` scored examples per latent, as ``/locality/example_counts`` would record."""
        counts = None if bars is None else np.full(len(scores), n, dtype=np.int64)
        with sae_dir() as sae:
            sink = FigureSink(sae / "supporting")
            rendered = _survival_ecdf_figure(scores, bars, counts, sink)
        match = re.search(r"<figcaption>(.*?)</figcaption>", rendered, re.S)
        assert match is not None, "the figure carries no caption"
        return match.group(1)

    def test_unmeasured_latents_are_not_counted_as_failures(self) -> None:
        scores = np.array([[0.9], [np.nan], [np.nan], [0.2]], dtype=np.float32)
        caption = self._caption(scores, np.full(4, 0.5))
        # The hop-0 curve is drawn from the two finite points, one of which clears 0.5.
        self.assertIn("50.0%", caption)
        self.assertIn("2 measured latents", caption)
        self.assertNotIn("25.0%", caption)

    def test_caption_share_equals_the_share_read_off_the_curve(self) -> None:
        rng = np.random.default_rng(3)
        successes = rng.integers(0, 11, size=(40, 2))
        scores = (successes / 10).astype(np.float32)  # k/n, stored float32 as /locality/scores is
        scores[rng.random(40) < 0.4, 0] = np.nan
        measured = np.isfinite(scores[:, 0])
        expected = 100 * float((successes[measured, 0] >= 5).mean())
        self.assertIn(f"{expected:.1f}%", self._caption(scores, np.full(40, 0.5)))

    def test_a_latent_exactly_on_its_bar_clears_it_despite_float32_storage(self) -> None:
        """9 of 10 survived and the critical count is 9: local. ``float32(0.9)`` is just below
        the float64 bar 0.9, so a fraction comparison used to call it a failure."""
        scores = np.array([[0.9], [0.9]], dtype=np.float32)
        self.assertLess(float(scores[0, 0]), 0.9)  # the round-down this guards against
        self.assertIn("100.0%", self._caption(scores, np.full(2, 0.9)))

    def test_every_latent_is_measured_against_its_own_bar(self) -> None:
        """A latent with fewer indexed examples is held to a higher surviving *fraction*."""
        scores = np.array([[0.95], [0.95]], dtype=np.float32)
        caption = self._caption(scores, np.array([0.90, 0.99]), n=100)
        self.assertIn("50.0%", caption)  # only the latent with the lower bar clears it
        self.assertIn("across latents", caption)  # and the spread is stated, not averaged away

    def test_no_bar_on_file_leaves_the_caption_unqualified(self) -> None:
        self.assertNotIn("%", self._caption(np.array([[0.4], [0.6]], dtype=np.float32), None))


class TestScopeColoring(unittest.TestCase):
    """Every figure colored by locality scope reads a scope as the same color."""

    def test_the_embedding_uses_the_shared_palette_and_keeps_unclassified_latents(self) -> None:
        frame = pd.DataFrame(
            {
                "feature_id": np.arange(6),
                "scope_label": np.array(["hop 2", "", "nonlocal", "hop 0", "hop 2", "hop 1"], dtype=object),
            }
        )
        ids = np.array([0, 1, 2, 4])  # a subsample missing "hop 0" and "hop 1"
        palette, labels, label = _color_by_property(frame, ids)
        shared = _frame_scope_palette(frame)
        self.assertEqual(label, "locality scope")
        # Same color per scope as the rank plot/pie, even though the subsample lacks two scopes.
        for scope in ("hop 2", "nonlocal"):
            self.assertEqual(palette[scope], shared[scope])
        # The unlabelled latent is drawn as "unclassified", not dropped.
        self.assertEqual(labels.tolist(), ["hop 2", "unclassified", "nonlocal", "hop 2"])
        self.assertEqual(next(iter(palette)), "unclassified")  # drawn first, so beneath the rest


class TestHopResponse(unittest.TestCase):
    def test_a_hop_nobody_was_measured_at_renders_without_warnings(self) -> None:
        scores = np.array([[0.2, np.nan, 0.8], [0.4, np.nan, 0.9]], dtype=np.float32)
        with sae_dir() as sae, warnings.catch_warnings():
            warnings.simplefilter("error")
            rendered = _hop_response_figure(scores, FigureSink(sae / "supporting"))
        self.assertIn("locality_hop_response", rendered)


class TestLocalityRecipeNote(unittest.TestCase):
    """The scope column is only interpretable next to the recipe that produced it."""

    def test_the_report_names_the_recipe_in_its_locality_section(self) -> None:
        with sae_dir() as sae:
            _minimal_analysis(sae, rng=np.random.default_rng(0))
            note = _locality_recipe_note(sae)
        self.assertIn("Recipe:", note)
        self.assertIn("examples per latent", note)

    def test_attrs_are_escaped_rather_than_interpolated_as_markup(self) -> None:
        with sae_dir() as sae:
            write_locality(
                sae,
                d_sae=4,
                scope_labels=["hop 0"],
                feature_ids=[0],
                attrs={
                    "perturbation_json": json.dumps({"kind": "<script>alert(1)</script>"}),
                    "example_selection": "<b>strongest</b>",
                    "examples_per_feature": 298,
                },
            )
            note = _locality_recipe_note(sae)
        self.assertNotIn("<script>", note)
        self.assertNotIn("<b>", note)
        self.assertIn("&lt;script&gt;", note)

    def test_an_absent_locality_group_says_nothing(self) -> None:
        self.assertEqual(_locality_recipe_note(Path("/nonexistent/sae")), "")


class TestGiftEvalBlock(unittest.TestCase):
    """R3: the report must say which sweep produced the headline number, now that
    ``features analyze`` stamps ``gift_eval_datasets``/``gift_eval_terms`` onto ``/gift_eval``."""

    def test_the_sweep_is_named_when_the_attrs_are_present(self) -> None:
        with sae_dir() as sae:
            write_gift_eval(sae, attrs={"gift_eval_datasets": "all", "gift_eval_terms": "short medium"})
            html_text = _gift_eval_block(sae, FigureSink(sae / "supporting"), {})
        self.assertIn("Sweep:", html_text)
        self.assertIn("datasets=<code>all</code>", html_text)
        self.assertIn("terms=<code>short medium</code>", html_text)

    def test_an_older_file_without_the_attrs_names_no_sweep(self) -> None:
        """A file written before this fix recorded no sweep -- the block must degrade quietly,
        not claim a sweep it cannot name."""
        with sae_dir() as sae:
            write_gift_eval(sae)
            html_text = _gift_eval_block(sae, FigureSink(sae / "supporting"), {})
        self.assertNotIn("Sweep:", html_text)


class TestClusterCountTicks(unittest.TestCase):
    """Unit coverage for the tick-thinning helper behind the shape-cluster-count histogram."""

    def test_no_thinning_needed_keeps_every_integer(self) -> None:
        self.assertEqual(_cluster_count_ticks(5), [0, 1, 2, 3, 4, 5])

    def test_thins_to_at_most_max_ticks(self) -> None:
        ticks = _cluster_count_ticks(100)
        self.assertLessEqual(len(ticks), 21)  # max_ticks=20 plus a possible appended max
        self.assertEqual(ticks[0], 0)

    def test_last_tick_always_conveys_the_maximum(self) -> None:
        for top in (5, 19, 20, 21, 63, 100, 863):
            ticks = _cluster_count_ticks(top)
            self.assertEqual(ticks[-1], top, f"top={top}")
            self.assertEqual(ticks, sorted(set(ticks)))  # strictly increasing, no duplicates

    def test_custom_max_ticks(self) -> None:
        ticks = _cluster_count_ticks(100, max_ticks=10)
        self.assertLessEqual(len(ticks), 11)
        self.assertEqual(ticks[-1], 100)


class TestNanTolerantFigureMath(unittest.TestCase):
    """AGENTS.md: series carry NaNs, so a figure's reductions must not be poisoned by one."""

    def test_one_missing_sample_does_not_drop_a_feature_from_the_recovery_figure(self) -> None:
        patch = np.linspace(0, 1, 16)
        self.assertAlmostEqual(_patch_pearson_r(patch, patch[None, :]), 1.0, places=9)
        holed = patch.copy()
        holed[3] = np.nan
        r = _patch_pearson_r(holed, patch[None, :])
        self.assertTrue(np.isfinite(r), "a single NaN silently removed the feature from the figure")
        self.assertAlmostEqual(r, 1.0, places=9)

    def test_best_of_several_medoids_ignores_the_undefined_one(self) -> None:
        patch = np.sin(np.linspace(0, np.pi, 16))
        medoids = np.vstack([np.full(16, np.nan), -patch, patch])
        self.assertAlmostEqual(_patch_pearson_r(patch, medoids), 1.0, places=9)

    def test_no_overlap_is_undefined_rather_than_wrong(self) -> None:
        patch = np.array([1.0, 2.0, np.nan, np.nan])
        medoid = np.array([[np.nan, np.nan, 3.0, 4.0]])
        self.assertTrue(np.isnan(_patch_pearson_r(patch, medoid)))

    def test_heatmap_row_normalization_survives_a_missing_bin(self) -> None:
        largest = _nanmax_rows(np.array([[1.0, np.nan, 4.0], [0.0, 0.0, 0.0]]))
        self.assertEqual(largest.shape, (2, 1))
        self.assertEqual(float(largest[0, 0]), 4.0)  # not NaN, so the row is drawn rather than blank
        self.assertEqual(float(largest[1, 0]), 0.0)

    def test_an_all_missing_row_normalizes_to_zero_not_nan(self) -> None:
        self.assertEqual(float(_nanmax_rows(np.full((1, 3), np.nan))[0, 0]), 0.0)


class TestProfileOrder(unittest.TestCase):
    """Heatmap row order must be reproducible: every unmeasured latent shares one sentinel."""

    def test_unmeasured_latents_keep_their_input_order(self) -> None:
        feature_ids = np.arange(6)
        frame = pd.DataFrame({"feature_id": feature_ids, "mean_position": [np.nan] * 5 + [0.1]})
        order = _profile_order(frame, feature_ids, np.zeros((6, 4)))
        self.assertEqual(order.tolist(), [5, 0, 1, 2, 3, 4])

    def test_the_profile_fallback_tolerates_a_missing_bin(self) -> None:
        profiles = np.array([[0.0, 0.0, 1.0], [1.0, np.nan, 0.0]])
        order = _profile_order(pd.DataFrame({"feature_id": [0, 1]}), np.array([0, 1]), profiles)
        # The second profile's mass sits at the start even with a hole in it, so it sorts first.
        self.assertEqual(order.tolist(), [1, 0])


class TestConfigHtmlGitProvenance(unittest.TestCase):
    """``_config_html`` reads directly from ``provenance``, so these hit it without needing a
    real ``feature_analysis.h5`` on disk — a nonexistent ``sae_dir`` just means every other group's
    ``read_group_attrs`` comes back empty, which is fine."""

    def setUp(self) -> None:
        self.current = git_revision()
        if self.current is None:
            self.skipTest("git unavailable in this environment")

    def test_stored_commit_shown_without_duplicate_when_it_matches_render_time(self) -> None:
        html = _config_html(Path("/nonexistent/sae"), {"sae_path": "x", "git_commit": self.current}, {})
        self.assertIn("git_commit", html)
        self.assertIn(self.current, html)
        self.assertNotIn("report render", html)

    def test_render_time_fallback_shown_when_no_commit_was_ever_stamped(self) -> None:
        html = _config_html(Path("/nonexistent/sae"), {"sae_path": "x"}, {})
        self.assertIn("git_commit (report render)", html)
        self.assertIn(self.current, html)

    def test_both_rows_shown_when_stored_and_rendered_commits_differ(self) -> None:
        html = _config_html(Path("/nonexistent/sae"), {"sae_path": "x", "git_commit": "deadbeefcafe"}, {})
        self.assertIn("deadbeefcafe", html)
        self.assertIn("git_commit (report render)", html)
        self.assertIn(self.current, html)


class TestLatentGroupsSection(unittest.TestCase):
    """The report's "Latent groups" section, and the header fix that motivated it: a Matryoshka/
    T-SAE checkpoint's inference-export ``cfg.json`` always says ``architecture: "jumprelu"`` (see
    ``zeitgeist.features.latent_groups``'s module docstring), and the header used to read straight from it.
    """

    def test_a_grouped_checkpoint_gets_the_section_and_the_true_architecture(self) -> None:
        with sae_dir() as sae:
            # The TRAINING cfg.json one directory above ``sae`` is what ``true_architecture()`` /
            # ``read_latent_groups()`` read; the inference cfg.json inside ``sae`` (written by
            # ``_rendered``) keeps saying "jumprelu".
            write_cfg(
                sae.parent,
                d_in=6,
                d_sae=D_SAE,
                architecture="tsae",
                hook=None,
                model=None,
                k=4.0,
                matryoshka_widths=[6, D_SAE],
            )

            html = _rendered(sae)

            self.assertIn("href='#latent-groups'", html)
            self.assertIn("id='latent-groups'", html)
            self.assertIn("Latent groups", html)
            # The header shows the TRUE (training-cfg) architecture, not the rewritten "jumprelu"
            # the inference cfg.json actually holds on disk.
            self.assertIn("<td>architecture</td><td>tsae</td>", html)
            self.assertNotIn("<td>architecture</td><td>jumprelu</td>", html)
            # k=4.0 in the training cfg renders as a bare int, not "4.0".
            self.assertIn("<td>k</td><td>4</td>", html)
            # groups row: sizes (6/6), not the stored cumulative boundaries (6/12).
            self.assertIn("<td>groups</td><td>2 groups: 6/6</td>", html)

    def test_an_ungrouped_checkpoint_gets_no_latent_groups_section(self) -> None:
        """The flat-SAE control: no training cfg one directory up at all (see
        ``_write_stub_metadata``) means ``read_latent_groups`` returns ``None``, so the section is
        skipped outright -- no placeholder, no empty "groups" header row."""
        with sae_dir() as sae:
            html = _rendered(sae)

            self.assertNotIn("Latent groups", html)
            self.assertNotIn("<td>groups</td>", html)


class TestPrefixFvuCurve(unittest.TestCase):
    """The Matryoshka/T-SAE nested-prefix decode curve beside the top-k one, in Reconstruction &
    sparsity -- absent (no figure, no placeholder) when ``prefix_fvu_curve`` is empty (a flat SAE,
    or a checkpoint whose core metrics predate it), present with its recipe note otherwise.
    """

    @staticmethod
    def _metrics(prefix_fvu_curve: dict[int, float]):
        from zeitgeist.saes.evaluation import CoreEvalMetrics

        return CoreEvalMetrics(
            summary={"fvu": 0.2, "median_l0": 4},
            topk_fvu_curve={4: 0.5, 8: 0.3},
            l0_counts=np.array([1, 2, 3]),
            l0_bin_edges=np.array([0.0, 1.0, 2.0, 3.0]),
            prefix_fvu_curve=prefix_fvu_curve,
        )

    def test_the_curve_and_its_recipe_note_render_when_present(self) -> None:
        from zeitgeist.features.report import _reconstruction_html

        with sae_dir() as sae:
            html = _reconstruction_html(self._metrics({6: 0.4, 12: 0.2}), sae, FigureSink(sae / "supporting"), {})
        self.assertIn("reconstruction_prefix_fvu", html)
        self.assertIn("FVU(w)", html)
        self.assertIn("Matryoshka", html)

    def test_no_curve_means_no_figure_and_no_placeholder(self) -> None:
        from zeitgeist.features.report import _reconstruction_html

        with sae_dir() as sae:
            html = _reconstruction_html(self._metrics({}), sae, FigureSink(sae / "supporting"), {})
        self.assertNotIn("reconstruction_prefix_fvu", html)
        self.assertNotIn("FVU(w)", html)


class TestDebugSection(unittest.TestCase):
    """The Debug section points at artifacts that exist."""

    def test_the_debug_table_only_names_files_that_exist(self) -> None:
        """Every path the Debug table names resolves — no row for an artifact that was never written."""
        with sae_dir() as sae:
            debug = _rendered(sae).split("id='debug'", 1)[1]
            named = re.findall(r"<td>([\w./*-]+)</td>", debug)
            self.assertIn("feature_analysis.h5", named)
            for name in named:
                self.assertTrue(list(sae.glob(name)), f"Debug table names {name}, which is not on disk")
            # input-max never ran in this fixture, so its pointer row must not be there.
            self.assertNotIn("exploration/input_maximization/", named)


def _empty_analysis(tmp: str) -> Path:
    """A minimal ``feature_analysis.h5`` the cost table can be read out of."""
    sae = Path(tmp) / "sae"
    sae.mkdir()
    with h5py.File(sae / "feature_analysis.h5", "w") as file:
        file.require_group("properties")
    return sae


class TestLlmCostTable(unittest.TestCase):
    """The usage written by the captioning stage must survive the trip into the report."""

    def test_round_trip_into_the_report_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sae = _empty_analysis(tmp)
            self.assertEqual(_llm_cost_html(sae), "", "no captioning stage -> no cost table")

            save_caption_usage(
                sae,
                _aggregate_usage(
                    [
                        {
                            "model": "gpt-5.6-luna",
                            "effort": "medium",
                            "usage": {"input_tokens": 1234, "output_tokens": 56},
                        }
                    ]
                ),
            )
            html = _llm_cost_html(sae)
            self.assertIn("gpt-5.6-luna (medium)", html)
            self.assertIn("1,234", html)
            self.assertIn("est. dollars", html)
            self.assertIn("$", html)

    def test_unpriced_model_renders_na_rather_than_a_wrong_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sae = _empty_analysis(tmp)
            save_caption_usage(
                sae,
                _aggregate_usage([{"model": "mystery-model", "effort": "low", "usage": {"input_tokens": 10}}]),
            )
            self.assertIn("n/a", _llm_cost_html(sae))

    def test_config_round_trips_onto_the_captions_group_attrs(self) -> None:
        """The captioning stage's own knobs (model/effort/max_clusters/clustering marker), not
        just token usage, must survive into ``/captions``' attrs -- the "Run configuration"
        section reads them straight from there, so a drift here would silently blank that part
        of the report rather than raise."""
        with tempfile.TemporaryDirectory() as tmp:
            sae = _empty_analysis(tmp)
            save_caption_usage(
                sae,
                _aggregate_usage([{"model": "gpt-5.6-luna", "effort": "medium", "usage": {"input_tokens": 1}}]),
                config={
                    "model": "gpt-5.6-luna",
                    "effort": "medium",
                    "max_clusters": 20,
                    "clustering": "shift1@0.8/average/floor=0.05/mad=inf",
                },
            )
            attrs = read_group_attrs(sae, "captions")
            self.assertEqual(attrs["model"], "gpt-5.6-luna")
            self.assertEqual(attrs["effort"], "medium")
            self.assertEqual(int(attrs["max_clusters"]), 20)
            self.assertEqual(attrs["clustering"], "shift1@0.8/average/floor=0.05/mad=inf")
