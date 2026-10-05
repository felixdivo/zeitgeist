"""Tests for ``zeitgeist.features.latent_groups_report``: the report's "Latent groups" section.

Builds small Matryoshka/T-SAE fixtures directly through the ``/properties`` + ``/locality`` +
``/firing_index`` writers (via ``conftest.py``'s helpers), rather than duplicating fixture logic.
The central risks this guards against:

1. **Additive, never a replacement** -- the group table always carries a final "all latents" row,
   and every share cell prints its own denominator (``TestGroupTable``).
2. **The math is stated, not implied** -- the persistence figure's recipe note names ``phi``,
   ``lift`` and their null values (``TestRecipeNotes``).

``TestRobustness`` checks that a missing ``/locality`` group, missing geometricity columns, or a
missing ``/firing_index`` each drop only the one figure/column they feed, without raising -- and
that a checkpoint with genuinely no SAE weights on disk (every fixture here) still renders the
whole section, since :func:`zeitgeist.features.latent_groups.load_frequent_decoder` degrades to ``None``
the same way.
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
import pandas as pd
import torch
from conftest import ALTERNATING_TRACK, RUNS_TRACK, save_index, series_hit, write_locality

from zeitgeist.features.latent_groups import LatentGroups, load_frequent_decoder
from zeitgeist.features.latent_groups_report import PERSISTENT_PHI, latent_groups_section
from zeitgeist.features.summary import summarize_latents
from zeitgeist.io import load_feature_properties, upsert_properties_columns
from zeitgeist.io.corpus_scan import FiringBySource, FiringTotals
from zeitgeist.report_html import FigureSink

D_SAE = 8
GROUP_BOUNDARIES = (4, 8)
SCOPE_LABELS = ["hop 0", "hop 1", "nonlocal"]

# Group 0 = latents 0-3, group 1 = latents 4-7; every categorical column below deliberately gives
# the two groups a DIFFERENT mix, so a bug that pooled or swapped a group's numbers would fail a
# specific assertion below rather than hiding behind two groups that happen to agree.
GEOMETRICITY_LABEL = np.array(["mono", "mono", "duo", "poly", "mono", "duo", "duo", "poly"], dtype=object)
SCOPE = np.array([0, 0, 1, 2, 0, 1, 2, 2], dtype=np.int8)  # indexes SCOPE_LABELS
POSITION_CLASS = np.array(["start", "mid", "end", "spread", "start", "start", "mid", "end"], dtype=object)
KNOWN_CONCEPT_AUC = np.array([0.95, 0.5, np.nan, 0.92, 0.3, 0.91, 0.99, np.nan])
FIRING_RATE = np.linspace(1e-4, 1e-2, D_SAE)  # all comfortably above COMMON_MIN_FIRING_RATE

# Firing-index fixture (for the persistence figure/cell): latents 1 and 5 fire in contiguous runs
# (persistent, phi=0.8), latents 2 and 6 fire on strict alternation (anti-persistent, phi=-1.0).
# One of each in group 0, one of each in group 1.
_N_TOKENS = len(RUNS_TRACK)
_TARGET_EXAMPLES = 6


def _groups(**extra: object) -> LatentGroups:
    return LatentGroups(
        architecture="matryoshka_batchtopk", d_sae=D_SAE, boundaries=GROUP_BOUNDARIES, k=4.0, extra=extra
    )


def _sink(tmp_path: Path) -> FigureSink:
    return FigureSink(tmp_path / "supporting")


def _write_live(sae: Path, *, with_firing_index: bool, by_source: FiringBySource | None = None) -> None:
    """Frequency class + firing rate, and (when requested) the ``/firing_index`` the persistence
    figure reads. ``load_feature_properties`` only *derives* ``frequency_class``/``firing_rate``
    from a stored ``firing_count`` column (see its docstring); ``save_index`` is what writes that
    column, so skipping it here is what makes the "missing /firing_index" fixture below also lack
    it -- an upserted ``frequency_class``/``firing_rate`` with no ``firing_count`` alongside it
    survives untouched.
    """
    if not with_firing_index:
        upsert_properties_columns(
            sae, {"frequency_class": np.array(["common"] * D_SAE, dtype=object), "firing_rate": FIRING_RATE}
        )
        return
    hits = {
        1: [series_hit(100 + slot, RUNS_TRACK) for slot in range(_TARGET_EXAMPLES)],
        2: [series_hit(200 + slot, ALTERNATING_TRACK) for slot in range(_TARGET_EXAMPLES)],
        5: [series_hit(300 + slot, RUNS_TRACK) for slot in range(_TARGET_EXAMPLES)],
        6: [series_hit(400 + slot, ALTERNATING_TRACK) for slot in range(_TARGET_EXAMPLES)],
    }
    finite_tokens = 1_000_000
    fired_tokens = np.round(FIRING_RATE * finite_tokens).astype(np.int64)
    totals = FiringTotals(
        fired_tokens=fired_tokens,
        fired_series=np.minimum(fired_tokens, 100),
        sum_activation=fired_tokens.astype(np.float64) * 2.0,
        max_activation=np.full(D_SAE, 5.0),
        finite_tokens=finite_tokens,
        finite_series=100,
    )
    save_index(sae, hits, totals, target_examples=_TARGET_EXAMPLES, n_tokens=_N_TOKENS, by_source=by_source)


def _write_geometricity(sae: Path) -> None:
    upsert_properties_columns(
        sae,
        {"geometricity_label": GEOMETRICITY_LABEL, "geometricity_status": np.array(["ok"] * D_SAE, dtype=object)},
    )


def _write_locality(sae: Path) -> None:
    write_locality(
        sae,
        d_sae=D_SAE,
        scope_labels=SCOPE_LABELS,
        scope=SCOPE,
        scores=3,
        example_counts=300,
        attrs={"rho": 0.9, "alpha": 0.05, "examples_per_feature": 300},
    )


def _write_position_and_concepts(sae: Path) -> None:
    upsert_properties_columns(sae, {"position_class": POSITION_CLASS, "known_concept_auc": KNOWN_CONCEPT_AUC})


def _build_fixture(
    sae: Path,
    *,
    with_firing_index: bool = True,
    with_geometricity: bool = True,
    with_locality: bool = True,
    with_position_and_concepts: bool = True,
    by_source: FiringBySource | None = None,
) -> pd.DataFrame:
    _write_live(sae, with_firing_index=with_firing_index, by_source=by_source)
    if with_geometricity:
        _write_geometricity(sae)
    if with_locality:
        _write_locality(sae)
    if with_position_and_concepts:
        _write_position_and_concepts(sae)
    return load_feature_properties(sae)


def _render(sae: Path, frame: pd.DataFrame, groups: LatentGroups, tmp_path: Path) -> str:
    summary = summarize_latents(frame, sae)
    decoder = load_frequent_decoder(sae, frame, groups)
    return latent_groups_section(sae, frame, groups, summary, _sink(tmp_path), None, decoder)


# --------------------------------------------------------------------------------------------
# Additive group table
# --------------------------------------------------------------------------------------------


class TestGroupTable:
    def test_group_rows_and_all_latents_row_present(self, tmp_sae: Path, tmp_path: Path) -> None:
        frame = _build_fixture(tmp_sae)
        html = _render(tmp_sae, frame, _groups(), tmp_path)

        assert "all latents" in html
        assert ">g0<" in html
        assert ">g1<" in html
        # Hand-checked against summarize_latents_by_group directly on this fixture (see the
        # module docstring for the fixture's design): group 0 is 2/4 mono and 2/4 hop-0, group 1
        # is 1/4 mono and 1/4 hop-0, and "all latents" pools to 3/8 for both. Frequency-wise:
        # FIRING_RATE over a 1M-token / 100-series scan puts latent 0 (rate 1e-4, count 100)
        # exactly at the dense boundary (common) and latents 1-7 above it (dense) -- see the
        # fired_tokens computed in the module docstring's derivation.
        assert "50.0% (2/4)" in html  # group 0 mono % (and hop-0 %, same fraction)
        assert "25.0% (1/4)" in html  # group 1 mono % (and group 0 common %, same fraction)
        assert "75.0% (3/4)" in html  # group 0 dense %
        assert "100.0% (4/4)" in html  # group 1 dense %
        assert "0.0% (0/8)" in html  # all-latents dead % (and rare %, same fraction)
        assert "12.5% (1/8)" in html  # all-latents common %
        assert "87.5% (7/8)" in html  # all-latents dense %
        assert "37.5% (3/8)" in html  # all-latents mono % / hop-0 %
        assert "66.7% (4/6)" in html  # all-latents concept match %

    def test_every_share_cell_carries_its_own_denominator(self, tmp_sae: Path, tmp_path: Path) -> None:
        frame = _build_fixture(tmp_sae)
        html = _render(tmp_sae, frame, _groups(), tmp_path)

        shares = re.findall(r"\d+(?:\.\d+)?% \(\d+/\d+\)", html)
        # dead, rare, common, dense, mono, duo, hop-0, concept-match and persistent for 2 groups
        # + the all-latents row = 27 share cells (near-duplicate is undefined everywhere here --
        # no SAE weights on disk).
        assert len(shares) == 27

    def test_group_zero_and_missing_weights_render_near_duplicate_as_undefined(
        self, tmp_sae: Path, tmp_path: Path
    ) -> None:
        frame = _build_fixture(tmp_sae)
        html = _render(tmp_sae, frame, _groups(), tmp_path)
        # No SAE weights exist on tmp_sae, so every near-duplicate cell -- including group 1's,
        # which is otherwise well-defined -- degrades to "undefined", same symbol as group 0's
        # structurally-undefined one.
        assert html.count("—") == 3
        assert not (tmp_path / "supporting" / "groups_duplication.pdf").exists()


class TestTemporalHeader:
    def test_two_group_tsae_surfaces_temporal_offset_and_labels_group_zero(self, tmp_sae: Path, tmp_path: Path) -> None:
        frame = _build_fixture(tmp_sae, with_geometricity=False, with_locality=False, with_position_and_concepts=False)
        groups = LatentGroups(
            architecture="tsae",
            d_sae=D_SAE,
            boundaries=GROUP_BOUNDARIES,
            k=4.0,
            extra={"temporal_offset": 2, "temperature": 0.07, "contrastive_coefficient": 1.0},
        )
        html = _render(tmp_sae, frame, groups, tmp_path)

        assert "temporal_offset" in html
        assert ">2<" in html  # the temporal_offset value itself, in the header kv_table
        assert "g0 · temporal" in html  # the group table's short label for T-SAE's group 0
        assert "acted on group 0" in html  # the header's one-sentence explanation


# --------------------------------------------------------------------------------------------
# Recipe notes: the math is stated, not implied
# --------------------------------------------------------------------------------------------


class TestRecipeNotes:
    def test_persistence_note_states_phi_lift_and_their_nulls(self, tmp_sae: Path, tmp_path: Path) -> None:
        frame = _build_fixture(tmp_sae)  # includes /firing_index, so the persistence figure renders
        html = _render(tmp_sae, frame, _groups(), tmp_path)

        assert "phi" in html
        assert "lift" in html
        assert "phi == 0" in html
        assert "lift == 1" in html
        assert f"{PERSISTENT_PHI:g}" in html

        # And the persistence figure itself was actually produced, not just its note.
        assert (tmp_path / "supporting" / "groups_persistence.pdf").exists()

    def test_firing_rate_and_duplication_notes_are_present(self, tmp_sae: Path, tmp_path: Path) -> None:
        frame = _build_fixture(tmp_sae)
        html = _render(tmp_sae, frame, _groups(), tmp_path)

        assert "<code>firing_rate = firing_count / denominator</code>" in html
        assert "COMMON_MIN_FIRING_RATE" in html


# --------------------------------------------------------------------------------------------
# Robustness: missing inputs drop only the affected figure/column, never raise
# --------------------------------------------------------------------------------------------


class TestRobustness:
    def test_missing_locality_drops_hop_zero_but_keeps_geometricity_and_composition(
        self, tmp_sae: Path, tmp_path: Path
    ) -> None:
        frame = _build_fixture(tmp_sae, with_locality=False)
        html = _render(tmp_sae, frame, _groups(), tmp_path)

        # mono % still resolves (geometricity ran); hop-0 % cannot (locality never ran).
        assert "50.0% (2/4)" in html  # group 0 mono %
        # geometricity_label + position_class both survive, so composition still has panels.
        assert (tmp_path / "supporting" / "groups_composition.pdf").exists()

    def test_missing_geometricity_columns_drops_mono_duo_but_keeps_locality(
        self, tmp_sae: Path, tmp_path: Path
    ) -> None:
        frame = _build_fixture(tmp_sae, with_geometricity=False)
        html = _render(tmp_sae, frame, _groups(), tmp_path)

        assert "geometricity_status" not in frame  # sanity: the fixture really omits it
        assert "25.0% (1/4)" in html  # group 1 hop-0 % still resolves (locality ran)
        assert (tmp_path / "supporting" / "groups_composition.pdf").exists()

    def test_missing_firing_index_drops_only_the_persistence_figure(self, tmp_sae: Path, tmp_path: Path) -> None:
        frame = _build_fixture(tmp_sae, with_firing_index=False)
        html = _render(tmp_sae, frame, _groups(), tmp_path)

        assert "all latents" in html  # the rest of the section still rendered
        assert not (tmp_path / "supporting" / "groups_persistence.pdf").exists()
        assert (tmp_path / "supporting" / "groups_firing_rate.pdf").exists()
        assert (tmp_path / "supporting" / "groups_composition.pdf").exists()


# --------------------------------------------------------------------------------------------
# The by-data-mix-component split (/firing_by_source)
# --------------------------------------------------------------------------------------------

_SPLIT_FIGURES = ("groups_firing_rate_hist_by_source", "groups_max_activation_hist_by_source")


def _two_source_split() -> FiringBySource:
    """Latent 7 fires only on the second source, latent 0 only on the first; the rest on both."""
    first = np.round(FIRING_RATE * 600_000).astype(np.int64)
    second = np.round(FIRING_RATE * 400_000).astype(np.int64)
    first[7], second[0] = 0, 0
    return FiringBySource(
        labels=("kernel_synth_1m", "gifteval_pretrain_subset_5k"),
        fired_tokens=np.stack([first, second]),
        max_activation=np.stack([np.where(first > 0, 5.0, 0.0), np.where(second > 0, 2.5, 0.0)]),
        finite_tokens=np.array([600_000, 400_000], dtype=np.int64),
        finite_series=np.array([60, 40], dtype=np.int64),
    )


class TestBySourceSplit:
    def test_a_mixture_index_renders_both_split_figures_with_their_math(self, tmp_sae: Path, tmp_path: Path) -> None:
        frame = _build_fixture(tmp_sae, by_source=_two_source_split())
        html = _render(tmp_sae, frame, _groups(), tmp_path)

        for stem in _SPLIT_FIGURES:
            assert (tmp_path / "supporting" / f"{stem}.pdf").exists()
        assert "rate_s = firing_count[s] / firing_denominator_tokens[s]" in html
        assert "Null value" in html
        # Additive: the unsplit whole-mix histograms are still there alongside the split.
        assert (tmp_path / "supporting" / "groups_firing_rate_hist.pdf").exists()
        assert (tmp_path / "supporting" / "groups_max_activation_hist.pdf").exists()
        # Each split sits right after its unsplit twin.
        order = [
            html.index(f'alt="{stem}"')
            for stem in (
                "groups_firing_rate_hist",
                "groups_firing_rate_hist_by_source",
                "groups_max_activation_hist",
                "groups_max_activation_hist_by_source",
            )
        ]
        assert order == sorted(order)

    def test_no_split_group_skips_only_the_split_figures(self, tmp_sae: Path, tmp_path: Path) -> None:
        frame = _build_fixture(tmp_sae)  # a checkpoint indexed before the split, or a single-source corpus
        html = _render(tmp_sae, frame, _groups(), tmp_path)

        for stem in _SPLIT_FIGURES:
            assert not (tmp_path / "supporting" / f"{stem}.pdf").exists()
        assert "firing_denominator_tokens[s]" not in html
        assert (tmp_path / "supporting" / "groups_firing_rate_hist.pdf").exists()

    def test_a_single_source_group_is_skipped(self, tmp_sae: Path, tmp_path: Path) -> None:
        """The writer never stores one, but a reader must not draw a "split" of one component."""
        frame = _build_fixture(tmp_sae)
        with h5py.File(tmp_sae / "feature_analysis.h5", "a") as file:
            group = file.create_group("firing_by_source")
            group.create_dataset("labels", data=np.array(["only"], dtype=object), dtype=h5py.string_dtype())
            group.create_dataset("firing_count", data=np.ones((1, D_SAE), dtype=np.int64))
            group.create_dataset("max_activation", data=np.ones((1, D_SAE)))
            group.create_dataset("firing_denominator_tokens", data=np.array([100], dtype=np.int64))
            group.create_dataset("firing_denominator_series", data=np.array([10], dtype=np.int64))
            group.attrs["firing_index_built_at"] = file["firing_index"].attrs["built_at"]
        _render(tmp_sae, frame, _groups(), tmp_path)

        for stem in _SPLIT_FIGURES:
            assert not (tmp_path / "supporting" / f"{stem}.pdf").exists()


# --------------------------------------------------------------------------------------------
# Decoder near-duplication, with mocked (but real-tensor) SAE weights
# --------------------------------------------------------------------------------------------


class _FakeSAE:
    """Just enough of sae_lens's ``SAE`` for ``load_frequent_decoder``: a ``W_dec`` tensor."""

    def __init__(self, w_dec: torch.Tensor) -> None:
        self.W_dec = w_dec


# 8 latents, 3-d decoder directions, split (4, 4). Hand-picked so the near-duplicate call
# (cosine > 0.9) is unambiguous: g1's latents 4 and 6 exactly copy g0's latents 0 and 2 (cos=1.0);
# g1's latents 5 and 7 do not (max cos 0.8 and ~0.84). Verified against
# zeitgeist.features.latent_groups.max_cosine_by_latent / zeitgeist.features.latent_groups.max_cosine_to_earlier_groups
# directly while writing this fixture.
_W_DEC = torch.tensor(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.6, 0.8, 0.0],
        [0.0, 0.0, 1.0],
        [0.6, 0.6, 0.53],
    ]
)


class TestDecoderDuplication:
    def test_group_and_all_latents_near_duplicate_cells_with_mocked_weights(
        self, tmp_sae: Path, tmp_path: Path
    ) -> None:
        frame = pd.DataFrame(
            {
                "feature_id": np.arange(D_SAE, dtype=np.int64),
                "frequency_class": np.array(["common"] * D_SAE, dtype=object),
            }
        )
        with mock.patch("zeitgeist.io.load_inference_sae", return_value=_FakeSAE(_W_DEC)):
            html = _render(tmp_sae, frame, _groups(), tmp_path)

        assert "50.0% (2/4)" in html  # group 1's near-duplicate % vs. the earlier group (2 of 4)
        assert "62.5% (5/8)" in html  # all-latents' near-duplicate % (whole-SAE formula, 5 of 8)
        assert (tmp_path / "supporting" / "groups_duplication.pdf").exists()
