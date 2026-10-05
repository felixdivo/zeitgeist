"""Unit tests for ``zeitgeist.features.latent_groups``: the Matryoshka/T-SAE latent-group partition reader,
and the per-latent temporal-persistence and decoder near-duplication statistics computed beside it.

Partition reader: builds tmp checkpoint dirs of the real shape -- ``<run>/final/cfg.json`` (training) and
``<run>/final/inference/cfg.json`` (inference, sae-lens's rewritten ``architecture: "jumprelu"``) --
since the whole point of that reader is that the training cfg is the only source of truth.

Persistence and near-duplication: ``firing_persistence`` is pinned on hand-built binary tracks where the
sign/nullity of the result is known by construction, including the row-boundary rule (examples must never
be paired across their edges). ``persistence_by_latent`` is checked against calling ``firing_persistence``
directly on a tiny synthetic ``feature_analysis.h5``, at two chunk sizes. ``max_cosine_by_latent`` is pinned
on small hand-built decoder matrices (a negated-copy pair, an orthogonal triple, a zero row), also at two
chunk sizes."""

import math
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from conftest import ALTERNATING_TRACK, RUNS_TRACK, firing_totals, save_index, series_hit, write_cfg

from zeitgeist.features.latent_groups import (
    FrequentDecoder,
    LatentGroups,
    firing_persistence,
    max_cosine_by_latent,
    max_cosine_to_earlier_groups,
    persistence_by_latent,
    read_latent_groups,
    true_architecture,
)


def _write_checkpoint(
    tmp_path: Path,
    *,
    architecture: str,
    d_sae: int,
    matryoshka_widths: list[int] | None = None,
    k: float | None = 4.0,
    extra: dict | None = None,
    training_cfg: bool = True,
) -> Path:
    """A ``<tmp_path>/run/final/{cfg.json, inference/cfg.json}`` tree, returning the inference dir."""
    final = tmp_path / "run" / "final"
    inference = final / "inference"
    inference.mkdir(parents=True)

    common = dict(d_in=768, d_sae=d_sae, hook="encoder_block_6")
    write_cfg(inference, architecture="jumprelu", **common)
    if training_cfg:
        # ``k=None`` / ``matryoshka_widths=None`` leave the key out of the file, as a flat SAE has it.
        write_cfg(final, architecture=architecture, k=k, matryoshka_widths=matryoshka_widths, **common, **(extra or {}))

    return inference


@pytest.mark.parametrize(
    ("d_sae", "widths", "sizes"),
    [
        (3072, [384, 768, 1536, 3072], (384, 384, 768, 1536)),
        (6144, [768, 1536, 3072, 6144], (768, 768, 1536, 3072)),
    ],
)
def test_matryoshka_batchtopk_shipping_configs_parse(tmp_path: Path, d_sae, widths, sizes) -> None:
    path = _write_checkpoint(tmp_path, architecture="matryoshka_batchtopk", d_sae=d_sae, matryoshka_widths=widths)
    groups = read_latent_groups(path)

    assert groups is not None
    assert groups.architecture == "matryoshka_batchtopk"
    assert groups.d_sae == d_sae
    assert groups.boundaries == tuple(widths)
    assert groups.sizes == sizes
    assert groups.n_groups == len(widths)
    assert not groups.is_temporal


@pytest.mark.parametrize(
    ("d_sae", "widths", "sizes"),
    [
        (3072, [614, 3072], (614, 2458)),
        (6144, [1229, 6144], (1229, 4915)),
    ],
)
def test_tsae_shipping_configs_parse(tmp_path: Path, d_sae, widths, sizes) -> None:
    path = _write_checkpoint(
        tmp_path,
        architecture="tsae",
        d_sae=d_sae,
        matryoshka_widths=widths,
        extra={"temporal_offset": 1, "temperature": 0.05, "contrastive_coefficient": 0.05},
    )
    groups = read_latent_groups(path)

    assert groups is not None
    assert groups.architecture == "tsae"
    assert groups.boundaries == tuple(widths)
    assert groups.sizes == sizes
    assert groups.is_temporal
    assert groups.extra == {"temporal_offset": 1, "temperature": 0.05, "contrastive_coefficient": 0.05}


def test_group_of_boundaries_pinned_exactly(tmp_path: Path) -> None:
    path = _write_checkpoint(tmp_path, architecture="tsae", d_sae=3072, matryoshka_widths=[614, 3072])
    groups = read_latent_groups(path)
    assert groups is not None

    ids = np.array([0, 613, 614, 3071])
    assert groups.group_of(ids).tolist() == [0, 0, 1, 1]


def test_mask_agrees_with_group_of(tmp_path: Path) -> None:
    path = _write_checkpoint(tmp_path, architecture="tsae", d_sae=3072, matryoshka_widths=[614, 3072])
    groups = read_latent_groups(path)
    assert groups is not None

    masks = [groups.mask(0), groups.mask(1)]
    assert masks[0].shape == (3072,)
    assert masks[0].sum() == 614
    assert masks[1].sum() == 2458
    assert not np.any(masks[0] & masks[1])  # partitions, no overlap

    all_ids = np.arange(3072)
    assert np.array_equal(masks[0], groups.group_of(all_ids) == 0)
    assert np.array_equal(masks[1], groups.group_of(all_ids) == 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param(dict(architecture="batchtopk", d_sae=4608), id="not_a_grouped_architecture"),
        pytest.param(
            dict(
                architecture="matryoshka_batchtopk",
                d_sae=3072,
                matryoshka_widths=[384, 768, 1536, 3072],
                training_cfg=False,
            ),
            id="no_training_cfg_at_all",
        ),
        pytest.param(dict(architecture="matryoshka_batchtopk", d_sae=3072, matryoshka_widths=None), id="widths_absent"),
        pytest.param(dict(architecture="matryoshka_batchtopk", d_sae=3072, matryoshka_widths=[]), id="widths_empty"),
        pytest.param(
            dict(architecture="matryoshka_batchtopk", d_sae=3072, matryoshka_widths=[3072]),
            id="widths_is_just_d_sae",
        ),
        pytest.param(
            dict(architecture="matryoshka_batchtopk", d_sae=3072, matryoshka_widths=[768, 384, 3072]),
            id="widths_non_increasing",
        ),
        pytest.param(
            dict(architecture="matryoshka_batchtopk", d_sae=3072, matryoshka_widths=[384, 768, 1536, 2000]),
            id="widths_dont_end_at_d_sae",
        ),
    ],
)
def test_read_latent_groups_returns_none_for(tmp_path: Path, kwargs: dict) -> None:
    """Each case is a distinct validation branch inside ``read_latent_groups``."""
    path = _write_checkpoint(tmp_path, **kwargs)
    assert read_latent_groups(path) is None


def test_none_when_caller_d_sae_disagrees(tmp_path: Path) -> None:
    path = _write_checkpoint(
        tmp_path, architecture="matryoshka_batchtopk", d_sae=3072, matryoshka_widths=[384, 768, 1536, 3072]
    )
    assert read_latent_groups(path, d_sae=6144) is None
    assert read_latent_groups(path, d_sae=3072) is not None


def test_read_latent_groups_never_raises_on_malformed_training_cfg(tmp_path: Path) -> None:
    inference = _write_checkpoint(tmp_path, architecture="tsae", d_sae=3072, training_cfg=False)
    (inference.parent / "cfg.json").write_text("{not valid json")

    assert read_latent_groups(inference) is None


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param(
            dict(architecture="tsae", d_sae=3072, matryoshka_widths=[614, 3072]), "tsae", id="prefers_training_cfg"
        ),
        pytest.param(
            dict(
                architecture="matryoshka_batchtopk",
                d_sae=3072,
                matryoshka_widths=[384, 768, 1536, 3072],
                training_cfg=False,
            ),
            "jumprelu",
            id="falls_back_to_inference_cfg_without_a_training_cfg",
        ),
    ],
)
def test_true_architecture(tmp_path: Path, kwargs: dict, expected: str) -> None:
    path = _write_checkpoint(tmp_path, **kwargs)
    assert true_architecture(path) == expected


@pytest.mark.parametrize(
    ("architecture", "widths", "expected_labels"),
    [
        pytest.param("tsae", [614, 3072], ("g0 [0:614] · temporal", "g1 [614:3072]"), id="tsae_group_zero_is_temporal"),
        pytest.param(
            "matryoshka_batchtopk",
            [384, 768, 1536, 3072],
            ("g0 [0:384]", "g1 [384:768]", "g2 [768:1536]", "g3 [1536:3072]"),
            id="matryoshka_group_zero_is_not_temporal",
        ),
    ],
)
def test_labels(tmp_path: Path, architecture: str, widths: list[int], expected_labels: tuple[str, ...]) -> None:
    path = _write_checkpoint(tmp_path, architecture=architecture, d_sae=widths[-1], matryoshka_widths=widths)
    groups = read_latent_groups(path)
    assert groups is not None
    assert groups.labels == expected_labels


def test_max_cosine_to_earlier_groups() -> None:
    # A tiny two-group partition of d_sae=4: latent 0 alone in group 0, latents 1-3 in group 1.
    groups = LatentGroups(architecture="matryoshka_batchtopk", d_sae=4, boundaries=(1, 4), k=None, extra={})
    ids = np.array([0, 1, 2])
    w_dec = np.array(
        [
            [1.0, 0.0],  # latent 0: group 0
            [-1.0, 0.0],  # latent 1: group 1, exact negated copy of latent 0's row
            [0.0, 1.0],  # latent 2: group 1, orthogonal to both other rows
        ]
    )

    earlier_max, whole_max = max_cosine_to_earlier_groups(w_dec, ids, groups)

    assert math.isnan(earlier_max[0])  # group 0 has no earlier group
    assert earlier_max[1] == pytest.approx(1.0)  # negated copy -> |cos| = 1
    assert earlier_max[2] == pytest.approx(0.0, abs=1e-12)  # orthogonal to the only earlier row

    # The second value is max_cosine_by_latent itself, out of the same single pass.
    np.testing.assert_allclose(whole_max, max_cosine_by_latent(w_dec))
    assert whole_max[0] == pytest.approx(1.0)  # latent 0's own negated copy lives in a LATER group


def test_frequent_decoder_computes_both_maxima_in_one_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """The report shares one FrequentDecoder between its whole-SAE duplication figure and the
    latent-groups section: both maxima come from the same pass, and the pass runs only once."""
    from zeitgeist.features import latent_groups

    groups = LatentGroups(architecture="matryoshka_batchtopk", d_sae=6, boundaries=(2, 6), k=None, extra={})
    rng = np.random.default_rng(5)
    decoder = FrequentDecoder(ids=np.array([0, 1, 3, 5]), weights=rng.standard_normal((4, 3)), groups=groups)

    calls = []
    original = latent_groups._max_cosines
    monkeypatch.setattr(latent_groups, "_max_cosines", lambda *a, **k: calls.append(1) or original(*a, **k))
    whole, earlier = decoder.max_cosine, decoder.max_cosine_to_earlier
    assert len(calls) == 1

    expected_earlier, expected_whole = max_cosine_to_earlier_groups(decoder.weights, decoder.ids, groups)
    np.testing.assert_allclose(whole, expected_whole)
    np.testing.assert_allclose(earlier, expected_earlier, equal_nan=True)
    assert np.isnan(earlier[:2]).all()  # group 0 rows


def test_earlier_group_maxima_are_chunk_invariant() -> None:
    groups = LatentGroups(architecture="matryoshka_batchtopk", d_sae=10, boundaries=(3, 6, 10), k=None, extra={})
    w = np.random.default_rng(4).standard_normal((10, 5))
    ids = np.arange(10)
    one = max_cosine_to_earlier_groups(w, ids, groups, chunk=1)
    many = max_cosine_to_earlier_groups(w, ids, groups, chunk=1000)
    for a, b in zip(one, many, strict=True):
        np.testing.assert_allclose(a, b, equal_nan=True)


def test_max_cosine_to_earlier_groups_rejects_mismatched_lengths() -> None:
    groups = LatentGroups(architecture="tsae", d_sae=4, boundaries=(2, 4), k=None, extra={})
    with pytest.raises(ValueError):
        max_cosine_to_earlier_groups(np.zeros((2, 3)), np.array([0, 1, 2]), groups)


def test_import_purity() -> None:
    """A bare ``import zeitgeist.features.latent_groups`` must never pull in torch or sae_lens.

    ``zeitgeist.io`` (used lazily inside the functions that need ``load_sae_cfg_json``) imports
    both transitively, and ``zeitgeist.saes.tsae`` registers a training class with sae-lens as an
    import side effect -- neither may happen just from importing this module.
    """
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, zeitgeist.features.latent_groups; assert 'torch' not in sys.modules and 'sae_lens' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


# --------------------------------------------------------------------------------------
# firing_persistence
# --------------------------------------------------------------------------------------


def test_alternating_firing_is_anti_persistent() -> None:
    fired = np.tile(np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=bool), (4, 1))
    phi, lift = firing_persistence(fired, lag=1)
    assert phi < 0
    assert lift < 1


def test_contiguous_runs_are_persistent() -> None:
    row = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    fired = np.tile(row, (4, 1))
    phi, lift = firing_persistence(fired, lag=1)
    assert phi > 0
    assert lift > 1


@pytest.mark.parametrize("value", [0, 1], ids=["all_zero", "all_ones"])
def test_zero_variance_track_is_nan_without_warning(value: int) -> None:
    fired = np.full((5, 20), value, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        phi, lift = firing_persistence(fired, lag=1)
    assert np.isnan(phi)
    assert np.isnan(lift)


def test_too_few_tokens_is_nan() -> None:
    fired = np.ones((5, 1), dtype=bool)  # n_tokens == lag, no pair possible
    phi, lift = firing_persistence(fired, lag=1)
    assert np.isnan(phi)
    assert np.isnan(lift)


def test_independent_firing_has_near_zero_phi() -> None:
    rng = np.random.default_rng(0)
    fired = rng.random((200, 500)) < 0.3
    phi, _lift = firing_persistence(fired, lag=1)
    assert abs(phi) < 0.05


def test_row_boundary_not_paired_across_examples() -> None:
    # Example 0 ends firing; example 1 begins firing. A correct implementation must not treat
    # that as a same-example lag-1 pair.
    fired = np.array([[0, 0, 0, 1], [1, 0, 0, 0]], dtype=bool)
    phi, lift = firing_persistence(fired, lag=1)
    assert phi == pytest.approx(-0.2)
    assert lift == pytest.approx(0.0)

    # An implementation that flattened examples end-to-end before pairing would instead treat
    # the boundary as one more same-example transition, visibly changing (here, flipping the
    # sign of) the result.
    wrong_phi, _wrong_lift = firing_persistence(fired.reshape(1, -1), lag=1)
    assert wrong_phi == pytest.approx(0.3)
    assert wrong_phi != pytest.approx(phi)


# --------------------------------------------------------------------------------------
# persistence_by_latent
# --------------------------------------------------------------------------------------


def _build_firing_index(tmp_sae: Path) -> tuple[dict[int, list], int, int]:
    """A tiny synthetic ``feature_analysis.h5`` with three live latents, distinct patterns each."""
    n_tokens = len(RUNS_TRACK)
    target_examples = 6
    d_sae = 5
    rng = np.random.default_rng(7)

    hits_by_feature = {
        0: [series_hit(100 + slot, ALTERNATING_TRACK) for slot in range(target_examples)],
        2: [series_hit(200 + slot, RUNS_TRACK) for slot in range(target_examples)],
        4: [
            series_hit(300 + slot, (rng.random(n_tokens) < 0.3).astype(np.float32) * 2.0)
            for slot in range(target_examples)
        ],
    }
    totals = firing_totals(d_sae, live_ids=[0, 2, 4])
    save_index(tmp_sae, hits_by_feature, totals, target_examples=target_examples, n_tokens=n_tokens)
    return hits_by_feature, target_examples, n_tokens


def test_persistence_by_latent_matches_direct_computation(tmp_sae: Path) -> None:
    hits_by_feature, _target_examples, _n_tokens = _build_firing_index(tmp_sae)

    feature_ids, phi, lift = persistence_by_latent(tmp_sae, lag=1, chunk=64)

    assert list(feature_ids) == [0, 2, 4]
    for i, nid in enumerate(feature_ids.tolist()):
        fired = np.stack([hit.fired_mask for hit in hits_by_feature[nid]])
        expected_phi, expected_lift = firing_persistence(fired, lag=1)
        assert phi[i] == pytest.approx(expected_phi, nan_ok=True)
        assert lift[i] == pytest.approx(expected_lift, nan_ok=True)


def test_persistence_by_latent_ignores_the_padding_past_hit_count(tmp_sae: Path) -> None:
    """A latent with fewer hits than ``target_examples`` has zero-padded slots after its last
    hit. They are not examples that never fired: counting them deflates both marginals and
    inflates ``lift`` by ``target_examples / hit_count`` (here 3x)."""
    target_examples, n_hits = 6, 2
    hits = {1: [series_hit(100 + slot, RUNS_TRACK) for slot in range(n_hits)]}
    save_index(tmp_sae, hits, firing_totals(3, live_ids=[1]), target_examples=target_examples, n_tokens=len(RUNS_TRACK))

    _ids, phi, lift = persistence_by_latent(tmp_sae, lag=1)

    stored = np.stack([hit.fired_mask for hit in hits[1]])
    expected_phi, expected_lift = firing_persistence(stored, lag=1)
    _padded_phi, padded_lift = firing_persistence(
        np.vstack([stored, np.zeros((target_examples - n_hits, stored.shape[1]), dtype=bool)]), lag=1
    )
    assert lift[0] == pytest.approx(expected_lift)
    assert phi[0] == pytest.approx(expected_phi)
    assert padded_lift == pytest.approx(3 * expected_lift, rel=0.05)  # what the padding used to do


def test_persistence_by_latent_chunking_is_invariant(tmp_sae: Path) -> None:
    _build_firing_index(tmp_sae)

    ids_1, phi_1, lift_1 = persistence_by_latent(tmp_sae, lag=1, chunk=1)
    ids_1000, phi_1000, lift_1000 = persistence_by_latent(tmp_sae, lag=1, chunk=1000)

    np.testing.assert_array_equal(ids_1, ids_1000)
    np.testing.assert_array_equal(phi_1, phi_1000)
    np.testing.assert_array_equal(lift_1, lift_1000)


# --------------------------------------------------------------------------------------
# max_cosine_by_latent
# --------------------------------------------------------------------------------------


def test_negated_row_is_a_near_duplicate() -> None:
    w = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    result = max_cosine_by_latent(w)
    assert result[0] == pytest.approx(1.0)
    assert result[1] == pytest.approx(1.0)


def test_orthogonal_rows_have_near_zero_cosine() -> None:
    w = np.eye(3)
    result = max_cosine_by_latent(w)
    assert np.allclose(result, 0.0, atol=1e-6)


def test_zero_row_is_nan() -> None:
    w = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    result = max_cosine_by_latent(w)
    assert np.isnan(result[2])
    assert not np.isnan(result[0])
    assert not np.isnan(result[1])


def test_max_cosine_chunking_is_invariant() -> None:
    rng = np.random.default_rng(3)
    w = rng.standard_normal((10, 5))
    result_1 = max_cosine_by_latent(w, chunk=1)
    result_1000 = max_cosine_by_latent(w, chunk=1000)
    np.testing.assert_allclose(result_1, result_1000, equal_nan=True)
