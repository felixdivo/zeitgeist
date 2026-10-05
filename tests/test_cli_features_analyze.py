"""``zeitgeist features analyze`` end to end through :mod:`zeitgeist.features.pipeline`: what each
stage is called with, skip guards, stage timing.

What each stage gets
--------------------
``--max-features`` must default to "the whole SAE" and reach every sub-stage as unset.
Regression test for a real bug: the orchestrator used to default ``--max-features`` to 1000 and
always hand that cap to geometricity/captions and an explicit ``0,...,999`` feature list to
input-max -- so the stages' own "uncapped means the whole SAE" default was never reachable from
``features analyze``. This mocks every heavy stage's library call and asserts on what each one is
actually called with. The same assertions cover ``--device`` and ``--force``, which input-max used
to be denied: it ran on its own default GPU (someone else's, on a shared box) and had no way to be
forced.

Skip guards
-----------
The skip-guards that make a bare re-run of ``zeitgeist features analyze`` a no-op chain. Each is
tested in *both* directions, because presence-only guards passed the first half for years: an
unchanged re-run must do nothing, and a re-run whose parameters changed must rebuild. This file
holds the gift-eval guard the pipeline itself owns (positional's is in
``test_features_pipeline.py``); the other stages' guards live with their stage:
``test_io_build_index.py``, ``test_features_geometricity.py``, ``test_locality_measure.py`` and
``test_features_input_max.py``.

Stage timing
------------
Whether a stage did work is what the stage *says* (its library call returns a bool), never a
guess from the clock. A no-op chain must keep the timings and the commit stamp of the run that
really produced the results; a stage that did work must overwrite its own timing however fast it
was.
"""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest import mock

import h5py
import pandas as pd
import pytest
from conftest import write_cfg, write_gift_eval

from zeitgeist.cli.features import analyze
from zeitgeist.features import pipeline
from zeitgeist.io import read_root_provenance, read_timings, record_stage_timing, resolve_analysis_path
from zeitgeist.locality.measure import LocalityConfig
from zeitgeist.paths import git_revision

D_SAE = 8


# --- mocking the pipeline's stages -------------------------------------------------------------

#: Stage name -> the library call ``run_analysis`` makes for it. ``gift_eval`` is the odd one
#: out: mocked only on request, since one test runs the real ``run_gift_eval``.
_STAGE_TARGETS = {
    "build_index": "build_feature_index",
    "measure_locality": "run_locality_measurement",
    "measure_geometricity": "run_geometricity",
    "caption_features": "run_captioning",
    "input_max": "run_input_maximization",
    "positional": "run_positional",
    "gift_eval": "run_gift_eval",
}


@contextmanager
def _stages(**results: bool) -> Iterator[dict[str, mock.Mock]]:
    """Mock every stage ``run_analysis`` runs (and its report), so only the orchestration executes.

    A stage reports that it reused its artifact (``False``) unless ``results`` says otherwise
    (``build_index=True``: it did work). ``gift_eval`` is mocked only when named. Yields the mocks
    by stage name.
    """
    unknown = set(results) - set(_STAGE_TARGETS)
    if unknown:
        raise TypeError(f"not stages of run_analysis: {sorted(unknown)}")
    with ExitStack() as stack:
        mocks = {
            name: stack.enter_context(mock.patch.object(pipeline, attribute, return_value=results.get(name, False)))
            for name, attribute in _STAGE_TARGETS.items()
            if name != "gift_eval" or name in results
        }
        stack.enter_context(mock.patch.object(pipeline, "build_report", return_value=None))
        stack.enter_context(mock.patch.object(pipeline, "_summary_table", return_value="table"))
        # Uncapped geometricity covers the whole SAE, whose d_sae the (here, absent) index records.
        stack.enter_context(mock.patch.object(pipeline, "get_d_sae", return_value=D_SAE))
        yield mocks


def _run(sae: Path, *flags: str, **results: bool) -> dict[str, mock.Mock]:
    """``analyze.main`` on ``sae`` with every stage mocked (see :func:`_stages`); returns the mocks."""
    write_cfg(sae)  # the only provenance run_analysis reads once every stage is mocked
    with _stages(**results) as mocks:
        analyze.main(["--sae-path", str(sae), *flags])
    return mocks


def _force(mocks: dict[str, mock.Mock], stage: str) -> bool:
    return mocks[stage].call_args.kwargs["force"]


def _input_max_config(mocks: dict[str, mock.Mock]) -> pipeline.InputMaxConfig:
    (config,) = mocks["input_max"].call_args.args
    return config


# --- what each stage gets ---------------------------------------------------------------------


def test_a_rebuilt_index_forces_the_stages_derived_from_it(tmp_sae: Path) -> None:
    """R1 regression: build-index reporting real work (e.g. a widened ``--sample-fraction``) must
    force measure-locality, measure-geometricity and positional to rebuild even though each of
    them, checked against its *own* unchanged parameters alone, would otherwise call itself
    already current and silently render the old 0.1-index scopes/labels against new firing rates."""
    mocks = _run(tmp_sae, build_index=True)

    assert _force(mocks, "measure_locality") is True
    assert _force(mocks, "measure_geometricity") is True
    assert _force(mocks, "positional") is True


def test_a_reused_index_does_not_force_the_stages_derived_from_it(tmp_sae: Path) -> None:
    """The other half: build-index reusing its artifact (nothing changed) must leave the
    downstream stages' own unchanged-parameters guards in charge, not force a rebuild nobody asked
    for on every single bare re-run."""
    mocks = _run(tmp_sae, build_index=False)

    assert _force(mocks, "measure_locality") is False
    assert _force(mocks, "measure_geometricity") is False
    assert _force(mocks, "positional") is False


@pytest.mark.parametrize("rebuilt", [True, False])
def test_a_rebuilt_index_does_not_force_captioning(tmp_sae: Path, rebuilt: bool) -> None:
    """Captions are paid for, and captioning's own reuse key (the medoid-shape hash) already
    re-buys exactly the clusters a rebuilt index re-shaped -- so only the user's ``--force``
    reaches it, never the rebuild-driven one the derived stages get."""
    mocks = _run(tmp_sae, "--with-captions", build_index=rebuilt)

    assert _force(mocks, "caption_features") is False
    assert _force(_run(tmp_sae, "--with-captions", "--force", build_index=rebuilt), "caption_features") is True


def test_unset_max_features_covers_the_whole_sae(tmp_sae: Path) -> None:
    """No --max-features on the CLI must mean every feature downstream, as each stage's own default."""
    mocks = _run(tmp_sae, "--with-captions", "--with-input-max")

    assert mocks["measure_geometricity"].call_args.args[1] == list(range(D_SAE))
    assert mocks["caption_features"].call_args.kwargs["feature_ids"] is None
    assert _input_max_config(mocks).feature_ids is None


def test_explicit_max_features_reaches_every_stage(tmp_sae: Path) -> None:
    mocks = _run(tmp_sae, "--with-captions", "--with-input-max", "--max-features", "5")

    assert mocks["measure_geometricity"].call_args.args[1] == [0, 1, 2, 3, 4]
    assert mocks["caption_features"].call_args.kwargs["feature_ids"] == [0, 1, 2, 3, 4]
    assert _input_max_config(mocks).feature_ids == [0, 1, 2, 3, 4]


def test_input_max_gets_the_run_s_device_and_force(tmp_sae: Path) -> None:
    """input-max is a GPU stage like its siblings, so it must not pick its own device."""
    mocks = _run(tmp_sae, "--with-input-max", "--device", "cuda:3", "--force")

    assert _input_max_config(mocks).device == "cuda:3"
    assert _input_max_config(mocks).force is True


def test_devices_alone_also_places_the_single_gpu_stages(tmp_sae: Path) -> None:
    """The scheduler passes only ``--devices cuda:N``; the single-GPU stages must follow it there
    rather than fall back to cuda:0, a card some other job may hold."""
    mocks = _run(tmp_sae, "--with-input-max", "--devices", "cuda:5", "--devices", "cuda:6")

    assert _input_max_config(mocks).device == "cuda:5"
    assert mocks["build_index"].call_args.args[1].device == "cuda:5"
    assert mocks["measure_locality"].call_args.kwargs["devices"] == ["cuda:5", "cuda:6"]


def test_locality_runs_the_stage_recipe_with_the_run_s_own_knobs(tmp_sae: Path) -> None:
    """``--seed``/``--max-hops``/``--model-batch-size`` reach locality; every other knob is the
    stage's own default, so ``analyze`` measures exactly what a bare ``measure-locality`` would."""
    mocks = _run(tmp_sae, "--seed", "9", "--max-hops", "2", "--model-batch-size", "64")

    assert mocks["measure_locality"].call_args.args[3] == LocalityConfig(seed=9, max_hops=2, model_batch_size=64)
    assert mocks["build_index"].call_args.args[1].seed == 9


# --- stage timing -----------------------------------------------------------------------------


def _stamp_old_run(sae: Path) -> None:
    """A finished run: a recorded build-index timing and the commit that produced it."""
    record_stage_timing(sae, "build-index", 1234.0)
    with h5py.File(resolve_analysis_path(sae), "a") as file:
        file.attrs["git_commit"] = "0ldc0mm1t"


def test_noop_chain_keeps_earlier_timings_and_commit_stamp(tmp_sae: Path) -> None:
    """Every stage reusing its artifact must not relabel the file that real work produced."""
    _stamp_old_run(tmp_sae)

    _run(tmp_sae)

    assert read_timings(tmp_sae)["build-index"]["seconds"] == 1234.0
    assert read_root_provenance(tmp_sae)["git_commit"] == "0ldc0mm1t"


def test_reused_stage_without_a_recorded_timing_is_recorded_as_skipped(tmp_sae: Path) -> None:
    record_stage_timing(tmp_sae, "build-index", 1234.0)  # creates the file; positional has no timing

    _run(tmp_sae)

    assert read_timings(tmp_sae)["positional"]["extra"]["skipped"] is True


def test_a_stage_that_did_work_records_its_own_timing_however_fast_it_was(tmp_sae: Path) -> None:
    """The mocked stage returns instantly -- under the old wall-clock guess that read as a no-op."""
    _stamp_old_run(tmp_sae)

    _run(tmp_sae, build_index=True)

    recorded = read_timings(tmp_sae)["build-index"]
    assert recorded["seconds"] != 1234.0
    assert "skipped" not in recorded["extra"]
    if git_revision() is not None:  # only then is there anything to re-stamp with
        assert read_root_provenance(tmp_sae)["git_commit"] != "0ldc0mm1t"


# --- skip guards: gift-eval-degradation ---------------------------------------------------------


def _gift_eval_fixture(sae: Path, *, datasets: str, terms: str) -> None:
    """An SAE whose analysis file already holds ``/gift_eval``, built for the given request.

    Only the two attrs the R3 guard compares are meaningful; the table/aggregate are placeholders,
    since the guard never opens the corpus or runs a real sweep.
    """
    write_gift_eval(sae, attrs={"gift_eval_datasets": datasets, "gift_eval_terms": terms})


def test_gift_eval_skips_when_its_own_request_matches_what_is_stored(tmp_sae: Path) -> None:
    """R3 regression, reuse half: an unchanged ``--gift-eval-datasets``/``--gift-eval-terms`` must
    not rebuy the sweep."""
    _gift_eval_fixture(tmp_sae, datasets="default", terms="short")

    mocks = _run(tmp_sae, "--with-gift-eval", gift_eval=True)

    mocks["gift_eval"].assert_not_called()


@pytest.mark.parametrize(
    "changed",
    [["--gift-eval-datasets", "all"], ["--gift-eval-terms", "medium"]],
    ids=lambda flags: flags[0].lstrip("-"),
)
def test_gift_eval_rebuilds_when_its_own_request_changes(tmp_sae: Path, changed: list[str]) -> None:
    """R3 regression, rebuild half: presence of ``/gift_eval`` alone used to be enough to skip --
    'default' followed by '--gift-eval-datasets all' logged "already present" and kept the
    curated subset's stale headline number instead of running the wider sweep."""
    _gift_eval_fixture(tmp_sae, datasets="default", terms="short")

    mocks = _run(tmp_sae, "--with-gift-eval", *changed, gift_eval=True)

    mocks["gift_eval"].assert_called_once()


def test_gift_eval_stage_persists_the_requested_parameters(tmp_sae: Path) -> None:
    """R3 regression: ``run_gift_eval`` (unmocked here) must run this run's datasets/terms on its
    device and pass them through to ``save_gift_eval_results`` as ``attrs`` -- not just use them to
    decide whether to skip -- or a later run has nothing on disk to compare its own request against."""
    captured: dict[str, object] = {}
    jobs = []

    def _fake_run_degradation(job):
        jobs.append(job)
        results = mock.Mock(per_config=pd.DataFrame({"config": []}), aggregate={}, warnings=[])
        return None, results, None

    def _fake_save(_sae_path, *, per_config, aggregate, warnings=(), attrs=None):
        captured.update(attrs or {})

    with (
        mock.patch.object(pipeline, "save_gift_eval_results", side_effect=_fake_save),
        mock.patch("zeitgeist.gift_eval.runner.run_degradation", side_effect=_fake_run_degradation),
    ):
        _run(
            tmp_sae, "--with-gift-eval", "--gift-eval-datasets", "all", "--gift-eval-terms", "medium", "--device", "cpu"
        )

    assert captured == {"gift_eval_datasets": "all", "gift_eval_terms": "medium"}
    (job,) = jobs
    assert (job.run.datasets, job.run.terms, job.model_device) == (["all"], ["medium"], "cpu")
