"""Pure string/state logic in `scripts/pipeline_scheduler.py`.

Deliberately narrow: `free_memory`, `machine_strain`, `launch` and the polling loop are
environment-bound (nvidia-smi, `/proc`, real subprocesses) -- mocking them would just test the
mock, not the scheduler. What *is* pure and worth pinning:

- the training-adoption matcher (S8): a `tail -f`/`grep`/editor on a training log must not be
  mistaken for the training run itself, since every log lives at `<fleet>/logs/<name>.log` and so
  contains both the checkpoint name and "train";
- the pending/blocked/parked bucket partition (S2): a job parked after repeated failures must
  land in exactly one bucket, and must count as outstanding work so the scheduler doesn't declare
  "all work complete" while it is still waiting to be retried;
- the single-instance lock, the "training finished" marker, and `train_argv`'s reading of
  `zeitgeist train`'s defaults.

The module is loaded directly from its file (it isn't part of the `zeitgeist` package) purely for
its pure functions/dataclass -- nothing here touches GPUs or launches subprocesses, and the few
filesystem checks run against `tmp_path`.
"""

import importlib.util
import sys
import unittest
from pathlib import Path

import pytest

from zeitgeist import jobs

_MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "pipeline_scheduler.py"
_SPEC = importlib.util.spec_from_file_location("pipeline_scheduler_under_test", _MODULE_PATH)
scheduler = importlib.util.module_from_spec(_SPEC)
# `dataclass` (on `Job`, below) resolves annotations via `sys.modules[cls.__module__]`, so the
# module must be registered before it executes its own body.
sys.modules[_SPEC.name] = scheduler
_SPEC.loader.exec_module(scheduler)


def _job(name: str, kind: str = "train", **kwargs) -> "scheduler.Job":
    defaults = dict(
        name=name,
        kind=kind,
        argv=[],
        logfile=Path("/tmp/does-not-exist.log"),
        done_when=Path("/tmp/does-not-exist.done"),
        subject=name,
    )
    defaults.update(kwargs)
    return scheduler.Job(**defaults)


class TestOwnTrainProcess(unittest.TestCase):
    """S8: training adoption must key off our own command line, not a bare name+"train" match."""

    name = "tsae_layer6_4x_k4"

    def test_matches_real_training_command(self):
        line = (
            f"user  1234  1  0 12:00 ?  00:01:00 uv run zeitgeist train tsae "
            f"--hdf5-sources [...] --checkpoint-dir {scheduler.CELLS_BY_NAME[self.name].path} "
            f"--num-checkpoints 8"
        )
        self.assertTrue(scheduler._own_train_process(self.name, line))

    def test_does_not_match_tail_on_the_log(self):
        line = f"user  5678  1  0 12:00 ?  00:00:00 tail -f {scheduler.LOGS / f'{self.name}.log'}"
        self.assertFalse(scheduler._own_train_process(self.name, line))

    def test_does_not_match_grep_on_the_log(self):
        line = f"user  5678  1  0 12:00 ?  00:00:00 grep -n loss {scheduler.LOGS / f'{self.name}.log'}"
        self.assertFalse(scheduler._own_train_process(self.name, line))

    def test_does_not_match_editor_on_the_log(self):
        line = f"user  5678  1  0 12:00 ?  00:00:00 vim {scheduler.LOGS / f'{self.name}.log'}"
        self.assertFalse(scheduler._own_train_process(self.name, line))

    def test_does_not_match_a_different_checkpoints_command_dir(self):
        # Same name, but a --checkpoint-dir elsewhere (e.g. a stray manual run) is not us either.
        line = f"uv run zeitgeist train tsae --checkpoint-dir /tmp/{self.name} --num-checkpoints 8"
        self.assertFalse(scheduler._own_train_process(self.name, line))


class TestRunningElsewhereForTrain(unittest.TestCase):
    """The adoption check built on top of `_own_train_process`, via `running_elsewhere`."""

    name = "tsae_layer6_4x_k4"

    def test_tail_on_log_is_not_adopted_as_the_run(self):
        processes = [f"user 5678 1 0 12:00 ? 00:00:00 tail -f {scheduler.LOGS / f'{self.name}.log'}"]
        job = _job(self.name, kind="train")
        self.assertFalse(scheduler.running_elsewhere(job, processes))

    def test_real_training_command_is_adopted(self):
        processes = [
            f"uv run zeitgeist train tsae --checkpoint-dir {scheduler.CELLS_BY_NAME[self.name].path} "
            "--num-checkpoints 8"
        ]
        job = _job(self.name, kind="train")
        self.assertTrue(scheduler.running_elsewhere(job, processes))

    def test_no_matching_process_is_not_adopted(self):
        processes = ["some unrelated line", "uv run zeitgeist features analyze --sae-path /x"]
        job = _job(self.name, kind="train")
        self.assertFalse(scheduler.running_elsewhere(job, processes))


class TestPartitionIdle(unittest.TestCase):
    """S2: `partition_idle` must place every idle job in exactly one of pending/blocked/parked,
    and a parked job must still read as outstanding work in the termination check."""

    @staticmethod
    def _ready(name, failures=0):
        return _job(name, kind="analyze", failures=failures)

    @staticmethod
    def _not_ready(name):
        # `after` names a marker that will never exist, so ready() is deterministically False.
        return _job(name, kind="analyze", after=Path("/tmp/does-not-exist-marker-for-tests"))

    def test_ready_job_is_pending(self):
        job = self._ready("a")
        pending, blocked, parked = scheduler.partition_idle([job], adopted=[])
        self.assertEqual((pending, blocked, parked), ([job], [], []))

    def test_not_ready_job_is_blocked(self):
        job = self._not_ready("b")
        pending, blocked, parked = scheduler.partition_idle([job], adopted=[])
        self.assertEqual((pending, blocked, parked), ([], [job], []))

    def test_maxed_out_failures_is_parked_not_dropped(self):
        job = self._ready("c", failures=scheduler.MAX_FAILURES)
        pending, blocked, parked = scheduler.partition_idle([job], adopted=[])
        self.assertEqual((pending, blocked, parked), ([], [], [job]))

    def test_failures_below_max_still_pending(self):
        job = self._ready("c2", failures=scheduler.MAX_FAILURES - 1)
        pending, blocked, parked = scheduler.partition_idle([job], adopted=[])
        self.assertEqual((pending, blocked, parked), ([job], [], []))

    def test_adopted_job_lands_in_no_bucket(self):
        # Not double-counted: something else is already doing this job's work.
        job = self._ready("d")
        pending, blocked, parked = scheduler.partition_idle([job], adopted=[job])
        self.assertEqual((pending, blocked, parked), ([], [], []))

    def test_every_idle_job_is_placed_exactly_once(self):
        jobs = [
            self._ready("ready"),
            self._not_ready("blocked"),
            self._ready("parked", failures=scheduler.MAX_FAILURES),
            self._ready("adopted"),
        ]
        adopted = [jobs[3]]
        pending, blocked, parked = scheduler.partition_idle(jobs, adopted=adopted)
        seen = pending + blocked + parked + adopted
        self.assertCountEqual(seen, jobs)
        self.assertEqual({j.name for j in pending}, {"ready"})
        self.assertEqual({j.name for j in blocked}, {"blocked"})
        self.assertEqual({j.name for j in parked}, {"parked"})

    def test_parked_job_alone_prevents_all_work_complete(self):
        """Mirrors `_run_iteration`'s termination guard: with nothing pending, running, blocked
        or adopted, a single parked job must still stop the "all work complete" verdict."""
        job = self._ready("e", failures=scheduler.MAX_FAILURES)
        pending, blocked, parked = scheduler.partition_idle([job], adopted=[])
        running, adopted = [], []
        all_complete = not pending and not running and not blocked and not adopted and not parked
        self.assertFalse(all_complete)

    def test_truly_nothing_left_is_all_work_complete(self):
        pending, blocked, parked = scheduler.partition_idle([], adopted=[])
        running, adopted = [], []
        all_complete = not pending and not running and not blocked and not adopted and not parked
        self.assertTrue(all_complete)


class TestCellNaming(unittest.TestCase):
    """The original fleet's cells must keep the exact name/root/key they always had -- every
    pre-existing checkpoint, log and `.done` marker on disk is addressed by that string, and this
    scheduler now also drives cells on other roots that must never collide with them."""

    def test_original_fleet_cell_is_unqualified(self):
        cell = scheduler.Cell(block=6, contrastive_coefficient=0.05, temperature=0.05)
        self.assertEqual(cell.name, "tsae_layer6_4x_k4")
        self.assertEqual(cell.root, scheduler.FLEET_ROOT)
        self.assertEqual(cell.key, "tsae_layer6_4x_k4")

    def test_different_mix_gets_its_own_root_and_a_qualified_key(self):
        cell = scheduler.Cell(block=6, train_mix=scheduler.KS1M_ONLY_MIX)
        self.assertNotEqual(cell.root, scheduler.FLEET_ROOT)
        self.assertEqual(cell.root.name, "chronos2-baseline-ks1m")
        self.assertEqual(cell.key, "chronos2-baseline-ks1m__tsae_layer6_4x_k4")

    def test_different_model_gets_its_own_root_and_a_qualified_key(self):
        cell = scheduler.Cell(block=2, slug="tirex2")
        self.assertEqual(cell.root.name, "tirex2-baseline-ks1m-gift5k")
        self.assertEqual(cell.key, "tirex2-baseline-ks1m-gift5k__tsae_layer2_4x_k4")

    def test_expansion_and_k_are_spelled_out_in_the_name(self):
        cell = scheduler.Cell(block=2, expansion=16, k=8)
        self.assertEqual(cell.name, "tsae_layer2_16x_k8")


class TestCellKeyUniqueness(unittest.TestCase):
    """Every cell this scheduler drives must be addressable by a distinct key: two cells sharing a
    key would silently share `CELLS_BY_NAME`, job names and `scheduler_state.json` assignments."""

    def test_every_cell_key_is_unique(self):
        keys = [cell.key for cell in scheduler.CELLS]
        self.assertEqual(len(keys), len(set(keys)))

    def test_cells_by_name_covers_every_cell(self):
        self.assertEqual(len(scheduler.CELLS_BY_NAME), len(scheduler.CELLS))


class TestTrainArgvDeviations(unittest.TestCase):
    """`train_argv` only carries `--expansion-factor`/`--k` when they deviate from the CLI's own
    defaults (4, 4), per its own docstring -- a future default change should be felt here, not
    silently pinned to today's value."""

    def test_default_expansion_and_k_add_no_flags(self):
        cell = scheduler.Cell(block=2, contrastive_coefficient=0.05, temperature=0.05)
        argv = scheduler.train_argv(cell)
        self.assertNotIn("--expansion-factor", argv)
        self.assertNotIn("--k", argv)

    def test_nondefault_expansion_adds_the_flag(self):
        cell = scheduler.Cell(block=2, expansion=16, contrastive_coefficient=0.05, temperature=0.05)
        argv = scheduler.train_argv(cell)
        self.assertIn("--expansion-factor", argv)
        self.assertEqual(argv[argv.index("--expansion-factor") + 1], "16")

    def test_nondefault_k_adds_the_flag(self):
        cell = scheduler.Cell(block=2, k=8, contrastive_coefficient=0.05, temperature=0.05)
        argv = scheduler.train_argv(cell)
        self.assertIn("--k", argv)
        self.assertEqual(argv[argv.index("--k") + 1], "8")

    def test_original_fleet_cell_keeps_the_fixed_weight(self):
        # No disk read for this one: same slug, same mix as the fleet always trained on, so
        # `train_weight` returns the fixed constant rather than deriving one from a corpus.
        cell = scheduler.Cell(block=2, contrastive_coefficient=0.05, temperature=0.05)
        self.assertEqual(scheduler.train_weight(cell), scheduler.HDF5_WEIGHT)


class TestMultiModelDumpGating(unittest.TestCase):
    """A multi-model cell's training must wait on its model's `dump` job; the original fleet, on
    an already-fully-dumped model, must not wait on anything."""

    def test_multi_model_slugs_are_every_registered_adapter_but_the_primary(self):
        from zeitgeist.models import MODEL_SLUGS

        self.assertEqual(set(scheduler.MULTI_MODEL_SLUGS), set(MODEL_SLUGS) - {"chronos2"})
        self.assertEqual(len(scheduler.MULTI_MODEL_SLUGS), len(set(scheduler.MULTI_MODEL_SLUGS)))

    def test_original_fleet_train_job_has_no_dump_dependency(self):
        jobs = scheduler.build_jobs()
        job = next(j for j in jobs if j.kind == "train" and j.subject == "tsae_layer6_4x_k4")
        self.assertIsNone(job.after)

    def test_multi_model_train_job_waits_on_its_dump_marker(self):
        jobs = scheduler.build_jobs()
        job = next(
            j for j in jobs if j.kind == "train" and j.subject == "chronos_bolt-baseline-ks1m-gift5k__tsae_layer2_4x_k4"
        )
        self.assertEqual(job.after, scheduler.dump_marker("chronos_bolt"))

    def test_every_dumped_slug_has_a_dump_job(self):
        jobs = scheduler.build_jobs()
        dump_subjects = {j.subject for j in jobs if j.kind == "dump"}
        self.assertEqual(dump_subjects, scheduler._DUMPED_SLUGS)

    def test_ttm_r3_train_job_waits_on_its_dump_marker(self):
        # ttm_r3 has zero pre-existing dumps (docs/multi_model.md), so every one of its blocks,
        # including block_0, must gate on the dump job like the other multi-model slugs.
        jobs = scheduler.build_jobs()
        job = next(
            j for j in jobs if j.kind == "train" and j.subject == "ttm_r3-baseline-ks1m-gift5k__tsae_layer0_4x_k4"
        )
        self.assertEqual(job.after, scheduler.dump_marker("ttm_r3"))

    def test_t0_train_job_waits_on_its_dump_marker(self):
        # t0 also has zero pre-existing dumps.
        jobs = scheduler.build_jobs()
        job = next(j for j in jobs if j.kind == "train" and j.subject == "t0-baseline-ks1m-gift5k__tsae_layer1_4x_k4")
        self.assertEqual(job.after, scheduler.dump_marker("t0"))

    def test_ttm_r3_and_t0_dump_jobs_cover_all_three_blocks_each(self):
        # Unlike the other five models (only some blocks missing), ttm_r3 and t0 have no dumps at
        # all yet, so DUMP_SPECS must list all three of their default blocks each.
        specs = dict((slug, blocks) for slug, blocks, _end_series in scheduler.DUMP_SPECS)
        self.assertEqual(specs["ttm_r3"], ("block_0", "block_1", "block_2"))
        self.assertEqual(specs["t0"], ("block_1", "block_12", "block_22"))

    def test_ttm_r3_and_t0_dump_full_mixture(self):
        # Both are small enough per-series (~43 kB and ~68 kB) that, unlike FlowState, they don't
        # need an --end-series subset.
        specs = dict((slug, end_series) for slug, _blocks, end_series in scheduler.DUMP_SPECS)
        self.assertIsNone(specs["ttm_r3"])
        self.assertIsNone(specs["t0"])

    def test_chronos2_synth_train_job_waits_on_its_dump_marker(self):
        # chronos2_synth has zero pre-existing dumps too.
        jobs = scheduler.build_jobs()
        job = next(
            j
            for j in jobs
            if j.kind == "train" and j.subject == "chronos2_synth-baseline-ks1m-gift5k__tsae_layer2_4x_k4"
        )
        self.assertEqual(job.after, scheduler.dump_marker("chronos2_synth"))

    def test_chronos2_synth_dump_job_covers_all_three_blocks_at_full_mixture(self):
        specs_blocks = dict((slug, blocks) for slug, blocks, _end_series in scheduler.DUMP_SPECS)
        specs_end = dict((slug, end_series) for slug, _blocks, end_series in scheduler.DUMP_SPECS)
        self.assertEqual(specs_blocks["chronos2_synth"], ("encoder_block_2", "encoder_block_6", "encoder_block_10"))
        self.assertIsNone(specs_end["chronos2_synth"])

    def test_tirex_train_job_waits_on_its_dump_marker(self):
        # tirex has zero pre-existing dumps too (unlike tirex2, whose mid/late blocks already
        # exist from the 2026-09-19 first run).
        jobs = scheduler.build_jobs()
        job = next(
            j for j in jobs if j.kind == "train" and j.subject == "tirex-baseline-ks1m-gift5k__tsae_layer2_4x_k4"
        )
        self.assertEqual(job.after, scheduler.dump_marker("tirex"))

    def test_tirex_dump_job_covers_all_three_blocks_at_full_mixture(self):
        specs_blocks = dict((slug, blocks) for slug, blocks, _end_series in scheduler.DUMP_SPECS)
        specs_end = dict((slug, end_series) for slug, _blocks, end_series in scheduler.DUMP_SPECS)
        self.assertEqual(specs_blocks["tirex"], ("block_2", "block_6", "block_10"))
        self.assertIsNone(specs_end["tirex"])


class TestStepsSweepCellNaming(unittest.TestCase):
    """The steps-sweep axis (task 5) uses `name_suffix`, not a change to `Cell.name`'s format, so
    it must produce a distinct, correctly-suffixed name/key while still living on the fleet's own
    root (same slug, same mix as the baseline)."""

    def test_steps_suffix_is_in_the_name_and_key(self):
        cell = scheduler.Cell(
            block=6,
            steps=25_000,
            name_suffix="_steps25k",
            contrastive_coefficient=0.05,
            temperature=0.05,
        )
        self.assertEqual(cell.name, "tsae_layer6_4x_k4_steps25k")
        self.assertEqual(cell.key, "tsae_layer6_4x_k4_steps25k")
        self.assertEqual(cell.root, scheduler.FLEET_ROOT)

    def test_default_steps_cell_is_unaffected(self):
        # No suffix, no `steps` override: this is exactly the pre-existing baseline cell shape.
        cell = scheduler.Cell(block=6, contrastive_coefficient=0.05, temperature=0.05)
        self.assertEqual(cell.steps, scheduler.STEPS)
        self.assertEqual(cell.name, "tsae_layer6_4x_k4")


class TestStepsSweepTrainArgv(unittest.TestCase):
    """`train_argv` only carries `--training-steps` when a cell deviates from the CLI's own
    100,000-step default, the same "deliberate deviations only" convention `--expansion-factor`/
    `--k` already follow."""

    def test_nondefault_steps_adds_the_flag(self):
        cell = scheduler.Cell(block=2, steps=25_000, contrastive_coefficient=0.05, temperature=0.05)
        argv = scheduler.train_argv(cell)
        self.assertIn("--training-steps", argv)
        self.assertEqual(argv[argv.index("--training-steps") + 1], "25000")

    def test_default_steps_adds_no_flag(self):
        cell = scheduler.Cell(block=2, contrastive_coefficient=0.05, temperature=0.05)
        argv = scheduler.train_argv(cell)
        self.assertNotIn("--training-steps", argv)


class TestStepsSweepTrainWeight(unittest.TestCase):
    """A steps-sweep cell must fall through to the dynamic weight branch rather than reusing the
    fixed `HDF5_WEIGHT`, which was sized specifically for 100,000 steps on the baseline mix and
    would be wrong (too small for >100k steps, needlessly large for <100k) for any other step
    count."""

    def test_nondefault_steps_cell_does_not_take_the_fixed_weight_branch(self):
        # Pure condition check, no disk/corpus access: same slug and mix as the fleet, but a
        # non-default step count must not satisfy `train_weight`'s fixed-weight guard.
        cell = scheduler.Cell(block=2, steps=25_000, contrastive_coefficient=0.05, temperature=0.05)
        self.assertFalse(
            cell.slug == scheduler.SLUG and cell.train_mix == scheduler.MIX and cell.steps == scheduler.STEPS
        )

    def test_nondefault_steps_cell_gets_a_numeric_weight_from_the_real_corpus(self):
        cell = scheduler.Cell(block=2, steps=25_000, contrastive_coefficient=0.05, temperature=0.05)
        weight = scheduler.train_weight(cell)
        self.assertNotEqual(weight, scheduler.HDF5_WEIGHT)
        self.assertGreater(weight, 0)
        # A 25k-step cell needs a quarter the epochs of the 100k-step baseline over the same
        # corpus, so its dynamic weight should be well below the fixed constant sized for 100k.
        self.assertLess(weight, scheduler.HDF5_WEIGHT)


class TestOriginalFleetUnaffectedByStepsSweep(unittest.TestCase):
    """Regression guard: adding the steps-sweep axis must not change any pre-existing baseline
    cell's name, key or weight."""

    def test_baseline_cell_name_key_and_weight_unchanged(self):
        cell = scheduler.Cell(block=6, contrastive_coefficient=0.05, temperature=0.05)
        self.assertEqual(cell.name, "tsae_layer6_4x_k4")
        self.assertEqual(cell.key, "tsae_layer6_4x_k4")
        self.assertEqual(scheduler.train_weight(cell), scheduler.HDF5_WEIGHT)

    def test_only_the_steps_sweep_cells_deviate_from_the_baseline_step_count(self):
        """The steps sweep sits on FLEET_ROOT beside every other fleet cell (same slug/mix) and
        is marked by a "_steps" name suffix; it must leave every other cell's `steps` untouched."""
        fleet_cells = [cell for cell in scheduler.CELLS if cell.root == scheduler.FLEET_ROOT]
        steps_sweep_cells = [cell for cell in fleet_cells if "_steps" in cell.name_suffix]
        non_steps_fleet_cells = [cell for cell in fleet_cells if "_steps" not in cell.name_suffix]
        self.assertTrue(steps_sweep_cells)
        self.assertTrue(non_steps_fleet_cells)
        for cell in steps_sweep_cells:
            self.assertNotEqual(cell.steps, scheduler.STEPS)
        for cell in non_steps_fleet_cells:
            self.assertEqual(cell.steps, scheduler.STEPS)


class TestBlockLabel(unittest.TestCase):
    """The activation-key convention: `encoder_block_N` for the three Chronos encoders
    (chronos2, chronos2_synth, chronos_bolt), `block_N` for everything else. chronos2_synth is a
    `Chronos2Adapter` subclass with the same encoder_block_N-keyed activations as chronos2 itself,
    so a wrong `block_N` here would silently point every corpus/index/analyze path at a
    nonexistent file rather than the real one."""

    def test_chronos_family_uses_encoder_block_prefix(self):
        for slug in ("chronos2", "chronos_bolt", "chronos2_synth"):
            with self.subTest(slug=slug):
                self.assertEqual(scheduler.block_label(2, slug), "encoder_block_2")

    def test_non_chronos_models_use_bare_block_prefix(self):
        for slug in ("timesfm3", "tirex2", "flowstate", "toto2", "ttm_r3", "t0"):
            with self.subTest(slug=slug):
                self.assertEqual(scheduler.block_label(2, slug), "block_2")


def test_a_second_scheduler_refuses_to_start_while_the_lock_is_held(tmp_path, monkeypatch):
    """Without the lock, a second copy would adopt nothing it launched itself and double-launch."""
    monkeypatch.setattr(scheduler, "LOCK", tmp_path / "scheduler.lock")
    held = jobs.hold_single_instance_lock(scheduler.LOCK)
    try:
        with pytest.raises(SystemExit, match="already running"):
            scheduler.main()
    finally:
        held.close()


def test_training_counts_as_finished_only_once_the_inference_cfg_exists(tmp_path, monkeypatch):
    """`final/` appears before any weights are written, so it must not read as "trained"."""
    monkeypatch.setattr(scheduler, "CKPT", tmp_path)
    cell = scheduler.Cell(block=6, contrastive_coefficient=0.05, temperature=0.05)
    job = _job(cell.key, kind="train", done_when=cell.trained)
    (cell.path / "final" / "inference").mkdir(parents=True)
    assert not job.finished
    (cell.inference / "cfg.json").write_text("{}")
    assert job.finished


def test_train_and_index_jobs_gate_on_the_same_marker():
    jobs_by_key = {(job.kind, job.subject): job for job in scheduler.build_jobs()}
    cell = scheduler.CELLS_BY_NAME["tsae_layer6_4x_k4"]
    assert jobs_by_key[("train", cell.key)].done_when == cell.trained
    assert jobs_by_key[("index", cell.key)].after == cell.trained
    assert cell.trained == cell.inference / "cfg.json"


def test_train_argv_compares_against_train_configs_own_defaults(monkeypatch):
    """A cell's 4x/k4/100k is its recipe: if `zeitgeist train`'s default moves, the flag appears."""
    cell = scheduler.Cell(block=2, contrastive_coefficient=0.05, temperature=0.05)
    assert "--expansion-factor" not in scheduler.train_argv(cell)
    moved = {**scheduler.TRAIN_DEFAULTS, "expansion_factor": 8, "k": 16, "total_training_steps": 50_000}
    monkeypatch.setattr(scheduler, "TRAIN_DEFAULTS", moved)
    argv = scheduler.train_argv(cell)
    for flag, value in (("--expansion-factor", "4"), ("--k", "4"), ("--training-steps", "100000")):
        assert argv[argv.index(flag) + 1] == value


def test_matryoshka_cells_leave_the_widths_to_the_cli_default():
    cell = next(cell for cell in scheduler.CELLS if cell.architecture == "matryoshka-batchtopk")
    assert "--matryoshka-widths" not in scheduler._architecture_args(cell)


def test_one_process_snapshot_answers_every_adoption_check():
    """`adopted_jobs` takes the pass's snapshot rather than running `pgrep` once per job."""
    cell = scheduler.CELLS_BY_NAME["tsae_layer6_4x_k4"]
    index = _job(f"index-{cell.key}", kind="index", subject=cell.key)
    analyze = _job(f"analyze-{cell.key}", kind="analyze", subject=cell.key)
    processes = [f"uv run zeitgeist build-index --sae-path {cell.inference} --force"]
    assert scheduler.adopted_jobs([index, analyze], processes) == [index]


class TestIndexLane(unittest.TestCase):
    """The fp32 models' `build-index` runs the model in its known-concepts pass, which is hours
    slower on CPU (`docs/multi_model.md`) -- those route to the GPU lane; the two Chronos encoders
    stay on the CPU lane as the fleet always has."""

    def test_fp32_models_index_on_gpu(self):
        for slug in ("timesfm3", "tirex2", "flowstate", "toto2", "ttm_r3", "t0"):
            with self.subTest(slug=slug):
                self.assertEqual(scheduler.Cell(block=2, slug=slug).index_lane, "gpu")

    def test_chronos_models_index_on_cpu(self):
        for slug in ("chronos2", "chronos_bolt", "chronos2_synth"):
            with self.subTest(slug=slug):
                self.assertEqual(scheduler.Cell(block=2, slug=slug).index_lane, "cpu")

    def test_gpu_lane_index_argv_has_no_hardcoded_cpu_device(self):
        jobs = scheduler.build_jobs()
        job = next(
            j for j in jobs if j.kind == "index" and j.subject == "tirex2-baseline-ks1m-gift5k__tsae_layer2_4x_k4"
        )
        self.assertEqual(job.lane, "gpu")
        self.assertNotIn("--device", job.argv)


def test_dump_jobs_name_every_block_in_the_form_prepare_activations_parses():
    """``--block`` repeats once per key; the old space-separated list now fails to parse."""
    from conftest import parse_cli

    from zeitgeist.cli import prepare_activations

    dumps = {job.subject: job for job in scheduler.build_jobs() if job.kind == "dump"}
    assert dumps
    for slug, blocks, _end_series in scheduler.DUMP_SPECS:
        argv = dumps[slug].argv
        assert argv[:2] == ["zeitgeist", "prepare-activations"]
        assert parse_cli(prepare_activations.command, *argv[2:]).block == tuple(blocks)


if __name__ == "__main__":
    unittest.main()
