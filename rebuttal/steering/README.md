# Steering experiments from the rebuttal

Run commands from the repository root after `uv sync --extra dev`. Set
`ZEITGEIST_STEERING_ROOT` to a separate directory for data, checkpoints, and outputs.
Forecast runs use one CUDA device per process. Use the original backbone snapshots and
inference SAE exports for numerical reproduction.

## Synthetic effect recovery

The original experiment in Appendix E.1 uses
[`generate_known_dynamics.py`](../../scripts/generate_known_dynamics.py) and
[`optimize_known_dynamics_steering.py`](../../scripts/optimize_known_dynamics_steering.py).

For the expanded comparison in Appendix E.2, use `rebuttal.steering.synthetic` as
the module prefix, for example
`uv run python -m rebuttal.steering.synthetic.run_baseline --help`. The fit seeds are 260928, 20261106, and 20261107. Each
has four families (0–3) and two settings (`independent`, `reversal`).

1. Place the original `known_dynamics.h5` and `split.npz` for seed 260928
   under `$ZEITGEIST_STEERING_ROOT/anchor/`. Their hashes are in
   [`baseline.json`](synthetic/baseline.json). Place the Chronos-2 layer-2
   inference export under `checkpoints/chronos2/` in the same run root.
2. Run `run_baseline prepare` for each fit seed using
   `--manifest rebuttal/steering/synthetic/baseline.json`, `--sae-path`, `--seed`,
   and `--output-path`. Run `run_baseline evaluate` with the same manifest and
   checkpoint, plus `--cache-path`, `--family`, `--arm`, and `--output-path`.
   Save the caches and results as `cache-seed<seed>.h5` and
   `seed<seed>-family<family>-<arm>.h5` under `runs/controls/full/chronos2/`.
   These two steps can also use the archived baseline caches and results.
3. Run `val_search` and then `independent_audit_val` for each cell. The search
   takes `--seed`, `--family`, and `--arm`. The audit takes the cell name
   (`seed<seed>-family<family>-<arm>`). Run `phase2_plan` once. For the cells
   it lists, run `phase2_val` and `independent_audit_phase2` with the same
   arguments as their phase-one counterparts.
4. Run `prepare_fresh`, `independent_audit_fresh_data`, then `fresh_freeze`.
   Run `fresh_evaluate` per cell with `--seed`, `--family`, and `--arm`. It
   applies the frozen policies to test generator seeds 20261113, 20261116, and
   20261118. Effect MAE compares the edited-minus-native median forecast with
   the analytic effect for the pair. Reversal fits the positive rule and
   uses its sign to orient the edit for both rules in the family.
5. Run `collect_fresh`, `summarize_fresh`, `compact_fresh_losses`,
   `bootstrap_fresh`, and `comparison_points`. Run `plot_print_size` followed
   by `plot_main_intended_style` for the paper comparison and gain-ablation
   figures. Run `collect_val` followed by `plot_validation_velocity` for
   the validation gain curves. These stages use stored predictions and scores.

### SAE training seeds

For Appendix E.5, use separate layer-2 Chronos-2 T-SAE exports from training
seeds 42, 43, and 44. Training used the common activation corpus and 100,000 steps
of 4,096 tokens each.
The [SAE configuration guide](../../docs/sae_configurations.md)
documents the repo's `zeitgeist train tsae` entry point.

Set `dgp_seeds` to `[260928]` in a copy of `baseline.json`. For each export,
run `run_baseline prepare`, all eight `run_baseline evaluate` cells, and
`summarize_baseline` in a separate output directory. This keeps the same 2,048
test pairs per setting for all three SAEs. The original per-seed launch and
freeze scripts and the cross-seed similarity collector are held in the run
archive. The shared helpers here are ports from the available source snapshots.
Exact historical GPU reruns require that archive and the original environments.

## Real forecasts

- **Christmas (Appendix E.3).** Use the existing
  [electricity preparation](../../scripts/prepare_christmas_electricity.py),
  [feature discovery](../../scripts/christmas_feature_discovery.py),
  [forecast](../../scripts/christmas_nextday_forecast.py),
  [quantile evaluation](../../scripts/christmas_nextday_probabilistic.py),
  and [strength sweep](../../scripts/christmas_alpha_sweep.py) scripts.
- **ERCOT WEST (Appendix E.4).** The module prefix is `rebuttal.steering.ercot`.
  Put the FEV ERCOT Parquet file under `runs/domain_search_20261107/fev/source/ercot.parquet`
  in the run root. Download the [pinned hourly ERCOT parquet](https://huggingface.co/datasets/autogluon/fev_datasets/resolve/d3e7e720f4158eab03ebcb021f1cce779cd92acc/ercot/1H/train-00000-of-00001.parquet)
  as `ercot.parquet`. The `prepare` stage verifies
  the source hash and extracts the fixed observed contexts and 48-hour future.
  Run `run --model chronos2` and `run --model timesfm3`, each with
  `--output "$ZEITGEIST_STEERING_ROOT/runs/real_event_feature_search_20261108/ercot_context_v1/results_v2/<model>"`.
  Use the layer-2 inference exports under `checkpoints/<model>/`. Then run
  `analyze_chronos2`, `analyze_timesfm3`, `plot_chronos2`, and `plot_timesfm3`.
  The displayed WEST case compares both signs of the SAE, PCA, and the fixed
  random decoder direction against the same observed future.
