# `zeitgeist compare checkpoints`

Reference for the checkpoint-comparison command: what it plots, how it discovers checkpoints,
and how it decides which checkpoints share a series. Implementation lives in
`zeitgeist/compare/checkpoints.py` (the logic) and `zeitgeist/cli/compare/checkpoints.py`
(the CLI wrapper) — this doc explains the *why*; read those modules' own docstrings for the
line-level detail.

```
uv run zeitgeist compare checkpoints --axis k
uv run zeitgeist compare checkpoints --axis all
```

Discovers every finished checkpoint under `--checkpoints-root` (default `checkpoints`), reads
one training-configuration value per checkpoint for the chosen `--axis`, and renders one PDF per
metric plus `metrics.csv` into `<checkpoints-root>/comparisons/by-<axis>/`. Omitting `--axis`
lists the distinct values found for every axis across the discovered checkpoints, so you can see
what's comparable before picking one.

## Axes

`--axis <layer|expansion|k|sae-type|model|data-mix|steps|probing-data|contrastive-coef|temperature|all>`

`layer` is **1-based** in every `compare` input and output — figures, legends, `--filter layer=`,
`--layers` of `compare concept-probes`, every `metrics.csv`/`concept_probing.csv` `layer` column
and file name (`concept_metrics_layer<L>.pdf`) — as a paper counts layers: block `N` of the
activation key (`encoder_block_<N>`) is layer `N + 1`, and **layer 0 is the model input** (the
residual stream entering block 0, activation key `<prefix>_input`). The convention lives in one
place, `zeitgeist.paths.layer_of_block_key`/`block_key_of_layer`. Only checkpoint directory names
(`tsae_layer6_4x_k4`) keep the 0-based block index, so `tsae_layer6_...` is layer 7; an SAE on the
model input spells its block `input` (`tsae_layerinput_4x_k4`, as `compare concept-probes`'s
`--sae` template expects). A
`concept_probing.csv` cached before this convention (no `schema_version` column, 0-based `layer`)
is converted in place on its next read. `contrastive-coef`/`temperature` are the T-SAE's
contrastive-loss knobs (`TSAETrainingSAEConfig`); they are NaN ("not applicable") for every other
architecture, and exist as axes so the `_ccX_tY` ablation runs no longer collide with the baseline
T-SAE on their layer.

Each axis reads one field from the checkpoint's **training** `cfg.json` — the file written next
to the weights that produced `feature_analysis.h5`, not the smaller cfg sae-lens writes for the
`inference/` export (that one drops `k` and rewrites `architecture` to `"jumprelu"`, the
threshold approximation inference runs with). Concretely: `sae_path.parent / "cfg.json"` for a
discovered `.../<run>/final/inference` directory.

`data-mix` reads `cfg["metadata"]["training_data"]` and `steps` reads
`cfg["metadata"]["total_training_steps"]`. Every checkpoint trained since 2026-09-17 stamps that
metadata unconditionally (`zeitgeist.saes.training.config.common_sae_kwargs`); an older checkpoint
raises `KeyError` on extraction instead, which lands a silent NaN in the frame rather than an
error. A NaN axis value is genuinely "not applicable", not a missing measurement, and is excluded
from series labels rather than rendered as `nan`.

`--axis all` loops over every axis, writing each into its own `by-<axis>/` directory with a
small progress bar. It does not accept `--output-dir`, since it needs one directory per axis.

## Filtering

`--filter AXIS=VALUE[,VALUE...]`, repeatable across different axes (an axis may appear at most
once; comma-separate its values instead). Different axes AND together, values within one axis
OR together — `--filter model=amazon/chronos-2 --filter k=8,16` keeps checkpoints on that model
with `k` of either 8 or 16. Values are matched against the **raw** cfg value, not the prefixed
form the no-`--axis` listing prints — pass `--filter layer=3`, not `--filter layer="layer 3"`.

Filtering narrows the checkpoint set before both the axis-values listing and the plots, and any
`--filter` switches the output root from `comparisons/` to `comparisons-subset/` so a narrowed
run never overwrites the unfiltered fleet-wide comparison sitting at the same path.

## Metrics

Ten PDFs, one per `Metric` in `zeitgeist.compare.checkpoints.METRICS`:

| Metric | Column | Denominator |
|---|---|---|
| `fraction_dead` / `fraction_rare` / `fraction_common` / `fraction_dense` | share of each frequency class | all latents, at the common/dense firing-rate cuts (`zeitgeist.frequency.COMMON_MIN_FIRING_RATE` and `dense_rate_threshold`) |
| `fvu` / `mse` | reconstruction FVU / mean MSE per token | from `sae_core_metrics.json` (written by `build-index`, not `features analyze` — a checkpoint can have a complete `feature_analysis.h5` and no reconstruction numbers) |
| `fraction_mono` / `fraction_duo` / `fraction_mono_duo` | share of geometricity classes | latents **geometricity-classified**, not `n_frequent` |
| `locality_hop0` | share hop-0 (tightest) local | latents **locality-classified**, not `n_frequent` |

There is no more `count_live` — the absolute per-class *counts* (`n_dead` / `n_rare` / `n_common` /
`n_dense`) live only as columns in `metrics.csv`, not as separate plotted metrics. The geometricity
and locality fractions are deliberately *not* shares of `n_frequent` (the common+dense count) —
their own stage's classified population is the correct denominator, and the two only coincide once
a checkpoint has been re-scanned under firing-count-based frequency classes. A metric whose stage
never ran for a checkpoint returns NaN and that checkpoint's point is simply absent from that one
figure — never dropped from the other metrics or from `metrics.csv`.

## Checkpoint discovery

`discover_checkpoints(root)` searches `root` at **any depth** for
`final/inference/feature_analysis.h5` — a one-level glob would miss a base model's fleet living at
`<root>/<model>/<run>/final/inference`, and the omission would be invisible in the output (the
comparison would just come out smaller). Any path component starting with `_` or `.` disqualifies a
match at **any** level below `root` — `_` marks the pipeline's scratch/staging trees, including
finished studies archived under `checkpoints/_mixed_HPs/` (e.g. the training-data-mix study's
arms, `docs/training_data.md`), `.` the machinery's own (`.fp16-tmp`, `.claude/worktrees`,
…). Only the `final` export matches; a mid-training snapshot is included by passing it explicitly
via `--sae-path` (repeatable), which **replaces** discovery entirely rather than extending it, so
that call must list every directory wanted.

Checkpoint names are root-relative and only as qualified as the tree requires — run names can
repeat across base models or across an archived study's arms, so a flat fleet gets bare names
(`tsae_layer6_4x_k4`) while a nested one gets qualified names
(`chronos_bolt-baseline-ks1m-gift5k/tsae_layer6_4x_k4`, as under the default `checkpoints` root). Point `--checkpoints-root` directly at an
underscore-prefixed tree (e.g.
`checkpoints/_mixed_HPs/study-training-data-mixes/<arm>`) to compare within it — the `_`/`.`
exclusion only applies to path components *below* `--checkpoints-root`, not to the root itself.

## Series assignment

Within one figure, every distinct combination of the axes *other than* the one being plotted
gets its own series (`_series_assignment`) — plots never average across incomparable runs. If
every other axis is constant, every checkpoint lands on one unlabelled series. A collision (two
checkpoints matching the same series *and* the same x-position/category — typically a re-run
after a crash) is logged by name and only the first is plotted; the dropped point still exists in
`metrics.csv`.

## One-knob studies (`compare studies`)

`uv run zeitgeist compare studies [--model amazon/chronos-2] [--study k --study sae-type ...]`
(`zeitgeist/compare/studies.py`) renders the paper figures for the studies that branch off the
baseline recipe. `compare checkpoints --axis k` draws *every* discovered run, so the k variants
share a figure with the steps, expansion and contrastive variants on the same layers and the
baseline sits under all of them; here each figure holds exactly one study's runs.

A study varies one knob; a checkpoint belongs to it when every *other* knob of
`BASELINE_RECIPE` (plus the base model) holds its baseline value. A knob only one architecture has
(the T-SAE's `contrastive-coef`/`temperature`) never disqualifies another architecture's run.

| Study | Varied knob | Values | Layers |
|---|---|---|---|
| `steps` | training steps | 25k, 50k, 75k, **100k**, 150k | 3, 7, 11 |
| `k` | active latents per token | 2, **4**, 8, 16 | 3, 7, 11 |
| `expansion` | `d_SAE / d_in` | 2, **4**, 8, 16 | 3, 7, 11 |
| `sae-type` | architecture | **T-SAE**, BatchTopK, Matryoshka | 1–12 |
| `data-mix` | SAE training data | **KernelSynth 1M + GIFT-Eval 5k**, KernelSynth 1M | 3, 7, 11 |
| `model` | base model | **Chronos-2**, Chronos-2 Synth | 3, 7, 11 |
| `contrastive` | loss weight λ_temp × temperature τ (full grid) | λ_temp ∈ {**0.05**, 0.2, 0.5, 1}, τ ∈ {**0.05**, 1} | 7 |

(Bold = baseline; values as on disk for Chronos-2 on 2026-09-25. The baseline recipe itself exists
on all 12 layers, so every by-layer figure carries the full-depth baseline beside the variants.)
The `model` study is restricted to Chronos-2 Synth (`Study.values`): every other base model is a
different network with a different depth, compared by the radar below instead. Figures label
every model by its adapter's `display_name`.

Output goes under `<checkpoints-root>/comparisons/studies/<model slug>/` (`--output-dir`
overrides it). Per study, into its `<study>/` subdirectory:

- `by_layer.pdf` — FVU, mono-geometric %, duo-geometric % and hop-0-local %
  (`HEADLINE_METRICS`; the radar shows all but FVU) over the 1-based layer, one series per knob value, the baseline
  drawn heavier. Skipped when the variants sit on one layer (`contrastive`).
- `by_layer/<metric>.pdf` — the same view, one column-width figure per metric in `METRICS`.
- `summary.pdf` — the same four metrics side by side over the varied knob itself (x axis), one
  series per layer the variants exist on. A numeric knob is a line plot with the baseline marked; a
  categorical one draws each value's mean over the layers every value was trained on, with each
  layer's own value shown individually.

plus, one level up in `<model slug>/`, a single `metrics.csv` of every checkpoint drawn by any
study, each once, with a `studies` column naming the studies it appears in.

Formulas and null values are those of the radar table below. Caveat for `data-mix`: the
KernelSynth-only arm was also *probed* on KernelSynth 1M (its `probing-data`), while the baseline
is probed on the default mix, so that study moves the training and the probing corpus together.

## Cross-model radar (`compare model-radar`)

`uv run zeitgeist compare model-radar` (`zeitgeist/compare/radar.py`) draws the same data two
ways into `<checkpoints-root>/comparisons/model-radar/`, with the rows it drew as `metrics.csv`
beside them. Both are one row of three radar panels, and in both each spoke is a foundation model:

- `model_radar.pdf`: one panel per metric (mono-geometric, duo-geometric and hop-0-local %; FVU
  is left off, see `RADAR_METRICS`), one line per layer position (early / mid / late, colored
  with viridis because the positions are ordered). Each panel has its own radial scale.
- `model_radar_by_layer.pdf`: the transpose, one panel per layer position, one line per metric
  (the shared muted palette; mono/duo keep the report's geometricity colors). All three panels
  share one radial scale, so a metric can be compared across layers.

Every model gets the same kind of SAE:

- **Baseline recipe only** (`zeitgeist.compare.checkpoints.BASELINE_RECIPE`, shared with `compare
  studies`): tsae, 4x, k=4, 100k steps, `DEFAULT_TRAINING_MIX`, and the default contrastive loss
  (`contrastive-coef`/`temperature` equal to `TSAETrainingSAEConfig`'s defaults). The last
  condition excludes Chronos-2's `_ccX_tY` ablation cells.
- **Each model's default blocks** (each adapter's `default_blocks`, the table in
  docs/multi_model.md): picked by name, not ranked from whatever exists, because Chronos-2 also
  has baseline SAEs on all 12 blocks from its block sweep. A model missing one of its blocks is
  dropped with a warning.
- **Spoke order** follows the paper's model table: encoder transformers, then decoder
  transformers, recurrent, SSM, MLP-mixer (the order of `ADAPTER_CLASSES`; spoke labels are the adapters' `display_name`).
- **Left off for now** (`EXCLUDED_SLUGS`): FlowState. It is pointwise (patch 1), so every latent
  is `too_few_patches` and its geometricity panels would be empty.

Metric definitions are those of the table above (FVU is used by `compare studies` only):

| Panel | Formula | Null value |
|---|---|---|
| Reconstruction FVU | `Σ‖x − x̂‖² / Σ‖x − x̄‖²` over the probing corpus | 1 (reconstructing every token as the mean) |
| Mono-geometric (%) | `mono / geometricity-classified` | 0 |
| Duo-geometric (%) | `duo / geometricity-classified` | 0 |
| Local at Hop 0 (%) | `hop-0 scope / locality-classified` | 0 |

A plotted model whose geometricity stage classified no latent into mono/duo/poly would show "n/a"
on those two panels, not a 0. Nothing is pooled across models. As with the per-axis plots above, the
comparison itself is between runs that differ on purpose.

## Concept probes (`compare concept-probes`)

`uv run zeitgeist compare concept-probes [--model chronos2] [--data ks1m-gift5k] [--layers 3 --layers 7 --layers 11]`
(`zeitgeist/compare/concept_probes.py`, whose module docstring documents the method) asks, per
synthetic concept from `zeitgeist gen-concepts`, how well a logistic-regression probe on the raw
model activations at a layer (the paper's baseline) reads the concept out, against the single SAE
latent whose firing predicts it best. Both are fit on 80% of the corpus's series and scored on
the held-out 20%. The SAE side runs once per `--architectures` entry (default `tsae`, `batchtopk`,
`matryoshka`), each found at `checkpoints/<model>-baseline-<data>/<--sae template>/final/inference`
(template `{arch}_layer{block}_4x_k4`, where `{block}` is the 0-based block, `input` for layer 0).

`--layers` is 1-based like everything above (default 3, 7, 11 = blocks 2, 6, 10). Into
`checkpoints/<model>-baseline-<data>/comparisons/concept_probing/` (`--out-dir` overrides it):

- `concept_probing.csv` — one row per (layer, architecture, concept, method), and also the cache:
  a re-run computes only the (layer, architecture) pairs it lacks, `--force` recomputes the
  requested ones. Rows carry `schema_version` 2; an older cache with 0-based `layer` values is
  converted in place on its next read.
- `concept_probing_table.tex` — the paper table (per-layer and overall geometric means).
- `concept_metrics_layer<L>.pdf` — Precision/Recall/F1 per concept for one layer, every
  architecture against the probe.
- `concept_metrics_all_layers.pdf` — the same panels for every requested layer in one figure.
- `concept_metrics_by_architecture.pdf` — each architecture's geometric mean across layers,
  against the probe.
