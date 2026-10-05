# Supplementary Code for *Finding the Zeitgeist in Time Series Foundation Models* 👻

Official code for the submission by Anonymous Authors.

## Installation

If you run in the [devcontainer](.devcontainer/devcontainer.json) (e.g., in VS Code), all should be set up automatically.

Optionally already log in to W&B using `wandb login` or set the `WANDB_API_KEY` environment variable to enable experiment tracking.
LLM feature captioning (`features caption-features`, `features analyze --with-captions`) reads
`OPENAI_API_KEY`; put it in an untracked `.env` at the repo root, which `import zeitgeist` loads.

This repo will potentially download hundreds of GBs of data and models.
Storing activations similarly requires a lot of disk space (potentially terabytes, depending on the configuration).
Be advised to keep an eye on disk usage (`df -h`) and clean up once done.

### Manual setup

First, we need some dependencies from the system package manager:

```shell
sudo apt-get update -q && sudo apt-get install -qy libzmq3-dev
```

This project uses `uv` for dependency management and virtual environments. It needs Python ≥ 3.12
(`requires-python`); the devcontainer uses 3.14.

```shell
pip install uv
# or run: curl -LsSf https://astral.sh/uv/install.sh | bash

uv sync --extra dev --extra gui
```

`gui` pulls in `streamlit` and `plotly` for the [feature atlas and the caption study](docs/feature_atlas_gui.md)
(`zeitgeist atlas`, `zeitgeist study ...`); their tests import `streamlit` at module scope, so the suite needs it too.

### Verify CUDA support

```shell
uv run python -c "import torch; print('cuda available', torch.cuda.is_available()); print('cuda version', torch.version.cuda); print('device count', torch.cuda.device_count()); print('devices', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]); print('compiled for', torch.cuda.get_arch_list())"
```

`torch` comes from PyTorch's `cu126` wheel index (see `[tool.uv.sources]` in `pyproject.toml`): since
torch 2.11 those are the only wheels still compiled for compute capability 7.0 (V100). `compiled for`
must list your GPU's `sm_XY`, or kernels fail with "no kernel image is available".

## Running

Assumptions of the code about the data:
- The time series are univariate

The code works with missing values (e.g., TS-Mixup 10M).

### Model support

Every stage that touches a foundation model goes through a `ModelAdapter`
([`zeitgeist/models/`](zeitgeist/models/)), so the pipeline
`prepare-activations -> train -> build-index -> features analyze` runs on any of these. Pass
`--model-id` (an HF id, or the slug below) to `prepare-activations`; everything downstream reads
the model back from the SAE checkpoint's provenance, which in turn comes from the corpus' own
`model_id` attribute.

| slug | HF id | activation keys |
|---|---|---|
| `chronos2` (default) | `amazon/chronos-2` | `encoder_block_input`, `encoder_block_0..11` |
| `chronos2_synth` | `autogluon/chronos-2-synth` | `encoder_block_input`, `encoder_block_0..11` |
| `chronos_bolt` | `amazon/chronos-bolt-base` | `encoder_block_input`, `encoder_block_0..11` |
| `timesfm3` | `google/timesfm-3.0-pytorch` | `block_input`, `block_0..19` |
| `tirex2` | `NX-AI/TiRex-2` | `block_input`, `block_0..11` |
| `tirex` | `NX-AI/TiRex` | `block_input`, `block_0..11` |
| `flowstate` | `ibm-research/flowstate` (rev `r1.1`) | `block_input`, `block_0..5` |
| `toto2` | `Datadog/Toto-2.0-2.5B` | `block_input`, `block_0..47` |
| `ttm_r3` | `ibm-granite/granite-timeseries-ttm-r3` (rev `2048-96-r3`) | `block_input`, `block_0..2` |
| `t0` | `theforecastingcompany/t0-beta` | `block_input`, `block_0..23` |

`<prefix>_<n>` is block `n`'s output; `<prefix>_input` is the residual stream entering block 0,
the model input. Every comparison output numbers layers 1-based, so the input is layer 0 and
block `n` is layer `n + 1` (`zeitgeist.paths.layer_of_block_key`); checkpoint directory names keep
the 0-based block. Width, patch size, context length, structural tokens, input normalization,
inference dtype and the default early/mid/late blocks of each model are tabulated in
[docs/multi_model.md](docs/multi_model.md), "Per-model facts and gotchas".

```shell
# Dump the baseline mix (DEFAULT_TRAINING_MIX) for another model, one corpus per block, one
# forward pass per batch. Weights are shares of series; set to each source's size, both are
# dumped whole -> data/tirex2/training_corpus_kernel_synth_1m+gifteval_pretrain_subset_5k_block_{1,6}.hdf5
uv run zeitgeist prepare-activations --model-id NX-AI/TiRex-2 \
    --data '[{"dataset":"training_corpus_kernel_synth_1m","weight":1000000},{"dataset":"gifteval_pretrain_subset_5k","source":"gift_pretrain","weight":414148}]' \
    --block block_1 --block block_6

# Train the baseline T-SAE + index on that corpus; its weight (epochs) is derived from its token
# count so the 100k-step default is reached (~9.21 here: patch 32 gives ~44M tokens, Chronos-2 ~89M)
uv run zeitgeist train-and-build-index tsae --model-id NX-AI/TiRex-2 --block block_6 \
    --checkpoint-dir checkpoints/tirex2-baseline/tsae_block6_4x_k4

# --hdf5-path defaults to the baseline-mix corpus of the SAE's own model and block
uv run zeitgeist features analyze --sae-path checkpoints/tirex2-baseline/tsae_block6_4x_k4/final/inference
```

Per-model quirks (kernel choice, which forward a capture runs, why a dtype is what it is) are
documented as comments in each adapter module; design decisions, per-model gotchas and the first
cross-model results are in [docs/multi_model.md](docs/multi_model.md). `measure-geometricity`
takes its `--patch-size` from the checkpoint's model unless told otherwise. What is
model-specific rather than generic:

- the **attention** and **gradient** attribution scorers (`compare locality-sweep` only) read
  Chronos-2's own internals and raise `NotImplementedError` for anything else (`chronos2_synth`
  is the same encoder architecture, so it's accepted too);
- **input maximization** needs gradients through the model, which neither TimesFM-3's `decode`
  nor Toto-2's `forecast` (both wrapped in `torch.no_grad`) provide. t0-beta's `forward` has no
  such wrapper, but its own scaler differentiates to `NaN` almost everywhere (an upstream
  `tfc-t0` bug — see docs/multi_model.md), so input-max silently produces `NaN` there rather
  than raising;
- **perturbation locality** removes the instance-norm confound exactly for the global-norm
  models (adding `chronos2_synth`) and only approximately for the causally normalized ones
  (TimesFM-3, FlowState, Toto-2, t0-beta) — see [`zeitgeist/locality/perturbation.py`](zeitgeist/locality/perturbation.py).
  TTM-R3 is a partial exception even though its input scaler is global: it also runs a LayerNorm
  over the whole flattened token grid before the mixer blocks, which restoring a perturbed
  patch's moments does not undo;
- **FlowState is pointwise**, so one series is 1024 tokens rather than 64: run the locality
  stage with `--model-batch-size 128` (a few GB; 1024 ran out of 32 GB, 32 was markedly
  slower, the current default of 512 is untested there), and `measure-geometricity`'s patch
  clustering degenerates (a "patch" is a single sample), so its verdicts mean nothing for that
  model. Its baseline-mix corpus is a 100,000-series subset (`DUMP_SPECS` in
  `scripts/pipeline_scheduler.py`) rather than the whole mix;
- **TTM-R3 caps `prediction_length` at 96 steps** (`ibm-granite/granite-timeseries-ttm-r3` ships
  as one checkpoint per context/horizon branch, not one config knob).

The labelled concept corpus `build-index` scores latents against is per patch size
(`data/synthetic_timeseries/synthetic_timeseries_patterns_len1024_patch{1,16,32}.hdf5`); the
default follows the model's patch size, and a missing file is a warning and a skip.
`gen-concepts --patch-length` generates patch 16 or 32 and `--derive-pointwise-from` derives
FlowState's patch-1 corpus from one of them; TTM-R3's patch size (64) has no corpus and
`gen-concepts` cannot generate one, so `build-index` warns and skips concept scoring for it.

### Preparing the data

```shell
# Generate the synthetic "known concepts" pattern corpus build-index probes against
uv run zeitgeist gen-concepts --patch-length 16   # and --patch-length 32 for the patch-32 models

# Prepare activations: Chronos-2 (the default model), kernel_synth_1m dataset, block 9
# This will also download the model and dataset if not already present
uv run zeitgeist prepare-activations --data training_corpus_kernel_synth_1m --block encoder_block_9

# Prepare activations: tsmixup_10m dataset, block 9
# This will also download the model and dataset if not already present
uv run zeitgeist prepare-activations --data training_corpus_tsmixup_10m --block encoder_block_9
```

A kernel_synth block is ~104 GB; the tsmixup corpus is ~1.7 TB. Dump a corpus only if
something downstream actually scans it — training can stream instead (see below), while
`build-index` and every `features` stage need a dump because they address tokens by a stable
`series_id`.

**`--data` also takes a weighted JSON list, for probing on a mixture of sources** — the same
three sources training can mix (kernel-synth, tsmixup, and `gift_pretrain`, the GIFT-Eval
*pretraining* slice, not the held-out benchmark below), dumped into one self-describing corpus
rather than several:

```shell
uv run zeitgeist prepare-activations \
  --data '[{"dataset":"training_corpus_kernel_synth_1m","weight":1.0},{"dataset":"gift_eval_pretrain_2k","source":"gift_pretrain","weight":0.5}]' \
  --block encoder_block_9
```

`weight` here is a share of *series* (not of tokens, unlike training's streaming mix), and the
resulting corpus's activation grid is bounded by the *narrowest* source in the mix, so a
gift_pretrain mixture does not inflate toward its longer series' width. Which mixture (or single
source) a corpus is gets stamped into its own root attrs, and copied from there onto every
`feature_analysis.h5` `build-index` builds against it — see docs/feature_properties.md, "Probing
dataset".

### Precision

- **Activations are stored as `float16`, uncompressed.** Chronos-2 activations peak around 93
  against float16's 65504 ceiling — ~700x of headroom, measured across all 12 encoder blocks —
  and float16 round-trips this data 8x more accurately than bfloat16, which spends mantissa
  bits on exponent range that is never used. The dump aborts rather than write an overflow;
  pass `--activation-dtype float32` if that guard ever trips. HDF5 has no bfloat16 type, so
  bfloat16 storage is not an option here regardless.
- **Resuming a corpus dumped before this switch keeps its old on-disk dtype.** `prepare-activations`
  appends into whatever dtype an existing activation dataset already has, ignoring
  `--activation-dtype` for it — a float32 corpus resumes as float32 (each new batch is still
  downcast to check for overflow, then upcast straight back on write, buying nothing). Pass a
  matching `--activation-dtype float32` to skip that round trip, or dump to a fresh file to
  actually get float16 on disk.
- **Never compress the activation datasets.** Zstd(clevel=5) shrinks float activations by only
  1.08x, and reads are the hot path for every downstream stage. There is deliberately no flag
  for this.
- Measured end to end on one V100, feeding a 6x/k=8 BatchTopK SAE from a dumped corpus, cache
  dropped before each cold run, on matched corpora holding identical data:

  | corpus format | cold read | SAE training |
  |---|---|---|
  | float32 + Zstd5 | 47 k tok/s | 34 k tok/s |
  | float16, uncompressed | 96 k tok/s | **69 k tok/s** |

  So the format change is worth **~2x** on training throughput, and roughly half the disk. For
  comparison, streaming the same activations from Chronos-2 measured 29-43 k tok/s across four
  real 320 M-token runs -- i.e. the *old* dump format bought almost nothing over streaming
  despite costing ~190 GB per block, and it is this change that makes dumping clearly worth it.
- **Reads are still the bottleneck, but not by much.** The SAE forward/backward/Adam step alone
  runs at 214 k tok/s with no IO, so even infinitely fast reads would only buy another ~3x, and
  further IO work has a low ceiling.
- **Chronos-2 runs in `float16`** in both the dump and streaming capture (each model has its
  own default, see docs/multi_model.md's table; `--inference-dtype` overrides it). It is 3.3x faster
  than float32 on V100s and changes forecast quantiles by ~4e-4, with no overflow observed.
  Prefer it over `bfloat16`, which is emulated on V100s (sm_70) and lands slower than float32.
  Chronos-Bolt and chronos2_synth are fp16 too (activation peaks ≈5 and ≈72 respectively).
- **"No overflow observed" is about captured hidden-state activations, not forecast values.**
  `zeitgeist.gift_eval.forecasting.setup_model` — used by `gift-eval-degradation` and
  `feature-intervention`, the two tools that score or plot actual forecast quantiles — always
  loads its model at `float32`, overriding the adapter's own `default_dtype`. The de-normalized
  forecast a Chronos-2 quantile head emits lives in the series' own raw scale, which is
  unbounded: GIFT-Eval's `m4_yearly`/`m4_monthly`/`electricity` configs routinely produce
  upper-quantile forecasts in the tens to hundreds of thousands, well past float16's 65504 max,
  silently overflowing to `+inf` and getting the whole config dropped as a non-finite CRPS
  (found via `features gift-eval-degradation` returning "PARTIAL: only 34 of 50" with 16 configs
  excluded — all of them the largest-magnitude datasets in the sweep). Activation *capture*
  (`prepare-activations`, `measure-locality`'s default) stays float16 by default, since it works
  from this repo's own bounded training corpus, not raw benchmark data.
- **Four of the other models are fp32-only, for three different reasons**, checked against each
  one's official docs/repo and confirmed by running fp16/bf16 locally on small synthetic
  batches (see each adapter module's docstring for the full numbers): Toto-2 and TimesFM-3
  fail outright in reduced precision (Toto-2's forecast comes back non-finite in fp16; TimesFM-3
  and FlowState hit hard dtype-mismatch crashes in fp16 *and* bf16, the latter two from
  incomplete PyTorch support for complex/FFT ops at reduced precision). TTM-R3 fails the same
  way, but fp16 fails *silently* — captured activations stay finite while the forecast itself
  comes back non-finite. TiRex-2 is more nuanced: bf16 tracks fp32 closely (~0.3% drift) while
  fp16 does not (~24% drift), matching upstream's own choice to only ever autocast to bf16 — but
  upstream doesn't validate any reduced precision on Volta at all (their guidance is `cpu`-only,
  i.e. fp32), so this isn't switched by default given the existing fp32 SAE fleet on this model.
- **t0-beta autocasts to fp16/bf16 by default, picked from the GPU's own compute capability** —
  the one model here with something to gain and no existing checkpoint fleet to invalidate.
  Upstream's own `predict()` already supports this (fp32 master weights, `torch.autocast`
  wrapping the rollout; confirmed here: ~0.05%/~0.24% relative drift for fp16/bf16, fully
  finite), and this adapter's capture path now reads the same `model._amp_dtype` flag and wraps
  its own forward the same way. bf16 tensor cores don't exist below compute capability 8.0
  (Ampere), so `T0Adapter._resolve_amp_dtype` defaults to fp16 on Volta/Turing (this box's V100s
  included) and bf16 at or above Ampere; `--inference-dtype float32` still gets the old
  full-fp32 behavior, and `dtype=` can pin either reduced dtype explicitly regardless of GPU.
  This is the one adapter here where `dtype=None` does not mean "run at `default_dtype`" (fp32
  weights never change) — it means "auto-pick the best autocast for this GPU."
- **SAE weights stay `float32`** with autocast disabled — the SAE is small enough that its own
  step is never the bottleneck, so there is nothing to buy by reducing it.

`notebooks/` holds three hand-run notebooks, none of them part of the pipeline: for an
interactive look at samples, forecasts, the length distribution, and the model architecture, open
[`notebooks/data/explore-data-and-model.ipynb`](notebooks/data/explore-data-and-model.ipynb);
[`notebooks/sae/assess-sae-quality.ipynb`](notebooks/sae/assess-sae-quality.ipynb) is the deeper
quality report described below; and [`notebooks/viz/perturbations.ipynb`](notebooks/viz/perturbations.ipynb)
plots the locality stage's perturbations (`zeitgeist.locality.perturbation`) around a feature's
firing patch, to try other perturbations and settings in isolation.

### Training an SAE and Assessing its Quality

**HDF5 mode** (requires pre-dumped activations from the step above):

```shell
uv run zeitgeist train batchtopk \
  --hdf5-sources '[{"hdf5_path":"data/chronos2/training_corpus_kernel_synth_1m_encoder_block_9.hdf5","hdf5_key":"encoder_block_9","weight":2.5},{"hdf5_path":"data/chronos2/training_corpus_tsmixup_10m_encoder_block_9.hdf5","hdf5_key":"encoder_block_9","weight":0.5}]' \
  --expansion-factor 4 \
  --lr 0.0001 \
  --k 4 \
  --training-steps 100000
```

**T-SAE mode** (Matryoshka BatchTopK + temporal contrastive loss; requires HDF5 activations; the current baseline architecture — see [docs/sae_configurations.md](docs/sae_configurations.md) for every architecture, its hyperparameters, and the baseline fleet):

```shell
uv run zeitgeist train tsae \
  --hdf5-sources '[{"hdf5_path":"data/chronos2/training_corpus_kernel_synth_1m_encoder_block_9.hdf5","hdf5_key":"encoder_block_9","weight":2.5},{"hdf5_path":"data/chronos2/training_corpus_tsmixup_10m_encoder_block_9.hdf5","hdf5_key":"encoder_block_9","weight":0.5}]' \
  --expansion-factor 4 \
  --k 4 \
  --lr 0.0001 \
  --training-steps 100000 \
  --high-frac 0.2 \
  --contrastive-coefficient 0.05 \
  --temperature 0.05 \
  --temporal-offset 1
```

**Streaming mode** (no pre-dump required — Chronos-2 runs on-the-fly during training):

```shell
uv run zeitgeist train batchtopk \
  --streaming-datasets '[{"dataset":"training_corpus_kernel_synth_1m","weight":2.5},{"dataset":"training_corpus_tsmixup_10m","weight":0.5}]' \
  --model-id amazon/chronos-2 --block encoder_block_9 \
  --expansion-factor 4 \
  --lr 0.0001 \
  --k 4 \
  --training-steps 100000
```

Those two sources are KernelSynth-1M and TSMixup-10M, both synthetic. Adding
`{"dataset":"gift_eval_pretrain_2k","source":"gift_pretrain"}` folds in a slice of the
**GIFT-Eval pretraining corpus**: 152 real-world datasets spanning traffic, energy, web, retail,
climate, health and finance. There are
two independently-cached slices, named by their per-dataset series cap — `gift_eval_pretrain_2k`
(the original) and `gifteval_pretrain_subset_5k` (a larger one) — see
`zeitgeist.gift_eval.pretrain.PRETRAIN_VARIANTS`; `gift_pretrain` is the *source kind* (which loader
to use), not a dataset name on its own, so `dataset` must always name one of these two explicitly.

```shell
uv run zeitgeist train batchtopk \
  --streaming-datasets '[{"dataset":"training_corpus_kernel_synth_1m","weight":1.0},{"dataset":"training_corpus_tsmixup_10m","weight":0.2},{"dataset":"gift_eval_pretrain_2k","source":"gift_pretrain","weight":1.0}]' \
  --model-id amazon/chronos-2 --block encoder_block_6 \
  --expansion-factor 4 \
  --lr 0.0001 \
  --k 8 \
  --training-steps 0
```

The full pretraining corpus is ~975 GB, so it is never downloaded. On first use,
`zeitgeist.gift_eval.pretrain` streams a seeded 20% sample of each dataset's shards — capped per
dataset (2,000 or 5,000 series), so era5/cmip6/buildings_900k cannot swamp the mixture — and
consolidates it into a single `data/gift_eval/pretrain_subset_2k.parquet` /
`pretrain_subset_5k.parquet`. Series are exploded to univariate and truncated to Chronos-2's
8192-point context, which is all the model reads anyway. The Hub file listing is taken at the
pinned `PRETRAIN_REVISION` and cached in `data/gift_eval/pretrain_manifest.json` (refetched only
if the pin moves), and each parquet records the parameters that produced it,
which every load re-checks, so rebuilds happen only when those parameters change.

The 2k slice yields **185,497 series across all 152 datasets, 3.7 GB, 76.9M tokens** — against the
synthetic pair's 201.3M weighted tokens, so `"weight": 1.0` makes it 27.6% of the mixture (use
0.46 for 15%); the 5k slice the baseline mix uses holds 414,148 series. Building a slice takes
about an hour, nearly all of it waiting on the Hub. Do that ahead of training rather than inside a
run (by variant name, so each lands in its own cache):

```shell
uv run python -c 'from zeitgeist.gift_eval.pretrain import load_pretrain_variant; load_pretrain_variant("gifteval_pretrain_subset_5k")'
```

What the added data is actually worth is measured in
[docs/training_data.md](docs/training_data.md), which also documents the current baseline mix
(`kernel_synth_1m+gifteval_pretrain_subset_5k`, no TSMixup) in full, compared with
`zeitgeist compare checkpoints --axis data-mix`.

On multi-GPU setups, dedicate one GPU to SAE training and run Chronos-2 inference in FP16 on the rest. On V100s, 2 inference GPUs saturate the training GPU — more don't help.

```shell
uv run zeitgeist train batchtopk \
  --streaming-datasets '[{"dataset":"training_corpus_kernel_synth_1m","weight":2.5},{"dataset":"training_corpus_tsmixup_10m","weight":0.5}]' \
  --model-id amazon/chronos-2 --block encoder_block_9 \
  --device cuda:0 --inference-devices '["cuda:1","cuda:2"]' \
 --expansion-factor 4 --lr 0.0001 --k 4
```

A source's `weight` is its epoch multiplier: the weighted sources must hold
`--training-steps` × 4,096 tokens, or training refuses to start (it prints the factor the
weights need). `--training-steps 0` trains exactly one pass over the weighted data. The
KernelSynth + TSMixup mix above holds ~201M tokens at weights 1.0/0.2, hence 2.5/0.5 for 100k
steps. Without `--hdf5-sources`/`--streaming-datasets`, `train` uses the
`kernel_synth_1m+gifteval_pretrain_subset_5k` corpus of `--model-id` and `--block` and derives its
weight from the corpus' token count.

Key options: `--checkpoint-dir`, `--wandb-project`, `--wandb-entity`, `--wandb-run-name`, `--wandb-group`, `--device`, `--seed`.
By default, W&B logs to the account associated with your API key. Use `--wandb-entity <team-or-user>` only when you have write access to that entity.
Streaming-specific options: `--model-id` (required: there is no corpus to read the model from), `--inference-batch-size` (default 128), `--inference-devices` (JSON list), `--inference-dtype` (default: the adapter's own, float16 for the Chronos encoders — see [Precision](#precision)). With `--hdf5-sources`, `--model-id` is read from the corpus' own `model_id` attr.
Run `uv run zeitgeist train --help` for a full list. (Run `uv run zeitgeist` to see all pipeline commands.)

**Tab completion.** The CLI is built on [Click](https://click.palletsprojects.com/), which gives
command/subcommand-name completion for free (not per-flag). Add `eval "$(_ZEITGEIST_COMPLETE=bash_source
zeitgeist)"` to `~/.bashrc` (or `zsh_source`/`fish_source` for those shells) to enable it.

The final SAE is written to `{checkpoint_dir}/final/` (training format) and
`{checkpoint_dir}/final/inference/` (inference format). Training curves are logged to
Weights & Biases, not written to the checkpoint directory. The checkpoint directory is
auto-derived as `checkpoints/sae_{model slug}_{primary source key}_{architecture}_{expansion}x`
if not specified.

A trained SAE is made ready to analyze by `uv run zeitgeist build-index`, which
scans a dumped activation corpus once and writes two artifacts next to the checkpoint:
`sae_core_metrics.json` (reconstruction quality, sparsity, top-k decode curve) and the
`/firing_index` + `/activation_mask` groups of `feature_analysis.h5` (per-latent firing stats
and cached firing examples for every feature that fired at least once, plus the bit-packed firing bitmap over a
sampled slice of the corpus). On the same SAE load it then runs the labelled synthetic concept
corpus (`--known-concepts-path`) through the checkpoint's own model into `/known_concepts` — what each latent
detects, measured against ground truth — warning and skipping if that file is absent.
Downstream notebooks read those instead of re-scanning the corpus.

`uv run zeitgeist features analyze --sae-path <SAE> --hdf5-path <corpus>` runs the whole per-SAE
property pipeline (firing index, activation mask, known concepts, locality, geometricity,
positional, and opt-in captions / input-max / GIFT-Eval) into that single `feature_analysis.h5`, then renders a one-file
`<SAE>/report/report.html` summarizing the run — plots with context, the full config, and a
per-stage compute-cost breakdown. To regenerate the report alone, re-run `features analyze` — a
no-op chain that re-renders the report without recomputing any stage. See `docs/feature_properties.md`.

Every report here (`report.html`, `cluster_sweep.h5`'s `report.html`, the locality study's) is a
plain static file — nothing in them polls or reloads itself. If a report keeps refreshing while
open in VS Code's Live Preview, that is the extension's own auto-refresh reacting to any file
changing anywhere in the workspace — expected here, since pipelines write files constantly.
`.vscode/settings.json` is gitignored (each contributor's own editor prefs), so set
`"livePreview.autoRefreshPreview": "Never"` there yourself once, or turn it off from the
preview pane's toolbar.

### Comparing clustering configurations

Geometricity clusters each latent's activating patches, and captioning consumes exactly those
clusters — so one clustering configuration decides both the `mono`/`duo`/`poly` verdict and what
the LLM is ever shown. `uv run zeitgeist compare cluster-sweep --sae-path <SAE>` asks what the
alternatives would have produced: it re-clusters a sample of latents (100 by default) under every
combination of distance metric (Euclidean, spectrum, shift-tolerant, and DTW with and without a
Sakoe-Chiba warping window — Itakura windows were swept too and dropped as not worth a full DTW
pass each), dendrogram cut (a forced cluster count or a distance-threshold factor), linkage
method, and the two cutoffs that send patches to the catch-all "diverse" bucket — a size floor
that is a *share* of the feature's own patches (so it means the same thing for a 60-patch feature
and a 1000-patch one) and a MAD outlier test, which only the sweep runs (the pipeline leaves it
off). It writes one
`cluster_sweep.h5` with every partition it produced and
one self-contained `report.html`, both under `<SAE>/exploration/cluster_sweep/`; re-running
reuses `cluster_sweep.h5` when it was built for exactly the same request (feature and browser
selection included) and re-sweeps otherwise; `--report-only` just re-renders the report and
`--force` clusters again regardless.

No configuration is the reference, including the one that ships. Scoring alternatives against
the incumbent would make a configuration good by resembling it, so every agreement number in the
report is symmetric — an Adjusted Rand Index between two alternatives. Only one configuration is
named, `SHIPPING_CONFIG` — the shift-tolerant metric at `max_shift=1`, not DTW, the same one
`measure-geometricity` runs — and it is named for a single, limited reason: every one-at-a-time
ray in the report pins the four knobs it is not varying at that configuration, so each of those
figures reads as what moving one knob away from what ships would cost. It is not ground truth,
and nothing on the page is scored against it.

Read the report in this order: **which knob decides the partition** ranks the five knobs by how
much their settings disagree with each other, which is the one number that says where an argument
is even worth having; the **metric x cut grids** say how many clusters each combination actually
yields and how tightly; the **downstream** sections say how many latents change their geometricity
label or caption status; and the **cluster browser** puts every setting of one knob side by side
as columns of clusters, ranked by size so the same rank lines up across columns, drawing each
cluster's medoid over its 10th/90th-percentile envelope with an optional overlay of sampled
member patches — which is how you tell a cluster that survives a knob change from one that splits
or dissolves. No LLM is called and `feature_analysis.h5` is never modified.

To do both in one shot, `uv run zeitgeist train-and-build-index` runs training and then
the index build, passing any extra flags straight through to `train` (and the index step's
own flags, like `--target-examples` and `--sample-fraction`, through to `build-index`):

```shell
uv run zeitgeist train-and-build-index \
  batchtopk \
  --checkpoint-dir checkpoints/my_sae \
  --hdf5-sources '[{"hdf5_path":"data/chronos2/training_corpus_kernel_synth_1m_encoder_block_9.hdf5","hdf5_key":"encoder_block_9","weight":1.0}]' \
  --expansion-factor 6 --k 32 --lr 0.0001
```

With streaming training, pass ``--block`` as usual. Evaluation and indexing still
scan a dumped activation corpus, so ``--hdf5-path`` is required:

```shell
uv run zeitgeist train-and-build-index \
  batchtopk \
  --checkpoint-dir checkpoints/my_streaming_sae \
  --streaming-datasets '[{"dataset":"training_corpus_kernel_synth_1m","weight":1.0}]' \
  --model-id amazon/chronos-2 --block encoder_block_9 \
  --hdf5-path data/chronos2/training_corpus_kernel_synth_1m_encoder_block_9.hdf5
```

To exercise the whole pipeline quickly (a tiny SAE and a short corpus scan — under a minute end
to end):

```shell
uv run zeitgeist train-and-build-index batchtopk \
  --checkpoint-dir /tmp/smoke_sae \
  --hdf5-sources '[{"hdf5_path":"data/chronos2/training_corpus_kernel_synth_1m_encoder_block_2.hdf5","hdf5_key":"encoder_block_2","weight":1.0}]' \
  --expansion-factor 2 --k 8 --lr 1e-3 --training-steps 200 --num-checkpoints 0 \
  --end-series 2000 --target-examples 20 \
  --device cuda:0
```

Deeper quality assessment — simple feature identification and proper tree learning (depth 1 or deeper) — is implemented in `notebooks/sae/assess-sae-quality.ipynb`, compared against each other at the end. The synthetic concepts dataset from earlier is used as a testbed for these analyses. It is a report you run by hand against a prepared checkpoint, not part of the pipeline.

A linear probe on the raw model activations (the paper's baseline) against the single best SAE latent, per synthetic concept, is `uv run zeitgeist compare concept-probes` — see docs/compare_checkpoints.md, "Concept probes", for what it writes.

For input maximization, `uv run zeitgeist features input-max` optimizes a raw time series whose length is set by `--context-length`.

### GIFT-Eval nCRPS degradation

`uv run zeitgeist features gift-eval-degradation` measures how much forecasting nCRPS
(`mean_weighted_sum_quantile_loss`, the GIFT-Eval leaderboard's "CRPS") degrades when the
SAE `encode → decode` reconstruction is spliced into the SAE's own block of the checkpoint's
model. For every GIFT-Eval config that model is run twice through the *same* pipeline — clean and
SAE-spliced — and that **same-pipeline delta is the headline number**. The published
leaderboard numbers (`--official-model`, default Chronos-2's:
[`SalesforceAIResearch/gift-eval`](https://github.com/SalesforceAIResearch/gift-eval/tree/main/results/chronos-2))
are loaded only as a reproduction cross-check on our clean baseline, and only compared when they
describe the checkpoint's model (`published_for` in `zeitgeist/gift_eval/runner.py`; skipped with
a warning otherwise). `--skip-repro-check` skips loading them; the degradation number is
unaffected either way.

Only univariate, covariate-free configs are cross-checked against the published baseline
(our forecast path is univariate and passes no covariates); `--include-noncomparable` also
runs multivariate/covariate configs (same-pipeline delta only).

The benchmark data (~1.6 GB) is pulled from the **public**, un-gated HF dataset repo
`Salesforce/GiftEval` into the HF cache (`$HF_HOME`) on first use — **no
`huggingface-cli login` required**. Pass `--gift-eval-path` to download/keep it in an
explicit directory, or set `$GIFT_EVAL` to a pre-existing copy.

```shell
# Default: 15 curated configs spanning small/medium/large dataset scale, short-term (~4 min)
uv run zeitgeist features gift-eval-degradation \
  --sae-path checkpoints/chronos2-baseline-ks1m-gift5k/tsae_layer9_4x_k4/final/inference \
  --model-device cuda:0

# The full 55-config comparable sweep, short-term (~30 min, 1.6 GB download)
uv run zeitgeist features gift-eval-degradation \
  --sae-path checkpoints/chronos2-baseline-ks1m-gift5k/tsae_layer9_4x_k4/final/inference \
  --datasets all --terms short --model-device cuda:0

# Quick smoke test (one small dataset, one rolling window)
uv run zeitgeist features gift-eval-degradation \
  --sae-path checkpoints/chronos2-baseline-ks1m-gift5k/tsae_layer9_4x_k4/final/inference \
  --datasets m4_weekly --terms short --max-windows 1 --skip-repro-check --model-device cuda:0
```

Outputs land in `data/gift_eval/degradation/<UTC timestamp>/`: `per_config_degradation.csv`
and `aggregate_summary.json`. `features analyze --with-gift-eval` runs the same sweep and
folds its aggregate summary into `<SAE>/feature_analysis.h5` (group `/gift_eval`).

## License

See the [LICENSE](LICENSE) file for details.

The T-SAE temporal contrastive loss (`zeitgeist/saes/tsae/`) is adapted from the official
[Temporal Sparse Autoencoders](https://github.com/AI4LIFE-GROUP/temporal-saes) implementation
(Bhalla et al., ICLR 2026; arXiv 2511.05541), which is released under the Apache-2.0 License.

Some individual files carry a different license from third-party sources they are adapted from;
where that's the case, it is noted in the file's header.
