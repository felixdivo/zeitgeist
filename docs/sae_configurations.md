# SAE configurations

Which SAE architectures this repo trains, their hyperparameters, the shared training recipe, and
the baseline fleet as the committed scheduler defines it. Everything here is read off code and
committed scripts, with file and symbol citations — not off what happens to be on disk in `checkpoints/`
at any given moment, which changes as training runs finish and is not itself checked into git (see
AGENTS.md, "Large artifacts ... live outside git"). For per-model activation facts (patch size,
layer count, default early/mid/late layers), see `docs/multi_model.md`; for what training data
means and how it becomes a step count, see `docs/training_data.md`; for how checkpoints are
discovered and compared, see `docs/compare_checkpoints.md`.

## Architecture is a subcommand, not a flag

`zeitgeist train`/`train-and-build-index` pick their architecture as a required positional
subcommand (`zeitgeist train tsae ...`, `zeitgeist train batchtopk ...`), via
`parser.add_subparsers(dest="architecture", required=True)` (`zeitgeist/cli/train.py`).
There is no `--sae-type` flag on `train`; `sae-type` is only the name `compare checkpoints` gives
the axis that reads `architecture` back out of a checkpoint's training `cfg.json`
(the `sae-type` entry of `AXES` in `zeitgeist/compare/checkpoints.py`).

Three architectures are registered (`REGISTRY`, `zeitgeist/saes/training/__init__.py`, a dict
from subcommand name to the builder module that declares its flags and builds its sae-lens
config):

### `batchtopk`

A plain BatchTopK SAE (sae-lens's `BatchTopKTrainingSAE`), no architecture-specific arguments
(`zeitgeist/saes/training/batchtopk.py`).

### `matryoshka-batchtopk`

Sae-lens's `MatryoshkaBatchTopKTrainingSAE`: nested reconstruction at several widths, so a prefix
of the latent vector is itself a valid, smaller reconstruction. One flag:

| Flag | Default | Note |
|---|---|---|
| `--matryoshka-widths` | `[d_sae/8, d_sae/4, d_sae/2, d_sae]` | derived from the SAE's own width (`default_matryoshka_widths` in `zeitgeist/saes/training/matryoshka_batchtopk.py`), so `[384, 768, 1536, 3072]` for Chronos-2 at `d_in=768`, 4x; pass a JSON list to override |

### `tsae` (the baseline architecture)

`TSAETrainingSAE`, subclassing `MatryoshkaBatchTopKTrainingSAE`
(`zeitgeist/saes/tsae/sae.py`): the temporal SAE from Bhalla et al., "Temporal Sparse
Autoencoders" (ICLR 2026, arXiv 2511.05541). It adds one training-only loss term — a temporal
InfoNCE contrastive loss on the high-level (first Matryoshka group) features, pulling each step's
high-level activation toward a nearby step of the *same series*. The contrastive term is adapted
from the paper's own reference implementation (`AI4LIFE-GROUP/temporal-saes`) and is dropped at
inference; everything else (nested reconstruction, BatchTopK, the auxiliary dead-latent loss,
unit-norm decoder) is inherited unchanged (`sae.py` module docstring). It requires HDF5 sources — temporal
pairing needs each series' own tokens adjacent in the buffer, which a streamed shuffle does not
guarantee (`TrainConfig.__post_init__` in `zeitgeist/saes/training/config.py`).

| Flag | Default | Note |
|---|---|---|
| `--high-frac` | 0.2 | high-level group width = `round(high_frac × d_sae)`; the two Matryoshka widths are `[that, d_sae]` (CLI flag: `add_model_args` in `saes/training/tsae.py`; the split itself: `matryoshka_widths_for_split`, `saes/tsae/sae.py`) |
| `--contrastive-coefficient` | 0.05 | paper α = 1.0; this repo's baseline fleet is tuned to 0.05 (CLI default: `add_model_args` in `saes/training/tsae.py`; rationale: the `TSAETrainingSAEConfig` docstring in `saes/tsae/sae.py`), with an A/B cell against 1.0/1.0 in the fleet below |
| `--temperature` | 0.05 | paper uses raw dot products (equivalent to 1.0); tuned to 0.05 here (CLI default: `add_model_args` in `saes/training/tsae.py`; rationale: the `TSAETrainingSAEConfig` docstring in `saes/tsae/sae.py`) |
| `--temporal-offset` | 1 | partner is step `t − temporal_offset` of the same series (CLI default: `add_model_args` in `saes/training/tsae.py`; rationale: the `TSAETrainingSAEConfig` docstring in `saes/tsae/sae.py`; matches the paper's default) |

**Batch size stays matched to the other architectures.** `TSAETrainingSAE.training_forward_pass`
consumes a `[2B, d_in]` tensor — `cat([current, partner], dim=0)` — which reads like a doubled
batch (`training_forward_pass` in `sae.py`). It isn't: `TemporalPairingBuffer` draws only `train_batch_size_tokens // 2`
pairs per step (`pairs_per_batch`, `zeitgeist/data/pairing.py`), so `2B` lands back on the same
`train_batch_size_tokens` (4,096) every architecture trains at, for the same `total_training_steps`
(100,000) — same step count, same rows/step, same compute cost per step as `batchtopk`/
`matryoshka-batchtopk` (the `TemporalPairingBuffer` docstring in `pairing.py`). What differs is composition, not size: half of every
T-SAE batch is the temporally-adjacent partner of the other half (needed for the contrastive loss to
have something to pull toward), not an independent draw, so the *effective* diversity of unique
series-positions per step is lower than the same-sized batch the flat buffer supplies the other two
architectures.

### Every training architecture exports to `jumprelu` for inference

All three are "training-only" (`TRAINING_ONLY_ARCHITECTURES`, `zeitgeist/io/checkpoints.py`).
The `final/inference/cfg.json` sae-lens writes rewrites `architecture` to `"jumprelu"` and drops
`k`, so it can no longer tell architectures apart — every downstream reader that needs the real
architecture (a report, `compare checkpoints`) reads the *training* `cfg.json` one level up instead
(`docs/feature_properties.md`, "Latent groups"; `docs/compare_checkpoints.md`, "Axes").

## Shared training recipe

Fields shared by every architecture, from `TrainConfig` (`zeitgeist/saes/training/config.py`) and
its use in `runner.py`. CLI defaults are read straight off the dataclass
(`_CFG_DEFAULTS` in `zeitgeist/cli/train.py`), so the two can't drift apart — the table below states which
of these are actually recorded in a checkpoint's `cfg.json`/`metadata` versus code-only defaults
that have to be assumed for any given checkpoint.

| Setting | Default | Recorded in `cfg.json`? |
|---|---|---|
| tokens per training step | 4,096 (`TRAIN_BATCH_SIZE_TOKENS`, the default of `train_batch_size_tokens`, both in `config.py`; not a flag) | no — code constant |
| expansion factor | 4x (`expansion_factor: int = 4`, `config.py`) | yes, as `d_sae`/`d_in` |
| k | 4 (`k: int = 4`, `config.py`) | yes (training cfg only — dropped from the inference export) |
| total training steps | 100,000 (`total_training_steps: int = 100_000`, `config.py`; `0` = one weighted pass) | yes, as `metadata.total_training_steps` |
| learning rate | 1e-4, constant schedule (`lr`/`lr_scheduler_name`, `config.py`) | yes |
| LR warm-up / decay | `steps // 20` / `steps // 5` (`lr_warm_up_ratio`/`lr_decay_ratio` properties) | derived, not stored directly |
| `lr_end` | `lr / 10` (`lr_end` in `config.py`, resolved in `__post_init__`) | yes |
| Adam β | 0.0 / 0.999 (`adam_beta1`/`adam_beta2`, `config.py`) | yes |
| seed | 42 (`seed`, `config.py`, defaulting to the pipeline-wide `zeitgeist.paths.DEFAULT_SEED`; a resumed run seeds its data order with `seed + n_training_steps`, `data_seed` in `runner.py`) | yes, as `seed` |
| aux-loss coefficient | 1.0 (`aux_loss_coefficient`, `config.py`) | yes |
| decoder-bias init | `geometric_median`, 50,000 tokens (`b_dec_init_method`/`b_dec_init_tokens`, `config.py`) | yes |
| decoder norm | kept at unit norm by a gradient-projection hook (`runner.py`) | not a field — always on |
| SAE dtype | float32 (`common_sae_kwargs`, `config.py`) | yes, `dtype` |
| `normalize_activations` | `"none"` (`common_sae_kwargs`, `config.py`) | yes |
| `apply_b_dec_to_input` | `True` (`common_sae_kwargs`, `config.py`) | yes |

Checkpoint directory layout: `{checkpoint_dir}/final/` (training format, incl. `cfg.json` with the
real architecture and `k`) and `{checkpoint_dir}/final/inference/` (the `jumprelu` export analysis
tools read). Auto-derived when `--checkpoint-dir` is not given:
`checkpoints/sae_{model slug}_{primary hook}_{architecture}_{expansion}x` (`TrainConfig.__post_init__` in `config.py`) —
not the fleet's own naming convention below, which is set explicitly per cell.

### Which activations

An SAE trains on one activation key: the `hdf5_key` of its `--hdf5-sources` (all sources must
share it), or `--block` for streaming and for the default corpus. Keys are the model's
`encoder_block_<n>`/`block_<n>` (a block's output, 0-based) or `<prefix>_input` — the residual
stream entering block 0, i.e. layer 0 (`ModelAdapter.input_key`; dump it with
`prepare-activations --block encoder_block_input`, then `train --block encoder_block_input`).
Comparison outputs number layers 1-based (`zeitgeist.paths.layer_of_block_key`: block `n` is
layer `n + 1`), while checkpoint directory names keep the 0-based block. With no sources given,
`train` reads the `DEFAULT_TRAINING_MIX` corpus of `--model-id`/`--block` and derives its weight
from the corpus' token count (`default_hdf5_source`, `config.py`); for HDF5 sources the model is
read from the corpus' own `model_id` attr; streaming has no corpus to ask, so `--model-id` is
required there.

## The baseline fleet

`scripts/pipeline_scheduler.py` is the one committed script that defines the baseline fleet. Its
module docstring states the recipe: "the tsae/batchtopk/matryoshka baseline grid at 4x expansion,
k=4, 100,000 steps, trained and probed on `kernel_synth_1m+gifteval_pretrain_subset_5k`", extended
along one axis at a time, every other setting held at that baseline (architecture tsae, 100k
steps, lr 1e-4, contrastive 0.05/0.05, no captions).

Fixed constants (module level in `scripts/pipeline_scheduler.py`): `MIX = DEFAULT_TRAINING_MIX`;
`STEPS = 100_000`; `CONTRASTIVE_COEFFICIENT = 0.05`, `TEMPERATURE = 0.05` (the tuned T-SAE
defaults, restated so the fleet's recipe does not move if a CLI default does);
`CAPTIONED_BLOCKS = (2, 6, 10)`; `ALL_BLOCKS = range(12)`; `AXIS_BLOCKS = (2, 6, 10)`, the probe
blocks every later axis reuses. `train_argv` passes `--expansion-factor`/`--k`/`--training-steps`
only where a cell differs from `TrainConfig`'s defaults.

The grid (`_all_cells()`) — 103 cells in total; blocks are 0-based activation-key indices:

| Group | Model | Architecture | Blocks | Varied | Cells |
|---|---|---|---|---|---|
| Headline T-SAE | Chronos-2 | `tsae` | 0–11 (`ALL_BLOCKS`) | — (blocks 2, 6, 10 also captioned) | 12 |
| Contrastive grid | Chronos-2 | `tsae` | 6 | temperature ∈ {0.05, 1.0} × coefficient ∈ {0.05, 0.2, 0.5, 1.0}, minus the (0.05, 0.05) baseline above. The (1.0, 1.0) corner is the CLI's un-tuned reference setting, trained first as a standalone side study | 7 |
| Architecture sweep | Chronos-2 | `batchtopk`, `matryoshka-batchtopk` | 0–11 | architecture; matryoshka widths are the CLI default | 24 |
| Data mix | Chronos-2 | `tsae` | 2, 6, 10 | trained *and probed* on `kernel_synth_1m` alone (`KS1M_ONLY_MIX`) | 3 |
| Expansion | Chronos-2 | `tsae` | 2, 6, 10 | 2x, 8x, 16x (`EXPANSION_SWEEP`) | 9 |
| k | Chronos-2 | `tsae` | 2, 6, 10 | 2, 8, 16 (`K_SWEEP`) | 9 |
| Multi-model | every other registered adapter (nine today) | `tsae` | each model's early/mid/late blocks (`MULTI_MODEL_BLOCKS`, read from each adapter's `default_blocks`) | base model | 27 |
| Steps | Chronos-2 | `tsae` | 2, 6, 10 | 25k, 50k, 75k, 150k (`STEPS_SWEEP`); appended last, so these train only once every earlier axis is running or done | 12 |

Naming (`Cell.name`): `{label}_layer{block}_{expansion}x_k{k}{suffix}`, where `label` is `tsae`,
`batchtopk` or `matryoshka` (matryoshka-batchtopk's checkpoints use the shorter label), `block` is
the 0-based block index, and `suffix` marks the contrastive grid (`_cc0.2_t0.05`) and the steps
sweep (`_steps25k`). For the original fleet's 4x/k=4 the derived name is exactly the string it
used to spell out, so existing checkpoint paths are unchanged. Directory:
`checkpoints/<model slug>-baseline-<mix tag>/{name}/final/inference/` (`Cell.root`/`.inference`),
with the mix tag `ks1m-gift5k` for the baseline mix and `ks1m` for the KernelSynth-only arm
(`MIX_TAGS`); the original fleet is `checkpoints/chronos2-baseline-ks1m-gift5k/` (`FLEET_ROOT`).

Per cell the scheduler runs three jobs: `train` (from the cell's HDF5 corpus; the original
Chronos-2 100k-step cells keep the fixed `HDF5_WEIGHT = 5.0`, every other cell derives its weight
from its own corpus with `epochs_for_steps` — `train_weight`), then `build-index --force`, then
`features analyze` (with `--with-captions` only for the captioned cells). A model whose mix corpus
is missing blocks gets one `prepare-activations` dump job first (`DUMP_SPECS`; FlowState dumps a
100,000-series subset, the others the full mixture), and its training cells wait on it. The
`build-index` job runs on a GPU for the float32 models, whose known-concepts pass runs the model
and is hours slower on CPU, and on the CPU lane for the fp16 Chronos encoders (`Cell.index_lane`).
How to start, stop and watch it: the `jobs` skill (`.claude/skills/jobs/SKILL.md`).

The scheduler also adopts and completes any checkpoint the since-removed
`scripts/chronos2_baseline_study.py` already started, rather than retraining it (the module
docstring); that script is gone, so this grid definition is the current one.

A one-off SAE outside the grid is a manual `train-and-build-index`/`features analyze`
invocation — see README.md's worked example (dumping a mix corpus for another model, then
`train-and-build-index tsae --model-id ... --block ...`, then `features analyze`). Per-model
activation facts an SAE config has to account for (patch size, block count, the default
early/mid/late layer choice) are in `docs/multi_model.md`, not restated here.

## Comparing configurations

`zeitgeist compare checkpoints --axis <layer|expansion|k|sae-type|model|data-mix|steps|...|all>` reads
every axis from a checkpoint's own training `cfg.json` rather than from its directory name — see
`docs/compare_checkpoints.md` for the axis definitions, discovery rules and output layout, and
`docs/training_data.md` for what the `data-mix`/`steps` axes exist for.
