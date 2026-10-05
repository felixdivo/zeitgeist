# Training data

What SAEs in this repo actually train and probe on: the current baseline mix, how a mix string
becomes a corpus, how a corpus's tokens become a step count, and the finished study that motivated
the switch away from TSMixup.

## The current baseline mix

`DEFAULT_TRAINING_MIX = "kernel_synth_1m+gifteval_pretrain_subset_5k"` (`zeitgeist/paths.py`) is
what `train`, `build-index` and `features analyze` all default to absent an explicit override. It
carries **no TSMixup** — a change from the fleet's original two-source mix (KernelSynth-1M plus a
20% TSMixup-10M slice), which is still what the finished mixture study below, and the legacy runs
archived under `checkpoints/_mixed_HPs/`, were trained on.

A mix string like this one is not parsed at train time; it only names a filename stem.
`default_activation_corpus_path` resolves it to
`data/<model slug>/training_corpus_<mix>_<block>.hdf5` (`zeitgeist/paths.py`). The mix itself
is realized once, at dump time, by `SeriesMixturePlan` (`zeitgeist/data/sources.py`), where
a source's `weight` means a share of *series*, not of tokens — series count is what `--end-series`
bounds, so it is the natural unit for a dump (the `SeriesMixturePlan` docstring). This is a different meaning of
`weight` from the training-side one below.

The command that produced the shipping corpus (for another model here; the same shape dumps
Chronos-2's) set each source's weight to its own full size, so both are included whole rather than
subsampled against each other (the `prepare-activations` example under "Running" in `README.md`):

```bash
uv run zeitgeist prepare-activations --model-id NX-AI/TiRex-2 \
    --data '[{"dataset":"training_corpus_kernel_synth_1m","weight":1000000},{"dataset":"gifteval_pretrain_subset_5k","source":"gift_pretrain","weight":414148}]' \
    --block block_1 --block block_6
```

So the shipping corpus holds all 1,000,000 KernelSynth-1M series plus all 414,148 of
`gifteval_pretrain_subset_5k` — 1,414,148 series total.

## Sources

A source is a pydantic model, validated wherever a source list enters: `SeriesSourceSpec`
(`{dataset, weight, source}`, raw series — `prepare-activations --data` and `train
--streaming-datasets`, parsed by `parse_source_specs`) and `HDF5ActivationSourceSpec`
(`{hdf5_path, hdf5_key, weight}`, a dumped corpus — `train --hdf5-sources`, parsed by
`parse_hdf5_sources` in `zeitgeist/saes/training/config.py`), both in `zeitgeist/data/sources.py`.
Unknown keys and non-positive weights are refused. Two source kinds exist (`SOURCE_KINDS`):

- **`chronos`** — a config name on `autogluon/chronos_datasets`, loaded with
  `datasets.load_dataset` (`load_source_dataset`, `CHRONOS_DATASETS_REPO`, `sources.py`) at the
  pinned `CHRONOS_DATASETS_REVISION`, so a corpus dumped today holds the same rows as one dumped
  before. KernelSynth-1M (1024-sample series) and
  TSMixup-10M are both `chronos` sources.
- **`gift_pretrain`** — one of the named, independently-cached slices of the GIFT-Eval
  *pretraining* corpus, built by `zeitgeist/gift_eval/pretrain.py`. A bare `gift_pretrain` with no
  named variant is rejected: `dataset` is a required field of `SeriesSourceSpec` and must name one
  of `PRETRAIN_VARIANTS` (`load_pretrain_variant` in `pretrain.py`).

Both GIFT-Eval variants share the same construction (`zeitgeist/gift_eval/pretrain.py`): a seeded 20% of each
dataset's shards (`fraction=0.20`, `seed=42`, at least one shard per dataset, `select_shards`,
`DEFAULT_FRACTION`; the seed is the pipeline-wide `zeitgeist.paths.DEFAULT_SEED`), multivariate rows exploded into univariate series (`_flatten`),
each series kept to its last 8192 points (`DEFAULT_MAX_CONTEXT`),
and at least 16 finite points required (`MIN_SERIES_LENGTH`).
They differ only in the per-dataset cap (`PRETRAIN_VARIANTS`):

| variant | per-dataset cap | series | cache |
|---|---|---|---|
| `gift_eval_pretrain_2k` (original) | 2,000 | 185,497, 152 datasets, 76.9M tokens (`README.md`, "Training an SAE and Assessing its Quality") | `data/gift_eval/pretrain_subset_2k.parquet` |
| `gifteval_pretrain_subset_5k` (baseline) | 5,000 | 414,148 (the `prepare-activations` example in `README.md`) | `data/gift_eval/pretrain_subset_5k.parquet` |

Both variants read the same seeded shard selection, so the 5k slice reads deeper into the same
shards rather than drawing new ones (the comment above `PRETRAIN_VARIANTS`). The two names are spelled
inconsistently — `gift_eval_pretrain_2k` vs. `gifteval_pretrain_subset_5k` — a fact about the code
worth knowing before grepping for one and missing the other.

## Activation corpus

`prepare-activations` runs the model once over the mixture and writes one HDF5 file per requested
block (`--block`, repeated once per activation key; `<prefix>_input`, e.g. `encoder_block_input`,
captures the model input before the first block — layer 0, see `docs/multi_model.md`). The captured grid's width is set by the *narrowest* source actually selected — the
1024-sample KernelSynth series, for the baseline mix — so GIFT-Eval's longer series are cut to that
same width rather than inflating the corpus toward their 8192-sample cap
(`zeitgeist/data/dump.py` module docstring). Shorter series are NaN left-padded, consistent with how every
stage tolerates missing values.

Defaults: `--seed 0` for the mixture's series interleaving, irrelevant for a single source;
`--activation-dtype float16`; `--model-id
amazon/chronos-2` (`DEFAULT_MODEL_ID`) — all options of `zeitgeist/cli/prepare_activations.py`. Every file records its own provenance as
attrs — `model_name`, `patch_size`, `n_special`, `activation_key`, both dtypes, and the realized
mixture as `probing_data`/`probing_sources`/`probing_seed`/`probing_n_series`
(`zeitgeist/data/dump.py` module docstring) — so a reader never has to be told which corpus a report or index
came from.

`epochs_for_steps`'s own docstring gives the resulting scale: **~88.9M training tokens for
Chronos-2, ~44M for the patch-32 models** (TimesFM-3, TiRex-2) — the same series budget yields
fewer patches at patch size 32 than at 16 (`epochs_for_steps` in `zeitgeist/saes/training/config.py`).

## From data to steps

A source's `weight` means something different once training reads it back: there it is an **epoch
multiplier**, not a share of series. `weighted_usable_tokens = weight × usable_tokens`, summed per
source (`SourceStats` in `zeitgeist/data/buffers.py`, the per-source schema all three training
buffers report), and `total_training_steps` may never exceed
`weighted_usable_tokens // train_batch_size_tokens` (4,096 tokens/step, `TRAIN_BATCH_SIZE_TOKENS`,
`zeitgeist/saes/training/config.py`): `resolve_training_steps` raises rather than silently truncate a run, because
cutting it short would also change the LR schedule, which scales with the step count
(`zeitgeist/saes/training/runner.py`, called from `buffer_preflight`). `--training-steps 0` asks for exactly that ceiling — one
full weighted pass.

`epochs_for_steps` derives the weight a single default-mix source needs for a given step target:
`ceil(steps × 4096 / tokens × 100) / 100`, rounded up, never below 1.0 (`epochs_for_steps` in
`zeitgeist/saes/training/config.py`). This is what `train`/`train-and-build-index` use whenever
`--hdf5-sources`/`--streaming-datasets` is left unset: `default_hdf5_source` (same module) builds
that single default-mix source, called from `config_from_args` in `zeitgeist/cli/train.py`.

The three training buffers share one base, `zeitgeist/data/buffers.py`: the flat
`TrainingActivationBuffer` (defined there), T-SAE's `TemporalPairingBuffer` (`pairing.py`) and the
`StreamingActivationBuffer` (`streaming.py`). Each step draws one source and takes all of that
step's tokens from it — a deliberate curriculum; the mixture holds across steps at the weighted
shares (`TrainingActivationBuffer.next_batch`). Every buffer reshuffles at each epoch boundary —
the two HDF5 buffers the order of their contiguous series blocks (`HDF5Source.next_block`), the
streaming one each worker's series permutation (`_Worker.next_rows`) — so a multi-epoch run
doesn't replay the same token order every pass. A resumed run seeds its buffer with
`seed + n_training_steps` (`data_seed` in `zeitgeist/saes/training/runner.py`), so it does not
replay from the top the batches its checkpoint already trained on.

`_scan_series_tokens`, the one-off real-per-series token count, runs only on the streaming path
(`streaming.py`); it reads every series' length off the Arrow list offsets (`series_lengths` in
`sources.py`) without decoding a row. HDF5 training instead reads the corpus's own stamped
`usable_tokens` attribute (`ActivationHDF5Store.usable_tokens`, `hdf5.py`), and refuses a corpus
without it.

`tsae` requires HDF5 sources — temporal pairing needs each series' own tokens adjacent in the
buffer, which a streamed shuffle does not guarantee (`TrainConfig.__post_init__` in `zeitgeist/saes/training/config.py`).

## Probing default

`build-index` and `features analyze` both default `--hdf5-path` to the same `DEFAULT_TRAINING_MIX`
corpus of the SAE's own model and block, absent an explicit override (`build_feature_index` in
`zeitgeist/io/build_index.py`; `run_analysis` in `zeitgeist/features/pipeline.py`). Every analysis file records which corpus it actually scanned in a
`probing_data` root attribute, copied straight from the corpus — see `docs/feature_properties.md`,
"Probing dataset", for how that interacts with `compare checkpoints --axis probing-data`.

## Provenance

Training stamps three fields into every checkpoint's `metadata` (`common_sae_kwargs`,
`zeitgeist/saes/training/config.py`):

| field | example (today's baseline) | used by |
|---|---|---|
| `training_data` | `kernel_synth_1m+gifteval_pretrain_subset_5k` | the `data-mix` comparison axis |
| `training_sources` | the full source list as JSON, weights included | provenance only |
| `total_training_steps` | `100000` (`0` resolves to the one-pass count) | the `steps` comparison axis |

`training_data` is deliberately **weight-independent** (`sources_label` in `zeitgeist/data/sources.py`): a
run that reaches its step budget via five epochs of one source at weight 5.0 saw the same *data* as
a one-epoch run at weight 1.0, so both land on the same `data-mix` point; the weights themselves
live only in `training_sources`. Checkpoints trained before these fields existed report `None`,
which `compare checkpoints`'s `data-mix`/`steps` axes turn into a warning and a `NaN` rather than
dropping the point (`_extract_axis_values`/`build_metrics_frame` in `zeitgeist/compare/checkpoints.py`).
