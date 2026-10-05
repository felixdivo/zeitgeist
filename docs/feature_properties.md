# Feature properties in Zeitgeist

*Working note — an inventory of every per-feature property the repo computes, and
whether/where it is persisted.*

Zeitgeist derives per-feature properties across several analysis passes (firing index,
activation-mask index, locality, geometricity, patch clustering, captioning, positional
analysis, known-concept response, input-max, interventions, GIFT-Eval degradation).
`zeitgeist features analyze` runs them in derivation
order and folds every result into **one file per SAE**, so new analysis code can reuse
existing artifacts instead of recomputing.

## One-shot pipeline

```
zeitgeist features analyze --sae-path <SAE> --hdf5-path <corpus> [--devices cuda:0 --devices cuda:1]
```

Runs each property computation in dependency order, every step reusing the previous steps'
artifacts, and writes everything into a single grouped HDF5 next to the SAE:

1. `build-index`           → `/firing_index` + `/activation_mask` + firing scalars in `/properties` (plus, on a multi-source probing corpus, `/firing_by_source`), all from one corpus pass; then `/known_concepts` + `known_concept*` columns in `/properties`, from one pass of the labelled synthetic concept corpus (`--known-concepts-path`) through the checkpoint's own model + the same SAE, which warns and skips when that corpus is absent; also `sae_core_metrics.json`, which for a Matryoshka/T-SAE checkpoint now additionally carries a `prefix_fvu_curve` (see [Latent groups](#latent-groups)) — refreshed on its own with `build-index --core-metrics-only`
2. `measure-locality`      → `/locality` + `scope` in `/properties`
3. `measure-geometricity`  → geometricity columns in `/properties` + the `/patch_clusters` table (per-cluster medoid, envelope, spread)
4. positional (inline)     → `/positional` + positional columns in `/properties`
5. `caption-features`      → caption columns in `/properties` + `caption`/`caption_group` on `/patch_clusters` (opt-in `--with-captions`; LLM $) — a pure consumer of step 3's clusters, no re-clustering
6. `input-max`             → synthetic max-activating inputs into `/input_max` (opt-in `--with-input-max`; slow)
7. `gift-eval-degradation` → `/gift_eval` nCRPS-degradation table + summary (opt-in `--with-gift-eval`; GPU, slow)
8. `report` (inline)       → `<SAE>/report/report.html` consolidating everything above, plus `<SAE>/report/supporting/` vector (PDF) copies of its figures (always runs, last)

The intrinsic steps 1–4 are cheap and always run; the heavy steps are opt-in. Every step is
idempotent *and says so*: its `main(argv)` returns `True` when it did its work and `False` when
it found its stored artifact already answering **this exact question** and reused it. So a
rerun resumes where it left off unless `--force` — a bare re-run is a fast no-op chain that just
re-renders the report.

"This exact question" means the parameters, not merely the group's presence. A stage compares
the knobs it recorded into its group's attrs against the ones it was just handed, and rebuilds
on any mismatch: changing `--patch-size`, `--sample-fraction`, `--readout`, `--example-selection`
or the seed asks a different question, and silently keeping the old answer is how a "changed"
re-run ends up reporting the previous run's numbers. Widening `--max-features` counts as a
mismatch too, so a capped first run cannot permanently block the whole-SAE run after it.
The `positional` stage is the one exception: it takes no knobs of its own, so its guard is
presence-only — `/positional` existing is enough to skip it, and `--force` is the only way
to rebuild it.

Each stage's wall-clock time is recorded into `/timings` and surfaced by the report; a stage
that reports no work keeps whatever timing its real run recorded, and only a run with real work
in it re-stamps the file with today's commit. The
`build-index` and per-`features` stage commands still exist and write into the *same*
`feature_analysis.h5`, so you can also run any single step by hand.

`--max-features` (shared by steps 3, 5 and 6) defaults to `None` — the whole SAE — since each of
those sub-commands already defaults to the whole SAE on its own; capping it is an explicit
opt-in size/cost control, not something `features analyze` imposes. An uncapped `--with-captions`
run calls an LLM per common/dense feature, so `features analyze` logs the feature scope for these three
stages before any of them starts.

`feature-intervention` is deliberately **not** part of this pipeline: it is a per-(feature, series)
forecast measurement that needs a separate forecasting dataset, not an intrinsic per-feature property.

## Storage conventions

- `<SAE>` = the inference checkpoint dir, e.g. `checkpoints/<run>/final/inference/`.
- `<SAE>/feature_analysis.h5` = the single consolidated analysis file (groups below).
- `<SAE>/report/report.html` = the one-file human report (see below); `<SAE>/report/supporting/`
  holds standalone lossless copies of its plots (PDF), and `<SAE>/report/paper/` the paper-sized
  variant of one figure (`positional_heatmap.pdf`). Figures only: the report mirrors no
  table, so to read one outside HDF5, dump it with `uv run zeitgeist features dump <group> --sae-path <SAE>`.
  The one thing the report caches is its costly raw-activation embedding, which lives beside the
  *corpus*, not the SAE (`<corpus dir>/.report_cache/`, shared by every report on that corpus; a
  hidden file in `supporting/` only when the corpus directory is not writable — see
  [Report](#report)).
- `<SAE>/exploration/` = other human-facing output (`feature_captions/`, `input_maximization/`,
  `cluster_sweep/`).
- `<SAE>/export/` = the portable hand-off files of `zeitgeist features export`
  (`feature_export.h5`, plus `sae_activations.h5` with `--data-dir` — see the master table).
- **Everything persisted lives outside git** — `.gitignore` excludes `/checkpoints*`,
  `/data`, `/data-felix`, `/feature_intervention`, `/paul_data`, `/wandb`
  and `/feature_firing_index_logs`.

**The consolidated file `feature_analysis.h5`** (root attrs: `schema_version`, `sae_path`,
`hdf5_path`, `activation_key`, `model_name`, `probing_data`, `probing_sources`,
`sae_weights_sha256`, `sae_architecture`, `d_in`, `corpus_input_sha256`, `git_commit` — shared
provenance lives once, here, not per group). `sae_path`/`hdf5_path` are stored repo-relative
(`zeitgeist.paths.to_repo_relative`; read back with `resolve_repo_path`, which also looks in the
shared checkout from a worktree and rebases a legacy absolute spelling), so a published copy of
the file finds `data/...` in any checkout. `corpus_input_sha256` fingerprints the corpus's raw
`model_input` rows (shape plus 256 evenly spaced rows), so a corpus regenerated with
`prepare-activations` is *checked* against the one the index was built from: build-index treats
a mismatch as a different corpus, and the atlas refuses to draw cards from it (it checks the
concept dataset against `/known_concepts` `source_sha256` the same way). Files written before
either change are accepted once and restamped in place by the next build-index (a bare
`features analyze` re-run). When the corpus is missing altogether but `/firing_index` and
`/activation_mask` exist, build-index keeps them unchecked with a warning instead of failing, so
`features analyze` still re-renders the report of a published analysis file.

**Publishing an SAE without its corpus.** The corpus (140 GB per Chronos-2 block) regenerates
row for row: both sources are pinned (`CHRONOS_DATASETS_REVISION` in `zeitgeist/data/sources.py`,
`PRETRAIN_REVISION` in `zeitgeist/gift_eval/pretrain.py`) and the mixture order is a seeded
permutation. The concept dataset does *not*: `gen-concepts` has changed since the shipped
patch-16 file was generated (same labels and motif masks, different `series`), so it ships with
the release. A release is therefore `<run>/final/cfg.json` (the training cfg, the only place the
T-SAE groups survive), the inference export's `cfg.json`, `sae_weights.safetensors`,
`sparsity.safetensors`, `sae_core_metrics.json` and `feature_analysis.h5`, plus the concept
dataset — the report re-renders from these, and the atlas needs the regenerated corpus only for
its top-activation cards.

`build-index` is the pass that loads the checkpoint, so it is the one that records what the
checkpoint was: `sae_weights_sha256` (the weight file's digest — the path alone does not pin it,
checkpoints get overwritten), `sae_architecture`, `d_in` and `model_name` (the foundation model
the activations came from, copied from the checkpoint's own provenance). Later stages leave
those four alone (`measure-locality` records the `sae_path`/`hdf5_path`/`activation_key` it
consumed on `/locality` itself, because the root copy is the index's provenance and
`build-index`'s staleness guard compares against it). They exist so nothing downstream has to open the checkpoint's `cfg.json` as a second
source — the feature atlas (`docs/feature_atlas_gui.md`) reads only this file. `d_sae` is
deliberately *not* among them: `get_d_sae` reads it from the group that owns it. A file written
before these attrs existed gains them on the next `build-index --force`, which rebuilds the
whole file — there is no cheaper way to add them after the fact, since attrs like these come
from the same pass as the groups they sit beside, `sae_weights_sha256` included.

`git_commit` is the short HEAD of the repo/worktree that ran the analysis (`+dirty` if its
working tree had uncommitted changes): `set_root_provenance` stamps it whenever `build-index`
does real work (the only stage that writes root provenance), and `stamp_git_revision` stamps it
once more, separately, for any `features analyze` invocation where *any* stage did real work — so
it stays current even when the only stage that ran doesn't itself touch root provenance
(locality or geometricity, say). It is absent on
older files; the report then falls back to showing the *rendering* code's own commit instead.

### Probing dataset

Which activation corpus (or weighted mixture of corpora) `build-index`/`features analyze` scan —
the **probing dataset** — is a property of the *analysis pass*, not of the checkpoint: a checkpoint
trained on one mixture can be probed on any other. `--hdf5-path` (default: the baseline
`kernel_synth_1m+gifteval_pretrain_subset_5k` mixture corpus, `DEFAULT_TRAINING_MIX` in
`zeitgeist/paths.py`, of the checkpoint's own model and `activation_key` —
`default_activation_corpus_path(model_id, activation_key)` there) names
it as before;
what's new is that it can now name a *mixture* corpus dumped by `prepare-activations --data
'[{"dataset": "...", "weight": ...}, ...]'` (see `zeitgeist/data/sources.py`), across kernel-synth,
tsmixup and `gift_pretrain` — the GIFT-Eval *pretraining* slice, not the held-out benchmark
`features gift-eval-degradation` scores against (probing on the benchmark itself would be
in-sample).

The corpus is the single source of truth for its own identity: `prepare-activations` stamps
`probing_data` (a `+`-joined, weight-independent label, e.g. `kernel_synth_1m+tsmixup_10m` — the
same formula `training_data_label` uses for `training_data`, via
`zeitgeist.data.sources.sources_label`) and `probing_sources` (the realized mixture as JSON: each
source's `dataset`/`source`/`weight`/`n_available`/`quota`) into the corpus HDF5's own root attrs,
plus a per-series `source_id` dataset recording which source produced each row. `build-index` then
copies both onto every `feature_analysis.h5` it builds from that corpus (`set_root_provenance`
reads them straight off the corpus via `read_corpus_probing_metadata`) — nothing re-derives the
label from a flag. A corpus dumped before this existed has neither attr (and an analysis file
outlives a corpus that has since moved), so `read_corpus_probing_metadata` falls back to
`zeitgeist.paths.probing_data_of_corpus`, parsing the label out of the corpus's own filename and
recording a single weight-1 source for it.

The per-series `source_id` is also what the corpus scan splits its firing counts by: on a corpus
mixing two or more sources, `build-index` writes `/firing_by_source` beside `/firing_index` (see
[§1](#firing-counts-by-data-mix-component-firing_by_source)), and the report's latent-groups
section draws its firing-rate and max-activation histograms once per source.

Switching an existing checkpoint's `--hdf5-path` to a different probing corpus already forces a
full `build-index` rebuild rather than silently reusing a stale index: the staleness guard already
keys on `hdf5_path`. `zeitgeist compare checkpoints --axis probing-data` compares across it; the
report's header table shows it as "probing data".

| Group | Holds |
|---|---|
| `/properties` | the one per-feature **scalar table** — one dataset per column, length `d_sae`, row *i* = latent *i*. The single source of truth for every per-feature scalar. Load as a DataFrame with `load_feature_properties(<SAE>)`. |
| `/firing_index` | the bulky per-feature firing *examples* (`series_ids`, per-token activations, `hit_counts`). |
| `/activation_mask` | the bit-packed feature × series × patch firing bitmap. |
| `/firing_by_source` | `/properties`' `firing_count` and `max_activation`, split by the probing corpus's data-mix component (`source_id`), with each component's token/series denominators. Only for a corpus of two or more sources, written by the same scan as `/firing_index`. Load with `load_firing_by_source(<SAE>)` (`None` when absent). See [§1](#firing-counts-by-data-mix-component-firing_by_source). |
| `/locality` | per-hop `frac_still_fires` scores + `scope` + each feature's tested `example_counts`. |
| `/positional` | per-feature positional firing profiles. |
| `/known_concepts` | each latent's response to the labelled synthetic concept corpus: the 143-wide registered `fingerprint`, the best-concept detection/localization AUCs, and the fixed example activation tracks. No dedicated loader: open the file with `open_analysis_for_read(<SAE>)` and read `file["known_concepts"]` (the review GUI does). |
| `/patch_clusters` | long/tidy per-(feature, shape-cluster) rows from geometricity's shape clustering (shift metric, `max_shift=1`, by default) — `cluster`, `rank`, `n_patches`, `fraction`, `spread`, `medoids` (+ optional `envelope_lo`/`envelope_hi`), plus `caption`/`caption_group` upserted later by captioning (`PATCH_CLUSTER_COLUMNS` in `zeitgeist/io/feature_analysis.py` is the current column list). Load with `load_patch_clusters(<SAE>)`. |
| `/input_max` | per-(feature, seed) activation-maximization results: `seeds`, `token_ids`, `best_objective`, and the shape-normalized argmax `patches`. Opt-in `--with-input-max`. Load with `load_input_max_patches(<SAE>)`. |
| `/gift_eval` | SAE-level (not per-feature) GIFT-Eval nCRPS-degradation: the per-config table (one dataset per column) + `aggregate_json` / `warnings_json` attrs and mirrored headline floats. Opt-in `--with-gift-eval`. Load with `load_gift_eval_results(<SAE>)`. |
| `/captions` | attrs only: the captioning token/dollar bill (`usage_json`) and the run's `model`/`effort`/`max_clusters`/clustering marker. Read with `read_caption_usage(<SAE>)`. |
| `/timings` | per-stage wall-clock compute cost (one attr per stage → JSON `{seconds, at, extra}`). Recorded by the pipeline, surfaced by the report. Read with `read_timings(<SAE>)`. |

Beyond those per-group loaders, `zeitgeist/io/feature_analysis.py` holds the plumbing every stage
shares: `open_analysis_for_read` (read-only handle; a `FileNotFoundError` naming the file when it
is absent), `frame_to_group` / `delete_group` (replace or drop a group), `read_group_attrs` /
`read_root_provenance`, `utc_now_iso`, and the staleness pair `mismatched_attrs` /
`stamp_group_attrs` — a stage compares the attrs it stored against what it was just asked, and
`mismatched_attrs(..., accept_absent=...)` names knobs a group may predate, so such a group is
accepted as current once and stamped rather than rebuilt. The checkpoint side is
`zeitgeist/io/checkpoints.py`: `load_sae_with_provenance` (validated inference SAE plus the
model/block it was trained on, checked before the weights load) and `load_training_cfg` (the
training `cfg.json` one directory up).

**Legend for "Persisted?"** — ✅ yes · ⚠️ only indirectly / opt-in / rendered into an image
· ❌ recomputed every run, never written.

## Latent groups

Matryoshka BatchTopK and T-SAE (`zeitgeist/saes/tsae/sae.py`) train with a nested reconstruction
loss over cumulative prefixes of the latent index: latents `[0, w)` alone must already reconstruct
the input at every recorded boundary `w`, up to the full `d_sae`. The training cfg's
`matryoshka_widths` records those boundaries — **CUMULATIVE PREFIX BOUNDARIES ending at `d_sae`,
not group sizes.** The four configurations that actually exist on disk:

| Architecture | Expansion | `matryoshka_widths` |
|---|---|---|
| `matryoshka_batchtopk` | 4x | `[384, 768, 1536, 3072]` |
| `matryoshka_batchtopk` | 8x | `[768, 1536, 3072, 6144]` |
| `tsae` | 4x | `[614, 3072]` |
| `tsae` | 8x | `[1229, 6144]` |

T-SAE's two-entry widths are Matryoshka's general nesting specialized to one cut: a temporal group
0 holding the first ~20% of latents, plus the rest as group 1. A latent's group is
`np.searchsorted(boundaries, idx, side="right")` (`LatentGroups.group_of`). T-SAE is Matryoshka
BatchTopK plus a temporal InfoNCE loss applied to group 0 only, with `temporal_offset` /
`temperature` / `contrastive_coefficient` recorded alongside `matryoshka_widths` in the training
cfg. `zeitgeist/features/latent_groups.py` is the one place that reads any of this.

**`sae_architecture` cannot tell a Matryoshka/T-SAE checkpoint from a flat one — read this before
touching architecture anywhere in this codebase.** The inference export sae-lens loads for
everything downstream (`<run>/final/inference/`) is *always* re-exported as a plain JumpReLU SAE:
sae-lens rewrites that export's own `cfg.json` to `architecture: "jumprelu"` and drops `k` /
`matryoshka_widths` entirely, for every checkpoint, Matryoshka/T-SAE or not — because at inference
time a Matryoshka/T-SAE checkpoint *is* just a JumpReLU SAE; the nested structure only mattered
for training. `feature_analysis.h5`'s root `sae_architecture` attr is copied straight from that
rewritten inference cfg, so it reads `jumprelu` for every checkpoint's file on disk and must never
be used to tell architectures apart. This is why the report has displayed `jumprelu` for every
Matryoshka/T-SAE checkpoint's architecture field until now. The only place the real answer
survives is the training cfg one directory up, `<run>/final/cfg.json`.
`zeitgeist.features.latent_groups.true_architecture` reads that (falling back to the inference cfg's value
only when no training cfg exists at all), and `read_latent_groups` is the corresponding accessor
for the group structure itself: it returns `None` for a flat SAE or an absent/malformed training
cfg, and never raises — a checkpoint whose training cfg is missing or unreadable is exactly as
ungrouped as one that was never Matryoshka/T-SAE in the first place.

### Three new derived quantities

Each has a **null value** — the value that means "nothing is happening" — worth knowing before
reading a report, so a null result (nothing here, correctly) reads differently from a bug (nothing
here, because something upstream broke):

- **Firing persistence** (`zeitgeist/features/latent_groups.py`) — does a latent's firing cluster in
  time, or is it a coin flip at every token? `phi = corr(f[t], f[t+lag])` on the binary firing
  indicator (the phi coefficient), and `lift = P(f[t+lag]=1 | f[t]=1) / P(f[t+lag]=1)`. Null
  values: `phi == 0`, `lift == 1` (temporally independent firing). Pairs are taken within one
  stored `/firing_index` example only — the lag-`lag` pair is `fired[:, :-lag]` against
  `fired[:, lag:]` per row, so the last token of one example is never paired with the first token
  of the next. Each latent is cut to its first `hit_counts` stored examples before pairing: the
  remaining slots of the fixed-width `token_activation` row are all-zero padding, and counting
  them as "never fired" examples would deflate both marginals and inflate `lift` by
  `target_examples / hit_count` for any under-filled latent. Computed at render time from
  `/firing_index/token_activation`; it is **not** a
  stored `/properties` column. Promoting it to one is the obvious next step if it proves
  interesting, since that is what would let `compare checkpoints --axis sae-type` put the flat-
  BatchTopK control beside the grouped families.
- **Near-duplicate share** (`zeitgeist/features/latent_groups.py::max_cosine_by_latent`,
  `zeitgeist/features/latent_groups.py::max_cosine_to_earlier_groups`) — L2-normalised decoder directions;
  each common/dense latent's max absolute cosine to any other common/dense latent's row (and,
  separately, to any latent's row in an EARLIER group), share above `NEAR_DUPLICATE_COSINE = 0.9`.
  `max_cosine_to_earlier_groups` returns `(earlier, whole)` out of the one chunked pass
  `max_cosine_by_latent` makes, so a grouped report never builds the cosine matrix twice; the
  report loads the common/dense decoder rows once as a `FrequentDecoder`
  (`latent_groups.load_frequent_decoder`), whose two maxima are computed lazily from that single
  pass and shared by the embedding figure, the whole-SAE duplication figure and the Latent groups
  section (~37 s on a 6144-latent SAE, so it must not run twice).
  Null value: 0 (orthogonal decoder directions). Dead and rare latents are excluded because a
  dead or rare latent's near-zero, barely-trained decoder direction would otherwise show up as
  spuriously "unique" (or, worse, spuriously duplicate another dead/rare latent).
- **Prefix FVU** (`zeitgeist/saes/evaluation.py`) — `FVU(w) = sum_t ||x_t - (a_t[:w] @
  W_dec[:w] + b_dec)||^2 / sum_t ||x_t - mean(x)||^2`, sharing the same pooled denominator as the
  headline `fvu`, so the point at `w = d_sae` equals it by construction (which is why that point is
  dropped from the stored curve rather than duplicated). Non-obvious: this **is** Matryoshka's
  training objective, not an approximation of it — `_decode_with_prefix` slices the
  already-selected top-k activations at a fixed cut point and does not re-select top-k per prefix,
  exactly matching `MatryoshkaBatchTopKTrainingSAE._iterable_decode`'s nested reconstruction loss.

### Denominators

The group-resolved locality, geometricity and known-concept shares in the report are taken over
the *indexed* population — the latents each of those stages actually classified (present in
`/firing_index`, and for locality possibly further subsampled) — never over the group's raw size.
That indexed population can be a small fraction of `d_sae`: on one real T-SAE checkpoint
`/firing_index` held well under half of the latents, so a single group's share can rest on a
population of only a few hundred latents. The report prints the count beside every share cell for
exactly this reason (`"27.3% (80/293)"`, never a bare percentage).

Two column definitions worth knowing before reading the group table. **Concept match** is the
share of a group's common/dense latents the known-concepts corpus scored (finite
`known_concept_auc`) whose concept AUC reaches `KNOWN_CONCEPT_AUC_HIT = 0.9`
(`zeitgeist/features/summary.py`; `>=`, so a latent exactly at the cut counts — see §8b). The
persistence column is headed `persistent % (lag N)`: the share of indexed latents with lag-N
`phi > 0.1` (`PERSISTENT_PHI`), where N is T-SAE's `temporal_offset` (1 for Matryoshka), so it can
differ from the lag-1 whole-SAE figure in the Frequency section.

### Measured results (`matryoshka_encoder_block_6_4x_k4`, `tsae_encoder_block_6_4x_k4`)

Recorded here because this doc is a working note and these are what the feature was built to find.

By prefix group, `matryoshka_encoder_block_6_4x_k4` (4x, `k=4`, widths `[384, 768, 1536, 3072]`).
These were recorded before persistence stopped counting a latent's unfilled `token_activation`
slots, so the `Persistent` column is the one a re-render would be expected to move:

| Group | Common/dense | Median common/dense firing rate | Hop-0 local | Concept match | Persistent (`phi > 0.1`) |
|---|---|---|---|---|---|
| g0 `[0:384]` | 88.0% | 4.7e-4 | 24.2% | 8.4% | 31.4% |
| g1 `[384:768]` | 88.8% | 1.5e-4 | 15.4% | 1.4% | 25.6% |
| g2 `[768:1536]` | 77.1% | 4.4e-5 | 6.4% | 0.2% | 17.5% |
| g3 `[1536:3072]` | 68.9% | 1.2e-5 | 1.7% | 0.3% | 11.8% |

Monotone across every column: inner (earlier) prefixes are more frequent, more locally scoped and
more concept-aligned than later ones — exactly what the nested reconstruction objective predicts,
since group 0 alone has to carry the most reconstruction weight.

Prefix FVU on the same checkpoint:

| Latents used | FVU |
|---|---|
| 12.5% (384) | 0.591 |
| 25% (768) | 0.502 |
| 50% (1536) | 0.451 |
| 100% (3072) | 0.432 |

`tsae_encoder_block_6_4x_k4` (4x, `k=4`, widths `[614, 3072]`), temporal group 0 vs. the residual
group 1:

| Group | Persistent | Mono | Hop-0 local |
|---|---|---|---|
| g0 `[0:614]` · temporal | 50.3% | 43.2% | 42.6% |
| g1 `[614:3072]` | 32.6% | 29.7% | 21.0% |

At block 2 the same comparison shows no persistence effect between the two groups — the temporal
signal this measures is block-dependent, not a universal property of T-SAE's group 0.

Near-duplicate share (whole-SAE, common/dense latents): 0% on `matryoshka_encoder_block_6_4x_k4`, 19.8% on
`tsae_encoder_block_6_4x_k4`.

## Report

The report is the final stage of `zeitgeist features analyze` (re-run it — a no-op chain — to
regenerate the report alone). `build_report(<SAE>)` in `zeitgeist/features/report.py` is the
library entry point.

Renders one self-contained `<SAE>/report/report.html` that consolidates the whole analysis into
appealing plots with prose context and a navigation pane, in this order:

1. **Reconstruction & sparsity** — SAE core metrics (FVU, cosine, L0), the top-k decode curve, and the L0 sparsity histogram, plus GIFT-Eval's nCRPS-degradation summary as an `<h3 id='gift-eval'>` subsection (opt-in) — folded in here rather than kept as its own top-level section, since GIFT-Eval measures the downstream forecast cost of the very reconstruction this section is about; the headline metrics table and the per-config degradation figure stay visible, the full per-config table moves inside a collapsed `<details>`, and when the stage never ran it renders the same inline "optional — not run" note captions uses inside Geometricity, rather than a placeholder section of its own. For a Matryoshka/T-SAE checkpoint this section also gains the prefix-FVU curve (see [Latent groups](#latent-groups)) alongside the top-k decode curve.
2. **Frequency** — per-latent frequency-class counts (dead/rare/common/dense, the two thresholds, and the measurement's own denominator and expected-count-at-threshold, so a reader can judge whether the count resolves the cut it is making), a "common-or-above latents vs. threshold" sensitivity curve sweeping the rate cut from 1e-8 to 1e-1 (see [below](#the-frequency-thresholds)), the firing-rate histogram (x-axis inverted so the most frequently firing latents sit on the left and the rarest on the right), the max-activation histogram, and the wide "common/dense latents ranked by firing rate" plot — common/dense latents only, rather than all latents with the dead/rare ones clipped onto a floor line, with the caption stating how many were excluded. Thresholds in titles, legends and axis labels are printed with two significant digits (`report_html.fmt_sci` / `fmt_threshold`), since one rounds a cut far enough to misstate it (1/1024 is 9.8×10⁻⁴, not 10⁻³). Every report now also gains a whole-SAE firing-persistence figure here (see [Latent groups](#latent-groups)) — not just the grouped checkpoints, since "does firing cluster in time" is a question about any SAE.
3. **Latent groups** — present only for a Matryoshka/T-SAE checkpoint, absent entirely (no placeholder) for a flat BatchTopK one: a per-group table plus figures resolving frequency class, locality, geometricity, known-concept match, near-duplication and firing persistence by prefix group, against a whole-SAE reference. On a checkpoint whose `/firing_by_source` exists (a multi-source probing corpus, indexed since the group was added), the by-group firing-rate and max-activation histograms are each followed by the same histogram once per data-mix component, one panel per source, with the whole-mix histogram as a grey outline on shared bins. See [below](#latent-groups) for what the groups are and why the numbers need reading carefully.
4. **Embedding-space overview** — a subsample of raw block activations and the SAE decoder directions, each projected to 2D via PCA / t-SNE / UMAP. The decoder-direction points are coloured by locality scope with the same palette as the rank plot and the scope pie (shared, so one scope is one colour across the report); latents the locality stage did not classify are drawn gray as `unclassified`, beneath the rest, rather than dropped, so the plot holds every latent its caption counts. The raw-activation embedding depends only on the corpus, activation key and seed — never the SAE — and costs ~60–110 s, so its rendered figure is cached in `<corpus dir>/.report_cache/embedding_raw_activations_<key>.{html,pdf}` (`_raw_activation_figure` in `zeitgeist/features/report.py`), keyed on the corpus's identity (path, size, mtime), the activation key, the seed and a figure version: every report on one corpus (a whole expansion/k/steps sweep of a block) reuses one computation, and entries under an older key are deleted when the new one is written. A corpus directory this user cannot write falls back to a hidden `.embedding_raw_activations_<key>.html` beside the figure's PDF in the report's own `supporting/`. Every report now also gains a whole-SAE decoder-near-duplication figure here (see [Latent groups](#latent-groups)) — the same measure the grouped section resolves by group, shown here as one whole-SAE distribution for every SAE.
5. **Locality** — each feature's locality-scope class as a pie chart with leader-line count/percentage annotations per slice, clearer than a bar chart for this small fixed set of categories (with the `too few examples` slice split out of `nonlocal`, see §4b), the median survival fraction by preserved hop, and the survival ECDF per hop with each latent's own binomial bar drawn on it. The ECDF caption's "clear their own bar" count is decided on integer counts exactly as the stage's verdict is (`rint(score · n) >= rint(bar · n)`): comparing the float32-stored fraction with the float64 bar instead flips roughly half of the latents sitting exactly on their bar to "fail".
6. **Geometricity** — geometricity's mono/duo/poly shares (now the same pie-with-leader-lines treatment), per-class ID lists, and a shape-cluster-count histogram, merged with captioning's status/coverage figures (an inline note if captioning didn't run) — one section, since captioning only names the same shape clusters geometricity already found. Renamed from "Shape clusters": the section covers geometricity as a whole, not just the clustering step — "shape cluster" stays the right term for the clustered objects themselves. The captioning figures (or its "not run" note) sit under their own `<h3>Captioning</h3>` sub-heading within this section, rather than blending into the geometricity prose above them.
7. **Feature browser** — the per-latent drill-down behind that section: pick a latent to see each of its shape-cluster medoids, its share, and its LLM caption (client-side, from one embedded JSON payload — see `zeitgeist/features/shape_browser.py`; its CSS and JS are plain files in `zeitgeist/report_assets/`, read with `report_html.load_asset` and filled into the page with `fill_template`, as are the report's own stylesheet and navigation script). The only section skipped outright (no placeholder) when geometricity never ran, since the aggregates above it already say so. For a grouped checkpoint each latent's card also shows its group as a chip, and a group filter (hidden for a flat SAE) composes with the existing geometricity/scope/frequency-class filters.
8. **Position Affinity**.
9. **Input maximization** — opt-in; when it ran, an objective histogram plus the headline figure: per feature, the best correlation of its optimized input against its own shape-cluster medoids, split by locality scope (does input maximization recover the shapes a feature responds to, and does it work better for local features?).
10. **Compute cost**, **Run configuration**, **Debug**.

Input-max is now the only opt-in stage that still gets a section of its own, rendering as a short
placeholder when it wasn't run; GIFT-Eval and captions are both inline notes instead of sections —
GIFT-Eval folded into "Reconstruction & sparsity", captioning into "Geometricity" under its own
"Captioning" sub-heading — since each rides
inside a section that already stands on its own without it. Latent groups is the one section that
is skipped outright, like the feature browser, rather than rendered as a placeholder — a flat
BatchTopK checkpoint has no groups to show, not a stage that merely didn't run. It reads only
on-disk artifacts (`feature_analysis.h5`, `sae_core_metrics.json`, `cfg.json`, and — for the
embeddings — the SAE weights + activation corpus), so it recomputes no stage and is cheap to
regenerate.

Beside `report.html` the report writes `<SAE>/report/supporting/`, a lossless
vector (PDF) copy of every figure. Those are not a mirror — the figures are rendered here, so
there is no other copy of them. It also writes `<SAE>/report/paper/`: paper-ready variants of a
few figures (single-column size, paper fonts, no title or in-figure notes, which go in the paper's
caption instead), drawn from the same data as their report twin and not embedded in the HTML —
today only `positional_heatmap.pdf`. **No table is mirrored.** The report used to also write
`properties.csv`, `summary_stats.json`, `provenance.json`, `timings.json`, `locality_scores.csv`,
`patch_clusters.csv`, `captions.json`, `gift_eval_per_config.csv`, `gift_eval_aggregate.json`,
`positional_profiles.csv` and `input_max_patches.csv`; every one was a second copy of data that
already lived in `feature_analysis.h5` (or, for `captions.json`, in `exploration/`), and each went
stale the moment a stage re-ran without the report.

Read any of them on demand instead, as CSV or JSON on stdout:

```bash
uv run zeitgeist features dump <group> --sae-path <SAE> [--format csv|json] [--output FILE]
```

`<group>` is `properties`, `locality`, `patch_clusters`, `positional`, `input_max`, `gift_eval`,
`gift_eval_aggregate`, `provenance`, `timings`, or `captions` (the per-feature
`exploration/feature_captions/*/caption.json` records, consolidated). Tabular groups default to
CSV, mapping groups to JSON. `dump` calls the same `zeitgeist.io` reader the report calls and
writes nothing back, so it can never disagree with the report or go stale. The Debug section's
file table now just *points at* `feature_analysis.h5`, `sae_core_metrics.json` and the
`exploration/` dirs.

---

## 1. Firing / activation statistics

Computed by `FiringExamplesConsumer` (`zeitgeist/io/corpus_scan.py`) during the same corpus scan
that builds `/firing_index` — not a separate token pool. Every latent is measured exactly, dead
ones included; there is no frequency pre-filter, since deciding which latents are worth indexing
needs a firing rate, and the firing rate is what this scan produces. Produced by
`zeitgeist build-index` / `features analyze`.

What is *stored* is a **count**, not a rate: `firing_count` (tokens on which the latent fired) and
`firing_series_count` (series in which it fired on at least one token), both exact over the
scanned window, plus the denominators the counts were measured over on the group's attrs
(`firing_denominator_tokens`, `firing_denominator_series`, `firing_count_source`). `firing_rate`
and `frequency_class` are **derived on read** by `load_feature_properties()` from `firing_count`
and the two denominators — see [below](#the-frequency-thresholds) for why.

| Property | Meaning | Persisted? | Where |
|---|---|---|---|
| `firing_count` | exact number of tokens (over the scanned window) on which the latent fired | ✅ | `feature_analysis.h5` → `/properties/firing_count` (i64) |
| `firing_series_count` | exact number of series in which the latent fired on at least one token — the true firing-series count, of which `hit_count` below is only the *stored* sample | ✅ | `/properties/firing_series_count` (i64) |
| `firing_rate` | `firing_count / firing_denominator_tokens` | ⚠️ derived at read | `load_feature_properties()` inserts `firing_rate` (f64) |
| `frequency_class` | `dead` / `rare` / `common` / `dense` (see [below](#the-frequency-thresholds)) | ⚠️ derived at read | `load_feature_properties()` inserts `frequency_class` (ordered categorical) |
| `mean_activation` | mean activation over *only* the tokens where it fired | ✅ | `/properties/mean_activation` (f64) |
| `max_activation` | global max activation ever seen | ✅ | `/properties/max_activation` (f64) |
| `hit_count` | firing *examples* stored in `/firing_index` (saturates at `--target-examples`; **not** how often the latent fires — read `firing_count`/`firing_series_count` for that) | ✅ | `/properties/hit_count` (i64) |

These columns cover **all** `d_sae` latents (dead ones have `firing_count` 0, and `firing_rate`/
`frequency_class` 0/`"dead"` once derived). The counts are also reachable through
`FeatureFiringIndex.firing_counts` / `.firing_rates` / `.frequent_ids` on `/firing_index`, which
derive the same way (`frequent_ids` is the common-or-dense subset). `FeatureStats` and the old
`feature_stats.json` / random-eval-pool mirror are gone — the counts live only in `/properties`.

### Firing counts by data-mix component (`/firing_by_source`)

A mixture probing corpus records which source each series came from (`source_id`, see
[Probing dataset](#probing-dataset)). The same scan that produces the counts above also splits
them by that id (`FiringExamplesConsumer` reduces each series over its patches first, then sums
those rows per source, so the split costs no extra pass) and stores the result as
`/firing_by_source`:

| Dataset | Shape / dtype | Meaning |
|---|---|---|
| `labels` | `(n_sources,)` str | each source's label, in `source_id` order (`SeriesSourceSpec.label` of the corpus's `probing_sources`, e.g. `kernel_synth_1m`, `gifteval_pretrain_subset_5k`) |
| `firing_count` | `(n_sources, d_sae)` i64 | tokens of source-`s` series on which the latent fired |
| `max_activation` | `(n_sources, d_sae)` f64 | the latent's largest activation on source-`s` series (0 where it never fired there) |
| `firing_denominator_tokens` | `(n_sources,)` i64 | finite (measured) tokens of source-`s` series: the rate denominator |
| `firing_denominator_series` | `(n_sources,)` i64 | source-`s` series scanned |

Per-source rate: `rate_s = firing_count[s] / firing_denominator_tokens[s]`
(`FiringBySource.firing_rates`). Summing `firing_count` and both denominators over sources, or
taking the max of `max_activation`, recovers the `/properties` values exactly.

The group attrs repeat `/firing_index`'s scan identity: `d_sae`, `scanned_series`,
`target_examples`, `start_series`, `end_series`, and `firing_index_built_at`, which equals the
`/firing_index` `built_at` the same call wrote. `load_firing_by_source` returns `None` when that
stamp no longer matches, i.e. when the index was rebuilt by code that didn't write the group.

It is written only when the split means something. A legacy corpus with no `source_id`, a
single-source corpus, or one whose `source_id` disagrees with its rows or `probing_sources`
(warned) gets no group, and a rebuild from such a corpus deletes any group left from an earlier
scan. The group is **not** part of `build-index`'s staleness check: a checkpoint indexed before it
existed stays current on a bare re-run, and gains it only on `build-index --force` (a full rescan,
which also invalidates every downstream group). The report skips the split figures until then.

### The frequency thresholds

Every latent falls into one of four ordered classes — `dead`, `rare`, `common`, `dense` — decided
in `zeitgeist/frequency.py`. `dead` means `firing_count == 0` (never fired). `rare` means it fired,
but below `COMMON_MIN_FIRING_RATE = 1e-6` — roughly one firing per million tokens. `common` means
at or above that rate, at most once per series on average. `dense` means it fires *more* than once
per series on average (`firing_count > firing_denominator_series`) — that cut is read off each
checkpoint's own `firing_denominator_series` rather than a fixed fraction, since tokens-per-series
is a model property (64 for chronos2/chronos_bolt/tirex2, 32 for timesfm3/toto2, 1024 for
flowstate), and a fixed fraction like 1/64 would silently mean something different on each.
`common` and `dense` together are exactly what earlier code called "live": every per-latent stage
(patch clustering, locality, captioning, export) keeps analyzing that same union under the new
names, deliberately excluding `rare` (and `dead`) because a rare latent still fires too seldom for
those stages to say anything trustworthy about it.

The common threshold replaces an accidental one: liveness used to mean "fired at least once in a
65,536-token random eval pool" (`--eval-tokens`, now deleted), i.e. a silent cut at ~1.5e-5 where a
latent sitting exactly on the boundary was called dead 37% of the time (`e^-1`). Measured across
six SAEs, the old rule and a 1e-5 cut agree to within a few latents, while 1e-6 recovers 269–2234
latents per SAE that do fire and were being discarded (today's `rare`, not `dead`).

Neither threshold is a CLI flag. The report plots the common-or-above latent count across the whole
measured threshold range (1e-8 to 1e-1, the "common-or-above latents vs. threshold" figure in the
Frequency section, with the dense threshold marked for reference), so any other cut a reader might
want is readable straight off that curve without recomputing anything — and because `firing_rate`/
`frequency_class` are derived on read rather than stored, changing `COMMON_MIN_FIRING_RATE` and
re-rendering the report is all a change of the common threshold costs; no checkpoint needs
rebuilding. (A file whose `/properties` still carries `firing_rate`/`is_live`/`frequency_class` as
*stored* columns from before this derivation existed has them dropped — `RETIRED_PROPERTY_COLUMNS`
— the next time anything upserts into `/properties`, so a stale, differently-defined rate or class
can never keep answering reads that should go through the derivation above.)

**Provenance: `full_scan` vs `activation_mask`.** `/properties`' `firing_count_source` attr says how
the stored counts were measured. `"full_scan"` means exact counts over every token of the scanned
window (what a normal `build-index` run produces). `"activation_mask"` means they were recovered
from the already-stored 10% `/activation_mask` bitmap instead. That was a one-off migration path for
checkpoints built before per-latent firing counts existed; **it has since been removed**, because
every checkpoint in the fleet had already been migrated, so nothing could still trigger it. The
value survives on those checkpoints and still means what it says. The recovery validated
against the exact full-window firing-series counts in `/firing_index/hit_counts` (uncapped rows
only) at median relative error −1.2% / +1.4% on two checkpoints — good enough to report, but a 10%
sample rather than the exact total, so `build-index --force` replaces it with `"full_scan"` counts
whenever a real re-scan is affordable. The report's Frequency-section note says which source a
given file used whenever it is not `"full_scan"`.

---

## 2. Firing examples (the firing index proper)

Computed by `FiringExamplesConsumer` during `scan_corpus()` (`zeitgeist/io/corpus_scan.py`),
stored for every feature that fired **at least once** in the scanned window — there is no frequency
pre-filter here either; a row exists the moment a feature fires once, whether or not that clears
`COMMON_MIN_FIRING_RATE` — for up to `target_examples` (default 2000) of the series it fires in. One
`SeriesHit` = one stored example. Written to the `/firing_index` group.

### What one example is — read this before aggregating

**The sampling unit is the series, not the firing.** A series enters the index once if the
feature fired on *any* of its patches; a series where it fires on 30 patches gets exactly the
same single slot as one where it fires on 1. The stored `token_activation` then covers *all*
`n_tokens` of that series, with zeros at the tokens that did not fire.

So the hits are an unbiased sample of the feature's **firing series**, and *not* a sample of
its **firing tokens**. Consequences:

| You want to… | Safe? | Why |
|---|---|---|
| take one patch/number per hit (argmax patch, one perturbation target) | ✅ | preserves one-vote-per-series; what `zeitgeist.clustering.patches` and `zeitgeist.locality.measure` do, both via `SeriesHit.peak_token` (the NaN-safe argmax token) |
| average a per-token quantity across hits (`features/positional.py`) | ✅ | every series contributes one row; a series firing at many positions adds mass at many positions *because that is the positional fact*, not because it is over-weighted |
| pool every fired token of every hit into one flat population and call it a random sample of the feature's firings | ❌ | weights each series by its own `fired_token_count` — use `/activation_mask` for token-level statistics |
| read `hit_counts` as "how often this feature fires" | ❌ | it is the number **kept**; it saturates at `target_examples` (see below) |

Selection is **reservoir sampling** (Algorithm R) over the scanned window, seeded by `--seed`,
so every firing series has the same `min(1, target_examples / n_firing_series)` chance of being
stored no matter where it sits in the corpus. This replaced an earlier "first `target_examples`
in ascending corpus order" scheme, which biased the sample toward the head of the corpus — a
non-issue for a shuffled synthetic corpus, a real one for any corpus grouped by dataset or
provenance. The sample does not depend on `--batch-series`. Hits are written ascending by
`series_id`; that order carries no meaning and is **not** an activation ranking — "max-activating"
enters only downstream, where each consumer takes the argmax *patch within* a stored series.

Because the reservoir never stops early, `build-index` sees each feature's true firing-series
count as it goes — that count is `/properties/firing_series_count` (§1), exact over the whole
scanned window; `hit_counts` below is only what got kept once the reservoir capped at
`target_examples`.

| Property | Meaning | Persisted? | Where |
|---|---|---|---|
| `series_ids` | corpus row indices where the feature fired (ascending; a uniform sample when capped) | ✅ | `/firing_index/series_ids` (i64, `-1`-padded, Zstd) |
| `token_activation` | per-token activation vector for each stored series | ✅ | `/firing_index/token_activation` (f32, shape `(n_indexed, target_examples, n_tokens)`, Zstd) |
| `hit_counts` | number of firing series **stored** per feature (saturates at `target_examples`; the exact total is `/properties/firing_series_count`) | ✅ | `/firing_index/hit_counts` (i64) |
| `feature_ids` | features indexed here — every feature that fired at least once, whatever its frequency class | ✅ | `/firing_index/feature_ids` (i64) |
| `fired_mask` | `token_activation > 0` per token | ⚠️ derived at read | reconstructed in `FeatureFiringIndex` |
| per-hit `max_activation`, `fired_token_count` | max / count within one series | ⚠️ derived at read | reconstructed in `FeatureFiringIndex` |

Group attrs: `target_examples`, `n_tokens`, `scanned_series`, `d_sae`, `built_at`, and the
scan window the run asked for, `start_series` / `end_series` (`end_series` is `-1` for "to the end
of the corpus", so two runs are compared on what they *asked*, knowable before the corpus is
opened); with `target_examples` they are the scan-sizing attrs `build-index`'s staleness guard
compares. This group is
the shared input for §4, §5/§6, and §8 — §7 (captioning) no longer reads it directly, since it
consumes the `/patch_clusters` summary §5/§6 already derived from it. Load with
`load_feature_firing_index(<SAE>)` (accepts the SAE dir or the `.h5` path).

**Chunking.** `token_activation` is chunked **one feature per chunk**
(`(1, target_examples, n_tokens)` at the defaults, ~256 KB). Every consumer reads a single
feature at a time — `hits_for` slices `[row, :count]` — so a chunk spanning several features
makes each read decompress its neighbours too. h5py's auto-chunking used to pick
`(55, 63, 8)` here, i.e. 55 features per chunk. `write_group(..., chunks=...)` sets it, sized
by `rows_per_chunk` so a small `--target-examples` still yields a sensibly sized chunk.

---

## 3. Activation-mask index (feature × series × patch firing bitmap)

`zeitgeist/io/activation_mask_index.py`, built by `zeitgeist build-index` (the same single
corpus pass that builds `/firing_index`). Stores the raw boolean "feature *f* fired on patch
*p* of sampled series *s*" in the `/activation_mask` group.

**Why this exists alongside `/firing_index`** — the two are complementary, and neither derives
from the other, so both are kept:

| | `/firing_index` | `/activation_mask` |
|---|---|---|
| value | float32 activation **magnitude** | 1 bit: fired or not |
| features | every feature that fired **at least once** in the scanned window (absent = never fired) | **all** `d_sae`, dead and never-firing included |
| series | the whole scanned window, **subsampled** to `target_examples` firing series per feature (uniform, seeded reservoir) | an unbiased seeded **random sample** (`--sample-fraction`) of that window |
| sampling unit | one **series** per stored hit, however many of its patches fired | one bit per **(series, patch)** |
| answers | how strongly, and on which patch, a feature fired in its stored examples | did feature *f* fire on patch *p* of series *s* — including where it did **not** |
| cannot answer | token-weighted statistics, or "which features fired on series *s*" | how *strongly* anything fired, or anything outside the sample |

Neither structure answers "how often does a feature fire" any more — that question moved to
`/properties/firing_count` / `firing_series_count` (§1), exact over the whole scanned window and
covering all `d_sae` latents, from the very `FiringExamplesConsumer` pass that also builds
`/firing_index`. So the mask is no longer the only all-feature source of firing frequencies; what
it is still for is what an exact count can't give: per-position frequencies (deriving these now
needs a manual reduction over `packed_mask` — the canned per-feature helpers were dropped, see
the note below), "which features fired on series *s*", and a cheap 10%-sample frequency estimate
(what the retired `activation_mask` migration used, and what `firing_count_source` still records
on the checkpoints it ran on). The firing index remains the only source of magnitudes. Any
per-feature count or percentage is derived from the mask on demand; no scalar is mirrored between the groups.

| Property | Meaning | Persisted? | Where |
|---|---|---|---|
| `packed_mask` | bit-packed firing bitmap over a random sample of series | ✅ | `/activation_mask/packed_mask` (uint8, chunked, Zstd) + `source_series_ids` |
| per-feature firing mask `(n_series, n_patches)`, per-series firing counts | unpacked per-feature view / reductions over it | ❌ not stored; no canned helper | unpack `/activation_mask/packed_mask` yourself — feature `f` is bit `f % 8` (little bit order) of byte `f // 8` on the last axis |

`load_activation_mask_index` (`zeitgeist/io/activation_mask_index.py`) returns an
`ActivationMaskIndex`, now a metadata handle only: `shape`, `source_series_ids`, `finite_tokens`.

Group attrs: `n_features`, `n_series`, `n_patches`, `bitorder`, `seed`, `built_at`,
`finite_token_count` (tokens actually measured — excludes non-finite patches, so a rate derived
from the mask uses this as its denominator, not `n_series * n_patches`), and the sample's size
bookkeeping: `source_series_count` (series in the scanned window the sample was drawn from),
`requested_sample_fraction` (what `--sample-fraction` asked for — the value `build-index`'s
staleness guard compares) and `sample_fraction` (the *realized* `n_series / source_series_count`,
which differs from the request by rounding). The series
sample is drawn from the scanned `[start, end)` window (so `--end-series` smoke runs stay cheap).
The group is replaced in place, so a crashed build leaves a partial group — rerun with `--force`.
`firing_counts_by_feature_and_patch()` and the percentage variant that used to live here were
dropped as unused once §1's exact counts existed, `firing_counts_by_feature()` (per-feature
token/series counts over the mask's sample) followed once the migration path it existed for was
retired, and `feature_mask()` / `firing_counts_by_series()` after it — nothing in the library
called any of them.

**Chunking.** Physical axes are `(series, patch, packed feature byte)`, and the chunk
**splits the packed-feature axis** — `(256, 64, 16)` at the reference shape, ~256 KB.
Reading one feature's mask reads the byte-column `[:, :, f // 8]`, so its cost is the chunk's extent
along *that* axis alone: leaving the axis whole (the obvious layout, since writes are
series-major) made reading one feature decompress the entire 3.7 GB logical bitmap. Splitting
it measured **~26× faster** for a single-feature read and ~4% slower for the full-scan aggregates,
and the smaller blocks compress slightly *better* (98.3 → 87.2 MB on the reference file).

**Chunk cache.** Each write covers only the sampled rows of one scan batch, so it is a
partial-chunk write. h5py's default 1 MiB chunk cache is smaller than one chunk, so without
`RDCC_NBYTES` (set on the handles in `build_firing_index_and_mask` in `zeitgeist/io/corpus_scan.py` and in `load_activation_mask_index`) HDF5
recompresses the whole chunk on every touch.

---

## 4. Locality

Orchestration: `zeitgeist/locality/measure.py`; scorers: `zeitgeist/locality/methods.py`;
CLI: `zeitgeist features measure-locality`. Requires the firing index.

> **Why so few features come out local, and how to test that:** see
> [`docs/locality_measures.md`](locality_measures.md) — an audit of this stage (the
> instance-norm confound and marginal firing examples meeting a binary gate), the alternatives
> from the literature, and `zeitgeist compare locality-sweep`, which sweeps them all and renders
> its own report.

**The verdict** is an exact one-sided binomial test, taken at each feature's *own* number of
scored examples n: H0 "the latent survives at most a ρ = 0.9 share of perturbed copies" at level
α = 0.05, so a feature is local iff its success count is at least `critical_count(n, ρ, α)`
(`binomial_local_decision`; there is no fraction threshold anywhere in the decision). The design
constants live in `zeitgeist/locality/methods.py`: `RHO` (0.9), `ALPHA` (0.05), `RHO1` (0.95) and
`BETA` (0.05) — the test is sized for power 1 − β at a true survival rate of ρ₁ — and
`DEFAULT_EXAMPLES_PER_FEATURE` (K = 298, with `DEFAULT_CRITICAL_COUNT` = 277), derived from them
by `optimal_binomial_sample_size`. `critical_fraction` is `r(n) / n`, the "bar" the reports draw.

### 4a. Single-method scores — ephemeral (`LocalityResult` in memory only)

| Property | Meaning |
|---|---|
| perturbation locality, `fired` readout | `PerturbationScores.frac_still_fires`: fraction of perturbed copies (firing patch ±`num_hops` preserved) where the latent is still gated on |
| perturbation locality, `ratio` readout | `frac_ratio_above(ratio_tolerance)` (`--readout ratio`): a copy survives if it keeps ≥ `--ratio-tolerance` of the clean activation; an example whose clean activation was 0 is dropped (the ratio is undefined), not scored as a failure |
| per-feature result | `LocalityResult.scores` / `.example_counts` / `.categories` (`"local"` / `"global"`, `""` where unmeasured) under the chosen readout. Both readouts are reduced from the same perturbed copies, so `.fired` and `.ratio` are each a `ReadoutResult` (`scores` = mean per-example score, `example_counts` = the n the test ran at, `is_local`, `p_values`) |
| attention locality | `AttributionProfiles` from `measure_feature_locality_attention`: attention mass within ±`num_hops` patches of the firing token, rolled out over the layers up to the SAE's block (feature-independent). Chronos-2 only; used by `compare locality-sweep` |
| gradient locality | `AttributionProfiles` from `measure_feature_locality_gradient`: share of \|∂act/∂input\| within ±`num_hops` patches, differentiated w.r.t. the *instance-normalized* patched context. Chronos-2 only; used by `compare locality-sweep` |

Both attribution scorers return a full per-patch `AttributionProfiles`, so one measurement
yields every hop — `fraction_within(num_hops)` — plus `erf_radius` (the window needed to capture
95% of the mass), `mean_distance` and `entropy` ("feature nonlocality") without extra forward
passes. Their verdict is a plain threshold, not the binomial test:
`AttributionProfiles.is_local` asks for at least ρ (the same 0.9) of the mass inside the window.

### 4b. Hierarchical multi-hop locality ("scope") — persisted

Runs perturbation locality for `num_hops = 0 … max_hops` (default 3).

| Property | Meaning | Persisted? | Where |
|---|---|---|---|
| `scope` (int8) | smallest hop count at which the feature is first "local"; `max_hops+1` = "nonlocal" = global | ✅ | `/locality/scope`, mirrored to `/properties/scope` (i64, `-1` = unmeasured) + `/properties/scope_label` |
| `scores` `(n_features, max_hops+1)` | per-hop `frac_still_fires` | ✅ | `/locality/scores` (f32) |
| `feature_ids` | which features were measured | ✅ | `/locality/feature_ids` |
| `example_counts` | per-feature number of indexed examples actually tested (the binomial test runs at *this* n, not the nominal `examples_per_feature`) | ✅ | `/locality/example_counts` (i64), read with `load_locality_example_counts` |
| `examples_per_feature` (= K), `binomial_critical_count` (= c) | the size of the experiment, **not** the bar any one feature is judged against — see the caveat below | ✅ | `/locality` attrs (+ `scope_labels`, `max_hops`, `seed`, `devices`, `model_id`, `built_at`) |
| perturbation provenance | exactly which perturbation produced the result, plus the readout used and the binomial design | ✅ | `/locality` attrs `perturbation_json` (from `Perturbation.describe()`), `perturbation`, `readout`, `ratio_tolerance`, `rho`, `alpha`, `rho1`, `beta` |
| what the run consumed | the SAE, corpus and block it read — recorded here, not on the file root (`measure-locality` no longer touches root provenance or `git_commit`) | ✅ | `/locality` attrs `sae_path`, `hdf5_path`, `activation_key` |
| staleness key | what a stored group must match to be reused: every `LocalityConfig` knob except the two batch sizes (how the work was spread, not what was asked), the binomial design (`rho`/`alpha`/`rho1`/`beta`), the perturbation `recipe_revision`, and the inputs those were asked of — `firing_index_built_at` (renewed by every `build-index` rebuild) and `sae_weights_sha256` | ✅ | `/locality` attrs. A group that predates `firing_index_built_at`, `sae_weights_sha256` or the binomial design is accepted as current once and stamped (`accept_absent`), not re-measured |
| intermediate shards | resumable per-worker output, resumed from by feature id whatever the `--devices` count | ⚠️ transient | `<SAE>/feature_analysis.h5.locality.parts/<attempt>_worker_NN.npz` (deleted after the merge) |

`save_locality_results` replaces only the `/locality` group and the two `/properties` columns —
the firing index and mask groups are left intact.

> **Caveat — `nonlocal` does not always mean "tested and found global".** Each feature is tested
> at its own `example_counts[i]`, which keeps the test's level right but not its power. K = 298
> buys 95% power at p = 0.95; a feature indexed with 160 examples gets ~72%, and one with 100
> gets ~44% — so a genuinely local feature can easily be recorded `nonlocal`. Worse, **below
> n = 29 the critical count exceeds the number of trials**, so a local verdict is arithmetically
> impossible and the label is unfalsifiable rather than measured. On
> `batchtopk_encoder_block_2_6x_k8`, 41 of 870 features fall below K (median n = 160) and 4 are
> in the impossible regime (n = 5, 6, 7, 12). The `/properties` scope column itself does not
> distinguish these cases from a real global verdict — filter on `/locality/example_counts` before
> quoting a global share from the raw table. The report's locality-scope pie does this filtering
> for you: `zeitgeist.features.summary.summarize_latents` counts, via `critical_fraction`, how many
> `nonlocal` latents could never have cleared the exact test at their own example count and splits
> them into their own `too few examples` slice, so `nonlocal` in the pie means "tested and found
> global" again. The sweeps behind the verdict's recipe are in
> [docs/locality_measures.md](locality_measures.md).

---

## 5. Geometricity (monogeometric / 2-geometric / polygeometric)

`zeitgeist/features/geometricity.py`, CLI `zeitgeist features measure-geometricity`. Clusters a feature's
activating patches by shape — the shift-tolerant metric at `max_shift=1` (`--max-shift`) by
default, not DTW: the sweep found that tolerating a one-step misalignment merges the shapes a
reader calls the same, and the warping metrics cost far more without partitioning any better —
and classifies by the cluster-share distribution. One `GeometricityResult` per feature.

The verdict is a function of the two largest non-`"diverse"` cluster shares (`top1 >= top2`) and
**two** thresholds, both exposed as CLI flags and both shipping at the same value:

| | Test | Flag | Default |
|---|---|---|---|
| `mono` | `top1 >= mono` — the largest cluster alone reaches the threshold; tested first, and wins outright over `duo` | `--mono-threshold` | 0.70 |
| `duo` | `top1 + top2 >= duo` — a threshold on the **sum** of the largest two, not on either alone | `--duo-threshold` | 0.70 |
| `poly` | everything else: three or more meaningful clusters, or no dominant cluster at all | | |

`mono` has to be tested first and win, not just happen to: `top1 >= threshold` already implies
`top1 + top2 >= threshold`, so every `mono` feature would also pass the `duo` test. `zeitgeist
compare cluster-sweep` sweeps both thresholds one at a time (0.5 to 0.8) against the shipping
clustering and plots every sampled feature in the `(top1, top2)` plane with both boundaries drawn
over it — which is how to tell a threshold sitting in empty space (safe to move) from one cutting
through a crowd of features.

**Renaming the third label from `"other"` to `"poly"` makes an existing `geometricity_label`
column stale** — any `feature_analysis.h5` written before this change still has `"other"` rows.
Re-running `measure-geometricity` fixes it, and it has to re-cluster from scratch anyway: the
clustering defaults changed in the same pass (§6).

| Property | Meaning | Persisted? | Where |
|---|---|---|---|
| `label` | `"mono"` / `"duo"` / `"poly"` | ✅ | `/properties/geometricity_label` (str) |
| `status` | `"ok"` / `"dead"` / `"rare"` / `"too_few_patches"` (also what a pointwise, patch-size-1 model such as FlowState gets: there is no patch shape to cluster) | ✅ | `/properties/geometricity_status` (str) |
| `n_patches` | usable max-activating patches | ✅ | `/properties/geometricity_n_patches` (i64, `-1` = unmeasured) |
| `n_clusters` | number of real (non-`"diverse"`) shape clusters found, i.e. `len(top_fracs)` | ✅ | `/properties/geometricity_n_clusters` (i64, `-1` = unmeasured) |
| `top_fracs` | each non-`"diverse"` cluster's share of patches, largest first | ✅ (top two, as scalars) / ✅ (all, as rows — see §6) | `/properties/geometricity_top1_frac`, `geometricity_top2_frac` (f64, NaN = unmeasured); every cluster's `fraction` is also a row in `/patch_clusters` |

The `/properties` columns above are the single source of truth for the per-feature scalars; the
human-readable geometricity summary (mono/duo/poly counts + per-class feature-ID lists, plus a
histogram of `n_clusters`) is rendered into the report's "Geometricity" section from these
columns — there is no separate geometricity Markdown or JSON any more. Its pie chart's denominator
is every common/dense, measured latent — status `"ok"` or `"too_few_patches"`, via
`zeitgeist.features.summary.summarize_latents` — not just `"ok"`, so a `"too few patches"` slice sits
alongside mono/duo/poly instead of those latents quietly falling out of the share; `"dead"` and
`"rare"` latents stay out of it (that's the Frequency section's job) and `""` means the stage never
looked at that latent at all. The per-cluster detail
behind those scalars (medoid, envelope, spread) is persisted in `/patch_clusters`; see
§6. Only features `0..--max-features` are scanned (default: the whole SAE); latents outside that
range stay at the sentinel values.

---

## 6. Activating-patch shape-clustering properties

`zeitgeist/clustering/patches.py`. Four metrics (Euclidean / spectral / shift-tolerant / DTW, the
last optionally under a Sakoe-Chiba warping window — Itakura windows were swept in
`zeitgeist.clustering.sweep` and dropped as not worth a full DTW pass each — `patch_distances` is the
one entry point for all of them, `cluster_patches(metric=…)` the one-call front end over it, and
`cluster_from_distances` cuts a precomputed distance matrix so a caller
comparing many configurations pays for the distances once); the shift-tolerant metric at
`max_shift=1`, cut by distance threshold, is what geometricity (§5) uses to build a feature's
clusters, and it is now the **one** clustering shared by geometricity and captioning (§7) — there is no separate
Euclidean clustering step captioning used to run on its own. A cluster's per-member data (every
activating patch, its distance to the medoid, the dendrogram internals) stays ephemeral — rebuilt
from the firing index whenever geometricity (re)clusters a feature — but the small per-cluster
*summary* (`PatchClusterResult.cluster_summary()`) is what geometricity persists into
`/patch_clusters`, and it is what captioning and the report's feature browser both read; nothing
downstream of that summary re-clusters or re-reads the corpus.

**The defaults that decide the shipping clustering live in exactly one place**: module
constants at the top of `zeitgeist/clustering/patches.py` — `DEFAULT_METRIC` (`"shift"`),
`DEFAULT_MAX_SHIFT` (1), `DEFAULT_DISTANCE_THRESHOLD_FACTOR` (0.8), `DEFAULT_LINKAGE_METHOD`
(`"average"`) and `DEFAULT_MIN_CLUSTER_FRACTION` (0.05). `measure-geometricity`'s CLI flags, the
`GeometricityConfig` that `run_geometricity` / `analyze_feature_geometricity` take (the CLI and
`features analyze` pass it through as one object; the metric is not a knob of it), and
`zeitgeist.clustering.sweep.SHIPPING_CONFIG` all read these instead of repeating the numbers, and a
test pins the CLI's parsed defaults against them knob by knob so the copies cannot drift apart.
The pipeline does not run the MAD outlier test at all: once the size floor became a *share* of a
feature's own patches rather than a raw count, the sweep found the test moving only 0.2 % of
patches — it was doing no work once the floor did that job on its own. It survives only as one
axis of the sweep, the `outlier_mad_multiplier` keyword of `cluster_from_distances` (default
`inf`, i.e. off), which `cluster_patches` does not expose.

| Property | Meaning | Persisted? | Where |
|---|---|---|---|
| `patches` + `patch_metadata` (`series_id`, `token_id`, `max_activation`) | max-activating window per firing example, z-scored against its whole source series | ❌ |
| `cluster` label per patch | hierarchical-clustering assignment; patches in a cluster under the size floor → `"diverse"` bucket | ❌ (per-member); ✅ per-cluster row in `/patch_clusters/cluster` |
| `diverse_reason` per patch | *why* a patch is `"diverse"`: `"small_cluster"` (its whole raw cluster held less than `min_cluster_fraction` — default 5 % — of the feature's own patches; a share, not a raw count, so it means the same thing whether the feature has 60 patches or 1000) or `"outlier"` (the MAD test rejected it from a cluster that was kept; only ever set by the sweep's MAD axis, see above) | ❌ (per-member; `compare cluster-sweep` reports the two shares) |
| `distance_to_cluster_medoid` per patch | distance (in the clustering metric) to the cluster medoid | ❌ (per-member); ✅ as `spread` (mean over members) per cluster |
| `linkage_matrix`, `raw_cluster_ids`, resolved `distance_threshold` | dendrogram internals | ❌ |
| `medoid_shape` per cluster | the real member patch closest to all others — the **only** cluster prototype, and the one `zeitgeist.features.captioning` captions. A coordinate-wise mean and a DTW barycenter (DBA) were tried and dropped: under a shift-tolerant metric the misalignment they existed to absorb is already gone, a real patch can't blur together members that are the same shape but phase-shifted the way an average can, and the barycenter was the single most expensive step in a sweep | ✅ | `/patch_clusters/medoids` |
| `envelope(lo, hi)` per cluster | the 10th/90th-percentile band of member values at each timestep | ✅ | `/patch_clusters/envelope_lo`, `envelope_hi` |
| `fraction` / `n_patches` per cluster | that cluster's share / count of the feature's activating patches | ✅ | `/patch_clusters/fraction`, `n_patches` |
| `cluster_order`, `representatives()`, `members()` | ranking / example-selection helpers | ❌ |

`/patch_clusters` rows are `(feature_id, cluster)`-keyed, sorted by `(feature_id, rank)`; group
attrs record the clustering parameters (`metric`, `patch_size`, `distance_threshold_factor`, …),
which is what lets a resumed `measure-geometricity` run tell whether existing rows can be reused
(§5) and what the caption reuse rule (§7) keys its `"clustering"` marker off of. Load with
`load_patch_clusters(<SAE>)`.

Which configuration those parameters *should* hold is what `zeitgeist compare cluster-sweep`
(`zeitgeist/clustering/sweep.py`) exists to answer: it re-clusters a sample of features under every
combination of metric, cut, linkage and the two "diverse" cutoffs, and reports how each choice
moves the cluster count, the diverse share (split by cause), the partition itself (adjusted Rand
index between alternatives — the configuration in use is named but never treated as correct), and
the §5/§7 verdicts downstream of it. It writes only `<SAE>/exploration/cluster_sweep/`, never
this file. That artifact, `cluster_sweep.h5`, is at schema version 3; configuration *names* are its
join keys, so `load_sweep` refuses to read one written by an older schema version rather than
silently rendering every one-at-a-time question as blank columns — re-run with `--force` to
rebuild it. It also records how its features were chosen (`feature_selection`, the feature
browser's `browser_selection` / `browser_clusters`, and `patch_size` / `max_patches` /
`min_patches`) as attrs, and `run_cluster_sweep` re-sweeps whenever any of them disagrees with
the request (an artifact predating one reads as not matching) instead of rendering another
request's answer.

---

## 7. LLM feature captions

`zeitgeist/features/captioning.py` (`caption_feature`, model `gpt-5.6-luna`, reasoning effort
`medium`). CLI: `zeitgeist features caption-features` (or `features analyze --with-captions`).
Captioning is a **pure consumer** of `/patch_clusters` (§6) — it reads the rows geometricity
already persisted (`cluster_captions_from_rows`), calls no clustering code, and never opens the
activation corpus. Two LLM passes over those per-cluster summaries:

1. **Per cluster** — each cluster's medoid (the real member patch closest to all its others, never
   a coordinate-wise average or a DTW barycenter — both blur together members that are the same
   shape but phase-shifted, see §6) is handed to the model as a plain list of `patch_size` floats — 16 for the Chronos encoders, 32
   for TimesFM-3 / TiRex-2 / Toto-2 and so on; the prompt states the actual length — rounded to 2 decimals
   before the prompt sees them, so what is stored with a caption is exactly what the model was
   shown; it returns one short phrase ("smooth downward slope from about 2 to -1").
2. **Per feature** — those phrases plus each cluster's activation share go back to the model,
   which returns an overall `title` and the clusters merged into `groups` with rough
   percentages. The title is required to be concrete — "diverse" and friends are explicitly
   forbidden by the prompt.

**Every cluster the clustering step kept is captioned** — there is no coverage target or
largest-first cutoff any more. Which patches form a describable cluster at all is decided **once**,
by `zeitgeist.clustering.patches`'s own `min_cluster_fraction` (§6): a second floor at captioning time could
only ever be redundant with that one, since anything the clustering step already dissolved into
`diverse` never reaches captioning as a cluster to begin with. `--max-clusters`
(`MAX_CAPTIONED_CLUSTERS` = `1 / min_cluster_fraction` = **20** at the shipping 5 % floor) survives
only as a hard safety cap against a runaway LLM bill if that floor is ever turned off, as one axis
of `compare cluster-sweep` does — the pipeline's own floor keeps a feature to at most 20 clusters
by construction, so the cap is unreachable in normal operation, and its `too_fragmented` status is
a guard firing, not a verdict about the feature. Either way (no shape clusters at all, or more of
them than the cap) **no LLM call is made** and the scalar record still lands in `/properties`:
`no_clusters` means every patch is `diverse`, `too_fragmented` means more clusters than the cap,
and `ok` means everything got captioned.

The per-cluster phrases go back onto the `/patch_clusters` rows they describe (`caption`,
`caption_group`); the per-feature scalars go into `/properties`; the full nested record (every
cluster's share, medoid, and phrase, the merged `groups`, the LLM exchanges, and usage/cost) stays
in a per-feature directory, because it does not fit a flat table.

| Property | Meaning | Persisted? | Where |
|---|---|---|---|
| `title` | pass-2 one-line summary of the whole feature | ✅ | `/properties/caption_title` (str) |
| `status` | `ok` / `too_fragmented` / `no_clusters` | ✅ | `/properties/caption_status` (str) |
| `fraction_captioned` / `_uncaptioned` / `_diverse` | the feature split three ways (sum to 1) | ✅ | `/properties/fraction_captioned` / `_uncaptioned` / `_diverse` (f64) |
| per-cluster caption phrase / merged-group description | the LLM's name for that shape | ✅ | `/patch_clusters/caption`, `caption_group` (str, `""` = not captioned) |
| full record: per-cluster `fraction`/`n_patches`/`medoid`/`caption`, `captioned_clusters`, merged `groups`, `model`/`effort`, token `usage`, and the reuse key (`"clustering"` marker, `shapes_sha256`) | everything `caption_feature` learned, plus what it was captioned against: which `/patch_clusters` cut (e.g. `"shift1@0.8/average/floor=0.05"`) and a hash of the medoid shapes the LLM was shown | ✅ | `<SAE>/exploration/feature_captions/feature_<id>/caption.json` |
| rendered prompts + raw responses | every LLM exchange, for prompt debugging | ✅ | `.../feature_<id>/prompts.txt` |

Since every shape cluster is now captioned, `fraction_uncaptioned` is `0.0` whenever
`status == "ok"` — it is only ever positive when captioning did not run at all
(`too_fragmented`), where it covers exactly the shape mass that got no caption.

There is no per-feature `overview.pdf` any more — captioning no longer clusters or holds member
patches to draw one.

LLM calls go through one shared `OpenAI` client whose retrying is the SDK's own
(`OpenAI(max_retries=max_attempts - 1)`, `--max-attempts`, default 4): it retries exactly the
failures worth paying for again (timeouts, rate limits, 5xx, dropped connections) with jittered
backoff, and a bad request fails at once. There is no second retry layer on top, so
`--max-attempts` is the whole per-call budget.

Without `--force`, a feature is reused rather than re-bought when its `caption.json` still exists
**and** its reuse key matches the one this run would write: the clustering marker, the `model`,
the reasoning `effort`, and `shapes_sha256`, a SHA-256 of every shape cluster's label and rounded
medoid (what the LLM is shown — after a rebuilt firing index and re-clustering, "cluster 3" can be
a different shape under the very same knobs). The `"clustering"` marker (e.g.
`"shift1@0.8/average/floor=0.05"`) packs every knob that can move a patch from one cluster to
another: the metric (with its shift window), the dendrogram cut, the linkage and the relative size
floor, read from `/patch_clusters`' attrs; a `/mad=…` fragment appears only for a group an older
pipeline clustered with the MAD test switched on. A record written before `model`, `effort` and
`shapes_sha256` were recorded is accepted once and upgraded in place, so the strict check applies
from the next run on. The reuse check is keyed off that key rather than the
HDF5 `caption` column: `measure-geometricity` rewrites `/patch_clusters` from scratch whenever it
does anything at all — including a run that only widens `--max-features` and resumes every
already-clustered feature under the *same* clustering — and `save_patch_clusters` resets `caption`
to `""` on every such rewrite regardless of whether the clustering itself changed, so a non-empty
column proves nothing about whether the cached record still applies. A cached record whose key
*disagrees* with this run's is not reused — its cluster labels may no longer line up
with `/patch_clusters` — the feature is rebought instead, logged at info level.

`features analyze --with-captions` hands captioning only the user's own `--force`, not the
cascade force an index rebuild raises for locality, geometricity and positional (it would re-buy
every caption): after a rebuild, only the captions whose medoid shapes actually changed are
re-bought, because `shapes_sha256` no longer matches.

---

## 8. Positional fingerprint ("where in the series does the feature fire?")

`zeitgeist/features/positional.py`. Computed from `/firing_index` and, as of the `features analyze`
pipeline, **persisted** (previously recomputed every run).

| Property | Meaning | Persisted? | Where |
|---|---|---|---|
| positional profile (length `n_bins`, one bin per token position) | per-feature firing mass vs. normalized position, averaged over the feature's stored examples. One bin per token means every token position maps to exactly one bin — e.g. 64 bins for Chronos-2, which patches a 1024-step context at `input_patch_size=16` (the bin count is the model's own token count) | ✅ | `/positional/profiles` (f64) + `/positional/feature_ids`, `n_bins` on the group |
| `mean_position` ∈ [0,1] | center of mass of the profile (~0 = series start, ~1 = end) | ✅ | `/properties/mean_position` (f64) |
| `concentration` ∈ [0,1] | `1 − entropy/log(n_bins)` — how tightly localized the firing is | ✅ | `/properties/concentration` (f64) |
| `peak_bin` | index of the strongest position bin | ✅ | `/properties/peak_bin` (i64, `-1` = dead) |
| position class | `start` / `mid` / `end` / `spread` | ✅ | `/properties/position_class` (str) |

---

## 8b. Known-concept response ("which planted concept does this latent detect?")

The second half of `zeitgeist build-index` (`run_known_concepts` in
`zeitgeist/features/known_concepts.py`, called from `build_feature_index` in
`zeitgeist/io/build_index.py`; the flags are declared in `zeitgeist/cli/build_index.py`), so it
rides along on the SAE that command has already loaded and needs no stage of its own. §8 asks *where* a latent fires on the training corpus; this
asks *what* it fires on, against ground truth: a labelled synthetic corpus in which every series
carries 1–6 planted patches of exactly one of 14 concepts
(`data/synthetic_timeseries/synthetic_timeseries_patterns_len1024_patch16.hdf5` for a patch-16
model such as the Chronos encoders — `known_concepts_path(patch_length)` names the corpus for the
model's own patch size, and a corpus patched differently from the checkpoint's model is refused:
`series`, `labels`, `label_names`, `pattern_mask` at sample resolution, `patch_slots`). The corpus is a
separate dataset, not something the pipeline derives, so a missing file is a warning and a skip,
never a failure of `build-index`. `--known-concepts-path` (on `build-index` and
`train-and-build-index`; `features analyze` takes its default) points elsewhere. The pass is
skipped when `/known_concepts` already exists *and* was built from the same corpus
(`source_sha256` — a content hash, so regenerating the corpus in place counts), patch size and
`--seed`, unless `--force`: `stale_known_concepts_reasons` compares them, so pointing
`--known-concepts-path` at another corpus or changing the seed rebuilds the group instead of being
silently ignored. A corpus scan that re-ran also forces it (the example-activation rows are aligned
to `/firing_index/feature_ids`, which a rescan can change), and a stale group is deleted rather
than left behind when the corpus file is missing. Otherwise a bare re-run of `build-index` is a
no-op, like the corpus scan's two groups.

One pass of the corpus through the checkpoint's own model and the SAE (`encode_concept_batches`,
over `saes.capture.iter_sae_latents` — the same `ActivationCapture` + `sae.encode` path as every
other analysis), reduced on the fly: the dense
`(7168, 64, d_sae)` latent grid (patch-16 corpus) is never materialized. The reduction keeps per-latent
aggregates, the per-series max activation, and the *nonzero* latents only (a top-k SAE fires
~1% of its latents per token), which is what makes the exact per-token localization AUC and the
example tracks affordable. `reduce_known_concepts` is pure — it consumes an iterator of encoded
batches — so the whole measurement is tested on a fabricated dictionary.

The **registered fingerprint** is 143 wide for this corpus, one row per latent.
`fingerprint_layout` in `zeitgeist/features/known_concepts.py` is the single definition of its column
spans — the group mirrors them in its `fingerprint_layout` attr, and the review GUI derives
them per file from the group's own `concept_count` (`zeitgeist.atlas.examples.fingerprint_columns`)
rather than hardcoding offsets, so a corpus with another number of concepts still reads right:

| Columns | Content |
|---|---|
| `[0:14]` | mean activation per concept, over every token of every series with that label |
| `[14:78]` | activation mass by position **relative to the motif**, normalized to sum 1 per latent |
| `[78]` | active fraction — tokens with activation > 0, over all corpus tokens |
| `[79:143]` | activation mass by absolute token position (64 tokens = 64 bins), normalized to sum 1 |

*Relative position*: a token's bin is `token index − index of the series' first masked token
+ 32`, clipped into `[0, 64)`. So offset 0 (the token where the motif starts) lands in bin 32,
the two edge bins are saturating catch-alls — no mass is dropped, which is what makes the
normalization exact — and series with no masked token contribute nothing. With several planted
patches per series the offsets are all measured from the *first* one, so the later patches show
up as positive-offset bumps rather than being re-centred.

| Property | Meaning | Persisted? | Where |
|---|---|---|---|
| `fingerprint` | the 143-wide registered response profile above, all `d_sae` latents (a dead latent's row is zeros) | ✅ | `/known_concepts/fingerprint` (f32 `(d_sae, 143)`, Zstd) |
| `concept` | best concept name (argmax AUC, **unthresholded** — see the note below), `""` for a latent that never fires on the corpus | ✅ | `/known_concepts/concept` (str) + `/properties/known_concept` |
| `concept_auc` | one-vs-rest ROC-AUC of the latent's per-series **max** activation vs `label == best concept`; NaN when the latent never fires (every score ties, so 0.5 would be meaningless) | ✅ | `/known_concepts/concept_auc` (f32) + `/properties/known_concept_auc` (f64) |
| `concept_average_precision` | average precision of the same one-vs-rest problem — the number to read when a concept is rare | ✅ | `/known_concepts/concept_average_precision` (f32) |
| `localization_auc` | token-level ROC-AUC of activation vs "token is inside the planted motif", over every series of the latent's best concept. 0.5 = fires anywhere in those series, 1.0 = fires exactly on the motif | ✅ | `/known_concepts/localization_auc` (f32) + `/properties/known_localization_auc` (f64) |
| fixed / negative examples | per concept, 6 seeded series of that concept and 3 of another, drawn **before** any activation is looked at (a per-concept `seed + concept` stream for the positives, a disjoint seed offset for the negatives) so nothing is cherry-picked per latent | ✅ | `/known_concepts/fixed_example_ids` (i64 `(14, 6)`), `negative_example_ids` (i64 `(14, 3)`) |
| fixed example activation | each **indexed** latent's (i.e. every latent with a `/firing_index` row — fired at least once, not filtered by the common threshold) activation track over its best concept's 6 fixed examples followed by that concept's 3 negatives (zeros for one with no best concept) | ✅ | `/known_concepts/fixed_example_activation` (f32 `(n_indexed, 9, 64)`, Zstd, whole-latent chunks), rows aligned to `/known_concepts/feature_ids` = `/firing_index/feature_ids` |

Group attrs: `source_path` (repo-relative) + `source_sha256` of the corpus file, `seed`,
`concept_count`, `concept_names` (JSON list), `n_series`, `n_tokens`, `patch_size`,
`relative_origin_bin`, `fingerprint_layout` (JSON), `schema_version`, `built_at`.

`/known_concepts` is the **source** for the three `known_*` scalars: every consumer that needs
`concept`, `concept_auc` or `localization_auc` together with the arrays they were derived from —
the review GUI — reads them from the group. The same three values are
*also* upserted into `/properties`, purely so the one per-latent scalar table stays complete for
whole-table browsing (the report's property tables). No code path reads them from both places.

**The winning `concept` is an unthresholded argmax.** Every latent that fires at all on the
corpus is named after its best-separating concept, however badly it separates: a latent at
`concept_auc` 0.51 carries a concept name exactly as a latent at 0.99 does, and `concept_auc`
is the only thing that distinguishes them (the report's "concept match" share applies the cut
`KNOWN_CONCEPT_AUC_HIT = 0.9` to `concept_auc`, in `zeitgeist/features/summary.py`). Read the two together — `concept` alone is "which
concept is this latent least bad at", not "this latent detects this concept". Consumers
inherit the same caveat: the feature atlas (`docs/feature_atlas_gui.md`) shows every named latent
its concept's fixed examples and labels it by that name. Introducing a floor (leaving `concept`
empty below it) is an open design decision, not a bug fix — it would change which latents carry
a name at all.

Requires `/firing_index` (raises otherwise); re-running is a no-op unless the corpus, patch size or
seed changed, or `--force`.

---

## 9. Input-maximization (synthetic optimized activating input)

`zeitgeist features input-max` (`zeitgeist/cli/features/input_max.py`; the run itself is `run_input_maximization` in `zeitgeist/features/input_max.py`), or `features analyze --with-input-max`.
Adam-optimizes a synthetic time series to maximize a feature's pre-ReLU activation, with an
L2-norm regularizer. Default is **every** feature × the given seeds, so it is slow.

The optimized series' argmax patch (the token that drove `best_objective`) is extracted and
shape-normalized with the exact recipe `extract_activating_patches` applies to real patches — the
optimized series is already roughly unit-variance thanks to the L2 term, so after
`shape_normalize` both are offset- and scale-free — which is what makes it directly comparable to
`/patch_clusters`' medoids; the report's input-max section and feature browser both rely on this.
The full optimized series/history remain image-only.

| Property | Meaning | Persisted? | Where |
|---|---|---|---|
| `best_objective` | highest activation achieved by any optimized input | ✅ | `/input_max/best_objective` (also rendered into the plot) |
| normalized argmax `patch` | the optimized series' most-activating patch, shape-normalized the same way as `/patch_clusters` medoids | ✅ | `/input_max/patches` (f32, `(n_rows, patch_size)`) |
| `seed`, `token_id` | which seed produced the row, and which patch position was the argmax | ✅ | `/input_max/seeds`, `token_ids` |
| optimized `series` (full) + per-token `feature_values` | the synthetic input and its activation trace | ⚠️ image only | rendered into the plot |
| optimization `history` (objective / loss / l2 / mean absolute gradient (`grad_abs_mean`, the "Mean Absolute Gradient" panel) per step) | trajectory | ❌ | — |
| the plot itself | visual | ✅ | `<SAE>/exploration/input_maximization/images/feature_{id:04d}_seed_{seed}.pdf` (the id is padded to at least 4 digits, wider for `d_sae > 10000`) + `.../config.json` |

One row per (feature, seed) in `/input_max`; a feature run with multiple seeds keeps all of them,
since seeds disagreeing is itself signal. Load with `load_input_max_patches(<SAE>)`. Optimizing one
feature costs minutes of GPU, so a re-run at the same settings (requested context length, steps,
learning rate, L2 weight, model, block and the SAE's identity) keeps the rows already stored and
optimizes only the missing (feature, seed) pairs; different settings drop the stored rows
wholesale, and a run with nothing left to do does not even load the model. TF32 matmuls are
enabled only inside `run_input_maximization` (restored afterwards), never process-wide, so they
cannot leak into the stages `features analyze` runs after it.

---

## 10. Feature-intervention forecast effect

`zeitgeist features feature-intervention` (`zeitgeist/cli/features/feature_intervention.py`; the run itself is `run_feature_intervention` in `zeitgeist/features/intervention.py`).
Downstream effect of clamping one feature high on the last context token — a
per-(feature, series) measurement, not an intrinsic property, and **not part of `features analyze`**.
Like GIFT-Eval degradation (§13) it splices the SAE into its block's output
(`SAEReconstructionHook`); an SAE trained on layer 0 — the model input, `<prefix>_input` — is
spliced into what *enters* block 0 instead, by a forward pre-hook that rewrites the block's
arguments (`ModelAdapter.with_input_hidden`).

| Property | Meaning | Persisted? | Where |
|---|---|---|---|
| `baseline_CRPS`, `intervention_CRPS`, `delta_CRPS`, `abs_delta_CRPS` | forecast-quality change under the clamp | ✅ | `<output>/selected_crps_changes.csv` (default dir `feature_intervention/`) + before/after PDFs |

---

## 11. SAE-level aggregates (reconstruction & sparsity)

`CoreMetricsConsumer` (`zeitgeist/saes/evaluation.py`) → `<SAE>/sae_core_metrics.json` (JSON,
schema_version 3), written by `build-index` / `features analyze`. Not per-feature, so it stays its
own JSON file rather than joining `/properties`. `mean_mse` / `fvu` / `cosine`, `mean_l0` /
`median_l0`, a top-k decode FVU curve, and an L0 histogram — token-pooled averages that converge
on a modest sample, unlike the per-latent firing counts in §1, which are a question about the tail
and are therefore counted exactly over the *whole* scanned window instead.

**`prefix_fvu_curve`** is an optional extra key, present only for a Matryoshka/T-SAE checkpoint:
`w -> FVU` decoding only latents `[0, w)` at each of the checkpoint's `matryoshka_widths` boundaries
(minus the final one, which duplicates the headline `fvu` — see [Latent groups](#latent-groups)
for the formula and why that point is dropped). It is **additive, with no `schema_version` bump**
— deliberately: `load_core_metrics_json` raises on a version mismatch, and bumping the version for
what is otherwise a pure addition would blank the whole Reconstruction & sparsity section of every
existing report until its checkpoint is re-indexed. Reading it back defaults to `{}` when the key
is absent, so old files stay loadable. Refresh a single checkpoint's copy on its own — scanning
just enough series to reach the metrics token target, not a full corpus pass, and never touching
`/firing_index` — with `zeitgeist build-index --core-metrics-only`.

**This file no longer holds the dead-feature rate.** Frequency class used to be decided here, from
whichever latents happened to show up in the same 65,536-token random pool this evaluation drew
(`--eval-tokens`, now deleted) — an accidental threshold un-auditable from the JSON alone. It is now
`/properties/firing_count` + `COMMON_MIN_FIRING_RATE` (§1), and "how many features are dead, rare,
common or dense" is answered by `load_feature_properties(<SAE>)`, not this file. `CoreMetricsConsumer` instead rides the
same corpus scan that produces the firing counts (`DEFAULT_METRICS_TOKENS = 1,048,576` tokens,
every `stride`-th scan batch, so these metrics are measured over the same window as the firing
counts and cost no extra corpus reads). The one-shot `evaluate_sae()` wrapper over an explicit
token pool is gone: the streaming `CoreEvalAccumulator` it was split from (feed it NaN-free token
batches with `update`, then `finalize`) is the single implementation, and `CoreMetricsConsumer`
is just that accumulator fed from the corpus scan.

`mean_l0`/`median_l0` is the number of latents active per token ("per patch"). For
`topk`/`batchtopk`/`matryoshka_batchtopk` checkpoints there is a nominal sparsity target `k`
recorded only in the *training* `cfg.json` (one directory up from the inference export).

**`mean_l0` is not expected to match `k` exactly for BatchTopK.** BatchTopK enforces `k` active
latents on average only *during training*, via an exact rank-based cutoff recomputed per
minibatch. `sae_lens` exports the trained SAE as a `JumpReLU` SAE with a single fixed,
value-based per-feature threshold — an EMA (`topk_threshold_lr`, slow by default) of the
minimum positive activation among the batch-selected latents. Applying that fixed threshold to a
new token pool is only an approximation of the training-time top-k behavior, and the
minimum-of-selected statistic used to seed it is a biased-low estimator of the true cutoff — so
the achieved L0 at inference/eval time tends to run **above** nominal `k` (observed on
`checkpoints/batchtopk_encoder_block_2_6x_k8/final/inference`: `k=8` but `mean_l0≈10.8`,
`median_l0=11`). This is structural to the BatchTopK→JumpReLU export, not a train/eval data
mismatch.

---

## 12. External / notebook-only per-feature properties

| Property set | Meaning | Persisted? | Where |
|---|---|---|---|
| linear probe vs. single SAE latent, per synthetic concept, across every `--architectures` (default: T-SAE/BatchTopK/Matryoshka) | `zeitgeist compare concept-probes` | ✅ | `checkpoints/<model>-baseline-<data>/comparisons/concept_probing/concept_probing.csv` |

---

## 13. GIFT-Eval nCRPS degradation (SAE-level)

`zeitgeist features gift-eval-degradation` (`zeitgeist/cli/features/gift_eval_degradation.py`,
which calls `run_and_save_degradation` in `zeitgeist/gift_eval/runner.py` and also writes
`per_config_degradation.csv` + `aggregate_summary.json`), or `features analyze --with-gift-eval`
(`run_gift_eval` in `zeitgeist/features/pipeline.py`, which calls the shared `run_degradation` and
folds the summary into `/gift_eval` instead). For every GIFT-Eval config the checkpoint's own
model (the one its SAE was trained on) is run twice through the *same* pipeline — clean and with
the SAE `encode → decode` reconstruction spliced into the provenance block (for an SAE trained on
layer 0, the model input, into block 0's input) — and the change in nCRPS
(`mean_weighted_sum_quantile_loss`) is the **same-pipeline delta**. The published leaderboard
numbers (Chronos-2's by default, `--official-model`) are loaded only as a reproduction
cross-check on the clean baseline, and only mean something for the model they were published
for: `published_for` in `runner.py` compares the leaderboard name against the checkpoint's model,
and for any other model (a non-Chronos-2 checkpoint) the check is skipped with a logged
warning. Every config is scored by the one `evaluate_quantile_forecasts` (explicit
seasonality from `Dataset.season_length`, NaN labels masked, a NaN forecast an error), and the
vendored loader respells GIFT-Eval's stored frequencies with current pandas aliases (`5min`,
`h`, `Y-DEC`). This is an SAE-level result, not per-feature, so
it gets its own group and nothing is written to `/properties`.

**Which datasets run.** `--datasets` (`--gift-eval-datasets` on `features analyze`) takes
`default`, `all`, or an explicit comma/space list. The default is `default`:
`constants.DEFAULT_DATASETS`, 15 univariate, covariate-free configs deliberately spanning
dataset scale (6 small / 6 medium / 3 large, ~7 K to ~52 M observations), ≈32.5 K forecast
instances ≈ 4 min on one GPU. `all` is the full 55-config sweep — a 1.6 GB download and ~250 K
instances. Neither is the 97-config leaderboard, and the aggregate's `warnings_json` says so, so
a `default` run is never mistakable for a published GIFT-Eval score.

**Reuse.** `features analyze --with-gift-eval` stamps `--gift-eval-datasets` / `--gift-eval-terms`
onto `/gift_eval` as `gift_eval_datasets` / `gift_eval_terms` and compares them against the run's
own request before skipping, the same way every other stage's guard works — not presence alone.
So `--with-gift-eval` (the `default` subset) followed by `--with-gift-eval --gift-eval-datasets
all` reruns the sweep rather than reporting "already present" with the subset's stale headline
number; only a request matching what is already stored is skipped.

| Property | Meaning | Persisted? | Where |
|---|---|---|---|
| per-config table (`config`, `comparable`, `baseline_CRPS`, `sae_CRPS`, `delta_CRPS`, `rel_delta_pct`, MASE cols, `published_CRPS`, `repro_rel_err_pct`, …) | one row per evaluated `(dataset, term)` | ✅ | `feature_analysis.h5` → `/gift_eval/<column>` (standalone command also writes `per_config_degradation.csv`) |
| config size (`n_series`, `total_obs`, `scale`) | how big the config is — `scale` is `small` / `medium` / `large` from `total_obs` (< 100 K / < 5 M / else), derived for *any* dataset, not just the curated default; `scale` is the one of the three the report's table shows | ✅ | same `/gift_eval` table |
| `aggregate` (headline `geomean_crps_ratio` / `median_rel_delta_pct`, coverage, cross-check summary) | the reportable summary | ✅ | `/gift_eval` attr `aggregate_json` (standalone: `aggregate_summary.json`) |
| `warnings` (subset/partial/repro-divergence notes) | review-before-reporting flags | ✅ | `/gift_eval` attr `warnings_json` |

Load it back with `load_gift_eval_results(<SAE>) -> (per_config_df, aggregate_dict)`.

---

## Master table — what is persisted, and where

| Artifact (relative to `<SAE>` unless noted) | Format | Per-feature contents |
|---|---|---|
| `feature_analysis.h5` → `/properties` | HDF5 scalar table | the one per-feature scalar table: `firing_count` / `firing_series_count` (exact counts; `firing_rate` / `frequency_class` derived at read, see §1) / `mean_activation` / `max_activation` / `hit_count`, `scope` (+ `scope_label`), `geometricity_label` / `_status` / `_n_patches` / `_n_clusters` / `_top1_frac` / `_top2_frac`, `mean_position` / `concentration` / `peak_bin` / `position_class`, `known_concept` / `known_concept_auc` / `known_localization_auc`, `caption_title` / `_status` / `fraction_{captioned,uncaptioned,diverse}` |
| `feature_analysis.h5` → `/firing_index` | HDF5 / Zstd, chunked per feature | firing examples (`series_ids`, per-token activations, `hit_counts`) for every feature that fired at least once — magnitudes, capped, not filtered by frequency class |
| `feature_analysis.h5` → `/firing_by_source` | HDF5 | `firing_count` / `max_activation` per (data-mix component, latent) plus each component's token/series denominators and `labels`; only for a multi-source probing corpus (§1) |
| `feature_analysis.h5` → `/activation_mask` | HDF5 / Zstd, bit-packed, chunked per feature block | raw feature × series × patch firing bit over an unbiased sample, all `d_sae` features (per-feature counts derived on demand) |
| `feature_analysis.h5` → `/locality` | HDF5 | per-hop `frac_still_fires` scores + `scope`, `example_counts`, `feature_ids` |
| `feature_analysis.h5` → `/positional` | HDF5 | per-feature positional firing profiles |
| `feature_analysis.h5` → `/known_concepts` | HDF5 / Zstd, whole-latent chunks | per-latent response to the labelled synthetic concept corpus: 143-wide `fingerprint`, `concept` / `concept_auc` / `concept_average_precision` / `localization_auc`, the per-concept `fixed_example_ids` / `negative_example_ids`, and the indexed latents' `fixed_example_activation` tracks |
| `feature_analysis.h5` → `/patch_clusters` | HDF5 | per-(feature, shape-cluster) rows: `cluster`, `rank`, `n_patches`, `fraction`, `spread`, `medoids` (+ optional `envelope_lo`/`envelope_hi`), `caption`/`caption_group` (upserted by captioning) |
| `feature_analysis.h5` → `/input_max` | HDF5 | per-(feature, seed) `seeds`, `token_ids`, `best_objective`, shape-normalized argmax `patches` (opt-in `--with-input-max`) |
| `feature_analysis.h5` → `/gift_eval` | HDF5 | SAE-level (not per-feature) GIFT-Eval nCRPS-degradation: per-config table + `aggregate_json` / `warnings_json` attrs (opt-in `--with-gift-eval`) |
| `feature_analysis.h5` → `/captions` | HDF5 attrs | SAE-level (not per-feature) captioning bill: `usage_json` (tokens and dollar estimate per model) plus the run's `model` / `effort` / `max_clusters` / clustering marker; `read_caption_usage` |
| `feature_analysis.h5` → `/timings` | HDF5 attrs | per-stage wall-clock compute cost (one attr per stage) |
| `sae_core_metrics.json` | JSON | SAE recon / sparsity metrics (`fvu` / `mean_mse` / `mean_cosine`, `mean_l0` / `median_l0`, top-k FVU curve, L0 histogram, optional `prefix_fvu_curve` for Matryoshka/T-SAE) — no frequency class; that's `/properties` (§1) |
| `report/report.html` | HTML (inline SVG) | one-file human report consolidating everything above (plots, config, compute cost) — see the Report section for its section order |
| `report/supporting/*.pdf` | PDF | lossless vector copy of every figure in the report — not recoverable from an artifact above |
| `report/paper/*.pdf` | PDF | paper-ready variants of selected report figures (column width, paper fonts, no title), not embedded in `report.html`; today only `positional_heatmap.pdf` (`render_paper_positional_heatmap`) |
| `<corpus dir>/.report_cache/embedding_raw_activations_<key>.{html,pdf}` (not under `<SAE>`) | HTML + PDF | the report's cached raw-activation embedding figure, shared by every report on that corpus; falls back to a hidden `.embedding_raw_activations_<key>.html` in `report/supporting/` when the corpus directory is not writable. Safe to delete: it is recomputed on the next render |
| `exploration/feature_captions/feature_<id>/caption.json` | JSON | full nested caption record per feature (every cluster's share / medoid / phrase, `title`, merged `groups`, usage, the reuse key: `"clustering"` marker + `shapes_sha256`) |
| `exploration/feature_captions/feature_<id>/prompts.txt` | text | every LLM exchange behind that record |
| `exploration/input_maximization/images/feature_*_seed_*.pdf` (+ `config.json`) | PDF + JSON | full optimized series + activation trace as a plot (the normalized argmax patch is in `/input_max`, not here) |
| `feature_intervention/selected_crps_changes.csv` (+ PDFs) | CSV | per-series forecast-CRPS delta under a clamped feature (standalone; not in `features analyze`) |
| `export/feature_export.h5` | HDF5 | portable, self-documenting snapshot of `/properties` + `/patch_clusters` (all features, unfiltered; only the current `/patch_clusters` schema, `PATCH_CLUSTER_COLUMNS`, is copied — a group written under an older schema loses its retired columns) for handing to external consumers without the zeitgeist library (`zeitgeist features export`) |
| `export/sae_activations.h5` | HDF5 | sparse per-token SAE activations for externally-supplied series (`--data-dir` of `zeitgeist features export`): `sae_activations` `(n_series, n_tokens, len(feature_ids))`, `feature_ids`, `labels`, `source_file` per row. The encoded latents are held sparse and densified chunk by chunk as they are written, never as one dense array |

**Computed on the fly, never persisted:** per-member `PatchClusterResult` data — individual patches,
per-patch distance-to-medoid, dendrogram internals, alternative (mean/DBA) prototypes (§6, the
per-*cluster* summary now *is* persisted, see `/patch_clusters` above); the single-method
`LocalityResult` (§4a); input-max's full optimized series/history beyond the persisted argmax patch
(§9); the activation-mask-derived per-feature counts (§3). Positional scalars (§8) used to be in
this list; they are now persisted in `/properties`.
