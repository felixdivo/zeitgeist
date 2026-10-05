# Feature atlas and caption study

Two separate local Streamlit apps over one SAE's `<SAE>/feature_analysis.h5`:

- **The atlas** (`zeitgeist atlas`, `zeitgeist/atlas/`) is for exploring: browse, filter and
  compare one checkpoint's features, with the raw series they fire on.
- **The caption study** (`zeitgeist study`, `zeitgeist/study/`) is for measuring: human raters
  score each LLM feature caption against the real activating patches it describes.

They share nothing but the analysis file and the Streamlit launcher
(`zeitgeist.cli._common.launch_streamlit`). Install with `uv sync --extra dev --extra gui`
(adds `streamlit`, `plotly`). Both bind `127.0.0.1:8501` by default (`--host`/`--port`); a
non-loopback host needs `--confirm-nonlocal`, since neither app has authentication.

## The atlas

```sh
zeitgeist atlas --sae-path <SAE>
```

Prerequisite: `zeitgeist features analyze` (or at least `zeitgeist build-index`) has run, so
`/properties`, `/firing_index` and `/known_concepts` exist (see `docs/feature_properties.md`). The
app also reads the activation corpus named by the analysis file's root `hdf5_path` attr (stored
repo-relative, resolved with `zeitgeist.paths.resolve_repo_path`), checked against the
`corpus_input_sha256` digest the analysis recorded before any example is drawn from it, so a
regenerated corpus that came out different is refused rather than silently showing the wrong
series. It writes nothing.

**Everything is measured on the probing corpus.** Every number and example on the page describes
the checkpoint's own probing corpus (the data `build-index` scanned), with one exception: the
table's last column, the synthetic-shape match.

The page, titled "Zeitgeist Atlas", has no sidebar and no view switch:

- **Filter bar.** One always-visible horizontal row mirroring the report's shape browser
  (`zeitgeist/features/shape_browser.py`), in its order and with its semantics:
  - search (ID, `#ID`, title, cluster captions, facets; substring match);
  - geometricity;
  - locality scope, including "local (any hop)";
  - latent group (Matryoshka/T-SAE only);
  - position affinity (start / mid / end / spread; not in the report browser);
  - frequency, defaulting to common + dense, with a count of the matches it hides;
  - "has input-max" (only when `features input-max` ran).

  Each select is absent when its pipeline stage never ran. The report's sort dropdown is not
  needed: clicking a table header sorts.
- **Feature table.** The columns, in order:
  - feature ID, title, frequency class, firing rate, max activation;
  - geometricity, activating patches, top-cluster share (the report's sort keys);
  - locality scope, latent group;
  - position affinity and position concentration;
  - last, the **synthetic shape match**.
- **The table selection picks the view.** One selected row explores that feature, two compare
  them, and more than two compare the first two (with a notice). Deep links: `?feature=` for
  Explore, `?compare_a=&compare_b=` for Compare.
- **Explore.**
  - A "Feature" search below the table jumps to any indexed feature regardless of the filters.
  - The feature's top-activation examples (its strongest stored firings in `/firing_index`) are
    drawn in an interactive raw-series/activation Plotly chart. The chart has controls for patch
    boundaries, the strongest activation, normalization and a local crop.
  - Three tabs sit below the chart:
    - **Summary:** the probing-corpus metrics, including position affinity, mean position and
      position concentration (`1 - H(p)/ln(n)`, 0 = uniform). Below them is the feature's
      positional profile `p`: activation averaged over its stored series and normalized to sum
      to 1, one bar per token position, against the uniform line `1/n`.
    - **Shape:** the activating-patch shape clusters. The caption heads each one, above its
      medoid and envelope.
    - **Help:** a glossary, plus the **provenance** table, the only place provenance is shown.
      It lists the SAE path, model, layer, SAE architecture, probing data, activation corpus,
      SAE weights digest and the commit that built the analysis.
- **Compare.** The two features' summary metrics in one table. Then two tabs:
  - **Raw-time behavior:** both features drawn on one shared series whenever the firing index
    stored one for both, otherwise each on its own strongest example.
  - **Shapes:** the two features' shape clusters side by side.

  "Back to explore" leaves Compare.

**The synthetic shape match** comes from `/known_concepts`: the synthetic series with planted
shapes from `zeitgeist gen-concepts`.
- A latent's concept AUROC is a one-vs-rest ROC-AUC of its per-series max activation, with the
  series carrying a shape as positives.
- `build-index` names each latent's best-scoring shape with no floor, so dozens of latents carry
  the same shape name down to chance level.
- The atlas therefore names each shape only on its **single best feature**: the indexed feature
  with the highest AUROC among those whose best shape it is, ties going to the lower ID
  (`zeitgeist.atlas.explorer.best_feature_per_shape`). Every other feature is blank.
- That includes the many latents that never fire on the synthetic series at all. Their AUROC is
  undefined (NaN), since every series ties at zero. On Chronos-2 T-SAE layer 7, 908 of 1658
  indexed latents are like that.

`zeitgeist/atlas/` holds:
- `examples.py`: reads example series out of the analysis file and the corpus.
- `explorer.py`: `InteractiveAtlas`, the feature index, filters, facets and Plotly figures.
- `app.py`: the Streamlit page.

### Ported from the feature-analysis report

The per-feature facets are joined into `InteractiveAtlas` from the same library readers the
report uses (`load_feature_properties`, `load_patch_clusters`, `load_positional_profiles`,
`read_latent_groups`, `load_input_max_patches`), so nothing is re-derived:
- frequency class and firing rate;
- geometricity;
- locality scope;
- latent group;
- position affinity, mean position, position concentration and the positional profile (`/positional`);
- LLM caption titles;
- patch-cluster shapes;
- whether input-max ran.

The report browser's input-maximization panel itself is not ported.

## The caption study

```sh
zeitgeist study rate --sae-path <SAE> --rater-id felix      # one rater's rating page
zeitgeist study agreement --sae-path <SAE>                  # statistics + agreement, JSON on stdout
```

Prerequisite: the SAE's features are clustered (`measure-geometricity`) and captioned
(`caption-features`), both part of `zeitgeist features analyze`.

### What a rater sees

**The feature set.** A study holds a seeded sample of `--n-features` (default 50) features whose
captioning succeeded (`caption_status == "ok"`), drawn with `--seed`. Every rater rates the same
set, each in an order shuffled by their rater ID, so position effects spread instead of piling
up on the same features. A rater can stop at any time: relaunching with the same `--rater-id`
resumes at their first unrated feature.

**One page per feature**, showing only captions and patches. There is no feature ID and no
properties, so a rating rests on the captions and patches alone:

- **Each captioned shape cluster.** Its caption phrase (`/patch_clusters/caption`), its share of
  the feature's patches, and a grid of 12 of its member patches. The uncaptioned "diverse" bucket
  is not shown.
- **The summary caption last** (`/properties/caption_title`), judged against all the clusters
  above it.

**The patches are real data.** Each one is the peak-activating 16-step window of a series in the
checkpoint's own probing corpus (whatever mix `build-index` scanned), z-scored per series and
shape-normalized. These are exactly the patches `measure-geometricity` clustered and the
captioner described.

**Members are recomputed.** `/patch_clusters` stores only each cluster's medoid and envelope, not
its members. So `zeitgeist.study.items.load_feature_item` works the members out again:
- It re-extracts the patches (`PatchSource.patches_for`).
- It re-clusters them with the knobs recorded on `/patch_clusters`. Clustering is
  deterministic, so this reproduces the stored clusters exactly.
- It checks every cluster's size against the stored one. If any differs, the page refuses with
  `StaleClustersError` rather than showing patches the caption was not written from.

**The sample is random.** The shown members are a seeded random sample, not the patches nearest
the medoid. Nearest-to-medoid patches would flatter a caption written from the medoid.

### Rating

Each caption gets a score from 1 to 5:

| Score | Meaning |
|---|---|
| 5 · exact | describes what the patches have in common, and nothing they lack |
| 4 · good | accurate, with a minor omission or imprecision |
| 3 · partly | some of it holds, some does not |
| 2 · poor | misses or misstates the main shape |
| 1 · wrong | describes something else |

A score of 2 or lower requires an **alternative caption** — what the rater would have written
instead. The form enforces this, and so does a `CHECK` constraint on the table. An optional
comment rides along.

"Submit and next" writes all of a feature's ratings in one transaction.

### Storage

The ratings live in one SQLite file, by default `<SAE>/study/ratings.sqlite` (override with
`--database`). It has one append-only table, `rating`, with one row per rated caption. Its
columns:

- `rater_id`, `feature_id`;
- `target`: `summary` or the cluster label;
- `caption_shown`: the caption text exactly as the rater saw it;
- `score`, `alternative`, `comment`;
- `sae_weights_sha256`, `submitted_at_utc`.

Re-rating a feature appends new rows, and every reader takes the latest row per
`(rater_id, feature_id, target)` (`RatingStore.latest`). Read the raw rows with any SQLite
client.

### Agreement

`zeitgeist study agreement` prints one JSON object and writes nothing. It has three blocks:
`summary` (summary captions), `cluster` (cluster captions) and `all` (both together). Each block
reports:

- the number of ratings, items (one caption of one feature) and raters;
- the items scored by at least two raters;
- the mean score, the 1–5 histogram, and the share of low scores (≤ 2);
- Krippendorff's α with the ordinal metric.

α is computed as follows:
- **Formula.** α = 1 − D_o / D_e, observed over chance-expected disagreement. It runs on the
  coincidence matrix of the items with ≥ 2 ratings.
- **Pair weighting.** Each item's pairs are weighted by 1/(m_u − 1), so items with more raters
  do not dominate.
- **Distance.** The ordinal distance between scores c ≤ k is (Σ_{g=c}^{k} n_g − (n_c + n_k)/2)².
- **Reading it.** α = 1 is perfect agreement and α = 0 is chance level. It is `null` when
  undefined: no item has two ratings, or every rating is the same value.

The implementation matches the `krippendorff` package's ordinal α.
