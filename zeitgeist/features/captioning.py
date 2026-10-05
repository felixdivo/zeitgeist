"""Caption what an SAE feature detects, from its activating-patch shape clusters.

The clusters are not computed here: the geometricity stage already clustered every
feature's activating patches and persisted one row per (feature, cluster) into
`<SAE>/feature_analysis.h5` `/patch_clusters`. Captioning is a pure consumer of that
table — `cluster_captions_from_rows` turns one feature's rows into the
`ClusterCaption` list the two passes below need, so cluster labels agree with
geometricity by construction and no corpus pass happens here.

Two LLM passes over those per-cluster summaries:

1. **Per cluster** — each cluster's medoid patch is handed to the model as a
   plain list of floats, and the model returns one short phrase describing its
   shape (`caption_cluster`).
2. **Per feature** — those phrases, with each cluster's share of the feature's
   activations, go back to the model, which returns an overall title plus the
   clusters merged into a handful of groups with rough percentages
   (`summarize_clusters`). Merging matters because "downward slope from 2 to -1"
   and "downward slope from 1.5 to -0.5" read better to a human as one line than
   as two.

Every cluster but the catch-all "diverse" bucket is captioned (see
`captionable_clusters`). Captioning applies no size floor of its own: which
patches form a describable shape at all is decided once, during clustering, by
`zeitgeist.clustering.patches`'s `min_cluster_fraction` — everything thinner is
already in "diverse", which has no single shape to describe. The only thing that
stops a feature being captioned is having more clusters than
`MAX_CAPTIONED_CLUSTERS`, which the pipeline's own size floor makes impossible.

Every fraction in the result — per cluster, per group, and per feature — is a
share of the same denominator: all of the feature's activating patches.

Reads OPENAI_API_KEY from the environment — set it in an untracked .env file at
the repo root; `zeitgeist/__init__.py` calls `load_dotenv()` on import, so it's
picked up automatically. Do not commit a real key to git.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from pydantic import BaseModel

from zeitgeist.clustering.patches import DEFAULT_MIN_CLUSTER_FRACTION, DIVERSE_CLUSTER
from zeitgeist.io import (
    PATCH_CLUSTERS_GROUP,
    get_d_sae,
    group_exists,
    load_patch_clusters,
    resolve_analysis_path,
    save_caption_usage,
    scatter_column,
    upsert_patch_cluster_columns,
    upsert_properties_columns,
)

if TYPE_CHECKING:  # lazy: the OpenAI SDK is only needed to actually caption (see `caption_feature`)
    from openai import OpenAI

logger = logging.getLogger(__name__)

MODEL = "gpt-5.6-luna"
EFFORT = "medium"

# A feature with more shape clusters than this is `"too_fragmented"` and buys no captions at all.
# This is a runaway-cost guard, not a policy: clustering's relative size floor cannot leave more
# than `1 / min_cluster_fraction` clusters, so the pipeline never reaches it by construction. But
# that floor is a knob — set it to 0.0, as one axis of `compare cluster-sweep` does, and a single
# feature can shatter into fifty slivers, each of which would be a paid call. The guard fails
# closed, the way every other non-"ok" status does, rather than silently captioning the largest
# few and quietly spending the money on a feature nobody can summarize anyway.
MAX_CAPTIONED_CLUSTERS = int(1 / DEFAULT_MIN_CLUSTER_FRACTION)

# USD per 1M tokens, OpenAI standard tier. Fetched once from
# https://developers.openai.com/api/docs/pricing on 2026-09-07 — prices move, so treat a
# reported dollar figure as an estimate and refresh this table when it matters.
PRICES_USD_PER_MTOK: dict[str, dict[str, float]] = {
    "gpt-5.6-luna": {"input": 0.20, "cached_input": 0.02, "output": 1.20},
    "gpt-5.6-terra": {"input": 2.00, "cached_input": 0.20, "output": 12.00},
    "gpt-5.6-sol": {"input": 4.00, "cached_input": 0.40, "output": 20.00},
}

CaptionStatus = Literal["ok", "too_fragmented", "no_clusters"]


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Tokens one or more LLM calls billed, split the way pricing splits them.

    `input_tokens` is the *total* prompt tokens, of which `cached_input_tokens` were served
    from the prompt cache at the lower cached rate; `output_tokens` includes reasoning tokens,
    which are billed as output.
    """

    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


class CaptioningError(RuntimeError):
    """A feature's captioning failed after already billing some LLM usage for it.

    `caption_feature` bills one call per selected cluster plus one summary call; if any of them
    raises, everything before it was still a real, paid call. Raising a plain exception there
    would let a caller that must drop the caption drop the bill along with it -- attaching
    `usage` (and the `model`/`effort` it was billed at) is what lets that caller keep the two
    separate: no caption, but the bill still counted.
    """

    def __init__(self, feature_id: int, model: str, effort: str, usage: TokenUsage, cause: BaseException) -> None:
        super().__init__(
            f"Feature {feature_id}: captioning failed after billing {usage.total_tokens} token(s): {cause}"
        )
        self.feature_id = feature_id
        self.model = model
        self.effort = effort
        self.usage = usage


def usage_from_response(response: Any) -> TokenUsage:
    """Read a chat-completions response's `usage` block, tolerating it being absent."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return TokenUsage()
    details = getattr(usage, "prompt_tokens_details", None)
    return TokenUsage(
        input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
        cached_input_tokens=int(getattr(details, "cached_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
    )


def estimate_cost_usd(model: str, usage: TokenUsage) -> float | None:
    """Dollar estimate for `usage` at `model`'s standard rates; None if the model is unpriced."""
    prices = PRICES_USD_PER_MTOK.get(model)
    if prices is None:
        return None
    uncached = max(0, usage.input_tokens - usage.cached_input_tokens)
    return (
        uncached * prices["input"]
        + usage.cached_input_tokens * prices["cached_input"]
        + usage.output_tokens * prices["output"]
    ) / 1e6


def _cluster_system_prompt(patch_size: int) -> str:
    """The per-cluster captioning prompt, parameterized by the SAE's actual patch length.

    Patch size varies by model (16 for Chronos-2/Chronos-Bolt, 32 for
    TimesFM-3/TiRex-2/Toto-2, 1 for FlowState), so the series length told to the model must match
    what it is actually sent rather than assuming Chronos-2's 16. The illustrative examples below
    stay as prose (step indices, cycle lengths) rather than scaled to `patch_size` -- they teach
    the model the *shape* of a good answer, not a second encoding of the window length.
    """
    return f"""\
You are a captioning system for short numeric time series (exactly {patch_size} points, \
given as a Python-style list of floats, index 0 first, evenly spaced).

Write ONE short phrase (roughly 5-15 words, lowercase, no leading "the time \
series"/"a time series", no trailing period) that captures the single most \
salient pattern in the series. Mention, whenever relevant:
- the overall shape (e.g. sine, ramp, plateau, slope, spike, zig-zag, step, \
alternating values)
- smoothness vs. noisiness (e.g. "smooth", "jagged", "high-frequency")
- approximate start/end or min/max values, rounded to the nearest integer or \
half-integer (e.g. "from about 2 to -1") unless very flat
- WHERE a change happens, as a fraction of the window or a step index (e.g. \
"after two thirds", "until step 10", "in the center half")
- for periodic/oscillating series, the approximate cycle length in steps and \
the value range (e.g. "cycle-length 4 and range 1 to -2")

Output only the phrase itself — no preamble, no explanation, no quotes.

Examples of the target style:
- a smooth single-cycle sine
- high-frequency alternating values, with lower first and higher last value
- smooth, gentle downward curve from about 2 to -1
- smooth downward slope from 2 to -1 after two thirds, then upward to 1
- ramp from -2 to 2, with a plateau in the center half
- flat below zero until step 10, then rise to 2
- zig-zag with cycle-length 4 and range 1 to -2
- downward trend from 2 to 0, bottoming near the end then rebounding slightly
- smooth broad hump, rising from about -1 to reach 1.5\
"""


_SUMMARY_SYSTEM_PROMPT = """\
You summarize what one feature of a sparse autoencoder over a time series model \
detects. You are given the shape clusters of the input patches that activate it: \
one line per cluster, with its label, its share of the feature's activations, and \
a short phrase describing that cluster's shape.

Produce two things.

1. A TITLE naming what this feature actually detects — a short noun phrase \
(roughly 3-10 words, lowercase, no trailing period). It must be CONCRETE. Vague \
catch-alls are forbidden: never answer "diverse", "various shapes", "mixed \
patterns", "multiple patterns" or anything of that kind. If the clusters \
genuinely disagree, name the two or three things instead, e.g. "single-cycle \
sines and late downward spikes".

2. GROUPS: the same clusters, merged where merging helps. Merge two or more \
clusters into one group ONLY when the merged phrase is easier for a human to \
read than the individual lines — typically when the clusters describe the same \
shape and differ in one attribute you can generalize into a range. Worked \
examples of good merges:
- "smooth downward slope from 2 to -1" + "smooth downward slope from 1.5 to \
-0.5" -> "smooth downward slopes, dropping about 2 to 3 units"
- "sharp spike at step 11" + "sharp spike at step 13" -> "a single sharp spike \
in the last third"
- "zig-zag with cycle-length 2" + "zig-zag with cycle-length 4" -> \
"high-frequency zig-zag, cycle length 2 to 4"
- "flat until step 10, then rise" + "flat until step 12, then rise" -> "flat, \
then a rise after roughly two thirds"
- "a smooth single-cycle sine" + "a single-cycle sine starting at its peak" -> \
"one full sine cycle, any phase"
Often no merge is possible, and that is fine — then each cluster stays its own \
group, keeping its phrase. Example of a pair that must NOT be merged: "a smooth \
single-cycle sine" + "flat, then a sharp downward spike at the end".

Rules for the groups: use the cluster labels EXACTLY as given, list every given \
cluster in exactly one group, order groups by descending percentage, and set \
each "percentage" to the sum of its members' shares, rounded to a whole number.\
"""


@dataclass(frozen=True, slots=True)
class ClusterCaption:
    """One shape cluster of a feature, with its LLM caption if it was captioned.

    This is the only view of a cluster the captioning path needs — a per-cluster
    summary, never its member patches — which is why it doubles as the input to
    `captionable_clusters` / `caption_feature` and as their output. Build one
    per persisted `/patch_clusters` row with `cluster_captions_from_rows`.

    `fraction` is the cluster's share of *all* the feature's activating patches,
    so the fractions of a feature's clusters sum to 1. `medoid` is the cluster's
    representative patch, already rounded to the precision the LLM is shown.
    """

    cluster: str
    n_patches: int
    fraction: float
    medoid: list[float]
    caption: str | None = None


@dataclass(frozen=True, slots=True)
class ClusterGroup:
    """One or more clusters the summary pass merged into a single human-readable line.

    `fraction` is the group's share of *all* the feature's activating patches, as
    estimated by the LLM: it asks for whole percents, which `summarize_clusters`
    converts, so expect it to be coarser than the exact `ClusterCaption.fraction`
    of its members.
    """

    description: str
    fraction: float
    clusters: list[str]


@dataclass(frozen=True, slots=True)
class FeatureCaption:
    """Everything `caption_feature` learned about one SAE feature.

    `clusters` covers *every* cluster of the feature (including "diverse"), so
    the fractions sum to 1; only those listed in `captioned_clusters` carry a
    `caption`. `title`/`groups` are `None`/empty unless `status == "ok"`.

    Three fractions split the feature's `n_patches` into what the caption does
    and does not speak for. All three are shares of the same denominator — every
    activating patch — so they sum to 1 and compare directly with each other,
    with `ClusterCaption.fraction`, and with `ClusterGroup.fraction`:

    - `fraction_captioned` — the patches the captioned clusters account for, i.e.
      how much of the feature the `title` and `groups` actually describe.
    - `fraction_uncaptioned` — patches in real shape clusters nobody wrote a shape
      down for. Since every shape cluster is captioned, this is zero whenever
      `status == "ok"`, and all of the feature's shape mass when it is not.
    - `fraction_diverse` — patches in the catch-all "diverse" bucket, which has
      no coherent shape to caption in the first place.
    """

    feature_id: int
    status: CaptionStatus
    patch_size: int
    n_patches: int
    model: str
    effort: str
    clusters: list[ClusterCaption]
    captioned_clusters: list[str]
    fraction_captioned: float
    fraction_uncaptioned: float
    fraction_diverse: float
    title: str | None = None
    groups: list[ClusterGroup] = field(default_factory=list)
    prompt_log: list[str] = field(default_factory=list)
    # What the LLM passes for this feature billed. Zero when `status` meant no call was made.
    # Persisted with the caption so a `--reuse` rerun still reports the true cumulative cost.
    usage: TokenUsage = field(default_factory=TokenUsage)

    def to_json_dict(self) -> dict[str, Any]:
        """Serializable record of the caption — everything but the debugging `prompt_log`."""
        record = asdict(self)
        del record["prompt_log"]
        return record


def cluster_captions_from_rows(
    frame: pd.DataFrame,
    medoids: np.ndarray,
    feature_id: int,
    decimals: int = 2,
) -> list[ClusterCaption]:
    """The `/patch_clusters` rows of one feature, as `ClusterCaption`s (largest cluster first).

    Args:
        frame: The `/patch_clusters` table from `zeitgeist.io.load_patch_clusters`.
        medoids: That call's `shapes["medoids"]`, row-aligned to `frame`.
        feature_id: Feature whose rows to take; a feature the geometricity stage
            did not cluster has none, and yields an empty list.
        decimals: Medoids are rounded to this many decimals *before* the prompt
            sees them, so what is stored with a caption is exactly the numbers
            the LLM was shown.
    """
    rows = np.flatnonzero(frame["feature_ids"].to_numpy() == feature_id)
    return [
        ClusterCaption(
            cluster=str(frame["cluster"].iat[row]),
            n_patches=int(frame["n_patches"].iat[row]),
            fraction=float(frame["fraction"].iat[row]),
            medoid=np.round(medoids[row], decimals).tolist(),
        )
        for row in rows
    ]


def _shape_cluster_sizes(clusters: Sequence[ClusterCaption]) -> tuple[list[ClusterCaption], np.ndarray, int]:
    """Split a feature's clusters into the shape ranks `caption_selection_outcomes` wants.

    Returns:
        `(shapes, sizes, total)` — the non-diverse clusters largest first, their member
        counts as a `(ranks,)` array, and every activating patch of the feature
        ("diverse" included), which is the denominator every fraction here shares.
    """
    total = sum(cluster.n_patches for cluster in clusters)  # every cluster, "diverse" included
    shapes = sorted(
        (cluster for cluster in clusters if cluster.cluster != DIVERSE_CLUSTER and cluster.n_patches > 0),
        key=lambda cluster: cluster.n_patches,
        reverse=True,
    )
    return shapes, np.array([cluster.n_patches for cluster in shapes] or [0], dtype=np.int64), total


def caption_selection_outcomes(
    sizes: np.ndarray,
    totals: np.ndarray,
    *,
    max_clusters: int = MAX_CAPTIONED_CLUSTERS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The caption-selection rule, vectorized over any number of clusterings.

    Every shape cluster is captioned. Clustering's own `min_cluster_fraction` already decided
    what is too thin to be a shape and dissolved it into "diverse", so a second cut here could
    only discard shapes that survived the first one.

    This is the *only* implementation of the rule: `captionable_clusters` applies it to one
    feature and `zeitgeist.clustering.sweep.caption_outcomes` to a whole sweep grid, so the study
    and the pipeline cannot disagree about which features are captionable.

    Args:
        sizes: `(..., ranks)` member counts of a feature's *non-diverse* clusters, largest
            first and zero-padded — a zero means "no such cluster", so a cluster with no
            members is not one. `zeitgeist.clustering.sweep.cluster_size_matrix` builds this for
            a whole sweep; `_shape_cluster_sizes` builds a single row.
        totals: `(...)` all of the feature's activating patches, "diverse" included.
        max_clusters: More clusters than this is `"too_fragmented"` (see
            `MAX_CAPTIONED_CLUSTERS`).

    Returns:
        `(status, fraction_captioned, n_selected)`, each shaped like `sizes` without its rank
        axis. `status` is `"no_clusters"` when the feature has no shape cluster at all (every
        patch is "diverse"), `"too_fragmented"` when it has more than `max_clusters` of them,
        and `"ok"` otherwise. `fraction_captioned` is the shape clusters' joint share of
        `totals`, which is `0.0` whenever `status` is not `"ok"` because nothing is then
        captioned at all; `n_selected` is likewise `0` there.
    """
    sizes = np.asarray(sizes)
    totals = np.asarray(totals)
    n_candidates = (sizes > 0).sum(axis=-1)
    status = np.where(
        n_candidates == 0,
        "no_clusters",
        np.where(n_candidates > max_clusters, "too_fragmented", "ok"),
    )
    fraction = sizes.sum(axis=-1) / np.where(totals > 0, totals, 1)
    is_ok = status == "ok"
    return status, np.where(is_ok, fraction, 0.0), np.where(is_ok, n_candidates, 0)


def captionable_clusters(
    clusters: Sequence[ClusterCaption],
    max_clusters: int = MAX_CAPTIONED_CLUSTERS,
) -> list[str] | None:
    """Every cluster of a feature that captioning describes, largest first.

    A thin wrapper over `caption_selection_outcomes`, which holds the rule itself.

    The catch-all "diverse" bucket (small/outlier patches reassigned by
    `zeitgeist.clustering.patches`) is never captioned — it has no shape to describe
    — but it does count towards the denominator, so every fraction in the
    resulting `FeatureCaption` is a share of all the feature's patches.

    Returns:
        The cluster labels, largest first, or `None` if the feature has no shape
        cluster at all or more than `max_clusters` of them.
    """
    shapes, sizes, total = _shape_cluster_sizes(clusters)
    status, _, _ = caption_selection_outcomes(sizes, np.asarray(total), max_clusters=max_clusters)
    if status.item() != "ok":
        return None
    return [cluster.cluster for cluster in shapes]


def caption_cluster(
    client: OpenAI,
    series: list[float],
    model: str = MODEL,
    effort: str = EFFORT,
) -> tuple[str, str, TokenUsage]:
    """Describe one cluster's representative series in a single short phrase.

    Returns:
        `(caption, prompt_log_entry, usage)` — the phrase, a rendered record of the
        exchange for `FeatureCaption.prompt_log`, and what the call billed.
    """
    system_prompt = _cluster_system_prompt(len(series))
    user_prompt = f"Time series (index 0 first): {series}"
    response = client.chat.completions.create(
        model=model,
        reasoning_effort=effort,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    caption = response.choices[0].message.content.strip()
    entry = _log_entry("cluster caption", model, effort, system_prompt, user_prompt, caption)
    return caption, entry, usage_from_response(response)


class _GroupSchema(BaseModel):
    """One group of `_SummarySchema` — `ClusterGroup`'s wire shape.

    Kept separate from `ClusterGroup` rather than reused directly: the prompt
    asks the model for a whole-number `percentage` (easier for it to estimate
    than a 0-1 fraction), which needs converting via `to_cluster_group` before
    it matches `ClusterGroup.fraction`'s units. Folding that conversion into
    `ClusterGroup` itself (e.g. an aliased field with a percent-to-fraction
    validator) would apply it even when `ClusterGroup` is constructed directly
    with an already-0-1 fraction elsewhere in this module — silently dividing
    it by 100 again.
    """

    description: str
    percentage: int
    clusters: list[str]

    def to_cluster_group(self) -> ClusterGroup:
        return ClusterGroup(
            description=self.description.strip(),
            fraction=self.percentage / 100,
            clusters=list(self.clusters),
        )


class _SummarySchema(BaseModel):
    """Structured-generation response schema for `summarize_clusters`."""

    title: str
    groups: list[_GroupSchema]


def summarize_clusters(
    client: OpenAI,
    captions: list[ClusterCaption],
    model: str = MODEL,
    effort: str = EFFORT,
) -> tuple[str, list[ClusterGroup], str, TokenUsage]:
    """Turn per-cluster captions into one title plus merged cluster groups.

    Args:
        client: OpenAI client.
        captions: The captioned clusters, largest first; each needs a `caption`.
        model: Chat-completions model.
        effort: Reasoning effort.

    Returns:
        `(title, groups, prompt_log_entry, usage)`.
    """
    user_prompt = "\n".join(
        f"{caption.cluster} ({100 * caption.fraction:.0f}% of activations): {caption.caption}" for caption in captions
    )
    response = client.chat.completions.parse(
        model=model,
        reasoning_effort=effort,
        response_format=_SummarySchema,
        messages=[
            {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    parsed = response.choices[0].message.parsed
    title = parsed.title.strip()
    groups = [group.to_cluster_group() for group in parsed.groups]
    raw = response.choices[0].message.content
    entry = _log_entry("feature summary", model, effort, _SUMMARY_SYSTEM_PROMPT, user_prompt, raw)
    return title, groups, entry, usage_from_response(response)


def caption_feature(
    feature_id: int,
    patch_size: int,
    n_patches: int,
    clusters: Sequence[ClusterCaption],
    max_clusters: int = MAX_CAPTIONED_CLUSTERS,
    model: str = MODEL,
    effort: str = EFFORT,
    client: OpenAI | None = None,
) -> FeatureCaption:
    """Caption every shape cluster of a feature, then summarize the feature as a whole.

    Each cluster is represented by its medoid — the real member patch closest to
    all the others — rather than an average, which can blur together members that
    are the same shape but phase-shifted. The medoids arrive already rounded (see
    `cluster_captions_from_rows`), so what is stored is what the model was shown.

    Args:
        feature_id: The SAE latent these clusters belong to.
        patch_size: Patch length in timesteps, recorded on the result.
        n_patches: The feature's total activating patches — the denominator every
            fraction here shares. `clusters` covers all of them, so their
            `n_patches` sum to it.
        clusters: Every shape cluster of the feature ("diverse" included), as
            built by `cluster_captions_from_rows`. All but "diverse" are captioned,
            and their joint share comes back as `FeatureCaption.fraction_captioned`.
        max_clusters: A feature with more shape clusters than this is reported as
            `status="too_fragmented"` and captioned not at all — a cost guard, see
            `MAX_CAPTIONED_CLUSTERS`.
        model: Chat-completions model for both passes.
        effort: Reasoning effort for both passes.
        client: OpenAI client; created from the environment if omitted.

    Returns:
        A `FeatureCaption`. Every cluster is recorded with its share and medoid
        either way; when the feature is too fragmented (or has nothing but
        "diverse" patches) no LLM call is made at all and `status` says so.
    """
    if n_patches <= 0:
        raise ValueError(f"Feature {feature_id}: n_patches must be positive, got {n_patches}")
    total = n_patches
    clusters = list(clusters)
    shapes, sizes, _ = _shape_cluster_sizes(clusters)
    verdict, _, _ = caption_selection_outcomes(sizes, np.asarray(total), max_clusters=max_clusters)
    status = cast(CaptionStatus, verdict.item())
    fraction_diverse = sum(c.n_patches for c in clusters if c.cluster == DIVERSE_CLUSTER) / total

    if status != "ok":
        if status == "no_clusters":
            logger.warning(
                "Feature %d: no_clusters — all %d activating patches are 'diverse'; not captioning.",
                feature_id,
                total,
            )
        else:
            logger.warning(
                "Feature %d: too_fragmented — %d shape cluster(s) exceeds the cap of %d; not captioning.",
                feature_id,
                len(shapes),
                max_clusters,
            )
        return FeatureCaption(
            feature_id=feature_id,
            status=status,
            patch_size=patch_size,
            n_patches=total,
            model=model,
            effort=effort,
            clusters=clusters,
            captioned_clusters=[],
            fraction_captioned=0.0,
            fraction_uncaptioned=1.0 - fraction_diverse,
            fraction_diverse=fraction_diverse,
            usage=TokenUsage(),
        )

    selected = [cluster.cluster for cluster in shapes]
    if client is None:
        from openai import OpenAI  # lazy: only captioning needs the SDK, and it is import-heavy

        client = OpenAI()
    prompt_log: list[str] = []
    usage = TokenUsage()
    by_label = {cluster.cluster: cluster for cluster in clusters}
    captioned: list[ClusterCaption] = []
    # Every iteration below is a paid call. If any of them -- a later cluster, or the final
    # summary -- raises, `usage` up to that point is real money already spent; wrapping the whole
    # block lets a caller that must give up on this feature's caption keep the bill honest instead
    # of silently dropping every call that came before the one that failed (see `CaptioningError`).
    try:
        for cluster_id in selected:
            cluster = by_label[cluster_id]
            caption, entry, call_usage = caption_cluster(client, cluster.medoid, model=model, effort=effort)
            prompt_log.append(entry)
            usage += call_usage
            captioned.append(replace(cluster, caption=caption))
            by_label[cluster_id] = captioned[-1]

        title, groups, entry, call_usage = summarize_clusters(client, captioned, model=model, effort=effort)
        prompt_log.append(entry)
        usage += call_usage
    except Exception as exc:
        raise CaptioningError(feature_id, model, effort, usage, exc) from exc
    fraction_captioned = sum(by_label[cluster_id].n_patches for cluster_id in selected) / total

    return FeatureCaption(
        feature_id=feature_id,
        status="ok",
        patch_size=patch_size,
        n_patches=total,
        model=model,
        effort=effort,
        clusters=[by_label[cluster.cluster] for cluster in clusters],
        captioned_clusters=selected,
        fraction_captioned=fraction_captioned,
        fraction_uncaptioned=1.0 - fraction_captioned - fraction_diverse,
        fraction_diverse=fraction_diverse,
        title=title,
        groups=groups,
        prompt_log=prompt_log,
        usage=usage,
    )


def _log_entry(kind: str, model: str, effort: str, system: str, user: str, response: str) -> str:
    """Render one LLM exchange for `FeatureCaption.prompt_log`."""
    return f"### {kind}\nmodel: {model}\neffort: {effort}\n---\nsystem: {system}\n---\nuser: {user}\n---\nresponse: {response}"


# --- The captioning stage: retrying client, concurrency, cache/resume -------------------------------
# `zeitgeist features caption-features` is a thin CLI over `run_captioning` below. Its logger keeps
# the stage's historical name, so log filters (and the tests' `assertLogs`) keyed on it still match.

stage_logger = logging.getLogger("caption_features")

# Report the running token/dollar total every this many captioned features.
USAGE_LOG_EVERY = 25


def _build_client(max_attempts: int, **client_kwargs: Any) -> OpenAI:
    """A shared, thread-safe OpenAI client that tries each call at most `max_attempts` times.

    Retrying is the SDK's own (``max_retries``): it retries exactly the failures worth paying for
    again -- request timeouts, conflicts, rate limits, any 5xx and dropped connections -- with
    jittered exponential backoff, and lets a server's ``Retry-After`` set the wait. A bad request,
    an auth failure or a malformed response fails at once. Every attempt is billed, so
    `max_attempts` is the whole budget per call, with no second retry layer stacked on top.
    `client_kwargs` go straight to ``OpenAI`` -- how a test hands it a mock transport.
    """
    from openai import OpenAI  # lazy: only captioning needs the SDK, and it is import-heavy

    return OpenAI(max_retries=max_attempts - 1, **client_kwargs)


def caption_concurrently(
    feature_ids: Sequence[int],
    caption_one: Callable[[int], dict],
    records: dict[int, dict],
    concurrency: int,
) -> list[int]:
    """Caption `feature_ids` with `concurrency` requests in flight, isolating failures.

    `records` is updated in place with each successful record; it may already hold reused ones,
    which count towards the running cost report. Every mutation and every read of it happens
    under one lock, so the usage totals stay exact however the threads interleave.

    Returns:
        The feature IDs that failed, in completion order. A single feature's API error must
        not throw away the hour of paid calls the rest of the run represents, so it is logged
        and skipped rather than raised; those features simply keep no record and can be
        re-captioned by re-running the stage.
    """
    lock = threading.Lock()
    failed: list[int] = []
    completed = 0

    def run(feature_id: int) -> None:
        nonlocal completed
        try:
            record = caption_one(feature_id)
        except Exception:
            with lock:
                failed.append(feature_id)
                completed += 1
            stage_logger.exception("feature %d: captioning failed; continuing with the rest", feature_id)
            return
        with lock:
            records[feature_id] = record
            completed += 1
            done = completed
            running = _aggregate_usage(records.values()) if done % USAGE_LOG_EVERY == 0 else None
        stage_logger.info(
            "[%d/%d] feature %d: %s — %s",
            done,
            len(feature_ids),
            feature_id,
            record.get("status", "?"),
            record.get("title") or "(no summary)",
        )
        if running is not None:
            stage_logger.info("Running total so far: %s", _usage_line(running))

    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="caption") as pool:
        list(pool.map(run, feature_ids))
    return failed


def run_captioning(
    sae_path: Path,
    *,
    feature_ids: Sequence[int] | None = None,
    max_clusters: int = MAX_CAPTIONED_CLUSTERS,
    model: str | None = None,
    effort: str | None = None,
    concurrency: int = 8,
    max_attempts: int = 4,
    output_dir: Path | None = None,
    force: bool = False,
) -> bool:
    """Caption every feature's activating-patch clusters. Returns whether it bought any.

    The defaults are what ``features analyze --with-captions`` runs, and what
    ``features caption-features``'s flags default to.

    Reads ``/patch_clusters`` out of ``<SAE>/feature_analysis.h5`` — one row per (feature,
    cluster), carrying that cluster's size, share and medoid — and asks an LLM to describe each
    shape cluster and then the feature as a whole. Nothing is re-clustered here and the
    activation corpus is never opened, so this step costs LLM latency and nothing else, and its
    cluster labels are geometricity's by construction.

    Being pure network wait, the features are captioned by a *thread* pool (``concurrency``)
    rather than processes. One feature's API error never sinks the run: transient failures are
    retried by the SDK, at most ``max_attempts`` tries per call (see :func:`_build_client`),
    anything else is logged and skipped, and the run reports what it spent as it goes — every
    retry is a real charge.

    A stored ``caption.json`` is reused only while it still describes what this run would buy:
    the same clustering, ``model``, ``effort`` and captioned shapes (see :func:`_reuse_key`). A
    record written before all four were recorded is accepted once and upgraded in place.

    The results go back into the same HDF5 file: the per-cluster phrases into
    ``/patch_clusters`` (``caption``, ``caption_group``), the per-feature scalars into
    ``/properties``, and the token bill into ``/captions``. Those writes happen in the parent
    after the pool has drained, in feature-ID order, so the file never depends on which caption
    came back first. One directory per feature under ``output_dir`` keeps the human-readable
    record — the full ``caption.json`` and a ``prompts.txt`` dump of every LLM exchange.

    ``sae_path`` is the resolved SAE checkpoint directory. ``feature_ids=None`` means every
    feature; ``model``/``effort`` of ``None`` mean :data:`MODEL`/:data:`EFFORT`; ``output_dir``
    of ``None`` means ``<sae_path>/exploration/feature_captions``; ``force`` re-buys captions
    for features that already have one stored.

    ``False`` means every caption came from the ``feature_<id>/caption.json`` cache, so no LLM
    was called and nothing new was learned -- ``features analyze`` reads that to leave the
    earlier run's recorded timing and revision stamp alone. The columns are still re-upserted
    either way: that is cheap, idempotent, and the only thing that repairs a ``/properties``
    rebuilt underneath a surviving cache.
    """
    if not group_exists(sae_path, PATCH_CLUSTERS_GROUP):
        raise FileNotFoundError(
            f"No /{PATCH_CLUSTERS_GROUP} group in {resolve_analysis_path(sae_path)}. Captioning only describes "
            f"clusters someone else found: run 'zeitgeist features measure-geometricity --sae-path {sae_path}' first."
        )

    table, shapes, cluster_attrs = load_patch_clusters(sae_path)
    medoids = shapes["medoids"]
    patch_size = int(medoids.shape[1])
    clustering = _clustering_marker(cluster_attrs)
    # Positional row indices per feature, so each feature's rows are found once rather than
    # re-scanned, and the write-back lands on exactly the rows the captions came from.
    rows_by_feature = {int(fid): rows for fid, rows in table.groupby("feature_ids").indices.items()}
    cluster_labels = table["cluster"].to_numpy()
    stored_captions = table["caption"].to_numpy()
    caption_column = np.array(stored_captions, dtype=object)
    group_column = np.array(table["caption_group"].to_numpy(), dtype=object)

    d_sae = get_d_sae(sae_path)
    feature_ids = list(range(d_sae)) if feature_ids is None else list(feature_ids)
    output_dir = (output_dir or sae_path / "exploration" / "feature_captions").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model, effort = model or MODEL, effort or EFFORT

    stage_logger.info("SAE path: %s", sae_path)
    stage_logger.info(
        "Clustering: %s (%d rows over %d clustered features)", clustering, len(table), len(rows_by_feature)
    )
    stage_logger.info(
        "Captioning %d feature(s) with %s (effort %s) into %s", len(feature_ids), model, effort, output_dir
    )

    # Pass one, sequential and free: sort the features into "already on disk" and "must buy".
    # Reading a stored record is local I/O, and doing it up front means the pool below holds
    # nothing but genuine LLM calls.
    caption_records: dict[int, dict] = {}
    clusters_by_feature: dict[int, list[ClusterCaption]] = {}
    reuse_keys: dict[int, dict[str, str]] = {}
    to_buy: list[int] = []
    without_clusters = upgraded = 0
    for feature_id in feature_ids:
        if feature_id not in rows_by_feature:
            # A whole-SAE run is mostly these (dead and rare features never reach geometricity),
            # so they are counted rather than logged one by one.
            without_clusters += 1
            continue
        clusters = clusters_by_feature[feature_id] = cluster_captions_from_rows(table, medoids, feature_id)
        key = reuse_keys[feature_id] = _reuse_key(clustering, model, effort, clusters)
        # measure-geometricity rewrites /patch_clusters from scratch on every run, including a
        # scope-only widening that re-clusters nothing, resetting `caption`/`caption_group` to ""
        # regardless of whether the clustering itself changed -- so that column cannot be what
        # proves a cached record still applies (it reads empty even right after an unchanged
        # rewrite). The reuse key recorded in each caption.json is the real proof.
        caption_path = _caption_path(output_dir, feature_id)
        if force or not caption_path.exists():
            to_buy.append(feature_id)
            continue
        record = json.loads(caption_path.read_text())
        stale = _stale_record_reasons(record, key)
        if stale:
            stage_logger.info(
                "feature %d: %s no longer describes what this run would caption (%s); rebuying.",
                feature_id,
                caption_path,
                "; ".join(stale),
            )
            to_buy.append(feature_id)
            continue
        if any(record.get(name) != value for name, value in key.items()):
            # Accepted above only because it predates part of the key; recording that part now is
            # what lets the next run hold it to the whole key instead of waving it through again.
            record.update(key)
            caption_path.write_text(json.dumps(record, indent=2))
            upgraded += 1
        caption_records[feature_id] = record

    stage_logger.info(
        "%d feature(s) have no clusters to caption; reusing %d stored caption(s)%s; "
        "buying %d with up to %d request(s) in flight",
        without_clusters,
        len(caption_records),
        f" ({upgraded} upgraded to the current reuse key)" if upgraded else "",
        len(to_buy),
        concurrency,
    )

    failed: list[int] = []
    # Usage billed by a feature that ultimately failed -- a later cluster call or the summary
    # call can raise after earlier ones in the same feature already cost money (CaptioningError
    # carries what was billed up to that point). Collected separately from `caption_records`
    # rather than folded into it: that dict drives the /patch_clusters and /properties
    # write-back below, and a failed feature must contribute nothing there, only to the bill.
    failed_usage: list[dict] = []
    if to_buy:
        client = _build_client(max_attempts)
        usage_lock = threading.Lock()

        def caption_one(feature_id: int) -> dict:
            clusters = clusters_by_feature[feature_id]
            try:
                caption = caption_feature(
                    feature_id=feature_id,
                    patch_size=patch_size,
                    n_patches=sum(cluster.n_patches for cluster in clusters),
                    clusters=clusters,
                    max_clusters=max_clusters,
                    model=model,
                    effort=effort,
                    client=client,
                )
            except CaptioningError as exc:
                if exc.usage.total_tokens:
                    with usage_lock:
                        failed_usage.append({"model": exc.model, "effort": exc.effort, "usage": asdict(exc.usage)})
                raise
            caption_path = _caption_path(output_dir, feature_id)
            caption_path.parent.mkdir(parents=True, exist_ok=True)
            # The reuse key's `clustering` and `shapes_sha256` are not part of FeatureCaption: they
            # describe the input the captioning module was handed, and only this file knows it.
            record = {**caption.to_json_dict(), **reuse_keys[feature_id]}
            caption_path.write_text(json.dumps(record, indent=2))
            (caption_path.parent / "prompts.txt").write_text("\n\n".join(caption.prompt_log))
            return record

        failed = caption_concurrently(to_buy, caption_one, caption_records, concurrency)

    n_captioned = sum(record.get("status") == "ok" for record in caption_records.values())
    stage_logger.info("Captioned %d/%d feature(s); output in %s", n_captioned, len(feature_ids), output_dir)
    if failed:
        stage_logger.error("%d feature(s) failed and have no caption: %s", len(failed), sorted(failed))

    # Saved regardless of whether any caption survived: a feature that failed after already
    # buying some calls still owes that bill (see CaptioningError / failed_usage above), and
    # gating this on `caption_records` being non-empty would silently drop it from /captions and
    # the report's cost table.
    usage_by_model = _aggregate_usage([*caption_records.values(), *failed_usage])
    if usage_by_model:
        save_caption_usage(
            sae_path,
            usage_by_model,
            config={"model": model, "effort": effort, "max_clusters": max_clusters, "clustering": clustering},
        )
        billed_but_failed = f"; {len(failed_usage)} failed feature(s) still billed" if failed_usage else ""
        stage_logger.info(
            "Token bill for this run (%d captioned feature(s)%s): %s",
            len(caption_records),
            billed_but_failed,
            _usage_line(usage_by_model),
        )

    if not caption_records:
        return bool(to_buy)

    # Per-cluster phrases go onto the geometricity rows they describe, and the per-feature
    # scalars into /properties; the nested record (medoids, merged groups, usage) stays in each
    # feature_<id>/caption.json. Rows/features without a record keep whatever they already had.
    # Walked in feature-ID order, so what lands in the file cannot depend on completion order.
    for feature_id in feature_ids:
        record = caption_records.get(feature_id)
        rows = rows_by_feature.get(feature_id)
        if record is None or rows is None:
            continue
        phrases, group_of = _cluster_phrases(record)
        caption_column[rows] = [phrases.get(label, "") for label in cluster_labels[rows]]
        group_column[rows] = [group_of.get(label, "") for label in cluster_labels[rows]]
    upsert_patch_cluster_columns(sae_path, {"caption": caption_column, "caption_group": group_column})

    ids = sorted(caption_records)
    records = [caption_records[fid] for fid in ids]

    def _text(key: str) -> np.ndarray:
        return scatter_column(d_sae, ids, [record.get(key) or "" for record in records], fill="")

    def _fraction(key: str) -> np.ndarray:
        return scatter_column(d_sae, ids, [record.get(key, np.nan) for record in records], fill=np.nan)

    upsert_properties_columns(
        sae_path,
        {
            "caption_title": _text("title"),
            "caption_status": _text("status"),
            "fraction_captioned": _fraction("fraction_captioned"),
            "fraction_uncaptioned": _fraction("fraction_uncaptioned"),
            "fraction_diverse": _fraction("fraction_diverse"),
        },
    )
    stage_logger.info(
        "Upserted caption columns into %s (/patch_clusters, /properties)", resolve_analysis_path(sae_path).name
    )
    return bool(to_buy)


def _caption_path(output_dir: Path, feature_id: int) -> Path:
    """Where one feature's human-readable caption record lives."""
    return output_dir / f"feature_{feature_id}" / "caption.json"


def _clustering_marker(attrs: Mapping[str, object]) -> str:
    """How ``/patch_clusters`` was cut, as one short string, e.g. ``"shift1@0.8/average/floor=0.05"``.

    Cluster labels only mean anything against the clustering that produced them, so this is part
    of every ``caption.json``'s reuse key (see :func:`_reuse_key`). Every knob that can move a
    patch from one cluster to another is in here — the metric (with the shift window that is part
    of it), the dendrogram cut, the linkage and the relative size floor — so a rerun that changed
    any of them is visibly a different clustering. The MAD outlier test appears (``/mad=3``) only
    for a group an older pipeline clustered with it switched on; the pipeline no longer runs it,
    and a test that is off says nothing. A file written before a knob was recorded reads as ``?``
    rather than silently matching.
    """
    metric = str(attrs.get("metric", "?"))
    if metric == "shift" and "max_shift" in attrs:
        metric = f"shift{_marker_value(attrs, 'max_shift')}"
    cut = _marker_value(attrs, "distance_threshold_factor")
    linkage = _marker_value(attrs, "linkage_method")
    floor = _marker_value(attrs, "min_cluster_fraction")
    mad = attrs.get("outlier_mad_multiplier")
    mad_fragment = (
        f"/mad={_marker_value(attrs, 'outlier_mad_multiplier')}" if mad is not None and np.isfinite(mad) else ""
    )
    return f"{metric}@{cut}/{linkage}/floor={floor}{mad_fragment}"


# The fragment older markers carried for a MAD test that was off (`inf`) or never recorded (`?`).
# `_clustering_marker` no longer writes it, so it is dropped from a stored marker before comparing
# -- otherwise every record written before the MAD knob left the pipeline would look stale.
_DISABLED_MAD_FRAGMENT = re.compile(r"/mad=(?:inf|\?)$")


def _reuse_key(clustering: str, model: str, effort: str, clusters: Sequence[ClusterCaption]) -> dict[str, str]:
    """What a stored ``caption.json`` must match to stand in for buying the feature again.

    The clustering marker alone is not enough: after a rebuilt firing index and re-clustering,
    "cluster 3" can be a different shape under the very same knobs, and the old phrase would be
    written onto the new row. So the key also pins the shapes the LLM was shown — every shape
    cluster's label and rounded medoid, hashed (``shapes_sha256``) — and the ``model``/``effort``
    that wrote it, so ``--model X`` after a run with Y buys X's captions instead of reusing Y's.
    """
    shown = [[cluster.cluster, cluster.medoid] for cluster in clusters if cluster.cluster != DIVERSE_CLUSTER]
    return {
        "clustering": clustering,
        "model": model,
        "effort": effort,
        "shapes_sha256": hashlib.sha256(json.dumps(shown).encode()).hexdigest(),
    }


# Key fields a record may lack because it was written before they were part of the key. Such a
# record is taken at its word for one run and upgraded (see `run_captioning`), rather than
# re-bought wholesale: the stricter check applies from the next run on.
_PREDATING_KEY_FIELDS = ("model", "effort", "shapes_sha256")


def _stale_record_reasons(record: Mapping[str, object], key: Mapping[str, str]) -> list[str]:
    """Why a stored caption record does not answer `key` (:func:`_reuse_key`) — empty means reuse it."""
    reasons = []
    for name, wanted in key.items():
        stored = record.get(name)
        if stored is None and name in _PREDATING_KEY_FIELDS:
            continue
        if name == "clustering" and isinstance(stored, str):
            stored = _DISABLED_MAD_FRAGMENT.sub("", stored)
        if stored != wanted:
            reasons.append(f"{name} {stored if stored is not None else '(unrecorded)'} != {wanted}")
    return reasons


def _marker_value(attrs: Mapping[str, object], key: str) -> str:
    """One stored clustering attr, compactly; ``"?"`` for an older file that never recorded it."""
    value = attrs.get(key)
    if value is None:
        return "?"
    return f"{value:g}" if isinstance(value, float) else str(value)


def _cluster_phrases(record: Mapping) -> tuple[dict[str, str], dict[str, str]]:
    """Split a caption record into ``{cluster: phrase}`` and ``{cluster: merged-group phrase}``.

    Works on a freshly built record and on one read back from ``caption.json`` alike, which is
    what lets the reuse path write the same two ``/patch_clusters`` columns as a fresh run.
    """
    phrases = {row["cluster"]: row.get("caption") or "" for row in record.get("clusters", [])}
    group_of = {
        cluster: group.get("description") or ""
        for group in record.get("groups", [])
        for cluster in group.get("clusters", [])
    }
    return phrases, group_of


def _aggregate_usage(records: Iterable[dict]) -> dict[str, dict[str, object]]:
    """Sum per-feature token usage into one row per ``"<model> (<effort>)"``, with a $ estimate.

    Reused records read back from ``caption.json`` count too, so the total stays true across
    reruns rather than only covering the features captioned this time. Pure over its argument:
    the caller is what holds the lock that makes `records` a consistent snapshot.
    """
    totals: dict[tuple[str, str], TokenUsage] = {}
    for record in records:
        usage = record.get("usage") or {}
        key = (str(record.get("model") or "unknown"), str(record.get("effort") or ""))
        totals[key] = totals.get(key, TokenUsage()) + TokenUsage(
            input_tokens=int(usage.get("input_tokens", 0) or 0),
            cached_input_tokens=int(usage.get("cached_input_tokens", 0) or 0),
            output_tokens=int(usage.get("output_tokens", 0) or 0),
        )
    return {
        f"{model} ({effort})" if effort else model: {
            "model": model,
            "effort": effort,
            "input_tokens": usage.input_tokens,
            "cached_input_tokens": usage.cached_input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
            "estimated_usd": estimate_cost_usd(model, usage),
        }
        for (model, effort), usage in sorted(totals.items())
    }


def _usage_line(usage_by_model: Mapping[str, Mapping[str, object]]) -> str:
    """The running bill from :func:`_aggregate_usage` as one log-friendly line."""
    tokens = sum(int(row["total_tokens"]) for row in usage_by_model.values())
    dollars = sum(float(row["estimated_usd"] or 0.0) for row in usage_by_model.values())
    unpriced = [name for name, row in usage_by_model.items() if row["estimated_usd"] is None]
    priced = f"~${dollars:.2f}" + (f" (excluding unpriced {', '.join(unpriced)})" if unpriced else "")
    return f"{tokens:,} tokens, {priced}"
