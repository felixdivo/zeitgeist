"""The report's interactive per-feature shape-cluster browser (search → detail → chart).

The aggregate sections of ``report.html`` say how *many* latents are ``mono``/``duo``/``poly``;
this widget is the one place the reader can ask "what does latent #712 actually respond to?" and
get an answer: its shape-cluster medoids, the LLM phrase written about each of them, and — when
the input-maximization stage ran — the optimized patch drawn on top of the same axes.

**Why one JSON blob + client-side SVG, not pre-rendered figures.** A real SAE has 870-4608 latents
with a mean of ~5.9 shape clusters each. Rendering a matplotlib figure per (feature, cluster) is
~150 MB of base64 and hours of build time; emitting the numbers once and drawing SVG polylines in
the browser costs ~1 KB per feature (~0.9 MB for a full SAE) and adds no figures at all, so report
build time is unchanged. The medoids are rounded to 2 dp — *exactly* the values the captioning LLM
was shown — so the drawn line and the phrase beside it are provably about the same numbers.

The payload is positional arrays with dictionary-encoded enums rather than objects (a measured 25%
smaller); :func:`_build_payload` documents the schema, which is also self-describing in the blob.

Security: caption text is LLM output rendered into a page people open locally. Two rules, each
commented at its site — the blob is escaped so ``</script`` is unrepresentable
(:func:`zeitgeist.report_html.json_script`), and the JavaScript writes every caption through
``textContent`` only, with ``innerHTML`` reserved for the numeric SVG string it builds itself (see
``_BROWSER_SCRIPT``).

:func:`build_shape_browser` is the entry point; it returns ``None`` when the geometricity stage
never ran, which is what lets the report make the whole section conditional.
"""

from __future__ import annotations

import html
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from zeitgeist.features.latent_groups import LatentGroups
from zeitgeist.features.summary import is_hop_scope
from zeitgeist.frequency import ANALYZED_CLASSES, FREQUENCY_CLASSES
from zeitgeist.io import (
    INPUT_MAX_GROUP,
    PATCH_CLUSTERS_GROUP,
    group_exists,
    load_input_max_patches,
    load_patch_clusters,
)
from zeitgeist.report_html import (
    CLUSTER_COLORS,
    COMPOSITION_STRIP_CSS,
    COMPOSITION_STRIP_JS,
    FREQUENCY_CLASS_COLORS,
    GEOMETRICITY_COLORS,
    SHAPE_CHART_JS,
    dictionary_encode,
    fill_template,
    json_script,
    load_asset,
    round_number,
    round_shape,
)

logger = logging.getLogger("feature_report")

# Payload-size mitigations, applied on every build. A latent's clusters are rank-ordered, so the
# head carries the meaning; the long tail of sub-1% clusters would roughly double the blob.
MAX_CLUSTERS_PER_FEATURE = 8
MIN_CLUSTER_FRACTION = 0.01

# Inline-payload budget, and what to give up (in order) when a build blows it. Measured on a
# synthetic SAE at the real shape (mean 6 clusters/latent, 16-point patches): ~1.6 KB/latent with
# envelopes, ~0.8 KB without, so a 4608-latent SAE needs the first step and a 10k one the second.
# Each step is a rebuild, which costs about a second — far less than the report's cheapest figure.
PAYLOAD_BUDGET_BYTES = 4_000_000
_DEGRADATIONS: tuple[tuple[str, dict[str, object]], ...] = (
    ("the envelope bands", {"with_envelope": False}),
    ("the leftover-cluster shapes", {"with_envelope": False, "drop_diverse_medoids": True}),
)

# Decimals kept per stored quantity. ``SHAPE_DECIMALS`` is not a display choice: 2 dp is what the
# captioning prompt showed the LLM, so re-rounding here would silently draw a different series.
SHAPE_DECIMALS = 2
FRACTION_DECIMALS = 4
SCORE_DECIMALS = 3

# List rows kept in the DOM at once; the rest sit behind a "show more" row, so even a 10k-latent
# SAE never lays out more than this many <li>. Substituted into the script as ``PAGE``.
LIST_PAGE_SIZE = 200


# --------------------------------------------------------------------------------------------
# Payload construction
# --------------------------------------------------------------------------------------------


def _text(value: object) -> str:
    """A stored string-column value as a plain ``str`` (``NaN``/``None`` → empty)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def _column(frame: pd.DataFrame, *names: str) -> pd.Series | None:
    """The first present of ``names`` (column names differ in number across the io helpers)."""
    for name in names:
        if name in frame.columns:
            return frame[name]
    return None


def _strings(frame: pd.DataFrame, *names: str) -> list[str]:
    """A string column as a ``list[str]``, or all-empty when no such column exists."""
    column = _column(frame, *names)
    return [""] * len(frame) if column is None else [_text(v) for v in column]


def _numbers(frame: pd.DataFrame, *names: str, dtype: type = np.float64) -> np.ndarray:
    """A numeric column as an array, or zeros when no such column exists."""
    column = _column(frame, *names)
    return np.zeros(len(frame), dtype=dtype) if column is None else np.asarray(column, dtype=dtype)


def _cluster_label(label: str) -> int | str:
    """``"cluster 6"`` → ``6``; anything else (``"diverse"``) stays a literal for JS to echo."""
    parts = label.split()
    if len(parts) == 2 and parts[0] == "cluster" and parts[1].isdigit():
        return int(parts[1])
    return label


def _select_clusters(rows: Sequence[int], fractions: np.ndarray, labels: Sequence[str]) -> tuple[list[int], int]:
    """Apply the per-feature cluster cap; return ``(kept_rows, n_dropped)``.

    Rows arrive rank-ordered (largest first, ``diverse`` last). Sub-``MIN_CLUSTER_FRACTION``
    clusters go first, then the head of the remaining real clusters is capped — but a surviving
    ``diverse`` row is always kept, because "how much of this latent is unexplained" is the one
    number that should never be silently truncated away.
    """
    kept: list[int] = []
    diverse: list[int] = []
    for row in rows:
        if float(fractions[row]) < MIN_CLUSTER_FRACTION:
            continue
        target = diverse if isinstance(_cluster_label(labels[row]), str) else kept
        target.append(row)
    kept = kept[:MAX_CLUSTERS_PER_FEATURE] + diverse
    return kept, len(rows) - len(kept)


def _build_payload(
    properties: pd.DataFrame,
    clusters: pd.DataFrame,
    shapes: Mapping[str, np.ndarray],
    input_max: tuple[pd.DataFrame, np.ndarray] | None,
    *,
    patch_size: int,
    with_envelope: bool,
    drop_diverse_medoids: bool = False,
    max_features: int | None,
    groups: LatentGroups | None = None,
) -> dict:
    """Assemble the blob the browser runs on: positional rows, dictionary-encoded enums, and
    ``0`` as the one absent-value sentinel (never ``null``).

    Schema::

        {patch_size, env, has_input_max, has_freq, n_total, n_frequent, capped, omitted[],
         caps: {max_clusters, min_fraction},
         geo[], scopes[], status[], cstat[], local_scopes[], groups[], freq[],
         features: [[id, geoIdx, scopeIdx, gstatusIdx, cstatIdx, title|0, n_patches,
                     clusters, inputmax|0, n_dropped, freqIdx, groupIdx], ...]}

        cluster  = [label|"diverse", fraction, n_patches, medoid[]|0, caption|0, group|0,
                    spread, lo[]|0, hi[]|0]   # lo/hi omitted when with_envelope=False
        inputmax = [[seed, token_id, best_objective, patch[]], ...]

    Every latent in ``/properties`` gets a row, dead and ``too_few_patches`` ones included (~40 B
    each): searching ``#712`` should find it and say *why* it is empty, not come up blank. Dead and
    rare latents are most of a real SAE, so they are in the payload but out of the *list* until the
    reader widens the frequency filter; the list then still reports how many of them the current
    query matched, which is what keeps the ``#712`` promise under the default filter. The ``freqIdx``
    flag comes from ``frequency_class`` (:mod:`zeitgeist.frequency`) — authoritative, unlike
    ``geometricity_status``, which is empty whenever that stage never ran.

    ``drop_diverse_medoids`` keeps a ``diverse`` cluster's row (its fraction is the "how much of
    this latent is unexplained" number) but drops its shape, which no one reads as a prototype.

    ``groups`` is the checkpoint's Matryoshka/T-SAE latent partition (``None`` for a flat SAE,
    which has none — see ``zeitgeist.features.latent_groups``). ``groups[]`` is that partition's label
    table, built directly from ``LatentGroups.labels`` in group order (not sorted, unlike the
    other dictionary-encoded tables above: group 0 must stay index 1) with the same leading
    ``""`` placeholder at index 0 for "no group". Every feature row's trailing ``groupIdx`` is
    ``0`` (that sentinel) whenever ``groups is None``, exactly like every other enum index here
    when its source column is absent — never a reason to special-case a flat SAE's browser.
    """
    labels = _strings(properties, "geometricity_label")
    scopes = _strings(properties, "scope_label")
    statuses = _strings(properties, "geometricity_status")
    cstatuses = _strings(properties, "caption_status")
    titles = _strings(properties, "caption_title")

    geo_table, geo_index = dictionary_encode(labels)
    scope_table, scope_index = dictionary_encode(scopes)
    status_table, status_index = dictionary_encode(statuses)
    cstat_table, cstat_index = dictionary_encode(cstatuses)

    ids_column = _column(properties, "feature_id")
    feature_ids = np.arange(len(properties)) if ids_column is None else np.asarray(ids_column, dtype=np.int64)
    total_patches_column = _numbers(properties, "geometricity_n_patches", dtype=np.int64)
    patches_by_id = {int(fid): int(n) for fid, n in zip(feature_ids, total_patches_column, strict=True)}

    # Latent-group table: built from LatentGroups.labels directly, in group order -- NOT run
    # through dictionary_encode, whose alphabetical sort would scramble "g0" before "g10" ahead of
    # "g1" et al. Index 0 is still the shared "no group" sentinel, so a flat SAE's every row keeps
    # reading 0 through the exact same code path as an absent geometricity/scope/status/caption.
    group_table = ["", *groups.labels] if groups is not None else []
    group_by_id = (
        {int(fid): int(g) + 1 for fid, g in zip(feature_ids, groups.group_of(feature_ids), strict=True)}
        if groups is not None
        else {}
    )

    # The columns above are positional (one entry per *row* of /properties) while everything the
    # loop below looks up is keyed by ``feature_id``. The two coincide today only because
    # `load_feature_properties` happens to set `feature_id = arange(len(frame))`; keying by id here
    # -- as `patches_by_id` and `live_by_id` already do -- is what makes that a coincidence rather
    # than a load-bearing assumption whose failure would silently mislabel every latent.
    def _by_id(values: list[str]) -> dict[int, str]:
        return {int(fid): value for fid, value in zip(feature_ids, values, strict=True)}

    label_by_id, scope_by_id = _by_id(labels), _by_id(scopes)
    status_by_id, cstat_by_id, title_by_id = _by_id(statuses), _by_id(cstatuses), _by_id(titles)

    # Frequency class drives the default filter (dead/rare hidden, common/dense shown) and the
    # detail-pane chip. A missing column is not "everything is dead": it means build-index never
    # ran, so every latent counts as unclassified and the browser hides the filter rather than
    # offering one that would silently empty the list. Built in FREQUENCY_CLASSES order rather
    # than through dictionary_encode (whose alphabetical sort would scramble dead/rare/common/
    # dense), the same reason group_table above is hand-built instead of encoded.
    freq_column = _column(properties, "frequency_class")
    freq_by_id = (
        {}
        if freq_column is None
        else {int(fid): str(v) for fid, v in zip(feature_ids, np.asarray(freq_column, dtype=object), strict=True)}
    )
    freq_table = ["", *FREQUENCY_CLASSES]
    freq_index = {name: i + 1 for i, name in enumerate(FREQUENCY_CLASSES)}

    # /patch_clusters rows, grouped by feature (already sorted by (feature_id, rank)).
    cluster_ids = _numbers(clusters, "feature_ids", "feature_id", dtype=np.int64)
    cluster_names = _strings(clusters, "cluster")
    fractions = _numbers(clusters, "fraction")
    cluster_patches = _numbers(clusters, "n_patches", dtype=np.int64)
    spread = _numbers(clusters, "spread")
    captions = _strings(clusters, "caption")
    # Renamed from the more obvious `groups` to avoid shadowing this function's `groups` parameter
    # (the checkpoint's LatentGroups) -- this is the LLM's merged-caption grouping of clusters
    # *within* one latent, a completely different axis from which latent a group owns.
    cluster_groups = _strings(clusters, "caption_group")
    medoids = np.asarray(shapes["medoids"], dtype=np.float64)
    envelope_lo = shapes.get("envelope_lo")
    envelope_hi = shapes.get("envelope_hi")
    envelope = bool(with_envelope and envelope_lo is not None and envelope_hi is not None)

    rows_by_feature: dict[int, list[int]] = {}
    for row, fid in enumerate(cluster_ids.tolist()):
        rows_by_feature.setdefault(int(fid), []).append(row)

    # /input_max rows, grouped the same way. A feature may have several seeds; their disagreement
    # is itself signal, so all of them ship and the UI switches between them.
    max_by_feature: dict[int, list[list]] = {}
    if input_max is not None:
        table, patches = input_max
        im_ids = _numbers(table, "feature_ids", "feature_id", dtype=np.int64)
        im_seeds = _numbers(table, "seeds", "seed", dtype=np.int64)
        im_tokens = _numbers(table, "token_ids", "token_id", dtype=np.int64)
        im_objective = _numbers(table, "best_objective")
        for row, fid in enumerate(im_ids.tolist()):
            max_by_feature.setdefault(int(fid), []).append(
                [
                    int(im_seeds[row]),
                    int(im_tokens[row]),
                    round_number(im_objective[row], SCORE_DECIMALS),
                    round_shape(patches[row], SHAPE_DECIMALS),
                ]
            )

    selected = [int(fid) for fid in feature_ids.tolist()]
    capped = max_features is not None and len(selected) > max_features
    if capped:
        # Last-resort mitigation: keeping only the busiest latents costs the "every latent is
        # searchable" property, so it is opt-in and the section says so in prose.
        busiest = sorted(selected, key=lambda fid: (-patches_by_id.get(fid, 0), fid))[:max_features]
        selected = sorted(busiest)

    features: list[list] = []
    n_frequent = 0
    for fid in selected:
        rows = rows_by_feature.get(fid, [])
        kept, dropped = _select_clusters(rows, fractions, cluster_names)
        cluster_rows: list[list] = []
        for row in kept:
            label = _cluster_label(cluster_names[row])
            shape: list | int = (
                0 if (drop_diverse_medoids and isinstance(label, str)) else round_shape(medoids[row], SHAPE_DECIMALS)
            )
            entry: list = [
                label,
                round_number(fractions[row], FRACTION_DECIMALS),
                int(cluster_patches[row]),
                shape,
                captions[row] or 0,
                cluster_groups[row] or 0,
                round_number(spread[row], SCORE_DECIMALS),
            ]
            if envelope:
                entry.append(round_shape(envelope_lo[row], SHAPE_DECIMALS))
                entry.append(round_shape(envelope_hi[row], SHAPE_DECIMALS))
            cluster_rows.append(entry)

        n_patches = patches_by_id.get(fid, 0)
        if n_patches <= 0 and rows:
            n_patches = int(cluster_patches[rows].sum())
        freq_cls = freq_by_id.get(fid, "")
        freq_idx = freq_index.get(freq_cls, 0)
        # No frequency_class column means build-index never ran, so every latent counts as
        # frequent here too -- the same "no data, don't filter" fallback used everywhere else
        # (is_frequent_series, load_frequent_decoder, ...), matching freqSel being hidden in that case.
        n_frequent += 1 if freq_column is None else int(freq_cls in ANALYZED_CLASSES)
        features.append(
            [
                fid,
                geo_index.get(label_by_id[fid], 0),
                scope_index.get(scope_by_id[fid], 0),
                status_index.get(status_by_id[fid], 0),
                cstat_index.get(cstat_by_id[fid], 0),
                title_by_id[fid] or 0,
                max(n_patches, 0),
                cluster_rows,
                max_by_feature.get(fid) or 0,
                dropped,
                freq_idx,
                group_by_id.get(fid, 0),
            ]
        )

    return {
        "patch_size": int(patch_size),
        "env": envelope,
        "has_input_max": bool(max_by_feature),
        "has_freq": freq_column is not None,
        "n_total": int(len(feature_ids)),
        "n_frequent": n_frequent,
        "capped": capped,
        # What the size mitigations took away, so the section can say so in prose rather than
        # quietly showing a thinner chart than the data supports.
        "omitted": (
            ([] if envelope else ["the min-max envelope bands"])
            + (["the shapes of the leftover diverse clusters"] if drop_diverse_medoids else [])
        ),
        "caps": {"max_clusters": MAX_CLUSTERS_PER_FEATURE, "min_fraction": MIN_CLUSTER_FRACTION},
        "geo": geo_table,
        "scopes": scope_table,
        "status": status_table,
        "cstat": cstat_table,
        # A "hop N" scope means the latent is defined by a local neighborhood; anything else
        # ("nonlocal") is global. That distinction drives the local-only filter, the chip emphasis
        # and the honesty note on the input-max comparison, so it is resolved once, here.
        "local_scopes": [i for i, name in enumerate(scope_table) if is_hop_scope(name)],
        "groups": group_table,
        "freq": freq_table,
        "features": features,
    }


# --------------------------------------------------------------------------------------------
# HTML / JSON emission
# --------------------------------------------------------------------------------------------


_NOSCRIPT = (
    "This browser needs JavaScript. Without it, the aggregate geometricity charts and the "
    "per-class latent ID lists in the section above cover the same run."
)


def _browser_html(payload: Mapping[str, object]) -> str:
    """The widget's static skeleton; every region below is filled in by ``_BROWSER_SCRIPT``.

    Server-rendering the shell (rather than creating it in JS) keeps the ARIA structure — the
    listbox, the tablist, the tabpanel, the two live regions — in the document even when scripting
    fails, and keeps the emitted HTML free of any interpolated LLM text.

    The group filter (``#sb-group``) is the one control this function decides the visibility of
    itself, via the boolean HTML ``hidden`` attribute — because ``payload["groups"]`` already says
    whether the checkpoint has any groups before a single line of JS runs. The frequency and
    input-max filters are hidden by the startup script instead (see ``_BROWSER_SCRIPT``), the same
    as before.
    """
    features = payload.get("features") or []
    n_total = int(payload.get("n_total", 0))
    has_groups = bool(payload.get("groups"))
    caps = payload.get("caps") or {}
    max_clusters = caps.get("max_clusters", MAX_CLUSTERS_PER_FEATURE) if isinstance(caps, Mapping) else None
    n_frequent = int(payload.get("n_frequent", len(features)))
    n_other = len(features) - n_frequent
    scope_note = (
        f"Showing the {len(features)} busiest of {n_total} latents (payload cap)."
        if payload.get("capped")
        else f"All {n_total} latents are in the payload, including those the geometricity stage could not cluster."
    )
    # The list defaults to common/dense latents only, so say so here rather than letting the reader
    # wonder why a search for a dead or rare latent comes up empty; the list itself repeats the
    # count in context.
    freq_note = (
        f" The list shows the {n_frequent} common/dense latents that fire often enough to trust a "
        f"per-latent read; the other {n_other} are dead or rare and appear only when the frequency "
        "filter is widened."
        if payload.get("has_freq") and n_other
        else ""
    )
    omitted = payload.get("omitted") or []
    size_note = f" To keep this one-file report small, {' and '.join(omitted)} are not embedded." if omitted else ""
    context = (
        "<p class='context'>Per-latent detail: every activating-patch shape cluster a latent responds to, drawn "
        "from the same 2-decimal medoids the captioning LLM was shown, so the line and the phrase beside it are "
        f"provably about the same numbers. {html.escape(scope_note)}{html.escape(freq_note)} Clusters holding under "
        f"{100 * MIN_CLUSTER_FRACTION:.0f}% of a latent's patches, and any beyond its largest {max_clusters}, are "
        f"omitted and counted in the detail pane.{html.escape(size_note)}</p>"
    )
    return (
        context
        + f"<noscript><p class='note'>{html.escape(_NOSCRIPT)}</p></noscript>"
        + '<div class="sb needs-js" id="sb-root">'
        + '<div class="sb-bar">'
        + '<input type="search" id="sb-q" placeholder="search id, caption, scope…" aria-label="Search latents">'
        + '<select id="sb-geo" aria-label="Filter by geometricity class"></select>'
        + '<select id="sb-scope" aria-label="Filter by locality scope"></select>'
        + '<select id="sb-group" aria-label="Filter by latent group"'
        + ("" if has_groups else " hidden")
        + "></select>"
        + '<select id="sb-sort" aria-label="Sort latents">'
        + '<option value="id">sort: id</option>'
        + '<option value="patches">sort: activating patches</option>'
        + '<option value="share">sort: top-cluster share</option>'
        + "</select>"
        + '<select id="sb-freq" aria-label="Filter by frequency class"></select>'
        + '<label id="sb-imwrap"><input type="checkbox" id="sb-im-only"> has input-max</label>'
        + "</div>"
        + '<div class="sb-body">'
        + '<div class="sb-listwrap">'
        + '<p class="sb-count" id="sb-count" aria-live="polite"></p>'
        + '<ul class="sb-list" id="sb-list" role="listbox" aria-label="Latents" tabindex="-1"></ul>'
        + '<p class="sb-freqnote" id="sb-freqnote" hidden></p>'
        + "</div>"
        + '<div class="sb-detail" id="sb-detail" aria-live="polite">'
        + '<div id="sb-head"></div>'
        + '<div class="sb-badges" id="sb-badges"></div>'
        + '<div class="sb-strip" id="sb-strip"></div>'
        + '<div class="sb-tabs" id="sb-tabs" role="tablist" aria-label="Shape clusters"></div>'
        + '<div class="sb-panel" id="sb-panel" role="tabpanel" tabindex="0"></div>'
        + '<div class="sb-inputmax" id="sb-imblock"></div>'
        + "</div></div></div>"
        + json_script(payload, "shape-data")
    )


# --------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------


def build_shape_browser(
    sae_dir: Path,
    frame: pd.DataFrame,
    *,
    with_envelope: bool = True,
    max_features: int | None = None,
    groups: LatentGroups | None = None,
) -> tuple[str, str, str] | None:
    """Return ``(style, body_html, script)`` for the feature-browser section, or ``None``.

    ``None`` when ``/patch_clusters`` is absent (the geometricity stage never ran), which is what
    lets the report make the section conditional. Reads ``/patch_clusters`` and — when present —
    ``/input_max``, joining both against the ``/properties`` ``frame`` the report already loaded.

    ``with_envelope=False`` drops the per-cluster min/max bands (measured: half the payload);
    ``max_features`` is the last-resort size cap and keeps the latents with the most activating
    patches. Even with both left at their defaults the payload stays inside
    ``PAYLOAD_BUDGET_BYTES``: a build that would exceed it re-runs with the next mitigation in
    order (see :data:`_DEGRADATIONS`) and says in the section prose what it gave up.

    ``groups`` is the checkpoint's Matryoshka/T-SAE latent partition, or ``None`` for a flat SAE
    (which has none); it is threaded straight through to :func:`_build_payload`, which documents
    the payload shape it adds. Left at its default, a flat SAE gets an empty ``groups[]`` table,
    every row's ``groupIdx`` stays the ``0`` sentinel, and the ``#sb-group`` filter renders
    ``hidden`` — the browser is otherwise unaffected.
    """
    if not group_exists(sae_dir, PATCH_CLUSTERS_GROUP):
        return None
    try:
        clusters, shapes, attrs = load_patch_clusters(sae_dir)
    except (FileNotFoundError, KeyError):
        return None
    if not len(clusters) or "medoids" not in shapes:
        return None

    input_max: tuple[pd.DataFrame, np.ndarray] | None = None
    if group_exists(sae_dir, INPUT_MAX_GROUP):
        try:
            table, patches, _ = load_input_max_patches(sae_dir)
            if len(table):
                input_max = (table, patches)
        except (FileNotFoundError, KeyError):
            input_max = None

    options: dict[str, object] = {
        "patch_size": int(attrs.get("patch_size", shapes["medoids"].shape[1])),
        "with_envelope": with_envelope,
        "drop_diverse_medoids": False,
        "max_features": max_features,
        "groups": groups,
    }

    def build(**overrides: object) -> tuple[dict, str]:
        options.update(overrides)
        payload = _build_payload(frame, clusters, shapes, input_max, **options)  # type: ignore[arg-type]
        return payload, _browser_html(payload)

    payload, body = build()
    for what, overrides in _DEGRADATIONS:
        size = len(body.encode("utf-8"))
        if size <= PAYLOAD_BUDGET_BYTES:
            break
        if all(options[key] == value for key, value in overrides.items()):
            continue  # the caller already asked for this one; try the next step, don't stop
        logger.info(
            "Shape browser at %.1f MB exceeds the %.1f MB budget; rebuilding without %s",
            size / 1e6,
            PAYLOAD_BUDGET_BYTES / 1e6,
            what,
        )
        payload, body = build(**overrides)

    size = len(body.encode("utf-8"))
    if size > PAYLOAD_BUDGET_BYTES:
        logger.warning(
            "Shape browser is %.1f MB even after every automatic mitigation; pass max_features to cap it",
            size / 1e6,
        )
    logger.info(
        "Shape browser: %d latent(s), %d cluster row(s), %.2f MB of inline HTML+JSON",
        len(payload["features"]),
        sum(len(feature[7]) for feature in payload["features"]),
        size / 1e6,
    )
    return COMPOSITION_STRIP_CSS + _BROWSER_STYLE, body, COMPOSITION_STRIP_JS + _BROWSER_SCRIPT


# --------------------------------------------------------------------------------------------
# Style / script (``report_assets/shape_browser.{css,js}``, like ``report_html.STYLE`` / ``NAV_SCRIPT``)
# --------------------------------------------------------------------------------------------


def _relative_luminance(color: str) -> float:
    """WCAG relative luminance of a ``#rrggbb`` string."""
    channels = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(a: str, b: str) -> float:
    """WCAG contrast ratio between two ``#rrggbb`` strings (1 = identical, 21 = black on white)."""
    lighter, darker = sorted((_relative_luminance(a), _relative_luminance(b)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def _text_color(color: str, *, background: str = "#ffffff", target: float = 4.5) -> str:
    """``color`` darkened just far enough to clear ``target`` contrast on ``background``.

    The six cluster hexes are picked to read as *lines*; as 12 px label text on the white card four
    of them (the orange at 2.6:1 and the teal at 2.3:1 worst) miss the 4.5:1 WCAG wants. Scaling
    the sRGB channels toward black leaves hue and saturation alone, so the darkened label still
    pairs unmistakably with the line it names — and the stroke, fill and swatch keep the plot's
    exact color, so the two are never *different* colors, only different lightnesses.
    """
    rgb = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    for step in range(101):
        scale = 1 - step / 100
        candidate = "#" + "".join(f"{round(channel * scale):02x}" for channel in rgb)
        if _contrast(candidate, background) >= target:
            return candidate
    return "#000000"


# Chips and lines take their colors from the palettes above, so the browser cannot drift from the
# aggregate figures. ``.sb-t{i}`` is the text twin of ``.sb-c{i}``: it colors a cluster's
# mini-headers (its tab, its facts-list terms) to match the medoid it draws. The ``.sb`` prefix is
# load-bearing — it outranks ``.sb-facts dt``, which would otherwise mute every term. ``.sb-tint{i}``
# is the same color at low alpha, for the share-bar background under the "all clusters" facts list.
_PALETTE_CSS = (
    "".join(
        f".sb-chip.sb-geo-{name} {{ background:{color}; border-color:{color}; color:#fff; }}\n"
        for name, color in GEOMETRICITY_COLORS.items()
    )
    + "".join(
        f".sb-chip.sb-freq-{name} {{ background:{color}; border-color:{color}; color:#fff; }}\n"
        for name, color in FREQUENCY_CLASS_COLORS.items()
    )
    + "".join(
        f".sb-c{i} {{ stroke:{color}; }} .sb-f{i} {{ fill:{color}; }} .sb-sw{i} {{ background:{color}; }}"
        f" .sb .sb-t{i} {{ color:{_text_color(color)}; }} .sb-tint{i} {{ --sb-tint:{color}33; }}\n"
        for i, color in enumerate(CLUSTER_COLORS)
    )
)

_BROWSER_STYLE = load_asset("shape_browser.css") + _PALETTE_CSS

_BROWSER_SCRIPT = fill_template(
    load_asset("shape_browser.js"), page_size=LIST_PAGE_SIZE, shape_chart_js=SHAPE_CHART_JS.strip()
)
