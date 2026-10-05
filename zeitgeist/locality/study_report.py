"""Render one self-contained ``report.html`` summarizing a :mod:`zeitgeist.locality.study` sweep.

``zeitgeist features measure-locality`` answers "is this SAE feature local?" with one fixed
recipe: one perturbation family, a binary fired/not-fired readout, and an exact one-sided
binomial test of "survives more than rho = 0.9 of the perturbations" at alpha = 0.05, run at
each feature's own example count. :mod:`zeitgeist.locality.study` reruns that decision across the space of choices
the recipe hardcodes -- perturbation family, strength, a continuous readout, and
attribution-based receptive fields -- so the (surprisingly low) production number can be
attributed to a cause instead of accepted as-is. The instance-norm correction is no longer
among those choices: it is unconditional in :class:`zeitgeist.locality.perturbation.Perturbation`.

This module turns the resulting ``locality_sweep.h5`` into one browsable document: a headline
table of how "local" each variant calls the feature set, pairwise method agreement, threshold
and strength sensitivity, hop-decay curves, and the marginal-firing evidence tying the low
production number to the SAE's binary gate. Every figure is guarded against degenerate input
(a single variant, all-NaN columns, one feature) since a study can be arbitrarily small.

``build_study_report`` is the entry point; everything else here is private.
"""

from __future__ import annotations

import html
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: never touch a display, safe under CLI/tests
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from sklearn.metrics import cohen_kappa_score

from zeitgeist.locality.methods import DEFAULT_CRITICAL_COUNT, DEFAULT_EXAMPLES_PER_FEATURE, critical_fraction
from zeitgeist.locality.study import (
    ATTRIBUTION_FAMILIES,
    FAMILY_COLORS,
    PERTURBATION_FAMILIES,
    StudyResults,
    core_variants,
    default_variant,
    load_study,
)
from zeitgeist.report_html import (
    CLUSTER_COLORS,
    FigureSink,
    Page,
    apply_plot_theme,
    dataframe_table,
    figures_block,
    fmt_number,
    fmt_percent,
    html_table,
    kv_table,
    title_case,
)

# The survival fraction the binomial test works out to *for a feature tested at the full K*.
# The stage does not gate on a fraction: `binomial_local_decision` tests each feature at its
# own example count, so a feature indexed with fewer hits faces a stricter fraction (and below
# some small n cannot be called local at all -- see that function's docstring).
_PRODUCTION_K, _PRODUCTION_R = DEFAULT_EXAMPLES_PER_FEATURE, DEFAULT_CRITICAL_COUNT
_PRODUCTION_CUTOFF = _PRODUCTION_R / _PRODUCTION_K


def build_study_report(
    study_path: str | Path,
    out_dir: str | Path | None = None,
    extra_sections: Sequence[tuple[str, str, str]] | None = None,
    related: Sequence[tuple[str, str]] | None = None,
) -> Path:
    """Render a locality study HDF5 into a single self-contained ``report.html``.

    Args:
        study_path: path to a ``locality_sweep.h5`` written by :func:`zeitgeist.locality.study.save_study`.
        out_dir: directory to write ``report.html`` and ``supporting/*.pdf`` into; defaults to
            ``study_path``'s own parent directory.
        extra_sections: ``(section_id, title, body_html)`` triples appended after the detail table.
            The study file holds only per-feature numbers, so anything needing the corpus or the
            model itself -- the example-series gallery in :mod:`zeitgeist.locality.examples`, say --
            is rendered by the caller and handed in here.
        related: ``(label, href)`` pairs for sibling reports, linked from the header. A sweep is
            usually rendered as more than one document (the core comparison and the strength grid
            are separate studies), and there is otherwise no way to get from one to the other.

    Returns:
        Path to the written ``report.html``.
    """
    study_path = Path(study_path)
    results = load_study(study_path)
    out_dir = Path(out_dir) if out_dir is not None else study_path.parent
    supporting = out_dir / "supporting"
    sink = FigureSink(supporting)
    apply_plot_theme()
    # No global warning filter here: averaging a legitimately all-NaN group (e.g. attr_frac_within
    # for a perturbation variant) is expected under the data contract, and the way this repo says
    # so is to mask the non-finite entries before reducing -- not to install a process-wide
    # `filterwarnings` from inside a render function, which silences the same warning everywhere
    # else in the interpreter for the rest of its life.

    features = _with_score_column(results.features)
    examples = results.examples
    variant_family = _variant_family_map(features)
    core_names = [v.name for v in core_variants() if v.name in variant_family]
    core_pert_names = [n for n in core_names if variant_family[n] in PERTURBATION_FAMILIES]

    page = Page(title="Locality study report")
    add = page.add

    add(
        "headline",
        "Headline: locality by variant",
        "<p class='context'>Per variant x hop. The <b>continuous columns come first on purpose</b>: "
        "a feature's median survival and median activation ratio are defined for every studied "
        "feature, whereas the binary verdict fires for only a few percent of them, so any statistic "
        "built on the binary sets rests on a handful of features and is correspondingly noisy. Read "
        "the continuous columns to compare variants and the <code>% local</code> columns to see what "
        "a given cutoff would have reported (the feature count behind each percentage is in "
        "parentheses). Attribution families (gradient/attention) need no perturbation, so they have "
        "no survival; their verdict is whether at least rho of the attributed mass already lies "
        "inside +/-hop, and <code>% local (ERF)</code> is the stricter statement that the whole "
        "95% receptive field fits in that window. The recipe the production stage runs is listed "
        "first. Where the study recorded rho/alpha, <code>% untestable</code> states how many of a "
        "row's features had too few indexed firing examples to ever clear the exact binomial test, "
        "regardless of variant -- every <code>% local</code> column rests on that same denominator.</p>"
        + _sample_size_note(features, examples)
        + _headline_table(features, results.spec),
    )

    agreement_body = _agreement_section(features, core_names, core_pert_names, sink)
    add(
        "agreement",
        "Method agreement (hop 0, core variants)",
        agreement_body,
    )

    threshold_fig = figures_block(_threshold_sensitivity_figure(features, core_pert_names, sink))
    add(
        "threshold",
        "Threshold sensitivity",
        threshold_fig
        and "<p class='context'>Number of features called local as a function of the survival-fraction "
        f"cutoff, swept 0-1, at hop 0. The dashed line marks {_PRODUCTION_CUTOFF:.4f} "
        f"({_PRODUCTION_R}/{_PRODUCTION_K}), which is where the binomial test lands for a feature tested "
        f"at the full K = {_PRODUCTION_K} -- it is not a gate the "
        "stage applies: each feature is tested at its own example count, so under-indexed features face a "
        "stricter fraction than this line (see <code>binomial_local_decision</code>'s docstring). This shows "
        "how much of the low production count is the bar rather than the underlying measurement.</p>"
        + threshold_fig,
    )

    strength_body = _strength_sweep_section(features, sink)
    add("strength", "Strength sweep", strength_body)

    hops_fig = figures_block(_hop_decay_figures(features, sink))
    add(
        "hops",
        "Hop / decay curves",
        hops_fig
        and "<p class='context'>How survival (perturbation families) or attributed mass (attribution "
        "families) falls off as the preserved neighborhood grows, plus the distribution of each "
        "attribution feature's effective receptive field and attention/gradient entropy.</p>"
        + hops_fig,
    )

    selection = results.spec.get("example_selection", "corpus")
    marginality_fig = figures_block(_marginality_figures(examples, sink))
    add(
        "marginality",
        "Marginality of the indexed firings",
        marginality_fig
        and "<p class='context'>Which firing examples a run tests is a choice, not a given: the index "
        "stores several times more than the binomial test consumes. Under <code>corpus</code> "
        "selection the examples are the first in corpus order -- an unbiased draw from a firing "
        "distribution dominated by barely-above-threshold firings, where a small perturbation flips "
        "the binary gate even for a genuinely local feature. Under <code>strongest</code> -- the "
        "production stage's default -- they are instead the firings with the highest peak activation "
        "the index holds, so survival is asked of the feature where it fires properly rather than "
        "where it barely fires. A quantile band drawn from uniformly was tried in between, to keep a "
        "spread of strengths, but it could never be narrower than the number of examples the test "
        "consumes and so collapsed back to this. "
        "clean_act is the feature's activation on the clean, unperturbed context; this run used "
        f"<code>{html.escape(str(selection))}</code> selection.</p>"
        + marginality_fig,
    )

    detail_table = _variant_summary_table(features)
    add(
        "detail",
        "Per-variant detail",
        detail_table
        and "<p class='context'>Compact per-variant summary at each variant's smallest studied hop.</p>"
        "<div class='wide'>"
        + detail_table
        + "</div>",
    )

    for section_id, title, body in extra_sections or ():
        add(section_id, title, body)

    header = _header_html(results, features, page.generated, related or ())
    document = page.render(header)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.html"
    report_path.write_text(document, encoding="utf-8")
    return report_path


# --------------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------------


def _with_score_column(features: pd.DataFrame) -> pd.DataFrame:
    """Add ``_score``: one continuous locality score per row regardless of family.

    Perturbation families report ``frac_still_fires``; attribution families have that column
    all-NaN and report ``attr_frac_within`` instead. Folding the two mutually-exclusive
    columns into one lets every figure that wants "the" continuous score use it without a
    per-family branch.
    """
    if features.empty:
        return features
    features = features.copy()
    is_perturbation = features["family"].isin(PERTURBATION_FAMILIES)
    features["_score"] = features["frac_still_fires"].where(is_perturbation, features["attr_frac_within"])
    return features


def _variant_family_map(features: pd.DataFrame) -> dict[str, str]:
    """``{variant name: family}``, from whatever variants are actually present."""
    if features.empty:
        return {}
    return features.drop_duplicates("variant").set_index("variant")["family"].to_dict()


def _variant_style(family: str) -> str:
    """Color by family, fixed across the report (and shared with the example gallery)."""
    return FAMILY_COLORS[family]


_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")


def _variant_order(names: Iterable[object]) -> list[str]:
    """Distinct variant names, the recipe ``measure-locality`` runs today first, then alphabetical.

    The one order every table and legend in the report lists variants in.
    """
    default = default_variant().name
    return sorted({str(name) for name in names}, key=lambda name: (name != default, name))


def _styled_variants(frame: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame, dict[str, str]]]:
    """``(variant, rows, line style)`` per variant in ``frame``, in :func:`_variant_order`.

    Color is fixed per family; the marker cycles within a family, so variants that share a
    family's color stay distinguishable.
    """
    seen: dict[str, int] = {}
    for variant in _variant_order(frame["variant"]):
        group = frame[frame["variant"].astype(str) == variant]
        family = str(group["family"].iloc[0])
        index = seen.get(family, 0)
        seen[family] = index + 1
        yield variant, group, {"color": _variant_style(family), "marker": _MARKERS[index % len(_MARKERS)]}


def _finite(values: pd.Series, statistic: str) -> float:
    """``values``' ``"mean"``/``"median"`` over its finite entries; ``nan`` -- not numpy's
    empty-slice warning -- for a column with none (an attribution column on a perturbation row,
    or a variant whose every feature went unmeasured)."""
    finite = values.astype(float)
    finite = finite[np.isfinite(finite)]
    return float(finite.agg(statistic)) if len(finite) else float("nan")


def _called_local(verdicts: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Boolean "called local" from a stored verdict column (1.0 / 0.0 / ``nan`` = unmeasured).

    An unmeasured feature is not called local -- it has no verdict at all, which is a different
    thing from a "not local" one, so a share of features *called local* counts it in the
    denominator but never in the numerator. Via float rather than ``.fillna(False)``, which
    pandas deprecation-warns on for the object columns a pivot/reindex of verdicts produces
    (and which older studies' bool columns become once a missing row is NaN-filled).
    """
    return verdicts.astype(float).fillna(0.0) > 0


# --------------------------------------------------------------------------------------------
# Header + key findings
# --------------------------------------------------------------------------------------------


def _header_html(
    results: StudyResults, features: pd.DataFrame, generated: str, related: Sequence[tuple[str, str]] = ()
) -> str:
    findings = _key_findings(features)
    findings_html = (
        "".join(f"<li>{html.escape(f)}</li>" for f in findings) if findings else "<li>This study has no rows.</li>"
    )
    spec = results.spec
    identity = {
        "SAE": results.provenance.get("sae_path"),
        "activation block": results.provenance.get("activation_key"),
        "built at": results.provenance.get("built_at"),
        "schema version": results.provenance.get("schema_version"),
        "hops": spec.get("hops"),
        "examples per feature": spec.get("examples_per_feature"),
        "example selection": spec.get("example_selection", "corpus"),
        "n_features (requested)": spec.get("n_features"),
        "ratio_tolerance": spec.get("ratio_tolerance"),
        "rho (required survival rate)": spec.get("rho"),
        "alpha (binomial test level)": spec.get("alpha"),
        "seed": spec.get("seed"),
        "n_variants": len(spec.get("variants", []) or []),
    }
    links = "".join(f" <a href='{html.escape(href)}'>{html.escape(label)}</a>" for label, href in related)
    related_html = f"<p class='sub'>See also:{links}</p>" if links else ""
    how_to_read = (
        "<p>How to read the rest of the report: the headline table gives the raw local-count under both "
        "readouts; method agreement asks whether the different perturbation families and attribution "
        "methods are measuring the same thing; threshold and strength sensitivity separate the "
        "measurement from the specific cutoff/strength the baseline recipe hardcodes; and the hop "
        "curves show how quickly survival or attributed mass falls off as the preserved neighborhood "
        "grows.</p>"
    )
    return (
        "<h1>Locality study report</h1>"
        f"<p class='sub'>generated {generated}</p>"
        f"{related_html}"
        f"<div class='callout'><b>Key findings</b><ul>{findings_html}</ul></div>"
        f"{kv_table(identity)}"
        f"{how_to_read}"
    )


def _key_findings(features: pd.DataFrame) -> list[str]:
    """Headline numbers, computed from the data -- never hardcoded."""
    findings: list[str] = []
    if features.empty:
        return findings

    hop0 = features[features["hop"] == features["hop"].min()]
    default_name = default_variant().name
    default_sub = hop0[hop0["variant"] == default_name]
    if not default_sub.empty:
        pct_fired = 100 * _called_local(default_sub["is_local_fired"]).mean()
        findings.append(
            f"The default recipe ({default_name}) labels {pct_fired:.1f}% of the {len(default_sub)} studied "
            f"features local at hop {int(hop0['hop'].min())} (binary fired readout)."
        )
        findings.append(
            "Chronos-2 instance-normalizes the whole context before patching, so an uncorrected "
            "perturbation shifts the supposedly-preserved patch by roughly 1.03 in normalized units "
            "(on a series with unit variance there); every perturbation in this study corrects for it."
        )
        pct_ratio = 100 * _called_local(default_sub["is_local_ratio"]).mean()
        findings.append(
            f"Under the continuous ratio-kept readout instead of the binary fired gate, the default "
            f"recipe calls {pct_ratio:.1f}% of features local."
        )

    shuffle_sub = hop0[hop0["variant"] == "shuffle"]
    if not default_sub.empty and not shuffle_sub.empty:
        merged = default_sub[["feature_id", "is_local_fired"]].merge(
            shuffle_sub[["feature_id", "is_local_fired"]], on="feature_id", suffixes=("_mod", "_shuf")
        )
        # Agreement is only defined where both gave a verdict -- an unmeasured feature agrees
        # with nothing.
        merged = merged.astype({"is_local_fired_mod": float, "is_local_fired_shuf": float}).dropna()
        if not merged.empty:
            agree = 100 * (merged["is_local_fired_mod"] == merged["is_local_fired_shuf"]).mean()
            findings.append(
                f"shuffle and modulation agree on whether a feature is local for {agree:.1f}% of the "
                f"{len(merged)} features both measured."
            )

    findings.append(
        f"{features['variant'].nunique()} variant(s) studied across hops "
        f"{sorted(int(h) for h in features['hop'].unique())}, covering {features['feature_id'].nunique()} "
        "distinct feature(s)."
    )
    return findings


# --------------------------------------------------------------------------------------------
# Headline table
# --------------------------------------------------------------------------------------------


def _per_feature_max(features: pd.DataFrame, column: str) -> pd.Series:
    """One value per feature: the max of ``column`` across every row it appears in.

    ``features`` holds one row per (variant, hop, feature), so a per-feature claim about
    ``column`` must be grouped first -- summarizing the column directly would weight a feature by
    how many variants/hops happened to cover it.
    """
    return features.groupby("feature_id")[column].max()


def _sample_size_note(features: pd.DataFrame, examples: pd.DataFrame) -> str:
    """State the study's own power up front, so no reader has to infer it from a table."""
    if features.empty:
        return ""
    n_features = int(features["feature_id"].nunique())
    per_feature = _per_feature_max(features, "n_examples")
    median_examples = int(per_feature.median()) if per_feature.notna().any() else 0
    underpowered = int((per_feature < median_examples).sum())
    parts = [
        f"<b>{n_features}</b> features",
        f"median <b>{median_examples}</b> indexed firing examples each",
    ]
    if underpowered:
        parts.append(f"{underpowered} feature(s) below that, so their binomial test runs at a smaller n")
    if not examples.empty:
        parts.append(f"<b>{len(examples):,}</b> stored per-example rows")
    return "<p class='note'>Sample size: " + "; ".join(parts) + ".</p>"


def _untestable_feature_ids(features: pd.DataFrame, spec: Mapping[str, object] | None) -> set[int] | None:
    """Feature ids whose own indexed-example count could never have cleared the exact binomial
    test at this study's rho/alpha -- the strict notion :func:`_sample_size_note`'s ``underpowered``
    ("below the median n") is not.

    ``None`` when the study's rho/alpha, or its per-feature example counts, are not on file, so
    the caller omits the column rather than guessing.
    """
    if not spec or features.empty or "n_examples" not in features.columns:
        return None
    rho, alpha = spec.get("rho"), spec.get("alpha")
    if rho is None or alpha is None:
        return None
    per_feature = _per_feature_max(features, "n_examples")
    if per_feature.empty:
        return None
    fractions = critical_fraction(per_feature.to_numpy(dtype=np.int64), rho=float(rho), alpha=float(alpha))
    return {int(fid) for fid, frac in zip(per_feature.index, fractions, strict=True) if frac > 1}


def _headline_table(features: pd.DataFrame, spec: Mapping[str, object] | None = None) -> str:
    if features.empty:
        return "<p class='note'>No rows in this study.</p>"
    untestable_ids = _untestable_feature_ids(features, spec)
    variants = _variant_order(features["variant"])

    def _median(sub: pd.DataFrame, column: str) -> str:
        if column not in sub.columns:
            return "--"
        return fmt_number(_finite(sub[column], "median"), ".3f", missing="--")

    def _percent(sub: pd.DataFrame, column: str) -> str:
        """Share of this cell's features called local, over every feature in the cell.

        A missing (unmeasured) verdict is not a skipped feature: it is a feature this variant did
        not call local, and the "n features" column beside it counts the whole cell either way
        (:func:`_called_local`). A NaN-skipping mean here would quietly use a smaller
        denominator than the column next to it.
        """
        if column not in sub.columns or sub.empty:
            return "--"
        called = _called_local(sub[column])
        return f"{fmt_percent(called.mean(), missing='--')} ({int(called.sum())})"

    def _untestable(sub: pd.DataFrame) -> str:
        n = int(sub["feature_id"].isin(untestable_ids).sum())
        return f"{fmt_percent(n / len(sub) if len(sub) else float('nan'), missing='--')} ({n})"

    rows = []
    for variant in variants:
        sub_variant = features[features["variant"] == variant]
        family = str(sub_variant["family"].iloc[0])
        attribution = family in ATTRIBUTION_FAMILIES
        for hop in sorted(sub_variant["hop"].unique()):
            sub = sub_variant[sub_variant["hop"] == hop]
            if attribution:
                within_str = fmt_number(_finite(sub["attr_frac_within"], "mean"), ".3f", missing="--")
                row = [
                    variant,
                    family,
                    int(hop),
                    len(sub),
                    "--",
                    "--",
                    within_str,
                    _percent(sub, "is_local_fired"),
                    "--",
                    _percent(sub, "is_local_erf"),
                ]
            else:
                row = [
                    variant,
                    family,
                    int(hop),
                    len(sub),
                    _median(sub, "frac_still_fires"),
                    _median(sub, "median_act_ratio"),
                    "--",
                    _percent(sub, "is_local_fired"),
                    _percent(sub, "is_local_ratio"),
                    "--",
                ]
            if untestable_ids is not None:
                row.append(_untestable(sub))
            rows.append(row)

    headers = [
        "variant",
        "family",
        "hop",
        "n features",
        "median survival",
        "median act ratio",
        "mean attr mass in window",
        "% local (fired)",
        "% local (ratio kept)",
        "% local (ERF)",
    ]
    if untestable_ids is not None:
        headers.append("% untestable")
    table = html_table(rows, headers=headers)
    return f"<div class='wide'>{table}</div>"


# --------------------------------------------------------------------------------------------
# Method agreement
# --------------------------------------------------------------------------------------------


def _agreement_section(
    features: pd.DataFrame, core_names: list[str], core_pert_names: list[str], sink: FigureSink
) -> str:
    if not core_names:
        return ""
    hop0 = features[(features["hop"] == features["hop"].min()) & (features["variant"].isin(core_names))]
    if hop0.empty:
        return ""

    # 1.0 / 0.0 per (feature, variant), NaN where the variant gave no verdict (no row, or an
    # unmeasured one). Kappa compares only verdicts both variants gave; the local *sets* (Jaccard,
    # the vote counts) treat unmeasured as "not called local" -- see _called_local.
    verdicts = (
        hop0.assign(is_local_fired=hop0["is_local_fired"].astype(float))
        .pivot_table(index="feature_id", columns="variant", values="is_local_fired", aggfunc="first", dropna=False)
        .reindex(columns=core_names)
    )
    wide_bool = _called_local(verdicts)
    n_local = {name: int(wide_bool[name].sum()) for name in wide_bool.columns}
    n_features = len(wide_bool)

    # The continuous comparison goes first: it uses every feature, whereas the binary
    # heatmaps below compare sets that may hold only a few features each.
    wide_score = hop0.pivot_table(index="feature_id", columns="variant", values="_score", aggfunc="first")
    wide_score = wide_score.reindex(columns=core_names)
    spearman = _spearman_matrix(wide_score)
    spearman_fig = _heatmap_figure(
        spearman,
        title="Spearman Correlation of Continuous Locality Scores",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        sink=sink,
        stem="agreement_spearman",
        caption=(
            f"Primary agreement measure. Rank correlation between each pair of variants' continuous "
            f"scores (frac_still_fires for perturbation families, attr_frac_within for attribution "
            f"ones), over all {n_features} studied features."
        ),
    )
    figs = spearman_fig or ""

    smallest = min(n_local.values()) if n_local else 0
    caveat = (
        f" Local-set sizes: {', '.join(f'{name} {count}' for name, count in sorted(n_local.items()))} of {n_features}."
    )
    if smallest < 20:
        caveat += (
            " Pairs involving one of the smaller sets are estimated from very few features -- read"
            " them as indicative, and prefer the Spearman panel above."
        )
    jaccard = _jaccard_matrix(wide_bool)
    kappa = _kappa_matrix(verdicts)
    jaccard_fig = _heatmap_figure(
        jaccard,
        title="Jaccard Index of Local-Sets (is_local_fired)",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        sink=sink,
        stem="agreement_jaccard",
        caption="Overlap of each pair of variants' local feature sets, |A n B| / |A u B|." + caveat,
    )
    kappa_fig = _heatmap_figure(
        kappa,
        title="Cohen's Kappa of Local-Sets (is_local_fired)",
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        sink=sink,
        stem="agreement_kappa",
        caption="Chance-corrected agreement between each pair of variants' binary local/not-local calls, "
        "over the features both gave a verdict for." + caveat,
    )
    figs += (jaccard_fig or "") + (kappa_fig or "")

    vote_table = _vote_counts_table(wide_bool, core_pert_names, core_names)
    vote_html = (
        "<p class='context'>How many methods call each feature local. The first count covers the "
        "perturbation families only; the second adds the attribution methods, whose verdict is that "
        "at least rho of the attributed mass already lies inside the preserved window. A row at 0 "
        "that holds nearly every feature is the sign that the binary agreement statistics above are "
        "resting on a small union of features.</p>" + vote_table
        if vote_table
        else ""
    )
    if not figs and not vote_html:
        return ""
    return figures_block(figs) + vote_html


def _jaccard_matrix(wide_bool: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Jaccard index ``|A n B| / |A u B|`` of a boolean frame's columns, as one matrix product.

    NaN where both sets are empty (the union is 0); the diagonal is 1 by definition.
    """
    members = wide_bool.to_numpy(dtype=np.int64)
    intersection = members.T @ members
    sizes = np.diag(intersection)
    union = sizes[:, None] + sizes[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        jaccard = np.where(union > 0, intersection / np.maximum(union, 1), np.nan)
    np.fill_diagonal(jaccard, 1.0)
    return pd.DataFrame(jaccard, index=wide_bool.columns, columns=wide_bool.columns)


def _kappa_matrix(verdicts: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Cohen's kappa of a verdict frame's columns (1.0 / 0.0 / NaN), over rows both columns measured.

    NaN for a pair with no common verdict, or where both raters are constant and agree --
    chance agreement is then 1 and kappa is undefined (sklearn would return NaN with a warning).
    """
    cols = list(verdicts.columns)
    out = pd.DataFrame(np.nan, index=cols, columns=cols)
    for i, a in enumerate(cols):
        for b in cols[i:]:
            pair = verdicts[[a, b]].dropna().to_numpy(dtype=float) > 0
            values = set(np.unique(pair[:, 0])) | set(np.unique(pair[:, 1]))
            kappa = cohen_kappa_score(pair[:, 0], pair[:, 1]) if len(values) > 1 else float("nan")
            out.loc[a, b] = out.loc[b, a] = kappa
    return out


def _spearman_matrix(wide: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Spearman rho over pairwise-complete rows, NaN where fewer than 2 or a constant column.

    The diagonal is 1 for every column holding any value (a column correlates perfectly with
    itself even where pandas, finding it constant or singular, would report NaN).
    """
    out = wide.corr("spearman", min_periods=2)
    diagonal = np.where(wide.notna().any().to_numpy(), 1.0, np.nan)
    values = out.to_numpy(copy=True)
    np.fill_diagonal(values, diagonal)
    return pd.DataFrame(values, index=out.index, columns=out.columns)


def _vote_counts_table(wide_bool: pd.DataFrame, core_pert_names: list[str], core_names: list[str]) -> str:
    """Vote histogram over the perturbation families, and again including the attribution ones.

    ``wide_bool`` is the boolean "called local" frame (:func:`_called_local`), so an unmeasured
    verdict casts no vote.

    The two columns are shown side by side because they answer different questions: the
    perturbation-only vote asks whether the four ways of destroying context agree, while the
    all-methods vote asks whether the perturbation-free attribution measures corroborate them.
    """
    pert_cols = [c for c in core_pert_names if c in wide_bool.columns]
    all_cols = [c for c in core_names if c in wide_bool.columns]
    if not pert_cols:
        return ""

    def _hist(cols: list[str], width: int) -> pd.Series:
        votes = wide_bool[cols].sum(axis=1)
        return votes.value_counts().reindex(range(width + 1), fill_value=0).sort_index()

    width = max(len(pert_cols), len(all_cols))
    pert_hist = _hist(pert_cols, width)
    rows: list[list[object]] = []
    if len(all_cols) > len(pert_cols):
        all_hist = _hist(all_cols, width)
        for k in range(width + 1):
            pert_cell = int(pert_hist[k]) if k <= len(pert_cols) else "--"
            rows.append([k, pert_cell, int(all_hist[k])])
        headers = [
            "# methods calling it local",
            f"# features ({len(pert_cols)} perturbation methods)",
            f"# features (all {len(all_cols)} methods)",
        ]
    else:
        rows = [[k, int(pert_hist[k])] for k in range(len(pert_cols) + 1)]
        headers = ["# methods calling it local", "# features"]
    return html_table(rows, headers=headers)


def _heatmap_figure(
    matrix: pd.DataFrame, *, title: str, cmap: str, vmin: float, vmax: float, sink: FigureSink, stem: str, caption: str
) -> str | None:
    """An annotated heatmap of a small square frame; ``None`` if there's nothing to compare."""
    if matrix.shape[0] < 2 or matrix.shape[1] < 2:
        return None
    fig, ax = plt.subplots(figsize=(0.7 * matrix.shape[1] + 2.6, 0.6 * matrix.shape[0] + 2.2))
    values = matrix.to_numpy(dtype=float)
    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            text = "-" if not np.isfinite(value) else f"{value:.2f}"
            txt = ax.text(j, i, text, ha="center", va="center", fontsize=8, color="white")
            txt.set_path_effects([patheffects.withStroke(linewidth=2, foreground="black")])
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    # A cell-per-pair image with a text label on every cell: the vector form is an order of
    # magnitude larger than the PNG and looks identical at any zoom a reader will use.
    return sink.embed(fig, stem, caption=caption, raster=True)


# --------------------------------------------------------------------------------------------
# Threshold sensitivity
# --------------------------------------------------------------------------------------------


def _threshold_sensitivity_figure(features: pd.DataFrame, core_pert_names: list[str], sink: FigureSink) -> str:
    if features.empty or not core_pert_names:
        return ""
    hop = features["hop"].min()
    hop0 = features[(features["hop"] == hop) & (features["variant"].isin(core_pert_names))]
    if hop0.empty:
        return ""

    cutoffs = np.linspace(0.0, 1.0, 101)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plotted = False
    for variant, sub, style in _styled_variants(hop0):
        values = sub["frac_still_fires"].dropna().to_numpy()
        if len(values) == 0:
            continue
        counts = [int((values >= c).sum()) for c in cutoffs]
        ax.plot(cutoffs, counts, label=variant, markevery=10, **style)
        plotted = True
    if not plotted:
        plt.close(fig)
        return ""
    ax.axvline(
        _PRODUCTION_CUTOFF,
        color="black",
        linestyle=":",
        linewidth=1.3,
        label=rf"binomial bar at $n={_PRODUCTION_K}$ (${_PRODUCTION_R}/{_PRODUCTION_K}$)",
    )
    ax.set_xlabel("Survival-Fraction Cutoff")
    ax.set_ylabel(title_case(f"# features called local (hop {int(hop)})"))
    ax.set_title("Threshold Sensitivity")
    ax.legend(fontsize=7, ncol=2, framealpha=0.85)
    fig.tight_layout()
    return sink.embed(
        fig,
        "threshold_sensitivity",
        caption="Feature count vs a simple survival-fraction cutoff (not the binomial test used elsewhere).",
    )


# --------------------------------------------------------------------------------------------
# Strength sweep
# --------------------------------------------------------------------------------------------


def _strength_sweep_section(features: pd.DataFrame, sink: FigureSink) -> str:
    if features.empty:
        return ""
    hop = features["hop"].min()
    hop0 = features[features["hop"] == hop]
    figs = ""
    if hop0["amplitude_frac"].dropna().nunique() > 1:
        figs += _strength_figures(hop0, "amplitude_frac", "amplitude_frac (Perturbation Strength)", sink)
    if hop0["temperature"].dropna().nunique() > 1:
        figs += _strength_figures(
            hop0, "temperature", "Temperature (Steepness of the Distance Ramp, Not Strength)", sink
        )
    if not figs:
        return ""
    return (
        "<p class='context'><code>amplitude_frac</code> is the actual perturbation strength: a "
        "dimensionless relative swing on the multiplicative channel, scaled by the series' own standard "
        "deviation on the additive channel. <code>temperature</code> only steepens the spatial ramp "
        "away from the preserved patch -- it changes how close to the patch full strength is reached, "
        "not how strong the perturbation ultimately gets.</p>" + figures_block(figs)
    )


def _strength_figures(hop0: pd.DataFrame, knob: str, xlabel: str, sink: FigureSink) -> str:
    sub = hop0.dropna(subset=[knob])
    if sub.empty:
        return ""
    # Share called local over every studied feature (unmeasured counts as not called), in percent.
    pct_local = sub.assign(_pct_local=100 * _called_local(sub["is_local_fired"]).astype(float))
    return _strength_figure(
        pct_local,
        knob,
        "_pct_local",
        "mean",
        xlabel=xlabel,
        ylabel="% Local (Fired)",
        title=rf"Percent Local vs. {title_case(str(knob))}",
        sink=sink,
        stem=f"strength_{knob}_pct_local",
        caption=f"Share of studied features the binomial test calls local (fired readout) at each {knob}, per "
        "family. A perturbation that changes nothing would call every feature local (100%); one that "
        "silences every firing, none (0%).",
    ) + _strength_figure(
        sub,
        knob,
        "median_act_ratio",
        "median",
        xlabel=xlabel,
        ylabel="Median act_ratio (Post/Pre Perturbation)",
        title=f"Median Activation Ratio vs. {title_case(str(knob))}",
        sink=sink,
        stem=f"strength_{knob}_act_ratio",
        caption=f"Median over features of each feature's median perturbed/clean activation ratio, at each {knob}, "
        "per family. 1 means the perturbation left the activation unchanged; 0 means it silenced the latent.",
    )


def _strength_figure(
    frame: pd.DataFrame,
    knob: str,
    column: str,
    reduce: str,
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    sink: FigureSink,
    stem: str,
    caption: str,
) -> str:
    """One line per family: ``column`` reduced by ``reduce`` (a pandas aggregation name) at each ``knob`` value."""
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    plotted = False
    for family, group in frame.groupby("family"):
        agg = group.groupby(knob)[column].agg(reduce).sort_index().dropna()
        if agg.empty:
            continue
        ax.plot(
            agg.index.to_numpy(dtype=float), agg.to_numpy(), marker="o", color=_variant_style(str(family)), label=family
        )
        plotted = True
    if not plotted:
        plt.close(fig)
        return ""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2, framealpha=0.85)
    fig.tight_layout()
    return sink.embed(fig, stem, caption=caption)


# --------------------------------------------------------------------------------------------
# Hop / decay curves
# --------------------------------------------------------------------------------------------


def _hop_decay_figures(features: pd.DataFrame, sink: FigureSink) -> str:
    if features.empty:
        return ""
    parts: list[str] = []
    pert = features[features["family"].isin(PERTURBATION_FAMILIES)]
    for column, ylabel, stem in (
        ("frac_still_fires", "Mean Fraction Still Firing", "hop_decay_fired"),
        ("frac_activation_kept", "Mean Fraction of Activation Kept", "hop_decay_ratio"),
    ):
        fig_html = _line_by_variant(pert, column, ylabel, title_case(f"{ylabel} vs hop"), sink, stem)
        if fig_html:
            parts.append(fig_html)

    attr = features[features["family"].isin(ATTRIBUTION_FAMILIES)]
    fig_html = _line_by_variant(
        attr,
        "attr_frac_within",
        "Mean attr_frac_within",
        r"Attribution Mass Within $\pm$hop Patches vs. Hop",
        sink,
        "hop_decay_attr_within",
    )
    if fig_html:
        parts.append(fig_html)

    if not attr.empty:
        snapshot = attr[attr["hop"] == attr["hop"].min()]
        for column, xlabel, stem in (
            ("attr_erf_radius", "Effective Receptive Field Radius (Patches)", "attr_erf_radius_hist"),
            ("attr_entropy", "Normalized Attribution Entropy (0 = One Patch, 1 = Uniform)", "attr_entropy_hist"),
        ):
            fig_html = _histogram(snapshot[column], xlabel, sink, stem)
            if fig_html:
                parts.append(fig_html)
    return "".join(parts)


def _line_by_variant(frame: pd.DataFrame, column: str, ylabel: str, title: str, sink: FigureSink, stem: str) -> str:
    if frame.empty or column not in frame:
        return ""
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    plotted = False
    for variant, group, style in _styled_variants(frame):
        agg = group.groupby("hop")[column].mean().dropna()
        if agg.empty:
            continue
        ax.plot(agg.index.to_numpy(dtype=int), agg.to_numpy(), label=variant, **style)
        plotted = True
    if not plotted:
        plt.close(fig)
        return ""
    ax.set_xlabel("Hop (Preserved-Neighborhood Radius, Patches)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2, framealpha=0.85)
    fig.tight_layout()
    return sink.embed(fig, stem, caption=title)


def _histogram(values: pd.Series, xlabel: str, sink: FigureSink, stem: str) -> str:
    vals = values.dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return ""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(vals, bins=min(30, max(5, len(vals))), color=CLUSTER_COLORS[0])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    fig.tight_layout()
    # The title used to be `xlabel` mechanically re-derived (first letter upper-cased) -- the same
    # idea stated three times over (xlabel, title, caption below). Dropped rather than Title Cased.
    return sink.embed(fig, stem, caption=f"Distribution of {xlabel.lower()}.")


# --------------------------------------------------------------------------------------------
# Marginality
# --------------------------------------------------------------------------------------------


def _marginality_figures(examples: pd.DataFrame, sink: FigureSink) -> str:
    if examples.empty:
        return ""
    parts: list[str] = []

    # clean_act is shared across variants (the clean pass runs once), so histogram just one
    # variant's rows to avoid counting the same underlying examples several times over.
    default_name = default_variant().name
    base_variant = default_name if default_name in set(examples["variant"]) else examples["variant"].iloc[0]
    base = examples[examples["variant"] == base_variant]
    fig_html = _histogram(base["clean_act"], "Clean Activation (Indexed Firing Examples)", sink, "clean_act_hist")
    if fig_html:
        parts.append(fig_html)

    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    plotted = False
    for variant, group, style in _styled_variants(examples):
        valid = group.dropna(subset=["clean_act", "fired"])
        if len(valid) < 3:
            continue
        n_bins = min(10, valid["clean_act"].nunique())
        try:
            bins = pd.qcut(valid["clean_act"], q=n_bins, duplicates="drop")
        except ValueError:
            continue
        survival = valid.groupby(bins, observed=True)["fired"].mean()
        if survival.empty:
            continue
        ax.plot(np.arange(len(survival)), 100 * survival.to_numpy(), label=variant, **style)
        plotted = True
    if plotted:
        # Examples are only ever stored at the sweep's smallest hop (see
        # study._run_perturbation_variant), which need not be 0 -- e.g. --hops 1 --hops 2.
        stored_hop = int(examples["hop"].iloc[0])
        ax.set_xlabel(r"Clean-Activation Decile (Low $\to$ High)")
        ax.set_ylabel("Percent Survived Perturbation (Still Fired)")
        ax.set_title(f"Marginality vs. Survival (Hop {stored_hop})")
        ax.legend(fontsize=7, ncol=2, framealpha=0.85)
        fig.tight_layout()
        parts.append(
            sink.embed(
                fig,
                "marginality_survival",
                caption="Survival rate by decile of how strongly the feature fired on the clean context.",
            )
        )
    else:
        plt.close(fig)
    return "".join(parts)


# --------------------------------------------------------------------------------------------
# Per-variant detail table
# --------------------------------------------------------------------------------------------


def _variant_summary_table(features: pd.DataFrame) -> str:
    if features.empty:
        return ""
    rows = []
    for variant in _variant_order(features["variant"]):
        group = features[features["variant"].astype(str) == variant]
        family = str(group["family"].iloc[0])
        hop0 = group[group["hop"] == group["hop"].min()]
        rows.append(
            {
                "variant": variant,
                "family": family,
                "min hop": int(group["hop"].min()),
                "n features": group["feature_id"].nunique(),
                # Over every feature in the row, like the headline table's "% local" columns.
                "% local (fired)": 100 * _called_local(hop0["is_local_fired"]).mean(),
                "% local (ratio)": 100 * _called_local(hop0["is_local_ratio"]).mean(),
                "mean attr_frac_within": _finite(hop0["attr_frac_within"], "mean"),
                "median act_ratio": _finite(hop0["median_act_ratio"], "median"),
            }
        )
    return dataframe_table(pd.DataFrame(rows), max_rows=50)
