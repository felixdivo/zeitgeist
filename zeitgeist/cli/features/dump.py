#!/usr/bin/env python3

"""Print one group of a SAE's ``feature_analysis.h5`` as CSV or JSON, on stdout.

``feature_analysis.h5`` is the single source of truth for everything the ``features analyze``
pipeline derives, which makes every number greppable only through HDF5. This command is the
grep-able view: it opens nothing of its own and computes nothing, it just calls the same
``zeitgeist.io`` reader the report calls and writes the result to stdout (or ``--output``), so
the report does not have to mirror those tables into ``report/supporting/`` to make them
readable. Nothing is written back into the pipeline's artifacts.

Group names are the HDF5 group names, plus ``provenance``/``timings`` (root attrs and
``/timings``) and ``captions`` (the per-feature ``exploration/feature_captions/*/caption.json``
records, which live outside the HDF5 file, consolidated into one object).

Examples:
    uv run zeitgeist features dump properties --sae-path <SAE> | head
    uv run zeitgeist features dump gift_eval --sae-path <SAE> --output /tmp/gift_eval.csv
    uv run zeitgeist features dump provenance --sae-path <SAE>
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import click
import pandas as pd

from zeitgeist.cli._common import configure_logging, run_command, sae_path_option
from zeitgeist.io import (
    load_feature_properties,
    load_gift_eval_results,
    load_input_max_patches,
    load_locality_scores,
    load_patch_clusters,
    load_positional_profiles,
    read_group_attrs,
    read_root_provenance,
    read_timings,
)


def _properties(sae_path: Path) -> pd.DataFrame:
    return load_feature_properties(sae_path)


def _locality(sae_path: Path) -> pd.DataFrame:
    feature_ids, scope, scores, scope_labels = load_locality_scores(sae_path)
    columns: dict[str, object] = {"feature_id": feature_ids, "scope": scope}
    if scope_labels:
        columns["scope_label"] = [scope_labels[s] if 0 <= s < len(scope_labels) else "" for s in scope.tolist()]
    hop_names = scope_labels[: scores.shape[1]] if scope_labels else [f"hop {i}" for i in range(scores.shape[1])]
    for i, name in enumerate(hop_names):
        columns[str(name).replace(" ", "_")] = scores[:, i]
    return pd.DataFrame(columns)


def _patch_clusters(sae_path: Path) -> pd.DataFrame:
    """The per-cluster table with the 2-D medoid shape flattened into ``medoid_<i>`` columns."""
    table, shapes, _ = load_patch_clusters(sae_path)
    medoids = shapes.get("medoids")
    if medoids is None:
        return table
    medoid_cols = pd.DataFrame({f"medoid_{i}": medoids[:, i] for i in range(medoids.shape[1])}, index=table.index)
    return pd.concat([table, medoid_cols], axis=1)


def _gift_eval(sae_path: Path) -> pd.DataFrame:
    return load_gift_eval_results(sae_path)[0]


def _gift_eval_aggregate(sae_path: Path) -> dict:
    """The aggregate summary next to the stage's warnings, which live in the group's attrs."""
    _, aggregate = load_gift_eval_results(sae_path)
    raw_warnings = read_group_attrs(sae_path, "gift_eval").get("warnings_json")
    try:
        warnings = json.loads(raw_warnings) if raw_warnings else []
    except (TypeError, json.JSONDecodeError):
        warnings = []
    return {"aggregate": aggregate, "warnings": warnings}


def _positional(sae_path: Path) -> pd.DataFrame:
    feature_ids, profiles, _ = load_positional_profiles(sae_path)
    return pd.DataFrame({"feature_id": feature_ids, **{f"bin_{i}": profiles[:, i] for i in range(profiles.shape[1])}})


def _input_max(sae_path: Path) -> pd.DataFrame:
    table, patches, _ = load_input_max_patches(sae_path)
    patch_cols = pd.DataFrame({f"patch_{i}": patches[:, i] for i in range(patches.shape[1])}, index=table.index)
    return pd.concat([table, patch_cols], axis=1)


def _captions(sae_path: Path) -> dict:
    """Every ``exploration/feature_captions/feature_*/caption.json``, keyed by feature ID.

    The only group that does not come out of the HDF5 file: captioning keeps its full records
    (prompt, clusters, usage) per feature on disk, where they double as its resume cache.
    """
    captions_dir = sae_path / "exploration" / "feature_captions"
    consolidated: dict[str, dict] = {}
    for path in sorted(captions_dir.glob("feature_*/caption.json")):
        consolidated[path.parent.name.removeprefix("feature_")] = json.loads(path.read_text())
    return consolidated


# Every group the analysis file can hold, mapped to the reader that returns it: a DataFrame
# (dumpable as CSV or JSON) or a plain mapping (JSON only). Ordered as the pipeline derives them.
_GROUPS: dict[str, Callable[[Path], pd.DataFrame | dict]] = {
    "properties": _properties,
    "locality": _locality,
    "patch_clusters": _patch_clusters,
    "captions": _captions,
    "gift_eval": _gift_eval,
    "gift_eval_aggregate": _gift_eval_aggregate,
    "positional": _positional,
    "input_max": _input_max,
    "provenance": read_root_provenance,
    "timings": read_timings,
}


def _render(data: pd.DataFrame | dict, fmt: str | None) -> str:
    """Serialize a group. ``fmt=None`` picks CSV for a table and JSON for a mapping."""
    if not isinstance(data, pd.DataFrame):
        if fmt == "csv":
            raise SystemExit("This group is a mapping, not a table — use --format json (the default for it).")
        return json.dumps(data, indent=2, default=str) + "\n"
    if fmt == "json":
        return json.dumps(json.loads(data.to_json(orient="records")), indent=2, default=str) + "\n"
    return data.to_csv(index=False)


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help=__doc__,
)
@click.argument("group", type=click.Choice(sorted(_GROUPS)))
@sae_path_option()
@click.option(
    "--format",
    "fmt",
    type=click.Choice(("csv", "json")),
    default=None,
    help="Output format. Defaults to CSV for the tabular groups and JSON for the mapping ones.",
)
@click.option("--output", type=click.Path(path_type=Path), default=None, help="Write here instead of stdout.")
def command(group: str, sae_path: Path, fmt: str | None, output: Path | None) -> None:
    configure_logging()
    try:
        data = _GROUPS[group](sae_path)
    except FileNotFoundError as exc:
        # An optional stage that never ran, or the wrong --sae-path: say so on one line rather
        # than spilling a traceback into whatever the caller piped this into.
        raise SystemExit(str(exc)) from exc
    text = _render(data, fmt)
    if output is None:
        sys.stdout.write(text)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text)


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist features dump")


if __name__ == "__main__":
    main()
