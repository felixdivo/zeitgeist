"""Build a dated, real-load Christmas forecasting example from GIFT-Eval electricity/H.

Each 48-hour forecast is issued at 23:00 on December 23. Its final 24 hours
cover Christmas Day, which has not yet appeared in the input. The previous-week
reference is used only for comparisons and training the SAE feature direction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import datasets
import numpy as np
import pandas as pd


def _index(start: pd.Timestamp, date: str) -> int:
    hours = (pd.Timestamp(date) - start).total_seconds() / 3600
    if hours != int(hours):
        raise ValueError("Expected hourly timestamps")
    return int(hours)


def build(data_dir: Path, *, context_length: int = 512, horizon: int = 48) -> dict:
    if horizon != 48:
        raise ValueError("Expected December 24-25 two-day forecast")
    data = datasets.load_from_disk(str(data_dir)).with_format("numpy")
    rows: list[dict] = []
    for entry in data:
        target = np.asarray(entry["target"], dtype=np.float32).reshape(-1)
        start = pd.Timestamp(str(entry["start"]))
        if entry["freq"].lower() not in {"h", "1h"}:
            raise ValueError("Expected hourly electricity series")
        for year in range(2011, 2015):
            christmas_cutoff = _index(start, f"{year}-12-23 23:00:00")
            reference_cutoff = _index(start, f"{year}-12-16 23:00:00")
            if christmas_cutoff + horizon >= len(target) or reference_cutoff - context_length + 1 < 0:
                continue
            context = target[christmas_cutoff - context_length + 1 : christmas_cutoff + 1]
            future = target[christmas_cutoff + 1 : christmas_cutoff + horizon + 1]
            reference = target[reference_cutoff + 1 : reference_cutoff + horizon + 1]
            # Training only: identify features active after December 25 versus
            # December 18 (the same weekday one week earlier).
            post_event_end = christmas_cutoff + horizon
            post_reference_end = reference_cutoff + horizon
            post_event = target[post_event_end - context_length + 1 : post_event_end + 1]
            post_reference = target[post_reference_end - context_length + 1 : post_reference_end + 1]
            chunks = (context, future, reference, post_event, post_reference)
            if any(len(chunk) != (horizon if i in (1, 2) else context_length) for i, chunk in enumerate(chunks)):
                continue
            if any(not np.isfinite(chunk).all() for chunk in (context, future, reference)):
                continue
            if year <= 2012 and any(not np.isfinite(chunk).all() for chunk in (post_event, post_reference)):
                continue
            if float(np.mean(context)) <= 5 or float(np.mean(reference)) <= 5:
                continue
            rows.append(
                {
                    "item_id": str(entry["item_id"]),
                    "year": year,
                    "context": context,
                    "future": future,
                    "previous_week": reference,
                    "post_event_context": post_event,
                    "post_reference_context": post_reference,
                }
            )
    if not rows:
        raise RuntimeError("No valid dated examples")
    return {
        "item_id": np.asarray([row["item_id"] for row in rows]),
        "year": np.asarray([row["year"] for row in rows], dtype=np.int16),
        **{
            field: np.stack([row[field] for row in rows]).astype(np.float32)
            for field in ("context", "future", "previous_week", "post_event_context", "post_reference_context")
        },
        "metadata_json": np.asarray(
            json.dumps(
                {
                    "source": "GIFT-Eval electricity/H, derived from UCI ElectricityLoadDiagrams20112014",
                    "source_url": "https://www.archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014",
                    "calendar": "Portuguese local time; December 24-25 future at December 23 23:00 cutoff",
                    "context_hours": context_length,
                    "future_hours": horizon,
                    "reference": "December 17-18, the same weekdays one week earlier",
                    "filter": "finite context/future/reference and pre-event/reference mean > 5 kW",
                }
            )
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    years, counts = np.unique(result["year"], return_counts=True)
    print(f"Saved {len(result['year'])} examples: {dict(zip(years.tolist(), counts.tolist(), strict=True))}")


if __name__ == "__main__":
    main()
