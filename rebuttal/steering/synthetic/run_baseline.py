"""Prepare TRAIN-only caches or execute one frozen full steering benchmark task."""

import argparse
from pathlib import Path

from rebuttal.steering.paths import RUN_ROOT
from zeitgeist.features.steering_benchmark import evaluate_task, prepare_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "evaluate"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sae-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--family", type=int)
    parser.add_argument("--arm", choices=("independent", "reversal"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.stage == "prepare":
        if args.seed is None:
            parser.error("prepare requires --seed")
        prepare_cache(
            args.manifest,
            args.sae_path,
            args.output_path,
            seed=args.seed,
            device=args.device,
            anchor_root=RUN_ROOT,
            batch_size=args.batch_size,
        )
    else:
        if args.cache_path is None or args.family is None or args.arm is None:
            parser.error("evaluate requires --cache-path, --family, and --arm")
        evaluate_task(
            args.manifest,
            args.cache_path,
            args.sae_path,
            args.output_path,
            family=args.family,
            arm=args.arm,
            device=args.device,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
