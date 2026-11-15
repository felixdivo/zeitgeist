"""Summarize all 24 completed steering tasks, with paired stratified bootstrap."""

import argparse
from pathlib import Path

from zeitgeist.features.steering_benchmark_analysis import summarize_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    args = parser.parse_args()
    summarize_suite(args.manifest, args.model_dir, args.output_path, draws=args.bootstrap_draws)


if __name__ == "__main__":
    main()
