#!/usr/bin/env python3

"""Measure how much SAE reconstruction degrades forecasting nCRPS on GIFT-Eval.

For each GIFT-Eval config, Chronos-2 is run twice through the *same* pipeline -- clean and
with the SAE ``encode -> decode`` reconstruction spliced into an encoder block -- and the
change in nCRPS (``mean_weighted_sum_quantile_loss``, the leaderboard's "CRPS") is
reported. **That same-pipeline delta is the headline number.** The published Chronos-2
leaderboard numbers are loaded only as a reproduction cross-check on our clean baseline;
they are never used as the baseline for the degradation figure.

Only univariate, covariate-free configs are evaluated by default (the ones our univariate
forecast path handles cleanly). ``--include-noncomparable`` adds multivariate / covariate
configs (same-pipeline delta only, no published cross-check).

The GIFT-Eval data (~1.6 GB) is pulled from the public HF dataset repo ``Salesforce/GiftEval``
on first use into the HF cache (``$HF_HOME``). It is not gated -- no ``huggingface-cli
login`` required. Pass ``--gift-eval-path`` to use / populate an explicit directory
instead, or set ``$GIFT_EVAL`` to a pre-downloaded copy.

The SAE checkpoint's ``cfg.json`` provenance chooses the encoder block and the base model;
neither is a CLI flag. The run itself is :func:`zeitgeist.gift_eval.runner.run_and_save_degradation`.

Example:
    uv run zeitgeist features gift-eval-degradation \\
        --sae-path checkpoints/chronos2-baseline-ks1m-gift5k/tsae_layer9_4x_k4/final/inference \\
        --datasets all --terms short
"""

from pathlib import Path

import click

from zeitgeist.cli._common import configure_logging, default_device, run_command, sae_path_option
from zeitgeist.gift_eval.leaderboard import DEFAULT_MODEL
from zeitgeist.gift_eval.runner import (
    DegradationConfig,
    DegradationJob,
    default_output_dir,
    parse_datasets,
    parse_terms,
    run_and_save_degradation,
)


def _parsed_by(parse):
    """A Click callback running one of the runner's list parsers, its ``ValueError`` a usage error."""

    def callback(ctx: click.Context, param: click.Parameter, value: str) -> list[str]:
        try:
            return parse(value)
        except ValueError as error:
            raise click.BadParameter(str(error), ctx=ctx, param=param) from error

    return callback


#: The smoke knobs: each restricts the run below the real benchmark when set.
_SMOKE = click.IntRange(min=1)


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Measure GIFT-Eval nCRPS degradation from SAE reconstruction (same-pipeline delta).",
)
@sae_path_option()
@click.option(
    "--model-device",
    default=default_device,
    show_default="cuda:0 if CUDA is available, else cpu",
    help="Torch device for the forecasting model.",
)
@click.option("--sae-device", default=None, help="Torch device for the SAE; defaults to --model-device.")
@click.option(
    "--gift-eval-path",
    type=click.Path(path_type=Path),
    default=None,
    help="GIFT-Eval data dir. Unset -> download into the HF cache. Overrides $GIFT_EVAL.",
)
@click.option(
    "--datasets",
    default="default",
    show_default=True,
    callback=_parsed_by(parse_datasets),
    help=(
        "'default' (curated ~15-config subset spanning small/medium/large dataset scale), "
        "'all' (the full 55-config GIFT-Eval sweep, ~1.6 GB download), or an explicit "
        "comma/space list of GIFT-Eval dataset names."
    ),
)
@click.option(
    "--terms",
    default="short",
    show_default=True,
    callback=_parsed_by(parse_terms),
    help="Comma/space subset of 'short medium long'.",
)
@click.option(
    "--include-noncomparable",
    is_flag=True,
    help="Also evaluate multivariate/covariate configs (same-pipeline delta only, no published cross-check).",
)
@click.option(
    "--batch-size", type=click.IntRange(min=1), default=256, show_default=True, help="Series per model predict call."
)
@click.option(
    "--max-windows",
    type=_SMOKE,
    default=None,
    help="SMOKE ONLY: cap rolling windows per config. Poisons benchmark comparability.",
)
@click.option(
    "--limit-series",
    type=_SMOKE,
    default=None,
    help="SMOKE ONLY: first N series per config. Poisons benchmark comparability.",
)
@click.option("--limit-configs", type=_SMOKE, default=None, help="SMOKE ONLY: stop after N evaluated configs.")
@click.option(
    "--repro-tol-pct",
    type=click.FloatRange(min=0),
    default=5.0,
    show_default=True,
    help="Warn when our clean baseline diverges more than this from the published nCRPS.",
)
@click.option(
    "--official-model",
    default=DEFAULT_MODEL,
    show_default=True,
    help="Published results folder name in gift-eval/results.",
)
@click.option(
    "--official-csv-path", type=click.Path(path_type=Path), default=None, help="Local published-results CSV (offline)."
)
@click.option("--official-csv-url", default=None, help="Override the published-results CSV URL.")
@click.option("--refresh-official-csv", is_flag=True, help="Re-download the published CSV.")
@click.option(
    "--skip-repro-check",
    is_flag=True,
    help="Do not load the published results (no reproduction cross-check). The degradation number is unaffected.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=None,
    help="Output dir; unset -> data/gift_eval/degradation/<UTC timestamp>.",
)
def command(
    sae_path: Path,
    model_device: str,
    sae_device: str | None,
    gift_eval_path: Path | None,
    official_model: str,
    official_csv_path: Path | None,
    official_csv_url: str | None,
    refresh_official_csv: bool,
    skip_repro_check: bool,
    output_dir: Path | None,
    **sweep: object,
) -> None:
    configure_logging()
    job = DegradationJob(
        sae_path=sae_path,
        run=DegradationConfig(repro_check=not skip_repro_check, **sweep),
        model_device=model_device,
        sae_device=sae_device,
        gift_eval_path=gift_eval_path,
        official_model=official_model,
        official_csv_path=official_csv_path,
        official_csv_url=official_csv_url,
        refresh_official_csv=refresh_official_csv,
    )
    run_and_save_degradation(job, output_dir or default_output_dir())


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist features gift-eval-degradation")


if __name__ == "__main__":
    main()
