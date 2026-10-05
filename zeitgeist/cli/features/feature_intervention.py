"""Forecast under a clamped SAE feature and plot the effect: the options and the one call into
:func:`zeitgeist.features.intervention.run_feature_intervention`."""

from pathlib import Path

import click

from zeitgeist.cli._common import configure_logging, default_device, run_command, sae_path_option
from zeitgeist.features.intervention import InterventionConfig, run_feature_intervention
from zeitgeist.paths import KERNEL_SYNTH_DIR


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Generate forecasts after forcing one SAE feature high on the latest context token.",
)
@sae_path_option()
@click.option("--model-device", default=default_device, show_default="cuda:0 if CUDA is available, else cpu")
@click.option("--sae-device", default=None, help="Torch device for the SAE; defaults to --model-device.")
@click.option(
    "--data-path",
    type=click.Path(path_type=Path),
    default=KERNEL_SYNTH_DIR,
    show_default=True,
    help="KernelSynth dataset to forecast on, as `zeitgeist gen-kernel-synth` writes it by default.",
)
@click.option("--offset", type=click.IntRange(min=0), default=64, show_default=True)
@click.option("--prediction-length", type=click.IntRange(min=1), default=48, show_default=True)
@click.option("--batch-size", type=click.IntRange(min=1), default=8, show_default=True)
@click.option("--num-plots", type=click.IntRange(min=0), default=8, show_default=True)
@click.option("--min-metric-delta", type=float, default=0.0, show_default=True)
@click.option("--feature-id", type=click.IntRange(min=0), required=True)
@click.option("--feature-value", type=float, default=100.0, show_default=True)
@click.option("--output-path", type=click.Path(path_type=Path), default=Path("feature_intervention"), show_default=True)
def command(model_device: str, sae_device: str | None, **settings: object) -> None:
    configure_logging()
    run_feature_intervention(
        InterventionConfig(model_device=model_device, sae_device=sae_device or model_device, **settings)
    )


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist features feature-intervention")


if __name__ == "__main__":
    main()
