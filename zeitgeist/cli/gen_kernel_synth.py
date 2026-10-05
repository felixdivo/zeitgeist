"""Generate a KernelSynth Hugging Face dataset; the generator itself is :mod:`zeitgeist.data.kernel_synth`."""

import logging
from pathlib import Path

import click

from zeitgeist.cli._common import configure_logging, run_command
from zeitgeist.data.kernel_synth import KernelSynthConfig, generate_kernel_synth
from zeitgeist.jobs import default_workers
from zeitgeist.paths import KERNEL_SYNTH_DIR

logger = logging.getLogger("kernel_synth")


@click.command(
    context_settings={"help_option_names": ["-h", "--help"]},
    help=(
        "Generate a KernelSynth Hugging Face dataset. "
        "Adapted from the Chronos-1 implementation, this also saves the used kernels as metadata."
    ),
)
@click.option(
    "--data-path",
    type=click.Path(path_type=Path),
    default=KERNEL_SYNTH_DIR,
    show_default=True,
    help="Output directory for the dataset.",
)
@click.option(
    "--num-proc",
    type=click.IntRange(min=1),
    default=default_workers(),
    show_default=True,
    help=(
        "Worker processes generating series. The default is a fraction of the machine's "
        "cores on purpose, so the machine stays usable."
    ),
)
@click.option("--num-series", type=click.IntRange(min=1), default=1_000_000, show_default=True)
@click.option("--max-kernels", type=click.IntRange(min=1), default=5, show_default=True)
@click.option("--seed", type=int, default=1, show_default=True, help="Seed for reproducible dataset generation.")
def command(data_path: Path, num_proc: int, num_series: int, max_kernels: int, seed: int) -> None:
    configure_logging()
    cfg = KernelSynthConfig(
        data_path=data_path,
        num_series=num_series,
        max_kernels=max_kernels,
        num_proc=min(num_proc, num_series),
        seed=seed,
    )
    generate_kernel_synth(cfg)
    logger.info(
        "To push this dataset to the Hugging Face Hub, run:\n"
        '  uv run python -c "from datasets import load_from_disk; '
        "load_from_disk('%s').push_to_hub('<your-username>/<dataset-name>')\"",
        cfg.data_path,
    )


def main(argv: list[str] | None = None) -> None:
    run_command(command, argv, prog_name="zeitgeist gen-kernel-synth")


if __name__ == "__main__":
    main()
