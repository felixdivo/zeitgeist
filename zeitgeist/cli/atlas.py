"""``zeitgeist atlas``: open the interactive feature atlas over one SAE's ``feature_analysis.h5``.

Launches the Streamlit app :mod:`zeitgeist.atlas.app`, bound to loopback unless
``--confirm-nonlocal``. See ``docs/feature_atlas_gui.md``.
"""

from __future__ import annotations

from pathlib import Path

import click

import zeitgeist.atlas
from zeitgeist.cli._common import launch_streamlit, run_command, sae_path_option, serve_options


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@sae_path_option()
@click.option("--seed", type=int, default=0, show_default=True, help="Example-sampling seed.")
@serve_options
def cli(sae_path: Path, seed: int, host: str, port: int, confirm_nonlocal: bool) -> None:
    """Open the interactive feature atlas (explore and compare features)."""
    launch_streamlit(
        Path(zeitgeist.atlas.__file__).with_name("app.py"),
        config_env=zeitgeist.atlas.GUI_CONFIG_ENV,
        config={"sae_path": str(sae_path.expanduser().resolve()), "seed": seed},
        host=host,
        port=port,
        confirm_nonlocal=confirm_nonlocal,
        title="Zeitgeist Atlas",
    )


def main(argv: list[str] | None = None) -> None:
    run_command(cli, argv, prog_name="zeitgeist atlas")


if __name__ == "__main__":
    main()
