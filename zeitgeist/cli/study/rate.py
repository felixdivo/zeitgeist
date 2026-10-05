"""``zeitgeist study rate``: open the caption-study rating page for one rater.

Launches the Streamlit app :mod:`zeitgeist.study.app`, bound to loopback unless
``--confirm-nonlocal``. See ``docs/feature_atlas_gui.md``.
"""

from __future__ import annotations

from pathlib import Path

import click

import zeitgeist.study
from zeitgeist.cli._common import launch_streamlit, run_command, sae_path_option, serve_options
from zeitgeist.study.items import DEFAULT_N_FEATURES


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@sae_path_option()
@click.option("--rater-id", required=True, help="Pseudonymous rater identity; resumes this rater's progress.")
@click.option(
    "--n-features",
    type=click.IntRange(min=1),
    default=DEFAULT_N_FEATURES,
    show_default=True,
    help="Captioned features in the study (a seeded sample; the same for every rater).",
)
@click.option("--seed", type=int, default=0, show_default=True, help="Feature- and patch-sampling seed.")
@click.option(
    "--database",
    type=click.Path(path_type=Path),
    default=None,
    help="Ratings database. Default: <SAE>/study/ratings.sqlite.",
)
@serve_options
def cli(
    sae_path: Path,
    rater_id: str,
    n_features: int,
    seed: int,
    database: Path | None,
    host: str,
    port: int,
    confirm_nonlocal: bool,
) -> None:
    """Rate feature captions against their real activating patches."""
    from zeitgeist.study.ratings import default_database

    if not rater_id.strip():
        raise click.BadParameter("must not be empty", param_hint="--rater-id")
    sae_path = sae_path.expanduser().resolve()
    launch_streamlit(
        Path(zeitgeist.study.__file__).with_name("app.py"),
        config_env=zeitgeist.study.GUI_CONFIG_ENV,
        config={
            "sae_path": str(sae_path),
            "rater_id": rater_id.strip(),
            "n_features": n_features,
            "seed": seed,
            "database": str((database or default_database(sae_path)).expanduser().resolve()),
        },
        host=host,
        port=port,
        confirm_nonlocal=confirm_nonlocal,
        title=f"Zeitgeist caption study (rater {rater_id.strip()})",
    )


def main(argv: list[str] | None = None) -> None:
    run_command(cli, argv, prog_name="zeitgeist study rate")


if __name__ == "__main__":
    main()
