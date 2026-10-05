"""``zeitgeist study agreement``: print the caption study's score statistics and agreement as JSON."""

from __future__ import annotations

import json
from pathlib import Path

import click

from zeitgeist.cli._common import run_command, sae_path_option


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@sae_path_option()
@click.option(
    "--database",
    type=click.Path(path_type=Path),
    default=None,
    help="Ratings database. Default: <SAE>/study/ratings.sqlite.",
)
def cli(sae_path: Path, database: Path | None) -> None:
    """Print per-caption-kind score statistics and Krippendorff's alpha (ordinal) as JSON."""
    from zeitgeist.study.agreement import study_agreement
    from zeitgeist.study.ratings import RatingStore, default_database

    path = (database or default_database(sae_path)).expanduser()
    if not path.exists():
        raise click.BadParameter(f"{path} does not exist; nobody has rated this SAE yet", param_hint="--database")
    print(json.dumps(study_agreement(RatingStore(path).latest()), indent=2, sort_keys=True))


def main(argv: list[str] | None = None) -> None:
    run_command(cli, argv, prog_name="zeitgeist study agreement")


if __name__ == "__main__":
    main()
