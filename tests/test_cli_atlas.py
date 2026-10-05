from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import click
import pytest
from click.testing import CliRunner
from conftest import parse_cli

from zeitgeist.cli import atlas

# The foundation models' own packages. Each adapter imports its package inside `load`, so nothing
# short of loading a model pulls one in. `transformers` is deliberately absent: `sae_lens`, which
# the study's patch extraction needs for SAE inference, imports it.
_MODEL_PACKAGES = ("chronos", "timesfm3", "tirex", "tirex2", "toto2", "tsfm_public", "t0")


def test_gui_startup_imports_no_foundation_model_library() -> None:
    """The GUIs only read artifacts: loading a model at startup would make them unusable.

    Imports everything they load (the Streamlit apps, whose ``main()`` runs only as a script, and
    the launchers) in a fresh interpreter, since this process holds whatever other tests loaded.
    """
    script = "\n".join(
        [
            "import json, sys",
            "import zeitgeist.atlas.app, zeitgeist.cli.atlas, zeitgeist.study.app, zeitgeist.cli.study.rate",
            f"print(json.dumps([name for name in {_MODEL_PACKAGES!r} if name in sys.modules]))",
        ]
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout.splitlines()[-1]) == []


def test_parser_takes_sae_path_seed_and_serving_flags() -> None:
    params = parse_cli(atlas.cli, "--sae-path", "/workspace/sae", "--seed", "1")
    assert params.sae_path == Path("/workspace/sae")
    assert params.seed == 1
    assert (params.host, params.port, params.confirm_nonlocal) == ("127.0.0.1", 8501, False)

    with pytest.raises(click.UsageError):
        parse_cli(atlas.cli)  # --sae-path is required
    with pytest.raises(click.UsageError):
        parse_cli(atlas.cli, "--sae-path", "sae", "--cards", "5")  # the card review is gone


def test_a_port_outside_the_tcp_range_is_a_usage_error() -> None:
    with pytest.raises(SystemExit) as caught:
        atlas.main(["--sae-path", "sae", "--port", "70000"])
    assert caught.value.code == 2


def test_a_non_loopback_host_is_refused_without_confirmation() -> None:
    with pytest.raises(SystemExit) as caught:
        atlas.main(["--sae-path", "sae", "--host", "0.0.0.0"])
    assert "--confirm-nonlocal" in str(caught.value.code)


def test_the_command_is_a_single_command_not_a_group() -> None:
    result = CliRunner().invoke(atlas.cli, ["--help"], prog_name="zeitgeist atlas")
    assert result.exit_code == 0
    assert "--sae-path" in result.output
    assert "Commands:" not in result.output
