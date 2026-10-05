"""The ``zeitgeist`` CLI tree-walking dispatcher (``zeitgeist.cli.main``), backed by Click."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

import zeitgeist.cli
from zeitgeist.cli import _COMMANDS, _is_group, cli, module_path

runner = CliRunner()


def _run(argv: list[str]) -> tuple[str, int]:
    """The command's output (stdout and stderr interleaved, as Click's runner reports it) and exit code."""
    result = runner.invoke(cli, argv, prog_name="zeitgeist")
    return result.output, result.exit_code


@pytest.mark.parametrize(
    ("group", "listed"),
    [
        (
            [],
            [
                "features",
                "compare",
                "build-index",
                "gen-kernel-synth",
                # Every group describes itself; they used to all be labelled as feature analysis.
                "Per-SAE feature analysis",
                "Comparisons between pipeline configurations",
            ],
        ),
        (["features"], ["analyze", "measure-locality", "dump", "feature-intervention"]),
        (["compare"], ["cluster-sweep", "locality-sweep", "checkpoints"]),
    ],
    ids=["top-level", "features", "compare"],
)
def test_a_group_lists_its_commands_bare_and_under_help(group: list[str], listed: list[str]) -> None:
    # A bare invocation of a Click group prints its help and exits 2 (standard Click behavior,
    # matching e.g. `git` with no subcommand); `--help` prints the same listing and exits 0.
    bare, bare_code = _run(group)
    helped, help_code = _run([*group, "--help"])
    assert (bare_code, help_code) == (2, 0)
    for name in listed:
        assert name in bare
        assert name in helped


@pytest.mark.parametrize(
    ("argv", "expect_in_out"),
    [
        (["features", "analyze", "--help"], "zeitgeist features analyze"),
        (["features", "dump", "--help"], "zeitgeist features dump"),
        (["features", "feature-intervention", "--help"], "zeitgeist features feature-intervention"),
        (["gen-kernel-synth", "--help"], None),
    ],
)
def test_subcommand_help_exits_zero(argv: list[str], expect_in_out: str | None) -> None:
    out, code = _run(argv)
    assert code == 0
    if expect_in_out is not None:
        assert expect_in_out in out


@pytest.mark.parametrize("argv", [["bogus"], ["features", "bogus"], ["compare", "bogus"]])
def test_unknown_command_exits_two(argv: list[str]) -> None:
    out, code = _run(argv)
    assert code == 2
    assert "No such command" in out


def _iter_leaves(node: dict, prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Walk ``_COMMANDS``, yielding the command path of every leaf command."""
    leaves = []
    for name, entry in node.items():
        path = (*prefix, name)
        if _is_group(entry):
            _help, subcommands = entry
            leaves.extend(_iter_leaves(subcommands, path))
        else:
            leaves.append(path)
    return leaves


@pytest.mark.parametrize("path", _iter_leaves(_COMMANDS), ids=" ".join)
def test_every_leaf_module_is_importable_with_main(path: tuple[str, ...]) -> None:
    module = importlib.import_module(module_path(path))
    assert callable(module.main), f"{' '.join(path)} -> {module_path(path)} has no callable main(argv)"


_HEAVY_MODULES = ("torch", "numpy", "pandas")
#: The concept generator is pure numpy: neither its help nor a generation run may load a model stack.
_GENERATOR_FORBIDDEN = ("torch", "sae_lens")


@pytest.mark.parametrize(
    ("code", "forbidden"),
    [
        ("from zeitgeist.cli import main; main(['--help'])", _HEAVY_MODULES),
        ("from zeitgeist.cli import main; main(['features', '--help'])", _HEAVY_MODULES),
        ("import zeitgeist.cli._common", ("torch",)),
        ("from zeitgeist.cli import main; main(['gen-concepts', '--help'])", _GENERATOR_FORBIDDEN),
        (
            "import tempfile; from zeitgeist.cli import main; main(['gen-concepts', '--patch-length', '16', "
            "'--series-length', '256', '--samples-per-pattern', '1', '--output-dir', tempfile.mkdtemp()])",
            _GENERATOR_FORBIDDEN,
        ),
    ],
    ids=["zeitgeist --help", "zeitgeist features --help", "import _common", "gen-concepts --help", "gen-concepts run"],
)
def test_listing_commands_imports_nothing_heavy(code: str, forbidden: tuple[str, ...]) -> None:
    """Listing a group, importing the plumbing every leaf shares, and generating the concept
    corpus must not pull in torch & co.

    A fresh interpreter, since this test process has long since imported all of them. ``main``
    exits via ``SystemExit`` after printing help, so the check runs in an ``atexit`` hook.
    """
    probe = (
        "import atexit, sys\n"
        f"atexit.register(lambda: print('LOADED', [m for m in {forbidden!r} if m in sys.modules]))\n"
        f"{code}\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr  # the generation run must have actually worked
    assert "LOADED []" in result.stdout, result.stdout + result.stderr


def test_cli_file_tree_mirrors_command_tree() -> None:
    """Every module under ``zeitgeist/cli/`` is a command, apart from the dispatcher's own helpers.

    Comparing dotted module names against ``module_path`` also pins its mapping: the command
    path, with dashes as underscores, under ``zeitgeist.cli``.
    """
    root = Path(zeitgeist.cli.__file__).parent
    on_disk = {
        ".".join(["zeitgeist", "cli", *p.relative_to(root).with_suffix("").parts])
        for p in root.rglob("*.py")
        if p.name not in {"__init__.py", "__main__.py", "_common.py"}
    }
    assert on_disk == {module_path(path) for path in _iter_leaves(_COMMANDS)}
