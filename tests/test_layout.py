"""The ``tests/`` layout rule: flat, and every test file is named after the module it tests.

``zeitgeist/<package>/<module>.py`` is tested in ``test_<package>_<module>.py`` (sub-packages join
the same way: ``saes/training/config.py`` -> ``test_saes_training_config.py``), a flat core module
in ``test_<module>.py``, a CLI module in ``test_cli_<command>.py`` and ``scripts/<name>.py`` in
``test_scripts_<name>.py``. Coverage is not the goal, so a module with no test file is fine; a test
file with no module is not. ``test_cli_dispatch.py`` (the ``zeitgeist/cli/__init__.py`` dispatcher)
and this file are the only exceptions.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
EXCEPTIONS = {"test_cli_dispatch", "test_layout"}


def _subject_names() -> set[str]:
    """Every module's flattened name: the path below ``zeitgeist/`` (or ``scripts_`` for scripts) joined by ``_``."""
    names = {
        "_".join(path.relative_to(ROOT / "zeitgeist").with_suffix("").parts)
        for path in (ROOT / "zeitgeist").rglob("*.py")
        if path.name != "__init__.py"
    }
    return names | {f"scripts_{path.stem}" for path in (ROOT / "scripts").glob("*.py")}


def test_tests_are_flat() -> None:
    nested = sorted(str(path.relative_to(TESTS)) for path in TESTS.rglob("test_*.py") if path.parent != TESTS)
    assert not nested, f"tests/ is flat; move {nested} up a level"


def test_every_test_file_is_named_after_the_module_it_tests() -> None:
    subjects = _subject_names()
    stray = sorted(
        path.name
        for path in TESTS.glob("test_*.py")
        if path.stem not in EXCEPTIONS and path.stem.removeprefix("test_") not in subjects
    )
    assert not stray, f"no module matches these test files (rename to test_<package>_<module>.py): {stray}"
