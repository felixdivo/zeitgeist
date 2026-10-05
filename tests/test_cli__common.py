"""The shared Streamlit-launch plumbing of ``zeitgeist atlas`` and ``zeitgeist study rate``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.web import cli as streamlit_cli

from zeitgeist.cli import _common

APP = Path("/some/app.py")


@pytest.mark.parametrize(
    ("host", "loopback"),
    [
        ("127.0.0.1", True),
        ("localhost", True),
        ("::1", True),
        ("0.0.0.0", False),
        ("192.168.1.5", False),
        ("box", False),
    ],
)
def test_is_loopback(host: str, loopback: bool) -> None:
    assert _common._is_loopback(host) is loopback


def test_streamlit_argv_binds_the_host_and_port_headless() -> None:
    argv = _common.streamlit_argv(APP, host="127.0.0.1", port=9000)
    assert argv[:3] == ["streamlit", "run", str(APP)]
    assert {"--server.address=127.0.0.1", "--server.port=9000", "--server.headless=true"} <= set(argv)
    assert "--browser.gatherUsageStats=false" in argv


def _launch(**overrides: object) -> None:
    kwargs: dict[str, object] = {
        "config_env": "ZEITGEIST_TEST_GUI_CONFIG",
        "config": {"sae_path": "sae", "seed": 3},
        "host": "127.0.0.1",
        "port": 8600,
        "confirm_nonlocal": False,
        "title": "test app",
    }
    _common.launch_streamlit(APP, **{**kwargs, **overrides})  # type: ignore[arg-type]


def _isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register the process state ``launch_streamlit`` writes, so teardown puts it back."""
    monkeypatch.setattr("sys.argv", ["zeitgeist"])
    for name in ("ZEITGEIST_TEST_GUI_CONFIG", "STREAMLIT_BROWSER_GATHER_USAGE_STATS", "STREAMLIT_SERVER_HEADLESS"):
        monkeypatch.setenv(name, "")


def test_launch_refuses_a_non_loopback_host_without_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(streamlit_cli, "main", lambda: pytest.fail("Streamlit must not start"))
    with pytest.raises(SystemExit) as caught:
        _launch(host="0.0.0.0")
    assert "--confirm-nonlocal" in str(caught.value.code)


def test_launch_hands_the_config_to_streamlit_through_the_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, object] = {}

    def fake_main() -> int:
        import os
        import sys

        seen["config"] = json.loads(os.environ["ZEITGEIST_TEST_GUI_CONFIG"])
        seen["argv"] = list(sys.argv)
        return 0

    monkeypatch.setattr(streamlit_cli, "main", fake_main)
    _isolate_environment(monkeypatch)
    with pytest.raises(SystemExit) as caught:
        _launch()
    assert caught.value.code == 0
    assert seen["config"] == {"sae_path": "sae", "seed": 3}
    assert seen["argv"] == _common.streamlit_argv(APP, host="127.0.0.1", port=8600)
    assert "http://127.0.0.1:8600" in capsys.readouterr().out


def test_launch_warns_but_proceeds_with_a_confirmed_non_loopback_host(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(streamlit_cli, "main", lambda: 0)
    _isolate_environment(monkeypatch)
    with pytest.raises(SystemExit):
        _launch(host="0.0.0.0", confirm_nonlocal=True)
    assert "non-local binding" in capsys.readouterr().err
