"""The app in a headless browser session: read-only without an API key, Re-run available with one."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


def rerun_buttons(at):
    return [b for b in at.button if b.label == "Re-run AI assessment"]


def test_without_key_app_is_read_only(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "Read-only" in at.sidebar.info[0].value
    assert not rerun_buttons(at)


def test_with_key_officer_can_rerun(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")  # nothing is called unless the button is clicked
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert rerun_buttons(at)
