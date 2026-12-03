import json
from types import SimpleNamespace

import pytest

import config
import llm
from ai_assess import Assessment, Criterion


def answer():
    none = Criterion(rating="none", evidence="", reason="")
    return Assessment(income_shock=none, medical_burden=none, caregiving_load=none, housing_insecurity=none)


def fake_openai(outputs):
    """Stands in for OpenAI(); each parse() call returns the next item in `outputs`."""
    outputs = list(outputs)

    def parse(**kwargs):
        usage = SimpleNamespace(input_tokens=100, output_tokens=50)
        return SimpleNamespace(output_parsed=outputs.pop(0), usage=usage)

    return lambda **kwargs: SimpleNamespace(responses=SimpleNamespace(parse=parse))


def read_log(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def log_path(tmp_path, monkeypatch):
    path = tmp_path / "llm_log.jsonl"
    monkeypatch.setattr(config, "LLM_LOG_PATH", path)
    return path


def test_success_is_logged(monkeypatch, log_path):
    monkeypatch.setattr(llm, "OpenAI", fake_openai([answer()]))
    assert llm.call_llm("APP-0001", "some text", Assessment) == answer()
    entry = read_log(log_path)[0]
    assert entry["status"] == "OK" and entry["attempts"] == 1 and entry["input_tokens"] == 100
    assert "narrative" not in entry


def test_retries_once_on_bad_output(monkeypatch, log_path):
    monkeypatch.setattr(llm, "OpenAI", fake_openai([None, answer()]))
    assert llm.call_llm("APP-0001", "some text", Assessment) == answer()
    assert read_log(log_path)[0]["attempts"] == 2


def test_gives_up_after_two_bad_outputs(monkeypatch, log_path):
    monkeypatch.setattr(llm, "OpenAI", fake_openai([None, None]))
    with pytest.raises(RuntimeError):
        llm.call_llm("APP-0001", "some text", Assessment)
    assert read_log(log_path)[0]["status"] == "AI_UNAVAILABLE"
