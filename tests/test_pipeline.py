"""Whole pipeline on freshly generated data, plus the release gate on the real model's evaluation results."""
import json

import pandas as pd
import pytest

import ai_assess
import mock_llm
from config import (AI_MAX, EVAL_LABELS_PATH, EVAL_MIN_ACCURACY, EVAL_RESULTS_DIR, LLM_MODEL, POLICY,
                    PROMPT_VERSION)
from data_gen import generate
from scoring import score_applications


@pytest.fixture(scope="module")
def run():
    apps, labels = generate()
    truth = labels.set_index("app_id").to_dict("index")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ai_assess, "use_mock", lambda: True)
        mp.setattr(mock_llm, "load_answer_keys", lambda: truth)
        ai = {r.app_id: ai_assess.assess_one(r.app_id, r.narrative, r.name)
              for r in apps.itertuples() if r.narrative.strip()}
    return apps, labels, ai, score_applications(apps, ai)


def test_shortlist_is_built_from_valid_eligible_applicants(run):
    _, _, _, df = run
    ranked = df[df["rank"].notna()]
    assert df["shortlisted"].sum() == POLICY["shortlist_size"]
    assert ranked["valid"].all() and ranked["eligible"].all()
    assert list(ranked["rank"]) == list(range(1, len(ranked) + 1))
    assert ranked["final_score"].is_monotonic_decreasing


def test_planted_problems_are_caught(run):
    _, _, _, df = run
    assert (~df["valid"]).sum() == 7  # 5 invalid values + both copies of the duplicate
    assert df["flags"].apply(lambda f: "INCONSISTENT_EMPLOYMENT" in f).sum() >= 5
    assert df["flags"].apply(lambda f: any(x.startswith("UNVERIFIED_EVIDENCE") for x in f)).sum() > 0
    assert (df["ai_score"] <= AI_MAX).all()


def test_evaluation_code_on_mock_answers(run):
    # the mock is the key plus ~8% noise, so this checks evaluate() itself, not any model
    _, labels, ai, _ = run
    assert 0.85 <= ai_assess.evaluate(ai, labels)["overall"] < 1.0


def test_release_gate_for_current_prompt():
    # real-model results on the evaluation set, written by eval_report.py for the prompt in config.py
    path = EVAL_RESULTS_DIR / f"eval_cache_{LLM_MODEL}_{PROMPT_VERSION}.json"
    if not path.exists():
        pytest.skip(f"no evaluation yet for {LLM_MODEL} prompt {PROMPT_VERSION}: run eval_report.py")
    result = ai_assess.evaluate(json.loads(path.read_text(encoding="utf-8")), pd.read_csv(EVAL_LABELS_PATH))
    assert result["n"] >= 40
    assert result["overall"] >= EVAL_MIN_ACCURACY
