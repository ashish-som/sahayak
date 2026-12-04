"""Whole pipeline on freshly generated data with a fake LLM, the evaluation report, and the release gate
on the real model's evaluation results."""
import json

import pandas as pd
import pytest

import ai_assess
import eval_report
from config import (AI_MAX, EVAL_LABELS_PATH, EVAL_MIN_ACCURACY, EVAL_RESULTS_DIR, LLM_MODEL, POLICY,
                    PROMPT_VERSION)
from data_gen import EVAL_N, EVAL_SEED, generate
from fake_llm import make_fake_llm
from scoring import score_applications


def rated_ids(apps, labels):
    """Applicants with a statement and at least one criterion that is not 'none'."""
    truth = labels.set_index("app_id")
    return [a for a, text in zip(apps["app_id"], apps["narrative"])
            if text.strip() and (truth.loc[a] != "none").any()]


@pytest.fixture(scope="module")
def run():
    apps, labels = generate()
    truth = labels.set_index("app_id").to_dict("index")
    ids = rated_ids(apps, labels)
    wrong, invented = set(ids[:10]), set(ids[10:15])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ai_assess, "call_llm", make_fake_llm(truth, wrong, invented))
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
    assert (df["ai_score"] <= AI_MAX).all()


def test_evaluation_counts_exactly_the_planted_mistakes(run):
    # 10 applicants have one wrong rating and 5 have an invented quote, so evaluate() must find exactly those
    _, labels, ai, _ = run
    result = ai_assess.evaluate(ai, labels)
    assert result["overall"] == 1 - 10 / (result["n"] * 4)
    assert result["failed_quotes"] == 5


def test_eval_report_runs_and_reuses_answers(tmp_path, monkeypatch):
    apps, labels = generate(seed=EVAL_SEED, n=EVAL_N, messy=False, prefix="EVAL")
    truth = labels.set_index("app_id").to_dict("index")
    calls = []

    def counting_llm(app_id, narrative, schema):
        calls.append(app_id)
        return make_fake_llm(truth, wrong=rated_ids(apps, labels)[:2])(app_id, narrative, schema)

    monkeypatch.setattr(ai_assess, "call_llm", counting_llm)
    path = tmp_path / "eval_cache.json"
    cache = eval_report.run_eval(apps, labels, path)
    report, summary = eval_report.build_report(cache, labels, "test set")
    assert len(calls) == EVAL_N and summary["n"] == EVAL_N
    assert summary["overall"] == 1 - 2 / (EVAL_N * 4) and summary["passed"]
    assert "## Confusion matrix" in report

    eval_report.run_eval(apps, labels, path)  # everything is fresh now, so no new calls
    assert len(calls) == EVAL_N


def test_release_gate_for_current_prompt():
    # real-model results on the evaluation set, written by eval_report.py for the prompt in config.py
    path = EVAL_RESULTS_DIR / f"eval_cache_{LLM_MODEL}_{PROMPT_VERSION}.json"
    if not path.exists():
        pytest.skip(f"no evaluation yet for {LLM_MODEL} prompt {PROMPT_VERSION}: run eval_report.py")
    result = ai_assess.evaluate(json.loads(path.read_text(encoding="utf-8")), pd.read_csv(EVAL_LABELS_PATH))
    assert result["n"] >= 40
    assert result["overall"] >= EVAL_MIN_ACCURACY
