"""Whole pipeline on freshly generated data, plus accuracy gates so a bad prompt or model change fails CI."""
import json

import pandas as pd
import pytest

import ai_assess
import mock_llm
from config import AI_MAX, EVAL_MIN_ACCURACY as MIN_ACCURACY, LABELS_PATH, LIVE_CACHE_PATH, POLICY
from data_gen import generate
from scoring import score_applications


@pytest.fixture(scope="module")
def run():
    apps, labels = generate()
    truth = labels.set_index("app_id").to_dict("index")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ai_assess, "use_mock", lambda: True)
        mp.setattr(mock_llm, "load_labels", lambda: truth)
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


def test_mock_accuracy_gate(run):
    _, labels, ai, _ = run
    assert ai_assess.evaluate(ai, labels)["overall"] >= MIN_ACCURACY


def test_live_accuracy_gate():
    # checks the committed real-model results; re-run ai_assess.py live after any prompt change
    if not LIVE_CACHE_PATH.exists():
        pytest.skip("no live results yet")
    cache = json.loads(LIVE_CACHE_PATH.read_text(encoding="utf-8"))
    result = ai_assess.evaluate(cache, pd.read_csv(LABELS_PATH))
    assert result["n"] >= 50
    assert result["overall"] >= MIN_ACCURACY
