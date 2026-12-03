import io

import pandas as pd
import pytest

from scoring import (check_eligibility, inr, load_applications, rank, scale_weights,
                     structured_score, validate)


def lakshmi(**changes):
    row = {
        "app_id": "APP-0001", "name": "Lakshmi Gowda", "age": 41, "gender": "F",
        "district": "Mysuru", "household_income_annual": 48000, "declared_dependents": 3,
        "employment_status": "unemployed", "disability": False, "months_on_waitlist": 14,
        "residency_years": 9, "narrative": "I lost my job at the garment factory in March when it closed.",
    }
    row.update(changes)
    return row


def test_eligible():
    ok, reasons = check_eligibility(lakshmi())
    assert ok
    assert "income 48,000 <= 1,20,000" in reasons


def test_ineligible_income_and_residency():
    ok, reasons = check_eligibility(lakshmi(household_income_annual=150000, residency_years=2))
    assert not ok
    assert "income 1,50,000 > 1,20,000" in reasons
    assert "residency 2 years < 3" in reasons


def test_lakshmi_score():
    pts = structured_score(lakshmi())
    assert pts["income"] == pytest.approx(18)
    assert pts["dependents"] == pytest.approx(12)
    assert pts["employment"] == pytest.approx(15)
    assert pts["waitlist"] == pytest.approx(5.83, abs=0.01)
    assert pts["disability"] == 0
    assert pts["total"] == pytest.approx(50.83, abs=0.01)


def test_weights_rescaled_to_80():
    w = scale_weights({"income": 10, "dependents": 10, "employment": 10, "waitlist": 10, "disability": 0})
    assert sum(w.values()) == pytest.approx(80)
    assert w["income"] == pytest.approx(20)


def test_rank_order_and_tie_break():
    df = pd.DataFrame({
        "app_id": ["APP-0003", "APP-0001", "APP-0002", "APP-0004"],
        "final_score": [60.0, 70.0, 60.0, 60.0],
        "months_on_waitlist": [10, 5, 20, 10],
    })
    ranked = rank(df, size=2)
    # 0002 waited longest; 0003 and 0004 tie on wait too, so app_id decides
    assert list(ranked["app_id"]) == ["APP-0001", "APP-0002", "APP-0003", "APP-0004"]
    assert list(ranked["shortlisted"]) == [True, True, False, False]


def test_close_call_band():
    df = pd.DataFrame({
        "app_id": ["A", "B", "C", "D"],
        "final_score": [90.0, 80.0, 78.0, 70.0],
        "months_on_waitlist": [0, 0, 0, 0],
    })
    ranked = rank(df, size=2, band=3.0)
    # cutoff is B's 80
    assert list(ranked["gap_to_cutoff"]) == [10.0, 0.0, -2.0, -10.0]
    assert list(ranked["close_call"]) == [False, True, True, False]


def test_validation_flags():
    df = pd.DataFrame([lakshmi(), lakshmi(app_id="APP-0002", age=16),
                       lakshmi(app_id="APP-0003", narrative=""), lakshmi(app_id="APP-0003")])
    out = validate(df)
    assert out["flags"].tolist() == [[], ["INVALID_VALUE"], ["DUPLICATE", "NO_NARRATIVE"], ["DUPLICATE"]]
    assert out["valid"].tolist() == [True, False, False, False]
    assert "age" in out["issues"][1]


def test_missing_columns():
    csv = io.StringIO("app_id,name,age\nAPP-0001,Lakshmi,41\n")
    with pytest.raises(ValueError, match="household_income_annual"):
        load_applications(csv)


def test_inr():
    assert inr(48000) == "48,000"
    assert inr(120000) == "1,20,000"
    assert inr(950) == "950"
