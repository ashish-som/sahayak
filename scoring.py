"""Validation, eligibility, scoring and ranking. Every decision is made here in plain Python, not by the LLM."""
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

POLICY = {
    "max_income": 120000,
    "min_residency_years": 3,
    "min_age": 18,
    "weights": {"income": 30, "dependents": 20, "employment": 15, "waitlist": 10, "disability": 5},
    "ai_points": {"none": 0, "moderate": 2.5, "strong": 5},
    "shortlist_size": 100,
    "final_size": 50,
    "close_call_band": 3.0,
}
STRUCTURED_MAX = 80

COLUMNS = ["app_id", "name", "age", "gender", "district", "household_income_annual",
           "declared_dependents", "employment_status", "disability", "months_on_waitlist",
           "residency_years", "narrative"]


class Application(BaseModel):
    app_id: str = Field(min_length=1)
    name: str
    age: int = Field(ge=18, le=100)
    gender: str
    district: str
    household_income_annual: int = Field(ge=0)
    declared_dependents: int = Field(ge=0, le=15)
    employment_status: Literal["employed", "informal", "unemployed"]
    disability: bool
    months_on_waitlist: int = Field(ge=0)
    residency_years: int = Field(ge=0)
    narrative: str = Field(max_length=2000)


def inr(n: float) -> str:
    """Indian digit grouping: 120000 -> 1,20,000."""
    s = str(int(n))
    sign, s = ("-", s[1:]) if s.startswith("-") else ("", s)
    if len(s) <= 3:
        return sign + s
    head, groups = s[:-3], []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return sign + ",".join(groups) + "," + s[-3:]


def load_applications(source) -> pd.DataFrame:
    """Read the applications CSV (path or uploaded file). Raises ValueError if columns are missing."""
    df = pd.read_csv(source)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(missing)}")
    df["narrative"] = df["narrative"].fillna("")
    return df


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Flag bad rows instead of dropping them, so they can go to manual review."""
    df = df.copy()
    dupes = df["app_id"].duplicated(keep=False)
    all_flags, all_issues = [], []
    for row, dup in zip(df.to_dict("records"), dupes):
        flags, issues = [], ""
        try:
            Application(**row)
        except ValidationError as e:
            flags.append("INVALID_VALUE")
            issues = "; ".join(f"{err['loc'][0]}: {err['msg']}" for err in e.errors())
        if dup:
            # we can't tell which copy is the real one, so both go to a person
            flags.append("DUPLICATE")
            issues = (issues + "; " if issues else "") + "app_id appears more than once"
        if not str(row["narrative"]).strip():
            flags.append("NO_NARRATIVE")
        all_flags.append(flags)
        all_issues.append(issues)

    df["flags"] = all_flags
    df["issues"] = all_issues
    df["valid"] = df["flags"].apply(lambda f: "INVALID_VALUE" not in f and "DUPLICATE" not in f)
    return df


def check_eligibility(row: dict) -> tuple[bool, list[str]]:
    """Hard rules. Returns (eligible, reasons) with one plain-English reason per rule."""
    income, years, age = row["household_income_annual"], row["residency_years"], row["age"]
    cap, min_years, min_age = POLICY["max_income"], POLICY["min_residency_years"], POLICY["min_age"]
    checks = [
        (income <= cap, f"income {inr(income)} {'<=' if income <= cap else '>'} {inr(cap)}"),
        (years >= min_years, f"residency {years} years {'>=' if years >= min_years else '<'} {min_years}"),
        (age >= min_age, f"age {age} {'>=' if age >= min_age else '<'} {min_age}"),
    ]
    return all(ok for ok, _ in checks), [reason for _, reason in checks]


def scale_weights(weights: dict) -> dict:
    """Rescale slider weights so the structured part always adds up to 80."""
    total = sum(weights.values())
    if total == 0:
        return dict(POLICY["weights"])
    return {k: v * STRUCTURED_MAX / total for k, v in weights.items()}


def structured_score(row: dict, weights: dict | None = None) -> dict:
    """Points per factor plus 'total' (max 80)."""
    w = scale_weights(weights or POLICY["weights"])
    cap = POLICY["max_income"]
    factors = {
        "income": min(max((cap - row["household_income_annual"]) / cap, 0), 1),
        "dependents": min(row["declared_dependents"], 5) / 5,
        "employment": {"unemployed": 1.0, "informal": 0.5}.get(row["employment_status"], 0.0),
        "waitlist": min(row["months_on_waitlist"], 24) / 24,
        "disability": 1.0 if row["disability"] else 0.0,
    }
    points = {k: factors[k] * w[k] for k in factors}
    points["total"] = sum(points.values())
    return points


def cross_check(row: dict, ai: dict) -> list[str]:
    # only flags it for the officer; a job can be lost after the form is filled
    if (row["employment_status"] == "employed" and ai["ratings"]["income_shock"] == "strong"
            and ai["verified"]["income_shock"]):
        return ["INCONSISTENT_EMPLOYMENT"]
    return []


def score_row(row: dict, ai: dict | None, weights: dict | None, rejected: set) -> dict:
    """Structured + AI score for one applicant. `rejected` holds criteria the officer threw out."""
    points = structured_score(row, weights)
    out = {f"pts_{k}": v for k, v in points.items() if k != "total"}
    flags = []
    ai_score = 0.0
    if ai is not None and ai["status"] != "OK":
        flags.append("AI_UNAVAILABLE")
    elif ai is not None:
        ai_score = sum(p for c, p in ai["points"].items() if c not in rejected)
        flags += ai["flags"] + cross_check(row, ai)
    out.update(structured_score=points["total"], ai_score=ai_score,
               final_score=round(points["total"] + ai_score, 2), score_flags=flags)
    return out


def rank(df: pd.DataFrame, size: int = POLICY["shortlist_size"],
         band: float = POLICY["close_call_band"]) -> pd.DataFrame:
    """Sort by final score; ties go to the longer wait, then app_id. Adds rank and cutoff columns."""
    df = df.sort_values(["final_score", "months_on_waitlist", "app_id"],
                        ascending=[False, False, True]).copy()
    df["rank"] = range(1, len(df) + 1)
    cutoff = df["final_score"].iloc[min(size, len(df)) - 1] if len(df) else 0
    df["shortlisted"] = df["rank"] <= size
    df["gap_to_cutoff"] = (df["final_score"] - cutoff).round(2)
    df["close_call"] = df["gap_to_cutoff"].abs() <= band
    return df


def score_applications(df: pd.DataFrame, ai: dict | None = None, weights: dict | None = None,
                       rejected: dict | None = None) -> pd.DataFrame:
    """Full pipeline: validate, eligibility, scores, rank. `ai` maps app_id -> ai_assess result."""
    ai, rejected = ai or {}, rejected or {}
    df = validate(df)
    rows = df.to_dict("records")

    elig = [check_eligibility(r) for r in rows]
    df["eligible"] = [ok for ok, _ in elig]
    df["eligibility_reasons"] = [", ".join(reasons) for _, reasons in elig]

    scores = pd.DataFrame([score_row(r, ai.get(r["app_id"]), weights, rejected.get(r["app_id"], set()))
                           for r in rows], index=df.index)
    df = df.join(scores)
    df["flags"] = df["flags"] + df.pop("score_flags")

    ranked = rank(df[df["valid"] & df["eligible"]])
    df = df.join(ranked[["rank", "shortlisted", "gap_to_cutoff", "close_call"]])
    df["rank"] = df["rank"].astype("Int64")
    df["shortlisted"] = df["shortlisted"].fillna(False).astype(bool)
    df["close_call"] = df["close_call"].fillna(False).astype(bool)
    return df.sort_values("rank", na_position="last")
