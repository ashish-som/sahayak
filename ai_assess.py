"""Get the LLM's rating of the hardship narrative, then check it before any of it counts."""
import argparse
import difflib
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from config import AI_MAX, APPLICATIONS_PATH, BATCH_WORKERS, CACHE_PATH, POLICY, PROMPT_VERSION
from llm import call_llm, mock_response, model_name, use_mock
from scoring import check_eligibility, load_applications, validate


class Criterion(BaseModel):
    rating: Literal["none", "moderate", "strong"]
    evidence: str
    reason: str


class Assessment(BaseModel):
    income_shock: Criterion
    medical_burden: Criterion
    caregiving_load: Criterion
    housing_insecurity: Criterion


CRITERIA = list(Assessment.model_fields)


def normalise(text: str) -> str:
    text = re.sub(r"\s+", " ", text.lower()).strip()
    return text.strip(" \"'.,;:!?“”‘’")


def verify_quote(quote: str, narrative: str) -> bool:
    """True if the quote really appears in the narrative."""
    q = normalise(quote)
    # a two-word "quote" like "my father" matches almost anything, so it proves nothing
    if len(q.split()) < 3:
        return False
    if q in normalise(narrative):
        return True
    # models sometimes fix a typo or drop a word while quoting; allow that against a single sentence
    sentences = re.split(r"(?<=[.!?])\s+", narrative)
    return any(difflib.SequenceMatcher(None, q, normalise(s)).ratio() >= 0.9 for s in sentences)


def score_assessment(a: Assessment, narrative: str) -> dict:
    """Turn a parsed assessment into points. Only verified quotes earn points."""
    out = {"ratings": {}, "evidence": {}, "reasons": {}, "verified": {}, "points": {}, "flags": []}
    for c in CRITERIA:
        crit = getattr(a, c)
        quote = crit.evidence.strip()
        if crit.rating == "none":
            ok = None  # nothing claimed, nothing to check; a stray quote is ignored
        elif not quote:
            ok = False
            out["flags"].append(f"EMPTY_EVIDENCE:{c}")
        else:
            ok = verify_quote(quote, narrative)
            if not ok:
                out["flags"].append(f"UNVERIFIED_EVIDENCE:{c}")
        out["ratings"][c] = crit.rating
        out["evidence"][c] = quote
        out["reasons"][c] = crit.reason
        out["verified"][c] = ok
        out["points"][c] = POLICY["ai_points"][crit.rating] if ok else 0
    out["ai_score"] = min(sum(out["points"].values()), AI_MAX)
    return out


def narrative_hash(narrative: str) -> str:
    return hashlib.md5(narrative.encode()).hexdigest()[:10]


def assess_one(app_id: str, narrative: str) -> dict:
    """Assess one narrative and return the validated result (never raises)."""
    meta = {"prompt_version": PROMPT_VERSION, "model": model_name(), "narrative_hash": narrative_hash(narrative)}
    try:
        if use_mock():
            a = Assessment.model_validate(mock_response(app_id, narrative))
        else:
            a = call_llm(app_id, narrative, Assessment)
    except RuntimeError as e:
        return {"status": "AI_UNAVAILABLE", "error": str(e), "ai_score": 0, "flags": [], **meta}
    return {"status": "OK", **score_assessment(a, narrative), **meta}


def is_fresh(entry: dict | None, narrative: str) -> bool:
    # re-run if the prompt, model or narrative changed, or the last attempt failed
    return (entry is not None and entry["status"] == "OK"
            and entry["prompt_version"] == PROMPT_VERSION and entry["model"] == model_name()
            and entry["narrative_hash"] == narrative_hash(narrative))


def load_cache() -> dict:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: dict):
    CACHE_PATH.write_text(json.dumps(cache, indent=1), encoding="utf-8")


def run_batch(df: pd.DataFrame, workers: int = BATCH_WORKERS, limit: int | None = None) -> dict:
    """Assess every valid, eligible applicant with a narrative, skipping fresh cache entries."""
    cache = load_cache()
    rows = validate(df).to_dict("records")
    todo = [r for r in rows if r["valid"] and check_eligibility(r)[0] and r["narrative"].strip()
            and not is_fresh(cache.get(r["app_id"]), r["narrative"])][:limit]
    print(f"{len(todo)} to assess ({model_name()}, prompt {PROMPT_VERSION}), {len(cache)} already in cache")

    with ThreadPoolExecutor(workers) as pool:
        results = pool.map(lambda r: assess_one(r["app_id"], r["narrative"]), todo)
        for i, (row, result) in enumerate(zip(todo, results), 1):
            cache[row["app_id"]] = result
            if i % 20 == 0:
                save_cache(cache)
                print(f"  {i}/{len(todo)}")
    save_cache(cache)
    return cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=APPLICATIONS_PATH)
    parser.add_argument("--limit", type=int, help="only assess this many (handy for a quick live test)")
    args = parser.parse_args()

    cache = run_batch(load_applications(args.csv), limit=args.limit)
    ok = [r for r in cache.values() if r["status"] == "OK"]
    unverified = sum(f.split(":")[0] in ("UNVERIFIED_EVIDENCE", "EMPTY_EVIDENCE") for r in ok for f in r["flags"])
    print(f"cache: {len(cache)} | ok: {len(ok)} | unavailable: {len(cache) - len(ok)} "
          f"| quotes failing verification: {unverified}")


if __name__ == "__main__":
    main()
