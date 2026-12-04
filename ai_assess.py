"""Get the LLM's rating of the hardship narrative, then check it before any of it counts."""
import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from config import (AI_MAX, APPLICATIONS_PATH, BATCH_WORKERS, LIVE_CACHE_PATH, MOCK_CACHE_PATH, POLICY,
                    PROMPT_VERSION)
from llm import call_llm, model_name, use_mock
from mock_llm import mock_response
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

# Order matters: 12-digit Aadhaar before 10-digit phone. Amounts like "4000 a month" must survive,
# they are evidence; these patterns only hit the exact shapes of IDs and phone numbers.
PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[ID]"),                       # PAN
    (re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)"), "[ID]"),         # Aadhaar
    (re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)"), "[PHONE]"),
]


def mask_pii(text: str, name: str = "") -> tuple[str, int]:
    """Mask the applicant's name, phone numbers, IDs and emails before text leaves our system."""
    count = 0
    for pattern, tag in PII_PATTERNS:
        text, n = pattern.subn(tag, text)
        count += n
    # we know the applicant's own name from the form; other people's names need NER (see README)
    for part in name.split():
        if len(part) > 2:
            text, n = re.subn(rf"\b{re.escape(part)}\b", "[NAME]", text, flags=re.IGNORECASE)
            count += n
    return text, count


def normalise(text: str) -> str:
    """Lowercase, no punctuation, single spaces: "60,000" matches "60000" and "don't" matches "dont"."""
    text = re.sub(r"[-–—/]", " ", text.lower())  # "single-parent" and "single parent" are the same words
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def verify_quote(quote: str, narrative: str) -> bool:
    """True if the quote's exact words appear in the narrative, ignoring case and punctuation."""
    q = normalise(quote)
    # a two-word "quote" like "my father" matches almost anything, so it proves nothing
    if len(q.split()) < 3:
        return False
    # exact words, no fuzzy match: "I can pay rent" is 90% similar to "I cannot pay rent".
    # Spaces around both so a quote ending in "rent" cannot match inside "parent".
    return f" {q} " in f" {normalise(narrative)} "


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


def assess_one(app_id: str, narrative: str, name: str = "") -> dict:
    """Mask, assess and validate one narrative. Never raises: failures come back as AI_UNAVAILABLE."""
    meta = {"prompt_version": PROMPT_VERSION, "model": model_name(), "narrative_hash": narrative_hash(narrative)}
    masked, n_masked = mask_pii(narrative, name)
    try:
        if use_mock():
            a = Assessment.model_validate(mock_response(app_id, masked))
        else:
            a = call_llm(app_id, masked, Assessment)
    except Exception as e:  # one bad applicant must not stop the batch; a person reads it instead
        return {"status": "AI_UNAVAILABLE", "error": f"{type(e).__name__}: {e}"[:300],
                "ai_score": 0, "flags": [], "masked": n_masked, **meta}
    # quotes are checked against the same masked text the model saw
    return {"status": "OK", **score_assessment(a, masked), "masked": n_masked, **meta}


def recheck(cache: dict, df: pd.DataFrame) -> int:
    """Re-verify saved quotes with the current checker and recompute points. No API calls.
    Returns how many quote results changed."""
    changed = 0
    for r in df.drop_duplicates("app_id").to_dict("records"):
        entry = cache.get(r["app_id"])
        if not entry or entry["status"] != "OK" or entry["narrative_hash"] != narrative_hash(r["narrative"]):
            continue
        saved = Assessment.model_validate({c: {"rating": entry["ratings"][c], "evidence": entry["evidence"][c],
                                               "reason": entry["reasons"][c]} for c in CRITERIA})
        new = score_assessment(saved, mask_pii(r["narrative"], r["name"])[0])
        changed += sum(new["verified"][c] != entry["verified"][c] for c in CRITERIA)
        entry.update(new)
    return changed


def is_fresh(entry: dict | None, narrative: str) -> bool:
    # re-run if the prompt, model or narrative changed, or the last attempt failed
    return (entry is not None and entry["status"] == "OK"
            and entry["prompt_version"] == PROMPT_VERSION and entry["model"] == model_name()
            and entry["narrative_hash"] == narrative_hash(narrative))


def cache_path():
    return MOCK_CACHE_PATH if use_mock() else LIVE_CACHE_PATH


def load_cache() -> dict:
    path = cache_path()
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: dict):
    cache_path().write_text(json.dumps(cache, indent=1), encoding="utf-8")


def evaluate(cache: dict, labels: pd.DataFrame) -> dict:
    """Accuracy of cached ratings against the true labels. Labels are used here only, never in scoring."""
    truth = labels.set_index("app_id")
    done = [(k, v) for k, v in cache.items() if v["status"] == "OK" and k in truth.index]
    n = len(done)
    hits = {c: sum(v["ratings"][c] == truth.at[k, c] for k, v in done) for c in CRITERIA}
    failed = sum(f.split(":")[0] in ("UNVERIFIED_EVIDENCE", "EMPTY_EVIDENCE") for _, v in done for f in v["flags"])
    return {
        "n": n,
        "per_criterion": {c: hits[c] / n if n else 0.0 for c in CRITERIA},
        "overall": sum(hits.values()) / (n * len(CRITERIA)) if n else 0.0,
        "failed_quotes": failed,
    }


def run_batch(df: pd.DataFrame, workers: int = BATCH_WORKERS, limit: int | None = None) -> dict:
    """Assess every valid, eligible applicant with a narrative, skipping fresh cache entries."""
    cache = load_cache()
    rows = validate(df).to_dict("records")
    todo = [r for r in rows if r["valid"] and check_eligibility(r)[0] and r["narrative"].strip()
            and not is_fresh(cache.get(r["app_id"]), r["narrative"])][:limit]
    print(f"{len(todo)} to assess ({model_name()}, prompt {PROMPT_VERSION}), {len(cache)} already in "
          f"{cache_path().name}")

    with ThreadPoolExecutor(workers) as pool:
        results = pool.map(lambda r: assess_one(r["app_id"], r["narrative"], r["name"]), todo)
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
    parser.add_argument("--recheck", action="store_true",
                        help="re-verify saved quotes after a checker change, without calling the LLM")
    args = parser.parse_args()

    if args.recheck:
        cache = load_cache()
        changed = recheck(cache, load_applications(args.csv))
        save_cache(cache)
        print(f"rechecked {cache_path().name}: {changed} quote results changed, no API calls")
    else:
        cache = run_batch(load_applications(args.csv), limit=args.limit)
    ok = sum(r["status"] == "OK" for r in cache.values())
    failed = sum(f.split(":")[0] in ("UNVERIFIED_EVIDENCE", "EMPTY_EVIDENCE")
                 for r in cache.values() for f in r["flags"])
    print(f"cache: {len(cache)} | ok: {ok} | unavailable: {len(cache) - ok} | quotes failing verification: {failed}")


if __name__ == "__main__":
    main()
