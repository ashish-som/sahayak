"""Stand-in for the LLM, built from the synthetic answer keys, so everything runs without an API key.

Kept apart from llm.py because it depends on the synthetic data generator; real provider code should not.
"""
import random
import re
from functools import lru_cache

import pandas as pd

import config
from data_gen import SENTENCES

LEVELS = ["none", "moderate", "strong"]
FAKE_QUOTE = "My family has no other source of income at all."  # not in any narrative


@lru_cache
def load_answer_keys() -> dict:
    # the demo intake (APP-...) and the evaluation set (EVAL-...) use different ids, so one lookup serves both
    keys = {}
    for path in (config.DEMO_KEY_PATH, config.EVAL_LABELS_PATH):
        if path.exists():
            keys.update(pd.read_csv(path).set_index("app_id").to_dict("index"))
    return keys


def find_sentence(criterion: str, narrative: str) -> str:
    for level in ("strong", "moderate"):
        for s in SENTENCES[criterion][level]:
            if s in narrative:
                return s
    return ""


def mock_response(app_id: str, narrative: str) -> dict:
    """Fake LLM answer from the answer key, with some noise so validation and monitoring have work to do."""
    rng = random.Random(app_id)  # same app_id, same mock answer every run
    truth = load_answer_keys().get(app_id, {c: "none" for c in SENTENCES})
    sentences = re.split(r"(?<=[.!?])\s+", narrative)
    out = {}
    for c in SENTENCES:
        rating = truth[c]
        evidence = find_sentence(c, narrative) if rating != "none" else ""
        if rng.random() < config.MOCK_SHIFT_RATE:
            i = LEVELS.index(rating)
            rating = LEVELS[i + 1] if i == 0 else LEVELS[i - 1] if i == 2 else rng.choice(["none", "strong"])
            if rating != "none" and not evidence:
                evidence = rng.choice(sentences)  # over-rating with a real but wrong quote
        if evidence and rating != "none" and rng.random() < config.MOCK_FAKE_QUOTE_RATE:
            evidence = FAKE_QUOTE
        out[c] = {"rating": rating, "evidence": evidence if rating != "none" else "",
                  "reason": "mock rating from the synthetic answer key"}
    return out
