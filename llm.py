"""The only module that talks to the LLM provider, plus the mock used when there is no API key."""
import json
import os
import random
import re
import threading
import time
from datetime import datetime
from functools import lru_cache
from typing import TypeVar

import pandas as pd
from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ValidationError

import config
from data_gen import SENTENCES

Schema = TypeVar("Schema", bound=BaseModel)
LEVELS = ["none", "moderate", "strong"]
LOG_LOCK = threading.Lock()


def use_mock() -> bool:
    return os.getenv("USE_MOCK_LLM") == "1" or not os.getenv("OPENAI_API_KEY")


def model_name() -> str:
    return "mock" if use_mock() else config.LLM_MODEL


def log_call(app_id: str, attempts: int, start: float, usage, status: str, error: str | None = None):
    # no narrative text in here: it is personal data, and app_id is enough to trace a call
    entry = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "app_id": app_id,
        "model": config.LLM_MODEL,
        "prompt_version": config.PROMPT_VERSION,
        "attempts": attempts,
        "latency_ms": round((time.perf_counter() - start) * 1000),
        "input_tokens": usage.input_tokens if usage else None,
        "output_tokens": usage.output_tokens if usage else None,
        "status": status,
        "error": error,
    }
    with LOG_LOCK, open(config.LLM_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def call_llm(app_id: str, narrative: str, schema: type[Schema]) -> Schema:
    """Structured-output call parsed into `schema`. Retries once on bad output, else raises RuntimeError."""
    # the SDK retries network errors and rate limits itself; the loop below is for unusable answers
    client = OpenAI(timeout=config.LLM_TIMEOUT, max_retries=config.LLM_MAX_RETRIES)
    text = config.USER_TEMPLATE.format(narrative=narrative)
    start, error, usage = time.perf_counter(), None, None
    for attempt in (1, 2):
        if error:
            text += f"\n\nYour previous answer could not be used ({error}). Follow the format exactly."
        try:
            resp = client.responses.parse(model=config.LLM_MODEL, instructions=config.SYSTEM_PROMPT,
                                          input=text, text_format=schema,
                                          temperature=config.LLM_TEMPERATURE)
            usage = resp.usage
            if resp.output_parsed is not None:
                log_call(app_id, attempt, start, usage, "OK")
                return resp.output_parsed
            error = "no parseable output"
        except (OpenAIError, ValidationError) as e:
            error = str(e)[:300]
    log_call(app_id, 2, start, usage, "AI_UNAVAILABLE", error)
    raise RuntimeError(error)


@lru_cache
def load_labels() -> dict:
    if not config.LABELS_PATH.exists():
        return {}
    return pd.read_csv(config.LABELS_PATH).set_index("app_id").to_dict("index")


def find_sentence(criterion: str, narrative: str) -> str:
    for level in ("strong", "moderate"):
        for s in SENTENCES[criterion][level]:
            if s in narrative:
                return s
    return ""


def mock_response(app_id: str, narrative: str) -> dict:
    """Fake LLM answer built from labels.csv, with some noise so eval and validation have work to do."""
    rng = random.Random(app_id)  # same app_id, same mock answer every run
    truth = load_labels().get(app_id, {c: "none" for c in SENTENCES})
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
            evidence = "My family has no other source of income at all."  # not in any narrative
        out[c] = {"rating": rating, "evidence": evidence if rating != "none" else "",
                  "reason": "mock rating from labels.csv"}
    return out
