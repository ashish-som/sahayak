"""The only module that talks to the LLM provider. Switching provider means changing this file."""
import json
import os
import threading
import time
from datetime import datetime
from typing import TypeVar

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ValidationError

import config

Schema = TypeVar("Schema", bound=BaseModel)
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
