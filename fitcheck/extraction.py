"""Step 1: turn a job posting into structured requirements with an LLM.

Design rules:
- The LLM only *reads* the posting. It never decides the fit label.
- Output must match the JobRequirements schema (checked by Pydantic).
- Every requirement must quote its source sentence; quotes that are not in the
  posting are dropped (grounding check), so invented requirements can't sneak in.
- Results are cached by posting text, so each posting is extracted once,
  no matter how many profiles are checked against it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Callable, Optional

import httpx
from pydantic import ValidationError

from .schemas import JobRequirements, Requirement

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """You extract hiring requirements from a job posting.
Return JSON that matches the given schema. Rules:

1. One item per requirement. Split lists: "Python, SQL and Docker" becomes three skill items.
2. hard = true for minimum / required / must-have items. hard = false for preferred,
   nice to have, good to have, bonus, plus.
3. Either/or minimums use groups. Example: "Master's degree and 0 years of experience, or
   Bachelor's degree and 2 years of experience" becomes:
   {type: degree, degree_level: master, group: "A"}, {type: experience, min_years: 0, group: "A"},
   {type: degree, degree_level: bachelor, group: "B"}, {type: experience, min_years: 2, group: "B"}.
   Requirements that are not part of an either/or choice have group = null.
4. "Bachelor's or Master's degree" (either degree is fine) is ONE degree item with the lowest
   level (bachelor), not two groups.
5. accepts_in_progress = true only if current students qualify ("pursuing", "final year",
   "currently enrolled", "graduating in").
6. Experience: put the minimum number of years in min_years ("1-3 years" -> 1, "5+ years" -> 5).
   Set internships_count = true if the posting says internships, co-ops, research or projects count.
7. Work authorization, visas, clearances and similar go in type "other".
8. source_text must be copied word for word from the posting. Do not paraphrase it.
9. Do not invent requirements that the posting does not state.
"""


class ExtractionError(Exception):
    """Raised when the model cannot produce valid requirements."""


def _normalize(text: str) -> str:
    text = text.lower()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", text).strip()


def ground(job: JobRequirements, posting: str) -> tuple[JobRequirements, list[Requirement]]:
    """Keep only requirements whose source_text really appears in the posting."""
    haystack = _normalize(posting)
    kept, dropped = [], []
    for req in job.requirements:
        quote = _normalize(req.source_text).strip(" .;:")
        (kept if quote and quote in haystack else dropped).append(req)
    return job.model_copy(update={"requirements": kept}), dropped


# --------------------------------------------------------------------------- LLM backends

RETRY_STATUS = {429, 500, 502, 503, 504}  # busy or rate-limited: worth retrying


def _post_with_retry(url: str, attempts: int = 4, **kwargs) -> httpx.Response:
    """POST with exponential backoff (2s, 4s, 8s) when the provider is busy or rate-limited."""
    for attempt in range(attempts):
        r = httpx.post(url, **kwargs)
        if r.status_code not in RETRY_STATUS or attempt == attempts - 1:
            r.raise_for_status()
            return r
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")

def _ollama_call(posting: str, extra: str = "") -> str:
    base = os.getenv("OLLAMA_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
    body = {
        "model": model,
        "stream": False,
        "format": JobRequirements.model_json_schema(),  # Ollama enforces the JSON shape
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Job posting:\n\n{posting}{extra}"},
        ],
    }
    r = _post_with_retry(f"{base}/api/chat", json=body, timeout=180)
    return r.json()["message"]["content"]


def _openai_compatible_call(posting: str, extra: str = "") -> str:
    """Works with OpenAI, Groq, Gemini's OpenAI endpoint, OpenRouter, etc."""
    base = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    key = os.environ["LLM_API_KEY"]
    model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    schema = json.dumps(JobRequirements.model_json_schema())
    body = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT + "\nJSON schema:\n" + schema},
            {"role": "user", "content": f"Job posting:\n\n{posting}{extra}"},
        ],
    }
    r = _post_with_retry(f"{base}/chat/completions", json=body,
                         headers={"Authorization": f"Bearer {key}"}, timeout=120)
    return r.json()["choices"][0]["message"]["content"]


def _backend() -> tuple[str, Callable[[str, str], str]]:
    name = os.getenv("LLM_PROVIDER", "ollama").lower()
    if name == "ollama":
        return f"ollama:{os.getenv('OLLAMA_MODEL', 'qwen2.5:7b')}", _ollama_call
    if name in {"openai", "api", "groq", "openai_compatible"}:
        return f"api:{os.getenv('LLM_MODEL', 'llama-3.3-70b-versatile')}", _openai_compatible_call
    raise ExtractionError(f"Unknown LLM_PROVIDER '{name}'. Use 'ollama' or 'api'.")


# --------------------------------------------------------------------------- public API

CACHE_DIR = Path(os.getenv("FITCHECK_CACHE", ".cache"))


def extract(posting: str, call: Optional[Callable[[str, str], str]] = None,
            use_cache: bool = True) -> tuple[JobRequirements, list[Requirement]]:
    """Return (grounded requirements, dropped requirements) for one posting."""
    posting = posting.strip()
    if not posting:
        raise ExtractionError("The job posting is empty.")

    model_id, default_call = _backend() if call is None else ("custom", call)
    call = call or default_call

    key = hashlib.sha256(f"{PROMPT_VERSION}|{model_id}|{posting}".encode()).hexdigest()[:24]
    cache_file = CACHE_DIR / f"{key}.json"
    if use_cache and cache_file.exists():
        job = JobRequirements.model_validate_json(cache_file.read_text(encoding="utf-8"))
        return ground(job, posting)

    extra, last_error = "", None
    for _attempt in range(2):  # one retry, with the validation error shown to the model
        try:
            raw = call(posting, extra)
            job = JobRequirements.model_validate_json(raw)
            break
        except (ValidationError, json.JSONDecodeError) as err:
            last_error = err
            extra = f"\n\nYour previous answer was invalid: {str(err)[:500]}\nReturn valid JSON only."
        except httpx.HTTPError as err:
            raise ExtractionError(f"Could not reach the LLM ({model_id}): {err}") from err
    else:
        raise ExtractionError(f"The model did not return valid requirements: {last_error}")

    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(job.model_dump_json(indent=2), encoding="utf-8")
    return ground(job, posting)
