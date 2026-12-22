"""Small client for Groq's OpenAI-compatible API, shared by make_test_set.py and llm_baseline.py."""
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import List, Optional

BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
MAX_WAIT_S = 120  # a longer wait means a daily limit, not a per-minute one


class DailyLimit(RuntimeError):
    """The API asked for a wait so long that the day's allowance must be used up."""


def _request(path: str, key: str, body: Optional[dict] = None):
    # A plain User-Agent: some gateways refuse Python's default one.
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
               "User-Agent": "borrower-intent-classifier/1.0"}
    data = json.dumps(body).encode() if body is not None else None
    return urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers)


def call(model: str, prompt: str, key: str, temperature: float = 0.0, retries: int = 6) -> str:
    body = {"model": model, "temperature": temperature, "messages": [{"role": "user", "content": prompt}]}
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"  # keeps a run inside the free plan's daily tokens
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(_request("/chat/completions", key, body), timeout=180) as resp:
                return json.loads(resp.read())["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:400]
            if e.code != 429:
                raise RuntimeError(f"{model}: HTTP {e.code}: {detail}") from e
            wait = math.ceil(float(e.headers.get("retry-after") or 20)) + 1
            if wait > MAX_WAIT_S or attempt == retries - 1:
                raise DailyLimit(f"{model}: asked to wait {wait} s: {detail}") from e
            print(f"  rate limited, waiting {wait} s", file=sys.stderr, flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def available_models(key: str) -> List[str]:
    with urllib.request.urlopen(_request("/models", key), timeout=60) as resp:
        return [m["id"] for m in json.loads(resp.read())["data"]]


def json_list(text: str) -> List:
    """The JSON array in a model's reply, ignoring any <think> block; [] when there is none."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    match = re.search(r"\[.*\]", text, re.S)
    try:
        found = json.loads(match.group(0)) if match else []
    except ValueError:
        return []
    return found if isinstance(found, list) else []


def key_and_models(models: List[str]) -> str:
    """The API key, after checking that Groq serves every model asked for."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        sys.exit("Set GROQ_API_KEY first.")
    served = available_models(key)
    for m in models:
        if m not in served:
            sys.exit(f"Groq does not serve {m!r} now. Pick from: {', '.join(sorted(served))}")
    return key
