"""Write an independent test set with other models through Groq.

The training replies and the challenge set were written by Claude. To check
that the classifier is not just learning one writer's style, this script asks
different models (served by Groq) to write fresh replies for each label and
language. Optionally a second model labels every reply without seeing the
intended label, and only replies where both agree are kept.

    export GROQ_API_KEY=...
    python src/make_test_set.py --dry-run         # shows how many requests it will make
    python src/make_test_set.py --check-with openai/gpt-oss-120b

Writes data/test_groq.jsonl. baseline.py and train.py score it automatically
when it exists. Read through it before you trust it.

Groq's free tier allows a limited number of requests per day per model, so
run this on a day you are not also running the RAG project's full evals.
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List

from build_dataset import LABELS, LANGS, ROOT

BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
LANG_NAMES = {
    "en": "English, as Indians type it on WhatsApp or as speech-to-text writes it",
    "hinglish": "Hinglish: Hindi and English mixed, written in Latin letters",
    "tanglish": "Tanglish: Tamil and English mixed, written in Latin letters",
}
DEFAULT_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"]


def call(model: str, prompt: str, key: str, retries: int = 4) -> str:
    body = json.dumps({"model": model, "temperature": 1.0,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    for attempt in range(retries):
        req = urllib.request.Request(f"{BASE_URL}/chat/completions", data=body, headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read())["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < retries - 1:
                wait = int(e.headers.get("retry-after") or 20)
                print(f"  rate limited, waiting {wait} s", file=sys.stderr)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("unreachable")


def available_models(key: str) -> List[str]:
    req = urllib.request.Request(f"{BASE_URL}/models", headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return [m["id"] for m in json.loads(resp.read())["data"]]


def json_list(text: str) -> List:
    match = re.search(r"\[.*\]", text, re.S)
    return json.loads(match.group(0)) if match else []


def write_prompt(rules: str, label: str, lang: str, n: int) -> str:
    return f"""You are helping build a test set for a classifier of borrowers' replies to EMI
(loan instalment) reminder calls and messages in India.

The labels and their rules:
{rules}

Write {n} different realistic replies that a borrower might give, all with the label
"{label}", in {LANG_NAMES[lang]}.
Vary them: short and long, polite and rude, clean and messy spelling, different
reasons and situations. Do not copy the examples above. Each reply must clearly
have the label "{label}" under the rules.

Answer with a JSON array of {n} strings and nothing else."""


def check_prompt(rules: str, replies: List[str]) -> str:
    numbered = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(replies))
    return f"""Label each borrower reply to an EMI reminder with exactly one label.

{rules}

Replies:
{numbered}

Answer with a JSON array of {len(replies)} label strings, in order, and nothing else."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="models that write replies")
    parser.add_argument("--per-call", type=int, default=10, help="replies per label, language and model")
    parser.add_argument("--check-with", default=None, help="model that labels the replies blind")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rules = (ROOT / "LABELS.md").read_text(encoding="utf-8")
    writes = len(args.models) * len(LABELS) * len(LANGS)
    checks = -(-writes * args.per_call // 20) if args.check_with else 0
    print(f"{writes} requests to write replies, {checks} to check them, "
          f"about {writes * args.per_call} replies before checking")
    if args.dry_run:
        print(write_prompt(rules, LABELS[0], LANGS[1], args.per_call))
        return

    key = os.environ.get("GROQ_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("Set GROQ_API_KEY first.")
    served = available_models(key)
    for m in args.models + ([args.check_with] if args.check_with else []):
        if m not in served:
            sys.exit(f"Groq does not serve {m!r} now. Pick from: {', '.join(sorted(served))}")

    rows: List[Dict] = []
    for model in args.models:
        for label in LABELS:
            for lang in LANGS:
                replies = [str(r).strip() for r in json_list(call(model, write_prompt(rules, label, lang, args.per_call), key))]
                rows += [{"text": r, "label": label, "lang": lang, "writer": model} for r in replies if r]
                print(f"{model} {label} {lang}: {len(replies)}")

    if args.check_with:
        for start in range(0, len(rows), 20):
            chunk = rows[start:start + 20]
            labels = json_list(call(args.check_with, check_prompt(rules, [r["text"] for r in chunk]), key))
            for row, got in zip(chunk, labels + [None] * (len(chunk) - len(labels))):
                row["checker_label"] = got
        agreed = [r for r in rows if r.get("checker_label") == r["label"]]
        print(f"checker agreed on {len(agreed)} of {len(rows)} replies ({len(agreed) / len(rows):.0%})")
        rows = agreed

    seen, unique = set(), []
    for r in rows:
        k = r["text"].lower()
        if k not in seen:
            seen.add(k)
            unique.append(r)
    out = ROOT / "data" / "test_groq.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in unique), encoding="utf-8")
    print(f"wrote {len(unique)} replies to {out}")


if __name__ == "__main__":
    main()
