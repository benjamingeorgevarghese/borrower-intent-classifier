import io
import json
import re
import urllib.error

import pytest

import groq_client
import llm_baseline
from build_dataset import LABELS

ROWS = [{"text": f"reply {i}", "label": LABELS[i % 8], "lang": "en"} for i in range(45)]


def replies_in(prompt):
    return re.findall(r"^\d+\. (reply \d+)$", prompt, flags=re.M)


def test_labels_return_to_their_own_replies_after_shuffling():
    gold = {r["text"]: r["label"] for r in ROWS}
    batches = []

    def ask(prompt):
        batches.append(replies_in(prompt))
        return [gold[t] for t in batches[-1]]

    out = llm_baseline.label_rows(ROWS, "rules", ask)
    assert out["pred"] == [r["label"] for r in ROWS] and out["invalid"] == 0
    assert [len(b) for b in batches] == [20, 20, 5]
    assert batches[0] != [r["text"] for r in ROWS[:20]]


def test_wrong_length_and_unknown_labels_count_as_wrong():
    answers = iter([["dispute"] * 19, ["dispute"] * 19 + ["maybe"], []])
    out = llm_baseline.label_rows(ROWS, "rules", lambda p: next(answers))
    assert out["invalid"] == 20 + 1 + 5
    assert out["pred"].count(llm_baseline.INVALID) == 26


def test_json_list_ignores_thinking_and_bad_json():
    assert groq_client.json_list('<think>[not this]</think>\n["dispute"]') == ["dispute"]
    assert groq_client.json_list("no list") == [] and groq_client.json_list('["cut') == []


def http_429(wait):
    return urllib.error.HTTPError("u", 429, "limit", {"retry-after": wait}, io.BytesIO(b"limit"))


def test_short_limits_are_waited_out_and_daily_limits_stop(monkeypatch):
    waits = []
    monkeypatch.setattr(groq_client.time, "sleep", waits.append)
    ok = io.BytesIO(json.dumps({"choices": [{"message": {"content": "[]"}}]}).encode())
    steps = [http_429("7.66"), ok]

    def fake(*_a, **_k):
        step = steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    monkeypatch.setattr(groq_client.urllib.request, "urlopen", fake)
    assert groq_client.call("m", "p", "k") == "[]" and waits == [9]
    steps[:] = [http_429("3600")]
    with pytest.raises(groq_client.DailyLimit):
        groq_client.call("m", "p", "k")
