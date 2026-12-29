"""Simulated transcript stress test. No speech recognizer or real calls involved."""
import argparse
import json
import random
import re

from classifier import load_classifier
from evaluate import ROOT, load_human_test, score


def transform(text, mode):
    if mode == "clean":
        return text
    words = text.split()
    rng = random.Random(text)
    if mode == "drop_one":
        if len(words) > 1:
            words.pop(rng.randrange(len(words)))
    elif mode == "join_words":
        if len(words) > 1:
            i = rng.randrange(len(words) - 1)
            words[i:i+2] = [words[i] + words[i+1]]
    elif mode == "disfluent":
        words = ["uh", words[0], *words]
    elif mode == "unpunctuated":
        return re.sub(r"[^\w\s]", "", text.lower())
    else:
        raise ValueError(mode)
    return " ".join(words)


def evaluate(clf, rows, mode):
    texts = [transform(r["text"], mode) for r in rows]
    pred = [p for i in range(0, len(rows), 32) for p in clf.predict(texts[i:i+32])]
    gold = [r["label"] for r in rows]
    metrics = score(gold, [p["top_label"] for p in pred], [r["lang"] for r in rows])
    accepted = [(g, p["label"]) for g, p in zip(gold, pred) if p["label"] != "unclear"]
    errors = sum(g != p for g, p in accepted)
    return {**{k: metrics[k] for k in ("rows", "macro_f1", "macro_f1_by_lang")},
            "changed": sum(t != r["text"] for t, r in zip(texts, rows)),
            "accepted": len(accepted), "accepted_errors": errors,
            "false_promises": sum(g != p and p == "promise_to_pay" for g, p in accepted),
            "coverage": round(len(accepted)/len(rows), 4),
            "accepted_accuracy": round(1-errors/len(accepted), 4) if accepted else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    clf = load_classifier(parser.parse_args().model)
    rows = sum([load_human_test(ROOT / "data" / f"test_{name}.txt")
                for name in ("chatgpt", "gemini")], [])
    report = {"model": clf.name, "threshold": clf.min_confidence,
              "synthetic_roleplay": evaluate(clf, load_human_test(ROOT / "data/roleplay.txt"), "clean")}
    for mode in ("clean", "unpunctuated", "disfluent", "join_words", "drop_one"):
        report[mode] = evaluate(clf, rows, mode)
    print(json.dumps(report, indent=2))
