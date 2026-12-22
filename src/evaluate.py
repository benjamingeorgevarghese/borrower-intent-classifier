"""Shared data loading and scoring, used by the baseline and the fine-tuned model."""
import json
import re
from pathlib import Path
from typing import Dict, List, Sequence

import yaml
from sklearn.metrics import confusion_matrix, f1_score

from build_dataset import LABELS, LANGS, ROOT


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_challenge(path: Path = ROOT / "data" / "challenge.yaml") -> List[Dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    rows = []
    for label in LABELS:
        for lang in LANGS:
            for text in data[label][lang]:
                rows.append({"text": str(text), "label": label, "lang": lang})
    return rows


def load_human_test(path: Path) -> List[Dict]:
    """Replies typed by a person, one per line: label | lang | reply. Lines starting with # are skipped."""
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [x.strip() for x in line.split("|", 2)]
        if len(parts) != 3 or parts[0] not in LABELS or parts[1] not in LANGS or not parts[2]:
            raise ValueError(f"{path.name} line {n}: expected 'label | lang | reply', got {line!r}")
        rows.append({"label": parts[0], "lang": parts[1], "text": parts[2]})
    return rows


def norm_text(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())


def extra_test_sets(exclude: Sequence[str] = ()) -> Dict[str, List[Dict]]:
    """Test sets that exist only after someone adds them: data/test_groq.jsonl from
    make_test_set.py, and any data/test_<name>.txt in the "label | lang | reply" format
    (typed by hand, or written by another model such as ChatGPT).

    Replies that repeat a training or validation text (pass those texts as exclude),
    or repeat an earlier reply in the same set, are dropped, so they cannot flatter the score."""
    found = {}
    groq = ROOT / "data" / "test_groq.jsonl"
    if groq.exists():
        found["groq_test"] = load_jsonl(groq)
    for path in sorted((ROOT / "data").glob("test_*.txt")):
        if ".example" not in path.name:
            found[path.stem.replace("test_", "", 1) + "_test"] = load_human_test(path)
    seen_outside = {norm_text(t) for t in exclude}
    sets = {}
    for name, rows in found.items():
        kept, seen = [], set()
        for r in rows:
            key = norm_text(r["text"])
            if key and key not in seen and key not in seen_outside:
                seen.add(key)
                kept.append(r)
        if len(kept) < len(rows):
            print(f"{name}: dropped {len(rows) - len(kept)} of {len(rows)} replies that repeat training text "
                  f"or an earlier reply")
        sets[name] = kept
    return sets


def score(gold: Sequence[str], pred: Sequence[str], langs: Sequence[str]) -> Dict:
    """Macro F1 overall and per language, F1 per label, accuracy and the confusion matrix."""
    result = {
        "rows": len(gold),
        "macro_f1": round(float(f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)), 4),
        "accuracy": round(sum(g == p for g, p in zip(gold, pred)) / len(gold), 4),
        "f1_by_label": dict(zip(LABELS, (round(float(x), 4) for x in
                                         f1_score(gold, pred, labels=LABELS, average=None, zero_division=0)))),
        "macro_f1_by_lang": {},
        "confusion": {"labels": LABELS, "matrix": confusion_matrix(gold, pred, labels=LABELS).tolist()},
    }
    for lang in LANGS:
        idx = [i for i, l in enumerate(langs) if l == lang]
        if idx:
            result["macro_f1_by_lang"][lang] = round(float(f1_score(
                [gold[i] for i in idx], [pred[i] for i in idx], labels=LABELS, average="macro", zero_division=0)), 4)
    return result


def mistakes(rows: Sequence[Dict], pred: Sequence[str], limit: int = 30) -> List[Dict]:
    return [{"text": r["text"], "lang": r["lang"], "gold": r["label"], "pred": p}
            for r, p in zip(rows, pred) if r["label"] != p][:limit]


def write_result(name: str, result: Dict) -> Path:
    out = ROOT / "results" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def confidence_table(gold: Sequence[str], probs, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)) -> List[Dict]:
    """For each threshold: the share of replies the model is that sure about, and its accuracy on them.

    An agent can act on confident replies and ask again on the rest ("unclear"),
    so this shows the trade-off between answering more and being right more often.
    """
    import numpy as np
    probs = np.asarray(probs)
    top = probs.max(axis=1)
    pred = [LABELS[i] for i in probs.argmax(axis=1)]
    table = []
    for t in thresholds:
        kept = [i for i, p in enumerate(top) if p >= t]
        correct = sum(pred[i] == gold[i] for i in kept)
        table.append({"threshold": t, "coverage": round(len(kept) / len(gold), 4),
                      "accuracy_when_sure": round(correct / len(kept), 4) if kept else None})
    return table
