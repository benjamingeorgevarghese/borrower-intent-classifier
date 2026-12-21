"""Shared data loading and scoring, used by the baseline and the fine-tuned model."""
import json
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


def extra_test_sets() -> Dict[str, List[Dict]]:
    """Test sets that exist only after someone builds them (see make_test_set.py)."""
    path = ROOT / "data" / "test_groq.jsonl"
    return {"groq_test": load_jsonl(path)} if path.exists() else {}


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
