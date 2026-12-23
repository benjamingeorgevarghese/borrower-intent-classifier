"""One way to load a classifier, shared by the API, the agent demo and predict.py.

    clf = load_classifier()            # TF-IDF baseline, trained from data/train.jsonl in a second
    clf = load_classifier("model")     # a folder saved by train.py --save-dir: MuRIL averaged with TF-IDF
    clf = load_classifier("name/repo") # the same folder, downloaded from Hugging Face
    clf.predict_proba(["salary aate hi bhar dunga"])   # rows of probabilities, LABELS order
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from build_dataset import LABELS, ROOT

MIN_CONFIDENCE = 0.6           # default cut-off below which a reply is "unclear"
ENSEMBLE_MIN_CONFIDENCE = 0.5  # MuRIL + TF-IDF, the chosen model: Decision 1 in docs/experiments.md


TFIDF_TRAIN_FILE = "tfidf_train.jsonl"  # saved next to the weights by train.py


def fit_tfidf(path: Path):
    from baseline import make_model
    from evaluate import load_jsonl
    rows = load_jsonl(path)
    return make_model().fit([r["text"] for r in rows], [r["label"] for r in rows])


class Classifier:
    name = "classifier"
    min_confidence = MIN_CONFIDENCE

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def predict(self, texts: Sequence[str], min_confidence: Optional[float] = None) -> List[Dict]:
        """One dict per text: label ("unclear" below min_confidence, by default the model's own cut-off),
        confidence and all probabilities."""
        cutoff = self.min_confidence if min_confidence is None else min_confidence
        out = []
        for probs in self.predict_proba(texts):
            best = int(probs.argmax())
            conf = float(probs[best])
            out.append({
                "label": LABELS[best] if conf >= cutoff else "unclear",
                "top_label": LABELS[best],
                "confidence": round(conf, 4),
                "probabilities": {label: round(float(p), 4) for label, p in zip(LABELS, probs)},
            })
        return out


def _in_label_order(model, probs: np.ndarray) -> np.ndarray:
    out = np.zeros((probs.shape[0], len(LABELS)))
    for j, label in enumerate(model.classes_):
        out[:, LABELS.index(label)] = probs[:, j]
    return out


class TfidfClassifier(Classifier):
    name = "tfidf-baseline"

    def __init__(self, model=None):
        if model is None:
            model = fit_tfidf(ROOT / "data" / "train.jsonl")
        self.model = model

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return _in_label_order(self.model, self.model.predict_proba(list(texts)))


class FineTunedClassifier(Classifier):
    """A saved transformer, averaged with TF-IDF when the folder has an ensemble.json.

    The TF-IDF half is trained again from the replies saved with the model, which takes about a second. A saved
    scikit-learn model would be a pickle: it can run code when opened, and may not open in another version."""

    def __init__(self, folder: str, max_len: int = 64, name: Optional[str] = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder).eval()
        self.max_len = max_len
        saved = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        if saved != LABELS:
            raise ValueError(f"model labels {saved} do not match {LABELS}")
        self.tfidf, self.weight = None, 1.0
        path = Path(folder)
        if (path / "ensemble.json").exists():
            if not (path / TFIDF_TRAIN_FILE).exists():     # never fall back to half a model without saying so
                raise ValueError(f"{folder} has ensemble.json but no {TFIDF_TRAIN_FILE}; save the model again")
            self.tfidf = fit_tfidf(path / TFIDF_TRAIN_FILE)
            self.weight = float(json.loads((path / "ensemble.json").read_text())["weight_on_finetuned"])
            self.min_confidence = ENSEMBLE_MIN_CONFIDENCE
        self.name = f"{name or self.model.config.name_or_path or 'fine-tuned'}" + (" + tfidf" if self.tfidf else "")

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        with self.torch.no_grad():
            enc = self.tokenizer(list(texts), padding=True, truncation=True, max_length=self.max_len,
                                 return_tensors="pt")
            probs = self.model(**enc).logits.softmax(-1).numpy()
        if self.tfidf is not None:
            tf = _in_label_order(self.tfidf, self.tfidf.predict_proba(list(texts)))
            probs = self.weight * probs + (1 - self.weight) * tf
        return probs


def load_classifier(source: Optional[str] = None) -> Classifier:
    """`source` is a saved folder or a Hugging Face repo id; without one, the TF-IDF baseline."""
    if not source:
        return TfidfClassifier()
    if Path(source).is_dir():
        return FineTunedClassifier(source)
    from huggingface_hub import snapshot_download
    return FineTunedClassifier(snapshot_download(source), name=source)
