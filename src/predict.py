"""Label replies with a trained model.

    python src/predict.py --model model "salary aate hi bhar dunga" "wrong number"
    python src/predict.py --model yourname/borrower-intent-muril "already kattiten sir"

A reply whose top probability is below --min-confidence is reported as
"unclear", so the voice agent can ask again instead of acting on a guess.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="folder or Hugging Face repo id")
    parser.add_argument("--min-confidence", type=float, default=0.6)
    parser.add_argument("texts", nargs="+")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    with torch.no_grad():
        enc = tokenizer(args.texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
        probs = model(**enc).logits.softmax(-1).numpy()

    # A saved folder may also hold the TF-IDF model and the ensemble weight.
    folder = Path(args.model)
    if (folder / "ensemble.json").exists():
        import joblib
        w = json.loads((folder / "ensemble.json").read_text())["weight_on_finetuned"]
        tfidf = joblib.load(folder / "tfidf.joblib")
        tf = tfidf.predict_proba(args.texts)[:, [list(tfidf.classes_).index(label) for label in labels]]
        probs = w * probs + (1 - w) * tf

    for text, p in zip(args.texts, probs):
        idx = int(p.argmax())
        label = labels[idx] if p[idx] >= args.min_confidence else "unclear"
        print(f"{label:20} {float(p[idx]):.2f}  {text}")


if __name__ == "__main__":
    main()
