"""Label replies with a trained model.

    python src/predict.py --model model "salary aate hi bhar dunga" "wrong number"
    python src/predict.py --model yourname/borrower-intent-muril "already kattiten sir"

A reply whose top probability is below --min-confidence is reported as
"unclear", so the voice agent can ask again instead of acting on a guess.
"""
import argparse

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
    with torch.no_grad():
        enc = tokenizer(args.texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
        probs = model(**enc).logits.softmax(-1)
    for text, p in zip(args.texts, probs):
        conf, idx = p.max(0)
        label = model.config.id2label[int(idx)] if conf >= args.min_confidence else "unclear"
        print(f"{label:20} {float(conf):.2f}  {text}")


if __name__ == "__main__":
    main()
