"""Zero-shot baseline: an open multilingual model labels replies with no training on our data.

It answers the question "is fine-tuning worth it, or would an off-the-shelf model do?".
The model is MoritzLaurer/mDeBERTa-v3-base-mnli-xnli (MIT licence), a natural-language
inference model: for each reply it scores how well each label description below fits.

The label descriptions were written once from LABELS.md, before this script was run on
any data, and must not be reworded to raise the scores on the test sets.

    python src/zero_shot.py              # needs the model download (about 1 GB)
"""
import argparse
import time
from typing import Dict, List

import numpy as np

from build_dataset import LABELS, ROOT
from evaluate import extra_test_sets, load_challenge, load_jsonl, mistakes, score, write_result

MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
TEMPLATE = "In this reply, the person {}."
DESCRIPTIONS = {
    "promise_to_pay": "promises to pay the instalment by a certain time",
    "already_paid": "says the instalment has already been paid",
    "financial_hardship": "says they cannot pay now because they have no money",
    "refuses_to_pay": "refuses to pay",
    "dispute": "says the amount, the charges or the loan are wrong",
    "wrong_person": "says they are not the borrower or that it is a wrong number",
    "call_back_later": "asks to be called back later because they are busy",
    "asks_for_details": "asks for details about the loan or how to pay",
}


def predict_proba(classifier, texts: List[str], batch_size: int = 16) -> np.ndarray:
    descriptions = [DESCRIPTIONS[label] for label in LABELS]
    out = np.zeros((len(texts), len(LABELS)))
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        results = classifier(chunk, descriptions, hypothesis_template=TEMPLATE, multi_label=False)
        if isinstance(results, dict):
            results = [results]
        for i, r in enumerate(results):
            for description, s in zip(r["labels"], r["scores"]):
                out[start + i, descriptions.index(description)] = s
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    from transformers import pipeline
    classifier = pipeline("zero-shot-classification", model=args.model, device=-1)

    train = load_jsonl(ROOT / "data" / "train.jsonl")
    val = load_jsonl(ROOT / "data" / "val.jsonl")
    sets = [("val", val), ("challenge", load_challenge()),
            *extra_test_sets([r["text"] for r in train + val]).items()]

    result: Dict = {"model": f"zero-shot {args.model}", "training_on_our_data": "none",
                    "hypothesis_template": TEMPLATE, "label_descriptions": DESCRIPTIONS}
    for name, rows in sets:
        start = time.time()
        probs = predict_proba(classifier, [r["text"] for r in rows])
        pred = [LABELS[i] for i in probs.argmax(axis=1)]
        result[name] = score([r["label"] for r in rows], pred, [r["lang"] for r in rows])
        result[name]["mistakes"] = mistakes(rows, pred)
        result[name]["seconds"] = round(time.time() - start)
        print(f"{name:13} macro F1 {result[name]['macro_f1']:.3f}  by language {result[name]['macro_f1_by_lang']}",
              flush=True)
    print(f"wrote {write_result('zero_shot_mdeberta', result)}")


if __name__ == "__main__":
    main()
