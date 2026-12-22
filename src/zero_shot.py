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


class ZeroShot:
    """Natural-language-inference zero-shot classification, batched by hand.

    For each reply, every label description is put in TEMPLATE as a hypothesis and the
    model scores how strongly the reply entails it. A softmax over the eight entailment
    scores gives the label probabilities (the same rule as the transformers
    zero-shot pipeline with multi_label=False), but the pairs are sent in large
    padded batches, which is several times faster on a CPU."""

    def __init__(self, model_name: str = MODEL, max_len: int = 96):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        label2id = {k.lower(): v for k, v in self.model.config.label2id.items()}
        self.entail = label2id["entailment"]
        self.max_len = max_len
        self.hypotheses = [TEMPLATE.format(DESCRIPTIONS[label]) for label in LABELS]

    def predict_proba(self, texts: List[str], batch_size: int = 8) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for start in range(0, len(texts), batch_size):
                chunk = texts[start:start + batch_size]
                premises = [t for t in chunk for _ in self.hypotheses]
                hyps = self.hypotheses * len(chunk)
                enc = self.tokenizer(premises, hyps, padding=True, truncation=True, max_length=self.max_len,
                                     return_tensors="pt")
                logits = self.model(**enc).logits[:, self.entail].reshape(len(chunk), len(LABELS))
                out.append(logits.softmax(-1).numpy())
        return np.concatenate(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()

    classifier = ZeroShot(args.model)

    train = load_jsonl(ROOT / "data" / "train.jsonl")
    val = load_jsonl(ROOT / "data" / "val.jsonl")
    # No choice is made with this model, so the validation set is not needed.
    sets = [("challenge", load_challenge()), *extra_test_sets([r["text"] for r in train + val]).items()]

    result: Dict = {"model": f"zero-shot {args.model}", "training_on_our_data": "none",
                    "hypothesis_template": TEMPLATE, "label_descriptions": DESCRIPTIONS}
    for name, rows in sets:
        start = time.time()
        probs = classifier.predict_proba([r["text"] for r in rows])
        pred = [LABELS[i] for i in probs.argmax(axis=1)]
        result[name] = score([r["label"] for r in rows], pred, [r["lang"] for r in rows])
        result[name]["mistakes"] = mistakes(rows, pred)
        result[name]["seconds"] = round(time.time() - start)
        print(f"{name:13} macro F1 {result[name]['macro_f1']:.3f}  by language {result[name]['macro_f1_by_lang']}",
              flush=True)
    print(f"wrote {write_result('zero_shot_mdeberta', result)}")


if __name__ == "__main__":
    main()
