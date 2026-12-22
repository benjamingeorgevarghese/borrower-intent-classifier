"""The page Hugging Face shows with the model. train.py writes it when it saves or publishes a model.

It describes the model that is actually in the folder: MuRIL averaged with TF-IDF (Decision 1), with that run's own
scores next to the mean of all runs. It lists every test set the run scored, not only the challenge set: the same
writer (Claude) wrote that set and the training replies, so on its own it says little about other people's replies.
"""
import json
from typing import Dict, List, Optional

from build_dataset import LABELS, ROOT
from classifier import ENSEMBLE_MIN_CONFIDENCE

REPO = "https://github.com/benjamingeorgevarghese/borrower-intent-classifier"
WRITERS = {
    "challenge": "Written by Claude, like the training replies",
    "chatgpt_test": "Written by ChatGPT",
    "gemini_test": "Written by Gemini",
    "groq_test": "Written by Qwen and GPT-OSS; used to choose this model and its cut-off",
    "human_test": "Typed by a person",
}


def published_run(summary: Dict) -> Dict:
    return next(r for r in summary["runs"] if r["seed"] == summary["best_seed"])


def scored_sets(summary: Dict) -> List[str]:
    return [key[:-len("_macro_f1")] for key in summary
            if key.endswith("_macro_f1") and not key.startswith(("val_", "ensemble_"))]


def score_rows(summary: Dict) -> str:
    """One table row per test set: this model, the mean of every run, and this model's MuRIL half alone."""
    run, rows = published_run(summary), []
    for name in scored_sets(summary):
        mean = summary[f"ensemble_{name}_macro_f1"]
        rows.append(f"| {WRITERS.get(name, name)} ({run[name]['rows']} replies) "
                    f"| {run['ensemble'][name]['macro_f1']:.3f} | {mean['mean']:.3f} ± {mean['std']:.3f} "
                    f"| {run[name]['macro_f1']:.3f} |")
    return "\n".join(rows)


def cutoff_rows(summary: Dict) -> str:
    """One table row per test set: how often this model is sure at its cut-off, and how often it is then right."""
    run, rows = published_run(summary), []
    for name in scored_sets(summary):
        at = next(r for r in run["ensemble_confidence"][name] if r["threshold"] == ENSEMBLE_MIN_CONFIDENCE)
        right = "-" if at["accuracy_when_sure"] is None else f"{at['accuracy_when_sure']:.0%}"
        rows.append(f"| {WRITERS.get(name, name)} | {at['coverage']:.0%} | {right} |")
    return "\n".join(rows)


def large_model_note(summary: Dict) -> str:
    """How a large chat model did on the same sets (experiment 2), from its results file."""
    path = ROOT / "results" / "llm_gpt-oss-120b.json"
    llm = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    scores = [f"{llm[name]['macro_f1']:.3f} on ChatGPT's replies" if name == "chatgpt_test" else
              f"{llm[name]['macro_f1']:.3f} on Gemini's" for name in ("chatgpt_test", "gemini_test")
              if name in llm and name in scored_sets(summary)]
    if not scores:
        return ""
    return (f"\nA large chat model (gpt-oss-120b), given only the label rules, scored higher: {' and '.join(scores)}. "
            "This\nmodel's case is that it runs on an ordinary CPU, with no fee per call and without sending replies "
            "elsewhere.\n")


def model_card(summary: Dict, hub_repo: Optional[str] = None) -> str:
    source = hub_repo or "path/to/this/folder"
    weight = published_run(summary)["ensemble_weight_on_finetuned"]
    return f"""---
language: [en, hi, ta]
license: apache-2.0
base_model: {summary['base_model']}
pipeline_tag: text-classification
---
# Borrower reply intent classifier

Labels a borrower's reply to an EMI (loan instalment) reminder with one of: {', '.join(LABELS)}.
It reads English, Hinglish and Tanglish typed in Latin letters.

**The model has two halves:** a fine-tuned `{summary['base_model']}`, and a TF-IDF model that matches words and pieces
of words. Their probabilities are averaged, with {weight:.0%} of the weight on the fine-tuned half. Both learnt from the
same {summary['train_rows']:,} synthetic replies written with Claude. The label rules, data, code and experiments are in
the [project repository]({REPO}).

## Use it

```bash
git clone {REPO} && cd borrower-intent-classifier
pip install torch -r requirements-serve.txt
python src/predict.py --model {source} "salary aate hi bhar dunga" "wrong number"
```

`pipeline("text-classification")` and `AutoModel` load **only the fine-tuned half**. Its scores are in the last column
below. The TF-IDF half is trained again from `tfidf_train.jsonl` when the model loads, in about a second, so nothing
here is a pickle file.

## Scores

Macro F1. Of {len(summary['runs'])} training runs, this is the one with the best validation score. No training or tuning
used ChatGPT's or Gemini's replies.

| Test set | This model | Mean of {len(summary['runs'])} runs | Fine-tuned half alone |
| --- | --- | --- | --- |
{score_rows(summary)}
{large_model_note(summary)}
## When it is not sure

Below a confidence of {ENSEMBLE_MIN_CONFIDENCE} the label is `unclear`, and an agent should ask again.

| Test set | Sure of | Right when sure |
| --- | --- | --- |
{cutoff_rows(summary)}

## Limits

- All the replies are synthetic: AI models wrote them. No real borrower's reply was used, and real borrowers will say
  things these do not cover.
- Latin letters only: no Devanagari or Tamil script.
- One label per reply, and some replies cannot be labelled from the words alone. "I never applied for this loan" is a
  dispute from the borrower and a wrong number from a stranger.
- This is a portfolio project, not a product. Disputes, refusals and hardship should go to a person.
"""
