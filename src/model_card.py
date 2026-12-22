"""The page Hugging Face shows with the model. train.py writes it when it saves or publishes a model.

It lists every test set the run scored, not only the challenge set: the same writer (Claude) wrote that set and
the training replies, so on its own it says little about other people's replies.
"""
from typing import Dict

from build_dataset import LABELS

REPO = "https://github.com/benjamingeorgevarghese/borrower-intent-classifier"
WRITERS = {
    "challenge": "Written by Claude, like the training replies",
    "chatgpt_test": "Written by ChatGPT",
    "gemini_test": "Written by Gemini",
    "groq_test": "Written by other models, through Groq",
    "human_test": "Typed by a person",
}


def score_rows(summary: Dict) -> str:
    """One table row per test set: the fine-tuned model alone, then averaged with TF-IDF."""
    rows = []
    for key, alone in summary.items():
        if not key.endswith("_macro_f1") or key.startswith(("val_", "ensemble_")):
            continue
        name, both = key[:-len("_macro_f1")], summary[f"ensemble_{key}"]
        rows.append(f"| {WRITERS.get(name, name)} ({summary['runs'][0][name]['rows']} replies) "
                    f"| {alone['mean']:.3f} ± {alone['std']:.3f} | {both['mean']:.3f} ± {both['std']:.3f} |")
    return "\n".join(rows)


def model_card(summary: Dict) -> str:
    return f"""---
language: [en, hi, ta]
license: apache-2.0
base_model: {summary['base_model']}
pipeline_tag: text-classification
---
# Borrower reply intent classifier

Labels a borrower's reply to an EMI (loan instalment) reminder with one of: {', '.join(LABELS)}.
It reads English, Hinglish and Tanglish typed in Latin letters.

Fine-tuned from `{summary['base_model']}` on {summary['train_rows']:,} synthetic replies written with Claude.
The label rules, data, code and experiments are in the [project repository]({REPO}).

## Scores

Macro F1, mean ± standard deviation over {len(summary['runs'])} training runs. The weights here come from the run
with the best validation score. No training or tuning used ChatGPT's or Gemini's replies.

| Test set | This model | Averaged with a TF-IDF model |
| --- | --- | --- |
{score_rows(summary)}

## Limits

- The training replies are synthetic. Real borrowers will say things they do not cover.
- Latin letters only: no Devanagari or Tamil script.
- One label per reply, and some replies cannot be labelled from the words alone. "I never applied for this loan" is a
  dispute from the borrower and a wrong number from a stranger.
- This is a portfolio project, not a product. Disputes, refusals and hardship should go to a person.
"""
