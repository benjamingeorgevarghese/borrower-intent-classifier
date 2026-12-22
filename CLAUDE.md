# Borrower intent classifier

Fine-tunes a multilingual encoder (MuRIL by default) to label a borrower's
reply to an EMI reminder with one of eight intents, in English, Hinglish and
Tanglish. Built as a portfolio project; companion to an EMI reminder voice agent.

## Layout

```
LABELS.md            the eight labels, the tie-break order, what is out of scope
data/seed/*.yaml     seed replies written by Claude, one file per label, by language
data/challenge.yaml  separate harder set, never used for training
data/train.jsonl, data/val.jsonl   built by src/build_dataset.py (committed)
data/test_groq.jsonl the choosing set (408), built by src/make_test_set.py; picked the model and its
                     cut-off (Decision 1), never train on it
data/test_chatgpt.txt, data/test_gemini.txt   independent test sets (504 each) written by other models
                     from docs/test_set_brief.md; evaluation only, never train or tune on them
src/build_dataset.py fill slots, make rough copies, split by seed sentence
src/evaluate.py      loading and scoring (macro F1 overall, by language, by label)
src/baseline.py      TF-IDF + logistic regression
src/train.py         PyTorch fine-tuning loop, several seeds, optional publish
src/model_card.py    the page Hugging Face shows with a published model
src/predict.py       label replies with a trained model
src/make_test_set.py independent test set through Groq
src/zero_shot.py     off-the-shelf multilingual model, no training
src/llm_baseline.py  a large chat model prompted with LABELS.md, through Groq (experiment 2)
src/adapt.py         experiment 1: continue MuRIL's pretraining on real Tanglish
docs/experiments.md  each experiment's plan, written before it runs, and its result
src/agent_demo.py    LangGraph demo: the classifier routes an EMI reminder conversation
src/classifier.py    one loader for the baseline or a saved model (used by api, predict, agent_demo)
src/api.py           FastAPI service: POST /predict, GET /health, GET /labels
src/analyze.py       writes results/error_analysis.md (per-label F1, mix-ups, confusion matrices)
Dockerfile           the API image; requirements-serve.txt is what it installs
results/*.json       scores; finetune_*.json come from the Train workflow
notebooks/train_colab.ipynb   same training on a free Colab GPU
```

## Running

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python src/build_dataset.py && python src/baseline.py
python -m pytest -q
python src/train.py --smoke      # tiny model, no download
```

Full training runs on GitHub (Actions → Train → Run workflow) or in Colab. Train commits its scores to
`results/`. Actions → Make test set builds `data/test_groq.jsonl` with the `GROQ_API_KEY` secret and
commits it. Both can be started from a phone; workflow logs are not readable through this session's
proxy, so they report through annotations (`::notice` / `::error`) on the run.

## Conventions

- Keep the split by seed sentence: copies of one sentence never sit on both
  sides. `tests/test_data.py` checks this and that no text is shared between
  train, validation and the challenge set.
- A new seed reply must follow the tie-break order in LABELS.md.
- Never add challenge-set sentences, or close variants of them, to the seeds.
- Report scores from `results/*.json` only. The training and challenge sets are
  synthetic; say so wherever a score is quoted.
- Rebuild `data/train.jsonl` and `data/val.jsonl` after editing seeds, and commit them.
