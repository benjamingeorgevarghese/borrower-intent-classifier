# Borrower intent classifier

A small fine-tuned model that reads a borrower's reply to an EMI reminder and
says what they mean: will pay, already paid, can't pay, refuses, disputes the
amount, wrong person, call back later, or a question. It works on English,
Hinglish and Tanglish written in Latin letters, the way people type on
WhatsApp or the way speech-to-text writes Indian speech.

It is meant to sit inside a voice or chat agent for loan reminders: the agent
transcribes the reply, this model labels it in a few milliseconds on a CPU,
and the agent decides what to say next. A low-confidence reply is treated as
unclear and the agent asks again.

## Results

| Model | Challenge macro F1 | English | Hinglish | Tanglish | Validation macro F1 |
| --- | --- | --- | --- | --- | --- |
| TF-IDF + logistic regression (baseline) | 0.838 | 0.812 | 0.843 | 0.860 | 0.873 |
| Fine-tuned MuRIL | 0.820 ± 0.040 | 0.836 | 0.848 | 0.771 | 0.874 ± 0.010 |
| **MuRIL + TF-IDF ensemble** | **0.868 ± 0.002** | 0.873 | 0.858 | 0.874 | 0.904 ± 0.014 |

The challenge set is 192 replies written separately from the training data
and never trained on. Fine-tuned rows are the mean and standard deviation over
three training seeds. Macro F1 averages the F1 score of the eight labels, so
every label counts equally. Scores are from
[results/](results) and GitHub Actions run 50896805465.

- **The ensemble wins.** Averaging the two models' probabilities beats either
  one alone, and it is steady across seeds (± 0.002). The two make different
  mistakes: TF-IDF keys on word endings ("kattiten" paid, "kattiduren" will
  pay); MuRIL reads the reply as a whole. The weight between them was picked on
  the validation set only.
- **MuRIL alone is no better than the baseline here,** and it varies a lot
  between seeds. With 1,493 training rows that is not a surprise; the
  independent test set will show whether it generalises better.
- **Speed:** the fine-tuned model labels one reply in about 54 ms on a GitHub
  Actions CPU runner. One training seed takes about 16 minutes there.
- **Honest caveat:** the challenge set was also used to compare the first
  attempts (below), so it is not fully untouched. The independent test set
  from other models is the next check.

### What did not work first

| Try | Change | Challenge macro F1 |
| --- | --- | --- |
| 1 | 4 epochs at learning rate 3e-5, all weights trained | 0.765 (3 seeds) |
| 2 | Word embeddings frozen, 8 epochs at 5e-5 | 0.838 (1 seed) |
| 3 | Same, 6 epochs, 3 seeds, plus the ensemble | 0.820 alone, 0.868 ensemble |

The first run barely learned: training loss was still 1.6 after four epochs
(it starts at 2.08, the loss of a random guess between eight labels). A check
that the pretrained weights loaded, and that the tokenizer splits Hinglish and
Tanglish without unknown tokens, ruled out a broken setup. The fix was a
higher learning rate and longer training; by the end of try 2 the loss was 0.12.
MuRIL's vocabulary of 197,000 words makes up most of its 238M parameters, so
that table is frozen: it keeps what pretraining learned about rare words.


## Labels

Eight labels with a fixed tie-break order, so a reply like "no money now, but
I'll pay on the 10th" always gets the same answer (`promise_to_pay`).
[LABELS.md](LABELS.md) has the definitions and rules.

## Data

All data is synthetic. No real borrower messages were used.

| Set | Rows | How it was made |
| --- | --- | --- |
| Seed sentences | 492 | Written by hand per label and language ([data/seed](data/seed)), with slots for dates, amounts and how people address the caller |
| Train | 1,493 | Seeds filled in and roughened: lower case, no punctuation, short forms ("pls", "nalaiku"), filler words, a typo |
| Validation | 379 | The same process on a held-back fifth of the seed sentences |
| Challenge | 192 | Written separately and never trained on: longer, messier, speech-to-text style, with other words and mixed intents |

The split is by seed sentence: all copies of one sentence stay on one side,
so the validation score is not inflated by near-duplicates. Tests check that
no text is shared between train, validation and challenge.

The training and challenge sets were both written with Claude, so they may
share a style the model can lean on. [src/make_test_set.py](src/make_test_set.py)
builds an independent test set with other models through Groq, optionally
keeping only replies a second model labels the same way. Its score is
reported automatically once `data/test_groq.jsonl` exists.

## How it is trained

[src/train.py](src/train.py) is a plain PyTorch loop around Hugging Face
Transformers: tokenise each batch, forward, cross-entropy loss, backward,
AdamW step with linear warm-up and decay. After each epoch it scores the
validation set and keeps the best epoch. Each setting runs with three seeds,
and the scores are reported as mean and standard deviation.

The base model is [MuRIL](https://huggingface.co/google/muril-base-cased),
which Google trained on 17 Indian languages and on their transliterations,
which is how Hinglish and Tanglish are written. The baseline is TF-IDF on
character and word n-grams with logistic regression.

## Run it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python src/build_dataset.py      # data/train.jsonl, data/val.jsonl
python src/baseline.py           # results/baseline.json, in seconds
python -m pytest -q              # data checks and a tiny training run
```

Fine-tuning:

- **GitHub:** Actions → Train → Run workflow. Runs on a CPU runner and
  reports the scores as annotations on the run.
- **Colab:** open [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb)
  on a free T4 GPU. It can also publish the model to Hugging Face.

A test set written by any other model (ChatGPT, for example) can be added as
`data/test_<name>.txt`, one `label | lang | reply` per line. Every such file is
scored by the baseline and the Train workflow. Replies that repeat a training
text, or repeat each other, are dropped first.

Everything can also be started from a phone, in the GitHub app or a browser:

1. Add the `GROQ_API_KEY` secret (and `HF_TOKEN` to publish): repo **Settings → Secrets and variables → Actions → New repository secret**.
2. **Actions → Make test set → Run workflow** writes the independent test set, scores the baseline on it and commits it.
3. **Actions → Train → Run workflow** fine-tunes, scores every test set and commits the scores to `results/`. Fill in `hub_repo` to publish the best run to Hugging Face.

Label replies with a trained model:

```bash
python src/predict.py --model model "salary aate hi bhar dunga" "already kattiten sir"
python src/predict.py "wrong number"   # no --model: the TF-IDF baseline
```

## Serve it: HTTP API and Docker

[src/api.py](src/api.py) is a FastAPI service. `POST /predict` takes up to 32
replies and returns, for each, the label (or `unclear` below the confidence
threshold), the confidence and all eight probabilities.

```bash
uvicorn api:app --app-dir src            # TF-IDF baseline, no download
MODEL_DIR=model uvicorn api:app --app-dir src   # a folder saved by train.py --save-dir

curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"texts": ["salary aate hi bhar dunga", "wrong number"]}'
```

The [Dockerfile](Dockerfile) packages the same service (Python 3.11, CPU-only
PyTorch, a non-root user and a health check):

```bash
docker build -t borrower-intent .
docker run -p 8000:8000 borrower-intent                      # baseline
docker run -p 8000:8000 -v "$PWD/model:/model:ro" -e MODEL_DIR=/model borrower-intent
```

On every change, GitHub builds the image, starts it, waits for `/health` and
checks two labels through `/predict`. It is a demo service: there is no
authentication or rate limit, so don't expose it to the internet as it is.

## Error analysis

[results/error_analysis.md](results/error_analysis.md) shows F1 per label and
language, the most common mix-ups and a confusion matrix for each model. It is
regenerated by `python src/analyze.py` and after every Train or Make test set
run. On the challenge set, several of the baseline's errors are replies with
two intents, where the tie-break order decides: "how much is it? I'll pay by
Saturday" should be `promise_to_pay`, and the baseline reads it as a question.

## Agent demo: the classifier as a router

[src/agent_demo.py](src/agent_demo.py) runs the EMI reminder conversation as a
LangGraph graph. The reply goes to a classify node; a conditional edge picks the
next step from the label; an in-memory checkpointer keeps the state between
turns of the same call.

| Label | Next step |
| --- | --- |
| promise_to_pay | Ask for and note the date |
| already_paid | Ask for the UTR or receipt number |
| financial_hardship, refuses_to_pay, dispute | Hand over to a person |
| wrong_person | Apologise and close |
| call_back_later | Ask for a time to call back |
| asks_for_details | Send the EMI details and payment link |
| unclear (confidence below 0.6) | Ask again; hand over after two unclear replies in a row |

```bash
python src/agent_demo.py "salary aate hi bhar dunga" "ye penalty galat hai" "hmm"
python src/agent_demo.py --chat      # several replies on one call
```

By default the router is the TF-IDF baseline, so the demo needs no GPU or
download; `--model <folder>` uses a trained model instead. Money questions
(hardship, refusals, disputes) always go to a person.

## Limits

- Synthetic data only. Real borrowers will say things these sets do not cover;
  the next step is a small set of real or role-played replies, labelled by hand.
- Latin letters only. Devanagari and Tamil script are out of scope for now.
- One label per reply. Replies with two intents are resolved by the tie-break
  order, which suits an agent but loses information.
