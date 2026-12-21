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

<!-- RESULTS -->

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

Label replies with a trained model:

```bash
python src/predict.py --model model "salary aate hi bhar dunga" "already kattiten sir"
```

## Limits

- Synthetic data only. Real borrowers will say things these sets do not cover;
  the next step is a small set of real or role-played replies, labelled by hand.
- Latin letters only. Devanagari and Tamil script are out of scope for now.
- One label per reply. Replies with two intents are resolved by the tie-break
  order, which suits an agent but loses information.
