# Borrower intent classifier

[Try the live demo](https://huggingface.co/spaces/BenjaminGV/borrower-intent-classifier) · [Download the evaluated model](https://huggingface.co/BenjaminGV/borrower-intent-classifier)

Use fictional replies only. The Space runs in your browser. Start with TF-IDF or select **Load MuRIL + TF-IDF** for the full ensemble (about 970 MB). All evaluation data is synthetic.

A small fine-tuned model that reads a borrower's reply to an EMI reminder and
says what they mean: will pay, already paid, can't pay, refuses, disputes the
amount, wrong person, call back later, or a question. It works on English,
Hinglish and Tanglish written in Latin letters, the way people type on
WhatsApp or the way speech-to-text writes Indian speech.

It is meant to sit inside a voice or chat agent for loan reminders: the agent
transcribes the reply, the model labels it in under 100 ms on a CPU,
and the agent decides what to say next. A low-confidence reply is treated as
unclear and the agent asks again.

## Results

**The chosen model is MuRIL averaged with TF-IDF.** It was picked by a rule written down
in advance, on a set of replies used for nothing else ([Decision 1](docs/experiments.md)).

The three trained models below were fixed before the independent test sets
existed: the training data, the settings and the ensemble weight were all chosen
on Claude's data and validation set only. The two untrained models were added
afterwards.

| Model | Claude's challenge set (192) | ChatGPT's replies (504) | Gemini's replies (504) |
| --- | --- | --- | --- |
| TF-IDF + logistic regression (baseline) | 0.838 | 0.770 | 0.788 |
| Fine-tuned MuRIL | 0.806 ± 0.019 | 0.862 ± 0.018 | 0.838 ± 0.022 |
| MuRIL + TF-IDF ensemble (chosen) | 0.870 ± 0.005 | 0.857 ± 0.024 | 0.863 ± 0.008 |
| Zero-shot mDeBERTa, no training on our data | 0.428 | 0.428 | 0.407 |
| Large chat model (gpt-oss-120b) given the label rules, no training | not run | **0.970** | **0.927** |

Macro F1: the F1 score of each of the eight labels, averaged, so every label
counts equally. Fine-tuned rows are the mean and standard deviation over three
training seeds. The trained models' numbers come from one run (GitHub Actions run
51062293082, [results/finetune_muril-base-cased.json](results/finetune_muril-base-cased.json)
and [results/baseline.json](results/baseline.json)), the zero-shot row from run
51040432185 ([results/zero_shot_mdeberta.json](results/zero_shot_mdeberta.json)) and
the large model's from run 51062230973
([results/llm_gpt-oss-120b.json](results/llm_gpt-oss-120b.json)).

The ChatGPT and Gemini sets were written from [a brief](docs/test_set_brief.md) without
access to the training or challenge data, so they test whether the models learnt
the task or only Claude's way of writing. Neither was trained or tuned on.

**Is fine-tuning worth it?** It depends on what you compare it with.

*Against a small model without training, yes.* An open multilingual model used zero-shot
([MoritzLaurer/mDeBERTa-v3-base-mnli-xnli](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli),
given one plain-English description per label, written once and not tuned)
scores 0.41 to 0.43, and only 0.18 to 0.21 on Tanglish. Fine-tuning on 1,493
replies roughly doubles that.

*Against a large chat model, not for accuracy.* gpt-oss-120b, given only the rules in
[LABELS.md](LABELS.md), scores 0.970 and 0.927, 0.11 and 0.06 above the chosen model. What
the small model offers is cost and privacy: it runs on an ordinary CPU, with no fee
per call, and borrowers' words stay on the machine. How this comparison would be read
was [written down before it ran](docs/experiments.md).

**What the independent sets show:**

- **TF-IDF had learnt Claude's style.** It drops 0.05 to 0.07 when someone else
  writes the replies, because it relies on exact word and letter patterns.
- **Fine-tuned MuRIL generalises.** It beats the baseline by 0.09 on ChatGPT's
  replies and 0.05 on Gemini's. It leads in all three languages, though only
  by 0.02 to 0.03 on Tanglish, its weakest language (0.78 to 0.79). On
  Claude's own challenge set it scores below the baseline.
- **Averaging the two helps, but less clearly than on Claude's data.** The
  ensemble leads MuRIL by 0.06 on the challenge set and 0.03 on Gemini's replies,
  and is level with it on ChatGPT's (0.857 against 0.862).
- **The choice was not made on these sets.** It was made on 408 replies written by
  Qwen and GPT-OSS through Groq, where the ensemble scored 0.854 and MuRIL 0.822.
  That set's Tanglish is noisy, so it is a way to choose, not a result to quote.
- **Scores move between runs.** An earlier run with the same settings
  (50966867224) gave the ensemble 0.827 and 0.847 on the two sets, and MuRIL
  0.870 and 0.841. The ensemble's weight is picked again for each seed, which is
  part of the reason.
- **Speed:** MuRIL labels one reply in 55 to 70 ms on a GitHub Actions CPU
  runner; one training seed takes 12 to 22 minutes there.

**Where the models still fail** ([results/error_analysis.md](results/error_analysis.md)):
replies like "I have never applied for a loan with you" are labelled
`wrong_person` in ChatGPT's set, but a borrower disputing a fraudulent loan says
the same words; the reply alone cannot settle it. Clear errors remain too: a
Tanglish refusal spelt "katta maaten" (the training data spells it "maatten")
is read as hardship, and "payment ho chuka hai, kyu baar baar call kar rahe ho"
(already paid, why do you keep calling) is read as call back later.

**Confidence:** below a cut-off the reply counts as unclear and the agent asks again.
For the chosen model the cut-off is 0.5, the lowest value tested that is at least 95%
accurate on the choosing set. On the independent sets it is then sure of 56%
(ChatGPT's) and 66% (Gemini's) of replies, and right on 95% and 97% of those. So it
still asks again on more than a third of replies.

### Experiments

[docs/experiments.md](docs/experiments.md) records each experiment's plan
before it runs and its result after. Experiment 1 continued MuRIL's
pretraining on 12,000 real Tamil-English YouTube comments before fine-tuning.
The model learnt the text (masked-word loss on unseen comments fell from 7.1
to 4.0) but its Tanglish scores on the independent sets did not rise, so by
the rule set in advance it was not adopted. Experiment 2 is the large chat model above.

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
| Seed sentences | 492 | Written one by one by Claude, per label and language ([data/seed](data/seed)), with slots for dates, amounts and how people address the caller |
| Train | 1,493 | Seeds filled in and roughened: lower case, no punctuation, short forms ("pls", "nalaiku"), filler words, a typo |
| Validation | 379 | The same process on a held-back fifth of the seed sentences |
| Challenge | 192 | Written separately and never trained on: longer, messier, speech-to-text style, with other words and mixed intents |
| Independent tests | 504 + 504 | Written by ChatGPT and Gemini from a brief; used only for the final scores |
| Choosing set | 408 | Written by Qwen and GPT-OSS; used only to pick the model and its cut-off |

The split is by seed sentence: all copies of one sentence stay on one side,
so the validation score is not inflated by near-duplicates. Tests check that
no text is shared between train, validation and challenge.

The training and challenge sets were both written with Claude, so they may
share a style the model can lean on. [src/make_test_set.py](src/make_test_set.py)
wrote the choosing set, [data/test_groq.jsonl](data/test_groq.jsonl): 480 replies by Qwen
and GPT-OSS through Groq, of which the 408 that a second model labelled the same way
were kept.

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
3. **Actions → Train → Run workflow** fine-tunes, scores every test set and commits the scores to `results/`. Fill in `hub_repo` to publish the run with the best validation score (of MuRIL + TF-IDF, the chosen model) to Hugging Face.

Label replies with a trained model:

```bash
python src/predict.py --model model "salary aate hi bhar dunga" "already kattiten sir"
python src/predict.py --model yourname/your-repo "wrong number"   # a published model
python src/predict.py "wrong number"   # no --model: the TF-IDF baseline
```

A saved model is a folder with MuRIL's weights and `tfidf_train.jsonl`, the replies the TF-IDF half is trained on again
when the model loads (about a second). Loading only the weights with `AutoModel` gives MuRIL alone, not the chosen model.

## Serve it: HTTP API and Docker

[src/api.py](src/api.py) is a FastAPI service. `POST /predict` takes up to 32
replies and returns, for each, the label (or `unclear` below the confidence
threshold), the confidence and all eight probabilities.

```bash
uvicorn api:app --app-dir src            # TF-IDF baseline, no download
MODEL_DIR=model uvicorn api:app --app-dir src   # a folder saved by train.py --save-dir, or a Hugging Face repo id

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
| unclear (confidence below 0.5 for the chosen model, 0.6 for the baseline) | Ask again; hand over after two unclear replies in a row |

```bash
python src/agent_demo.py "salary aate hi bhar dunga" "ye penalty galat hai" "hmm"
python src/agent_demo.py --chat      # several replies on one call
```

By default the router is the TF-IDF baseline, so the demo needs no GPU or
download; `--model <folder>` uses a trained model instead. Money questions
(hardship, refusals, disputes) always go to a person.

## Limits

- Synthetic data only, all written by AI models. Real
  borrowers will say things these sets do not cover; the next step is a small
  set of real or role-played replies, labelled by hand.
- Latin letters only. Devanagari and Tamil script are out of scope for now.
- One label per reply. Replies with two intents are resolved by the tie-break
  order, which suits an agent but loses information.

## Simulated transcript errors

Run `python src/stress.py` for the baseline or `python src/stress.py --model model`
for a saved ensemble. Train also includes the ensemble report in its results
artifact. Leave hub_repo empty for an evaluation-only run before publication.

The test compares the same 1,008 synthetic ChatGPT and Gemini replies under
four separate changes. It removes punctuation and lowercases, adds a hesitation
and repeats the first word, merges a word pair, or deletes one word. Each
score compares the prediction to the original intended meaning, even when a
lost word such as "not" makes that meaning impossible to recover.

Macro F1 uses every top prediction. Coverage, accepted errors and false
promises use the model's confidence cutoff. A false promise means a reply
with another gold label was accepted as a promise to pay.

The 24 additional [synthetic role-play examples](data/roleplay.txt) cover
each language and intent once. These are diagnostic examples with related
scenarios across languages. Neither test measures real speech recognition
quality or validates performance on human conversations.

## Interactive demo

Run `uvicorn api:app --app-dir src` and open http://127.0.0.1:8000/.
The default is TF-IDF. To run the published MuRIL + TF-IDF ensemble locally, use
`MODEL_DIR=BenjaminGV/borrower-intent-classifier uvicorn api:app --app-dir src`.
Use fictional text only. The page shows the active model, top three scores,
confidence cutoff and inference time. It performs no account actions.

### Evaluated ensemble

[Training run 52154561678](https://github.com/benjamingeorgevarghese/borrower-intent-classifier/actions/runs/52154561678)
selected one checkpoint by validation score. Its [stress report](results/stress_ensemble.json)
uses a 0.5 cutoff. The earlier three-seed comparison above describes a separate run.

| Simulated condition | Macro F1 | Accepted out of 1,008 | Errors among accepted | False promises |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.868 | 641 | 22 | 1 |
| Lowercase without punctuation | 0.867 | 641 | 22 | 1 |
| Hesitation and repetition | 0.862 | 608 | 21 | 1 |
| Two words joined | 0.834 | 596 | 27 | 1 |
| One word missing | 0.849 | 591 | 28 | 2 |

The model accepted 18 of 24 additional role-play replies and got two of those
wrong. Confirm payment commitments explicitly. These synthetic tests do not
establish performance on real calls.
