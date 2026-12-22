# Experiments

Each experiment is written down here before it runs: the question, the exact
settings, and what result would count as a gain. Results are added afterwards,
whatever they show.

## Experiment 1: teach MuRIL real Tanglish before fine-tuning

Registered 22 Dec 2026, before any run.

**Question.** Tanglish is the fine-tuned model's weakest language. Does
continuing MuRIL's pretraining on real Tamil-English text, before fine-tuning
on our 8 labels, raise its Tanglish scores on replies from other writers?

**Why it might work.** Our Tanglish training replies are synthetic and use one
writer's spellings ("maatten", "kattiduren"). Real comments spell the same words
many ways ("maaten", "katturen"). Continued pretraining with the masked-word
objective MuRIL was built with (hide 15% of word pieces, predict them) exposes
the model to those spellings without needing labels. This is domain-adaptive
pretraining (Gururangan et al., 2020).

**Data.** Tamil-English YouTube comments from DravidianCodeMix (Chakravarthi et
al., 2022; [Zenodo record 4750858](https://zenodo.org/record/4750858),
CC BY 4.0). Labels are ignored. Only comments mostly in Latin letters with 3 to
60 words are kept, duplicates and any text equal to one of our replies are
dropped, and 12,000 are drawn at random (seed 13), plus 500 more held out. The
data is downloaded during the run and not committed.

**Step 1, adaptation** (`src/adapt.py`): 1 pass over the 12,000 comments,
learning rate 5e-5 with 10% warm-up, batch 32, at most 64 word pieces, word
embeddings frozen (as in our fine-tuning). The masked-word loss on the 500
held-out comments is measured before and after, to confirm the model adapted.

**Step 2, fine-tuning**: exactly the settings of the reported MuRIL run (6
epochs, learning rate 5e-5, batch 16, word embeddings frozen, seeds 13, 21 and
42, best epoch picked on validation), starting from the adapted model.

**Reference** (reported run 50966867224, MuRIL alone, mean ± std over seeds):

| Test set | Tanglish | All languages |
| --- | --- | --- |
| ChatGPT's replies | 0.816 ± 0.024 | 0.870 ± 0.011 |
| Gemini's replies | 0.771 ± 0.042 | 0.841 ± 0.020 |

**What counts as a gain.** Tanglish macro F1 higher on both the ChatGPT and
the Gemini sets by more than that set's reference standard deviation, and the
all-language macro F1 not lower by more than its standard deviation on either.
Anything else is reported as no clear effect. Runs on GitHub's CPUs are not
exactly repeatable, so smaller differences are noise.

**What it does not decide.** Whether the adapted model replaces the current one
is decided on the choosing set (`data/test_human.txt`), not on these test sets.

**Not in this experiment.** Hinglish. It is already the stronger of the two
code-mixed languages, and the large real Hinglish corpus (L3Cube-HingCorpus,
52.9M tweets) needs a separate download and sampling plan.

**Result** (GitHub Actions run 50992962838; `results/adapt_tanglish.json`,
`results/finetune_muril_tanglish_adapted.json`): **no gain. Not adopted.**

Step 1 worked as a language-learning step. 41,926 usable comments were found
in the Tamil files, 12,000 were used, and the masked-word loss on the 500
held-out comments fell from 7.14 to 4.00, so the model did get much better at
predicting real Tanglish text. The pass took 77 minutes.

Step 2, MuRIL alone, mean ± std over seeds 13, 21, 42:

| Test set | Measure | Reference | Adapted | Change |
| --- | --- | --- | --- | --- |
| ChatGPT's replies | Tanglish | 0.816 ± 0.024 | 0.787 ± 0.025 | -0.029 |
| ChatGPT's replies | All languages | 0.870 ± 0.011 | 0.854 ± 0.008 | -0.016 |
| Gemini's replies | Tanglish | 0.771 ± 0.042 | 0.775 ± 0.016 | +0.004 |
| Gemini's replies | All languages | 0.841 ± 0.020 | 0.838 ± 0.002 | -0.003 |
| Claude's challenge set | All languages | 0.816 ± 0.025 | 0.830 ± 0.004 | +0.014 |

By the rule set before the run, this is not a gain: Tanglish did not rise on
either independent set by more than the reference spread, and on ChatGPT's
replies both Tanglish and the overall score fell by more than it. The adapted
model was steadier across seeds (spreads of 0.002 to 0.008 overall, against
0.011 to 0.020), and it scored higher on Claude's own challenge set, but that
set shares the training data's writer and is not the test that matters.

Likely reasons, untested: YouTube film comments ("padam semma mass") share
little vocabulary with loan replies; the word embeddings stayed frozen, so new
spellings could not get vectors of their own; and one pass over 12,000
comments is small. A second attempt would need its own plan written here
first, not a tweak chosen after seeing these numbers.

## Experiment 2: could a prompted large model do this without any training?

Registered 22 Dec 2026, before any run.

**Question.** A company could skip fine-tuning and ask a large chat model to
label each reply. How does that compare on the independent test sets?

**Set-up** (`src/llm_baseline.py`). `openai/gpt-oss-120b` through Groq,
temperature 0, low reasoning effort. The prompt holds all of LABELS.md and 20
replies at a time. The test files are sorted by label, so the replies are
shuffled first (seed 13). One attempt, no prompt tuning. A missing or invalid
label, or a list of the wrong length, counts as wrong.

**Compared with** the reported MuRIL run (50966867224): 0.870 ± 0.011 on
ChatGPT's replies and 0.841 ± 0.020 on Gemini's.

**How it will be read.** The large model is better on a set if it beats MuRIL's
mean by more than MuRIL's standard deviation there, worse if it falls short by
more than that, and level otherwise. A better large model is a likely outcome
and does not make fine-tuning pointless: MuRIL runs offline on a CPU in under
100 ms with no per-call cost and no borrower data leaving the machine. The
result decides how the project is described, not which test numbers are kept.

**Known bias.** The large model is OpenAI's, and so is the writer of the
ChatGPT set, which may favour it there. Gemini's set has no such link.

**Result** (GitHub Actions run 51062230973; `results/llm_gpt-oss-120b.json`): **the large model is better on both
sets.** All 1,008 answers were usable.

| Test set | Measure | MuRIL alone | gpt-oss-120b | Change |
| --- | --- | --- | --- | --- |
| ChatGPT's replies | All languages | 0.870 ± 0.011 | 0.970 | +0.100 |
| ChatGPT's replies | Tanglish | 0.816 | 0.946 | +0.130 |
| Gemini's replies | All languages | 0.841 ± 0.020 | 0.927 | +0.086 |
| Gemini's replies | Tanglish | 0.771 | 0.838 | +0.067 |

Both gaps are several times MuRIL's spread, so by the rule set before the run the large model is better. The gap on
Gemini's set, which has no link to OpenAI, shows that the known bias is not the whole reason.

So when accuracy is all that matters, prompting a large model is the better choice. The case for the small model is
cost and privacy: it runs on an ordinary CPU, with no fee per call, and borrowers' words stay on the machine. Speed was
not compared fairly: a request of 20 replies took 1.1 to 1.2 seconds through Groq, and single replies were not timed.

## Decision 1: MuRIL alone or the MuRIL + TF-IDF ensemble?

Registered 22 Dec 2026, before the choosing set existed.

The two models each win on some test sets, and choosing by those scores would
spend the test sets. The choice is made on a separate **choosing set** instead:

- `data/test_human.txt` if it has at least 72 replies (typed by a native
  Hinglish and Tanglish speaker), otherwise `data/test_groq.jsonl`.
- The model with the higher macro F1, averaged over seeds 13, 21 and 42, is
  chosen. If they are within 0.01, MuRIL alone is chosen, as it is simpler.
- The "unclear" cut-off is the lowest threshold in the confidence table (0.5 to
  0.9) at which the chosen model is at least 95% accurate on the choosing set.
- ChatGPT's and Gemini's sets play no part. They stay the final test.

**The choosing set**, noted 22 Dec 2026 before any fine-tuned model was scored on it. `data/test_groq.jsonl` holds 408
replies written by `qwen/qwen3.8-27b` and `openai/gpt-oss-20b` (run 51059738840). `openai/gpt-oss-120b` labelled all
480 without seeing the intended label, and only the 85% where it agreed were kept. None repeats a training text.

- `refuses_to_pay` has the fewest replies (37) and `call_back_later` the most (60). Macro F1 weighs them equally.
- Its Tanglish is weaker than ChatGPT's and Gemini's: some replies are not natural Tamil. The rule above stays as it
  is, but this set is a way to choose, not a result to quote.

**Outcome** (Train run 51062293082): **the MuRIL + TF-IDF ensemble, with a cut-off of 0.5.**

| Model | Macro F1 on the choosing set | Seeds 13, 21, 42 |
| --- | --- | --- |
| MuRIL alone | 0.822 ± 0.022 | 0.844, 0.800, 0.820 |
| MuRIL + TF-IDF ensemble | **0.854 ± 0.018** | 0.860, 0.834, 0.868 |

- The ensemble leads by 0.032, more than the 0.01 the rule asks for, and with every seed.
- At 0.5 it is 95.6% accurate on the replies it is sure of, so 0.5, the lowest threshold in the table, is the cut-off.
  It is sure of 63% of the choosing set and would ask again on the other 37%.
- The run retrained both models, so their test scores moved too; the README reports this run. The ensemble moved most
  (0.827 to 0.857 on ChatGPT's replies, 0.847 to 0.863 on Gemini's). Its weight is picked on validation for each
  seed: this time all three seeds gave MuRIL half the weight, last time two of them gave it a quarter.
- `results/finetune_muril-base-cased.json` now holds this run. The reference numbers in experiments 1 and 2 are from
  run 50966867224 and stay as they were; that file is in the git history.
