import re

from build_dataset import LABELS, LANGS, build, load_seeds
from evaluate import load_challenge, score


def norm(text):
    return " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())


def test_build_is_repeatable():
    assert build() == build()


def test_every_label_and_language_is_in_both_splits():
    train, val = build()
    for rows in (train, val):
        assert {(r["label"], r["lang"]) for r in rows} == {(l, g) for l in LABELS for g in LANGS}


def test_no_seed_sentence_is_split_across_train_and_val():
    train, val = build()
    assert not {r["group"] for r in train} & {r["group"] for r in val}


def test_no_text_is_shared_between_train_val_and_challenge():
    train, val = build()
    train_texts = {norm(r["text"]) for r in train}
    val_texts = {norm(r["text"]) for r in val}
    challenge_texts = [norm(r["text"]) for r in load_challenge()]
    assert not train_texts & val_texts
    assert not (set(challenge_texts) & (train_texts | val_texts))
    assert len(challenge_texts) == len(set(challenge_texts))


def test_seed_sentences_are_unique():
    texts = [norm(s["text"]) for s in load_seeds()]
    assert len(texts) == len(set(texts))


def test_challenge_covers_every_label_and_language_evenly():
    rows = load_challenge()
    counts = {(r["label"], r["lang"]) for r in rows}
    assert counts == {(l, g) for l in LABELS for g in LANGS}
    assert len(rows) == 8 * len(LABELS) * len(LANGS)


def test_score_of_perfect_predictions():
    gold = ["promise_to_pay", "dispute", "wrong_person"]
    result = score(gold, gold, ["en", "hinglish", "tanglish"])
    assert result["accuracy"] == 1.0
    assert result["f1_by_label"]["dispute"] == 1.0
