import re

from build_dataset import LABELS, LANGS, build, load_seeds
from evaluate import confidence_table, extra_test_sets, load_challenge, load_human_test, score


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


def test_hand_typed_test_file_format(tmp_path):
    f = tmp_path / "test_human.txt"
    f.write_text("# comment\npromise_to_pay | tanglish | salary vandhadhum kattiduren\n\nwrong_person | en | wrong no\n")
    rows = load_human_test(f)
    assert [r["label"] for r in rows] == ["promise_to_pay", "wrong_person"]


def test_extra_test_sets_load_and_drop_repeats(tmp_path, monkeypatch):
    import evaluate
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "test_other.txt").write_text(
        "wrong_person | en | Wrong number.\n"
        "wrong_person | en | wrong number\n"
        "dispute | hinglish | ye charge maine kabhi nahi liya\n")
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    sets = evaluate.extra_test_sets(exclude=["wrong number!"])
    assert [r["text"] for r in sets["other_test"]] == ["ye charge maine kabhi nahi liya"]


def test_committed_extra_test_files_are_well_formed():
    train, val = build()
    for name, rows in extra_test_sets([r["text"] for r in train + val]).items():
        assert rows, name


def test_confidence_table():
    gold = ["promise_to_pay", "dispute"]
    probs = [[0.9] + [0.1 / 7] * 7, [0.55, 0.45] + [0.0] * 6]
    table = {row["threshold"]: row for row in confidence_table(gold, probs, thresholds=(0.5, 0.8))}
    assert table[0.5] == {"threshold": 0.5, "coverage": 1.0, "accuracy_when_sure": 0.5}
    assert table[0.8] == {"threshold": 0.8, "coverage": 0.5, "accuracy_when_sure": 1.0}
