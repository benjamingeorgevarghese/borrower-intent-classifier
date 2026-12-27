from stress import ROOT, evaluate, load_human_test, transform
from evaluate import LABELS, LANGS, load_jsonl, norm_text


def test_roleplay_is_balanced_and_unseen():
    rows = load_human_test(ROOT / "data/roleplay.txt")
    assert len(rows) == len(LABELS) * len(LANGS)
    assert {(r["label"], r["lang"]) for r in rows} == {(l, g) for l in LABELS for g in LANGS}
    seen = {norm_text(r["text"]) for split in ("train", "val")
            for r in load_jsonl(ROOT / f"data/{split}.jsonl")}
    assert not seen.intersection(norm_text(r["text"]) for r in rows)


def test_noise_repeatable_and_nonempty():
    for mode in ("drop_one", "join_words", "unpunctuated", "disfluent"):
        assert transform("no", mode)
        text = "I cannot pay"
        assert transform(text, mode) == transform(text, mode) != text


def test_abstentions_are_excluded():
    class Stub:
        def predict(self, texts):
            return [{"top_label": "promise_to_pay", "label": label}
                    for label in ("unclear", "promise_to_pay")]
    rows = [{"text": "no", "label": "refuses_to_pay", "lang": "en"}] * 2
    result = evaluate(Stub(), rows, "clean")
    assert result["coverage"] == 0.5
    assert result["accepted_accuracy"] == 0
    assert result["false_promises"] == 1
