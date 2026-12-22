"""TF-IDF and logistic regression: the score the fine-tuned model has to beat.

Character n-grams cope with loose spelling ("naalaikku", "nalaiku"), which
matters for Hinglish and Tanglish typed in Latin letters. Trains in seconds on a CPU.

    python src/baseline.py
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from build_dataset import ROOT
from evaluate import extra_test_sets, load_challenge, load_jsonl, mistakes, score, write_result


def make_model():
    features = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True),
    )
    return make_pipeline(features, LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))


def main() -> None:
    train = load_jsonl(ROOT / "data" / "train.jsonl")
    val = load_jsonl(ROOT / "data" / "val.jsonl")
    challenge = load_challenge()

    model = make_model()
    model.fit([r["text"] for r in train], [r["label"] for r in train])

    result = {"model": "tfidf-char-word + logistic regression", "train_rows": len(train)}
    seen = [r["text"] for r in train + val]
    for name, rows in [("val", val), ("challenge", challenge), *extra_test_sets(seen).items()]:
        pred = list(model.predict([r["text"] for r in rows]))
        result[name] = score([r["label"] for r in rows], pred, [r["lang"] for r in rows])
        result[name]["mistakes"] = mistakes(rows, pred)
        print(f"{name:9} macro F1 {result[name]['macro_f1']:.3f}  by language {result[name]['macro_f1_by_lang']}")
    print(f"wrote {write_result('baseline', result)}")


if __name__ == "__main__":
    main()
