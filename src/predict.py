"""Label replies with a trained model, or with the TF-IDF baseline when no model is given.

    python src/predict.py "salary aate hi bhar dunga" "wrong number"
    python src/predict.py --model model "already kattiten sir"
    python src/predict.py --model yourname/borrower-intent-muril "evlo kattanum"

A reply whose top probability is below --min-confidence is reported as
"unclear", so the voice agent can ask again instead of acting on a guess.
"""
import argparse

from classifier import load_classifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None, help="folder or Hugging Face repo id (default: TF-IDF baseline)")
    parser.add_argument("--min-confidence", type=float, default=None, help="default: the model's own cut-off")
    parser.add_argument("texts", nargs="+")
    args = parser.parse_args()

    clf = load_classifier(args.model)
    for text, result in zip(args.texts, clf.predict(args.texts, args.min_confidence)):
        print(f"{result['label']:20} {result['confidence']:.2f}  {text}")


if __name__ == "__main__":
    main()
