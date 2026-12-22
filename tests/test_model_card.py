from model_card import model_card


def result(mean, std):
    return {"mean": mean, "std": std, "runs": [mean] * 3}


def run(seed, alone, both, coverage, right):
    sets = {"val": 379, "challenge": 192, "chatgpt_test": 504, "new_test": 72}
    return {"seed": seed, "ensemble_weight_on_finetuned": 0.75,
            **{name: {"rows": rows, "macro_f1": alone} for name, rows in sets.items()},
            "ensemble": {name: {"macro_f1": both} for name in sets},
            "ensemble_confidence": {name: [{"threshold": 0.5, "coverage": coverage, "accuracy_when_sure": right},
                                           {"threshold": 0.6, "coverage": 0.01, "accuracy_when_sure": None}]
                                    for name in sets}}


def summary():
    return {
        "base_model": "google/muril-base-cased", "train_rows": 1493, "settings": {}, "best_seed": 21,
        "val_macro_f1": result(0.99, 0.0), "ensemble_val_macro_f1": result(0.99, 0.0),
        "challenge_macro_f1": result(0.8157, 0.0249), "ensemble_challenge_macro_f1": result(0.8601, 0.0054),
        "challenge_macro_f1_by_lang": {"en": 0.8}, "chatgpt_test_macro_f1": result(0.8696, 0.0112),
        "ensemble_chatgpt_test_macro_f1": result(0.8274, 0.0104), "new_test_macro_f1": result(0.5, 0.1),
        "ensemble_new_test_macro_f1": result(0.6, 0.2),
        "runs": [run(13, 0.11, 0.12, 0.13, 0.14), run(21, 0.7, 0.8, 0.6, 0.95), run(42, 0.15, 0.16, 0.17, 0.18)]}


def test_card_gives_the_published_runs_own_scores_beside_the_mean():
    table = [line for line in model_card(summary()).splitlines() if line.startswith("| ")]
    assert table[2:5] == [
        "| Written by Claude, like the training replies (192 replies) | 0.800 | 0.860 ± 0.005 | 0.700 |",
        "| Written by ChatGPT (504 replies) | 0.800 | 0.827 ± 0.010 | 0.700 |",
        "| new_test (72 replies) | 0.800 | 0.600 ± 0.200 | 0.700 |",
    ]
    assert table[7:] == ["| Written by Claude, like the training replies | 60% | 95% |",
                         "| Written by ChatGPT | 60% | 95% |", "| new_test | 60% | 95% |"]


def test_card_says_what_the_model_is_how_to_load_it_and_its_limits():
    card = model_card(summary(), "someone/borrower-intent")
    assert "0.990" not in card          # validation scores picked the run, so they are not a result
    assert "75% of the weight on the fine-tuned half" in card and "1,493 synthetic replies" in card
    assert "--model someone/borrower-intent" in card and "**only the fine-tuned half**" in card
    assert "confidence of 0.5" in card and "Of 3 training runs" in card
    assert "scored higher: 0.970 on ChatGPT's replies." in card         # Gemini's set was not scored here
    assert "## Limits" in card and "No real borrower" in card
