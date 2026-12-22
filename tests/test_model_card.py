from model_card import model_card


def result(mean, std):
    return {"mean": mean, "std": std, "runs": [mean] * 3}


def test_card_lists_every_test_set_and_the_limits():
    run = {name: {"rows": rows} for name, rows in (("val", 379), ("challenge", 192), ("chatgpt_test", 504), ("new_test", 72))}
    card = model_card({
        "base_model": "google/muril-base-cased", "train_rows": 1493, "settings": {},
        "val_macro_f1": result(0.99, 0.0), "ensemble_val_macro_f1": result(0.99, 0.0),
        "challenge_macro_f1": result(0.8157, 0.0249), "ensemble_challenge_macro_f1": result(0.8601, 0.0054),
        "challenge_macro_f1_by_lang": {"en": 0.8}, "chatgpt_test_macro_f1": result(0.8696, 0.0112),
        "ensemble_chatgpt_test_macro_f1": result(0.8274, 0.0104), "new_test_macro_f1": result(0.5, 0.1),
        "ensemble_new_test_macro_f1": result(0.6, 0.2), "runs": [run] * 3})
    table = [line for line in card.splitlines() if line.startswith("| ")]
    assert table[2:] == [
        "| Written by Claude, like the training replies (192 replies) | 0.816 ± 0.025 | 0.860 ± 0.005 |",
        "| Written by ChatGPT (504 replies) | 0.870 ± 0.011 | 0.827 ± 0.010 |",
        "| new_test (72 replies) | 0.500 ± 0.100 | 0.600 ± 0.200 |",
    ]
    assert "0.990" not in card          # validation scores picked the best epoch, so they are not a result
    assert "over 3 training runs" in card and "1,493 synthetic replies" in card and "## Limits" in card
