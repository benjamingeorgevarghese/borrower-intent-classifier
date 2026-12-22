import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent.parent


def test_adaptation_runs_end_to_end_on_a_tiny_model(tmp_path):
    from transformers import AutoModelForSequenceClassification, BertConfig, BertForMaskedLM

    sys.path.insert(0, str(ROOT / "src"))
    from train import smoke_model_and_tokenizer

    words = "naan nalaiku kattiduren padam super ah irukku semma mass thalaivar vera level bro".split()
    comments = [" ".join(words[(i + j) % len(words)] for j in range(6)) + f" {i}" for i in range(40)]
    rows = "\n".join(["text\tlabel"] + [f"{c}\tPositive" for c in comments] + ["\u0b87\u0ba4\u0bc1 \u0ba4\u0bae\u0bbf\u0bb4\u0bcd\tNegative"])
    zip_path = tmp_path / "data.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("DravidianCodeMix/tamil_train.tsv", rows)
        z.writestr("DravidianCodeMix/mal_train.tsv", "ignored\tPositive")

    _, tokenizer = smoke_model_and_tokenizer(comments)
    config = BertConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=128)
    base = tmp_path / "base"
    BertForMaskedLM(config).save_pretrained(base)
    tokenizer.save_pretrained(base)

    out = tmp_path / "adapted"
    subprocess.run([sys.executable, "src/adapt.py", "--zip", str(zip_path), "--base", str(base), "--out", str(out),
                    "--comments", "20", "--held-out", "5", "--batch-size", "8"], cwd=ROOT, check=True)
    result = json.loads((ROOT / "results" / "adapt_tanglish.json").read_text())
    (ROOT / "results" / "adapt_tanglish.json").unlink()
    assert result["train_comments"] == 20 and result["usable_comments"] == 40
    model = AutoModelForSequenceClassification.from_pretrained(out, num_labels=8)
    assert model.config.num_labels == 8
