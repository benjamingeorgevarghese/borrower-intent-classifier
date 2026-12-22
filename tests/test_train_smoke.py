import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent.parent


def test_training_runs_end_to_end_on_a_tiny_model():
    subprocess.run([sys.executable, "src/build_dataset.py"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "src/train.py", "--smoke"], cwd=ROOT, check=True)
    result = json.loads((ROOT / "results" / "smoke.json").read_text())
    assert 0.0 <= result["challenge_macro_f1"]["mean"] <= 1.0
    assert result["runs"][0]["epochs"][0]["epoch"] == 1
    assert result["latency_ms_cpu_one_reply"] > 0


def test_saved_model_loads_for_prediction_and_the_api(tmp_path, monkeypatch):
    from classifier import load_classifier
    folder = tmp_path / "model"
    subprocess.run([sys.executable, "src/build_dataset.py"], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "src/train.py", "--smoke", "--save-dir", str(folder)], cwd=ROOT, check=True)
    assert (folder / "tfidf.joblib").exists() and (folder / "ensemble.json").exists()
    assert "| Test set | This model |" in (folder / "README.md").read_text(encoding="utf-8")
    clf = load_classifier(str(folder))
    probs = clf.predict_proba(["salary aate hi bhar dunga", "wrong number"])
    assert probs.shape == (2, 8) and abs(probs.sum(axis=1) - 1).max() < 1e-4
    assert clf.name.endswith("+ tfidf") and clf.min_confidence == 0.5

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import api
    monkeypatch.setenv("MODEL_DIR", str(folder))
    with TestClient(api.app) as c:
        assert c.get("/health").json()["model"].endswith("+ tfidf")
        assert c.get("/labels").json()["unclear_below"] == 0.5
        assert len(c.post("/predict", json={"texts": ["ok"]}).json()["predictions"]) == 1
