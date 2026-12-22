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
    assert (folder / "tfidf_train.jsonl").exists() and not list(folder.glob("*.joblib")) and (folder / "ensemble.json").exists()
    assert "| Test set | This model | Mean of 1 runs |" in (folder / "README.md").read_text(encoding="utf-8")
    clf = load_classifier(str(folder))
    probs = clf.predict_proba(["salary aate hi bhar dunga", "wrong number"])
    assert probs.shape == (2, 8) and abs(probs.sum(axis=1) - 1).max() < 1e-4
    assert clf.name.endswith("+ tfidf") and clf.min_confidence == 0.5

    # A published model is the same folder, found by its Hugging Face name: it must keep both halves.
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo: str(folder))
    hub = load_classifier("someone/borrower-intent")
    assert hub.name == "someone/borrower-intent + tfidf"
    assert (hub.predict_proba(["wrong number"]) == clf.predict_proba(["wrong number"])).all()

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import api
    monkeypatch.setenv("MODEL_DIR", str(folder))
    with TestClient(api.app) as c:
        assert c.get("/health").json()["model"].endswith("+ tfidf")
        assert c.get("/labels").json()["unclear_below"] == 0.5
        assert len(c.post("/predict", json={"texts": ["ok"]}).json()["predictions"]) == 1

    (folder / "tfidf_train.jsonl").unlink()
    with pytest.raises(ValueError, match="tfidf_train.jsonl"):
        load_classifier(str(folder))        # half a model must not load quietly


def test_the_saved_run_is_picked_by_the_chosen_model():
    from train import pick_best

    def run(seed, alone, both):
        return {"run": {"seed": seed, "val": {"macro_f1": alone}, "ensemble": {"val": {"macro_f1": both}}}}
    assert pick_best([run(1, 0.90, 0.91), run(2, 0.87, 0.93)])["run"]["seed"] == 2
    assert pick_best([run(1, 0.87, 0.93), run(2, 0.90, 0.93)])["run"]["seed"] == 2      # a tie: MuRIL's own score
