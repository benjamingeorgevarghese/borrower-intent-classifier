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
