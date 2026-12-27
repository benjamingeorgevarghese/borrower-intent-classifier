import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402
from build_dataset import LABELS  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.delenv("MIN_CONFIDENCE", raising=False)
    with TestClient(api.app) as c:
        yield c


def test_health_and_labels(client):
    assert client.get("/health").json() == {"status": "ok", "model": "tfidf-baseline"}
    assert client.get("/labels").json() == {"labels": LABELS, "unclear_below": 0.6}


def test_predict_returns_a_label_and_all_probabilities(client):
    body = client.post("/predict", json={"texts": ["already kattiten sir", "wrong number, I am not Rahul"]}).json()
    first, second = body["predictions"]
    assert first["top_label"] == "already_paid" and second["top_label"] == "wrong_person"
    assert set(first["probabilities"]) == set(LABELS)
    assert abs(sum(first["probabilities"].values()) - 1) < 0.01
    assert body["model"] == "tfidf-baseline" and body["milliseconds"] >= 0


@pytest.mark.parametrize("payload", [{"texts": []}, {"texts": ["  "]}, {"texts": ["hi"] * 33}, {}])
def test_bad_requests_are_refused(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_low_confidence_is_unclear(monkeypatch):
    monkeypatch.setenv("MIN_CONFIDENCE", "0.999")
    with TestClient(api.app) as c:
        pred = c.post("/predict", json={"texts": ["hmm ok"]}).json()["predictions"][0]
    assert pred["label"] == "unclear" and pred["top_label"] in LABELS


def test_demo(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "fetch('/predict'" in page.text
