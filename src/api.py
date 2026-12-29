"""HTTP API: label borrower replies.

    uvicorn api:app --app-dir src                     # TF-IDF baseline, no download
    MODEL_DIR=model uvicorn api:app --app-dir src     # a folder saved by train.py --save-dir, or a Hugging Face repo id

    curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \\
         -d '{"texts": ["salary aate hi bhar dunga", "wrong number"]}'

Settings come from the environment: MODEL_DIR (empty = TF-IDF baseline) and
MIN_CONFIDENCE (below it the label is "unclear"; default: the model's own cut-off,
0.5 for MuRIL + TF-IDF and 0.6 otherwise).
"""
import os
import time
from contextlib import asynccontextmanager
from typing import Dict, List

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from build_dataset import LABELS
from classifier import load_classifier

MAX_TEXTS = 32
MAX_CHARS = 500

state: Dict = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load once at start-up, so /health passes only when the model is ready.
    state["classifier"] = load_classifier(os.getenv("MODEL_DIR") or None)
    state["min_confidence"] = float(os.getenv("MIN_CONFIDENCE") or state["classifier"].min_confidence)
    yield
    state.clear()


app = FastAPI(title="Borrower intent classifier", version="1.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=MAX_TEXTS,
                             description=f"1 to {MAX_TEXTS} borrower replies")

    @field_validator("texts")
    @classmethod
    def no_blank_replies(cls, texts: List[str]) -> List[str]:
        if any(not t.strip() for t in texts):
            raise ValueError("replies must not be blank")
        return texts


class Prediction(BaseModel):
    text: str
    label: str
    top_label: str
    confidence: float
    probabilities: Dict[str, float]


class PredictResponse(BaseModel):
    model: str
    min_confidence: float
    milliseconds: float
    predictions: List[Prediction]


@app.get("/health")
def health() -> Dict:
    return {"status": "ok", "model": state["classifier"].name}


@app.get("/labels")
def labels() -> Dict:
    return {"labels": LABELS, "unclear_below": state["min_confidence"]}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    # Long inputs are cut, not refused: the model reads at most 64 tokens anyway.
    texts = [t.strip()[:MAX_CHARS] for t in request.texts]
    start = time.perf_counter()
    results = state["classifier"].predict(texts, state["min_confidence"])
    elapsed = round((time.perf_counter() - start) * 1000, 1)
    return PredictResponse(
        model=state["classifier"].name,
        min_confidence=state["min_confidence"],
        milliseconds=elapsed,
        predictions=[Prediction(text=t, **r) for t, r in zip(texts, results)],
    )


@app.get("/", include_in_schema=False)
def demo():
    from pathlib import Path
    from fastapi.responses import FileResponse
    return FileResponse(Path(__file__).with_name("demo.html"))
