# The classifier as an HTTP API. Without a model folder it serves the TF-IDF
# baseline, trained from data/train.jsonl at start-up. To serve a trained model:
#   docker run -p 8000:8000 -v "$PWD/model:/model:ro" -e MODEL_DIR=/model borrower-intent
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf \
    MODEL_DIR= \
    MIN_CONFIDENCE=0.6

WORKDIR /app

# CPU-only torch first: the default build pulls several GB of GPU libraries.
RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY src/ src/
COPY data/train.jsonl data/train.jsonl

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
    CMD python -c "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health').status != 200)"
CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
