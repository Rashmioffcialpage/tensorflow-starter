# tensorflow-starter

Python project with [TensorFlow](https://github.com/tensorflow/tensorflow): a sentiment analysis model trained with `tf.keras`, served via a FastAPI REST API, containerized with Docker, tested with pytest, and deployable to Render.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt   # includes runtime deps + pytest/httpx
```

## Train the model

`sentiment.py` trains a text classification model (IMDB movie review sentiment):

```bash
python sentiment.py
```

Trains a Bidirectional LSTM with dropout regularization, using early stopping on validation loss (up to 20 epochs). Reports test accuracy (~87%) and saves the trained model to `sentiment_model.keras` (already committed to this repo so the API can serve it without retraining).

## Predict on your own text (CLI)

```bash
python predict.py "This movie was great" "I hated every second of it"
```

Run with no arguments to see it score a few built-in example sentences. Note: this small model struggles with negation (e.g. "did not enjoy") — a known limitation of a lightweight LSTM trained on a small dataset, not a bug.

## Run the API locally

```bash
uvicorn api:app --reload
```

- `GET /health` → `{"status": "ok"}`
- `POST /predict` with body `{"texts": ["some sentence", "another one"]}` → per-text label + score

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"texts": ["This movie was great", "I hated this film"]}'
```

## Run with Docker

```bash
docker build -t tensorflow-starter-api .
docker run -p 8000:8000 tensorflow-starter-api
```

## Tests

```bash
python -m pytest tests/ -v
```

Runs automatically on every push/PR to `main` via GitHub Actions (see `.github/workflows/ci.yml`).

## Deploy to Render

This repo includes a `render.yaml` Blueprint that defines the Dockerized web service on Render's free tier.

To deploy:

1. Go to the [Render Dashboard](https://dashboard.render.com/) and sign in (or create an account).
2. Click **New +** → **Blueprint**.
3. Connect your GitHub account and select the `tensorflow-starter` repo.
4. Render will detect `render.yaml` and provision the `tensorflow-starter-api` web service automatically.
5. Once deployed, your API will be live at `https://tensorflow-starter-api.onrender.com` (or similar) with `/health` and `/predict` reachable publicly.

Note: this step requires your own Render login and repo authorization — it can't be completed on your behalf without your credentials.
