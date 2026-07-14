from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from sentiment_lib import build_word_index, load_model, predict_scores

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model()
    state["word_index"] = build_word_index()
    yield
    state.clear()


app = FastAPI(title="Sentiment Analysis API", lifespan=lifespan)


class PredictRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=32)


class Prediction(BaseModel):
    text: str
    label: str
    score: float


class PredictResponse(BaseModel):
    predictions: list[Prediction]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    scores = predict_scores(state["model"], state["word_index"], request.texts)
    predictions = [
        Prediction(text=text, label="positive" if score >= 0.5 else "negative", score=score)
        for text, score in zip(request.texts, scores)
    ]
    return PredictResponse(predictions=predictions)
