"""
FastAPI scoring service — the "real" production endpoint that Phases 1/2
faked by just calling model.predict_proba() in the same process.

Loads the trained XGBoost model and chosen threshold ONCE at startup (not
per-request — that would be needlessly slow and is not how you'd run this
for real). Exposes:

  POST /score   body = the 7 features for one transaction
                returns fraud_probability + a block/allow decision

Feature computation still happens in consumer.py (via RedisFeatureStore) —
this service only does the last step: turn features into a decision. That
split mirrors a real system, where the scoring service usually doesn't own
the feature store.

Run with: uvicorn app:app --host 0.0.0.0 --port 8000
"""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from train_model import FEATURE_COLS, load_model_and_threshold

_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, threshold, feature_cols = load_model_and_threshold()
    _state["model"] = model
    _state["threshold"] = threshold
    _state["feature_cols"] = feature_cols
    print(f"model loaded, threshold={threshold:.2f}")
    yield
    _state.clear()


app = FastAPI(lifespan=lifespan)


class FeatureVector(BaseModel):
    velocity_5min: int
    amount_ratio: float
    is_new_device: int
    geo_mismatch: int
    minutes_since_last: float
    hour: int
    is_night: int


class ScoreResponse(BaseModel):
    fraud_probability: float
    decision: int
    threshold: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score", response_model=ScoreResponse)
def score(features: FeatureVector):
    model = _state["model"]
    threshold = _state["threshold"]

    # read explicitly by name (not dict(features) field order) so a reorder
    # on either side can't silently swap two feature columns. A named
    # DataFrame, not a bare array, avoids XGBoost's feature-name mismatch
    # warning and matches how the model was trained in train_model.py.
    row = pd.DataFrame([[getattr(features, c) for c in FEATURE_COLS]], columns=FEATURE_COLS)
    prob = float(model.predict_proba(row)[0, 1])
    decision = int(prob >= threshold)

    return ScoreResponse(fraud_probability=prob, decision=decision, threshold=threshold)
