
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List
import joblib, json
from src.config import ARTIFACTS, MODEL_VERSION
from src.features import ensure_lists
from src.confidence import topk_confidence

description = """
Career Recommendation Engine API

- Predicts top careers for a user profile
- Returns **confidence scores** normalized to 100 for the top-K
"""

app = FastAPI(title="Career Recommendation Engine", version="1.1.0", description=description)

_pipeline = None
_labels = None
_metadata = None

def load_artifacts():
    global _pipeline, _labels, _metadata
    if _pipeline is None:
        if not ARTIFACTS["pipeline"].exists():
            raise RuntimeError("Model artifacts missing. Please run training first.")
        _pipeline = joblib.load(ARTIFACTS["pipeline"])
    if _labels is None:
        with open(ARTIFACTS["labels_json"], "r", encoding="utf-8") as f:
            _labels = json.load(f)["classes"]
    if _metadata is None:
        with open(ARTIFACTS["metadata_json"], "r", encoding="utf-8") as f:
            _metadata = json.load(f)

class PredictIn(BaseModel):
    skills: List[str] = Field(default_factory=list)
    interests: List[str] = Field(default_factory=list)
    education_level: str = "bachelor"
    years_experience: float = 0.0
    top_k: int = 5

class PredictOutItem(BaseModel):
    career: str
    confidence: float

class PredictOut(BaseModel):
    model_version: str
    recommendations: List[PredictOutItem]

@app.get("/healthz", tags=["health"])
def healthz():
    return {"ok": True}

@app.get("/metadata", tags=["model"])
def metadata():
    load_artifacts()
    return {"model_version": MODEL_VERSION, **_metadata}

@app.get("/labels", tags=["model"])
def labels():
    load_artifacts()
    return {"labels": _labels}

@app.post("/predict", response_model=PredictOut, tags=["prediction"])
def predict(inp: PredictIn):
    load_artifacts()
    row = {
        "skills": inp.skills,
        "interests": inp.interests,
        "education_level": inp.education_level,
        "years_experience": inp.years_experience,
    }
    row = ensure_lists(row, ["skills","interests"])
    import pandas as pd, numpy as np
    X = pd.DataFrame([row])

    try:
        prob = _pipeline.predict_proba(X)[0]
    except Exception:
        decision = _pipeline.decision_function(X)[0]
        prob = 1 / (1 + np.exp(-decision))

    top = topk_confidence(_labels, prob, row, k=inp.top_k)
    return {"model_version": MODEL_VERSION, "recommendations": top}
