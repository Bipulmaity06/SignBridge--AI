"""FastAPI server reusing the trained ASL model and shared normalize() read-only.

Run from workspace root:
    python web_api/server.py
Then open:
    http://localhost:8000
"""

from __future__ import annotations

import os
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# Keep Keras config/cache inside a writable temp dir so sandboxed runs never
# hit PermissionError on user-home ~/.keras/keras.json.
os.environ.setdefault("KERAS_HOME", os.path.join(tempfile.gettempdir(), "signpulse_keras"))

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"

# Read-only import from existing project modules
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.utils import load_model_bundle, normalize, predict_proba_single  # noqa: E402


class LandmarkPoint(BaseModel):
    """Single MediaPipe 3D hand landmark point."""

    x: float
    y: float
    z: float = 0.0


class PredictRequest(BaseModel):
    """Request body containing up to 2 detected hands (21 landmarks each)."""

    hands: List[List[Union[LandmarkPoint, List[float]]]] = Field(
        default_factory=list,
        description="List of 0-2 hands, each containing 21 (x, y, z) landmarks.",
    )

    @field_validator("hands")
    @classmethod
    def validate_hands(
        cls, v: List[List[Union[LandmarkPoint, List[float]]]]
    ) -> List[List[LandmarkPoint]]:
        if len(v) > 2:
            raise ValueError("At most 2 hands are supported.")
        parsed_hands: List[List[LandmarkPoint]] = []
        for idx, hand in enumerate(v):
            if len(hand) != 21:
                raise ValueError(f"Hand {idx} must have exactly 21 landmarks, got {len(hand)}.")
            pts: List[LandmarkPoint] = []
            for pt in hand:
                if isinstance(pt, LandmarkPoint):
                    pts.append(pt)
                elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    pts.append(
                        LandmarkPoint(
                            x=float(pt[0]),
                            y=float(pt[1]),
                            z=float(pt[2]) if len(pt) > 2 else 0.0,
                        )
                    )
                else:
                    raise ValueError("Each landmark must be {x, y, z} or [x, y, z].")
            parsed_hands.append(pts)
        return parsed_hands


class TopPrediction(BaseModel):
    """Single class probability entry."""

    label: str
    confidence: float


class PredictResponse(BaseModel):
    """Prediction result returned by POST /predict."""

    label: Optional[str]
    confidence: float
    top3: List[TopPrediction]


# Global read-only model state loaded once at startup
_model_state: Dict[str, Any] = {}


def _ensure_model_loaded() -> Dict[str, Any]:
    """Load the trained model bundle once and cache in memory."""
    if "model" not in _model_state:
        model, scaler, labels, meta = load_model_bundle()
        _model_state["model"] = model
        _model_state["scaler"] = scaler
        _model_state["labels"] = labels
        _model_state["meta"] = meta
        _model_state["model_type"] = meta.get("best_model_type", "keras")
    return _model_state


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load trained artifacts once at server startup."""
    _ensure_model_loaded()
    yield


app = FastAPI(
    title="ASL Sign Language Recognition API",
    description="Real-time ASL A-Z and 0-9 landmark classification API.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow localhost frontend origins during development or separate hosting
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, Any]:
    """Return service health and loaded model metadata."""
    state = _ensure_model_loaded()
    meta = state["meta"]
    best_name = meta.get("best_model_name", "Unknown")
    best_test_acc = None
    for m in meta.get("models", []):
        if m.get("name") == best_name:
            best_test_acc = m.get("test_acc")
            break
    return {
        "status": "ok",
        "model": best_name,
        "num_classes": len(state["labels"]),
        "labels": state["labels"],
        "test_accuracy": best_test_acc,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Normalize raw MediaPipe hand landmarks via src/utils.normalize() and classify."""
    if not payload.hands:
        return PredictResponse(label=None, confidence=0.0, top3=[])

    state = _ensure_model_loaded()

    try:
        hands_arrays = [
            np.array([[pt.x, pt.y, pt.z] for pt in hand], dtype=np.float32)
            for hand in payload.hands
        ]
        features = normalize(hands_arrays)
        probs = predict_proba_single(
            features,
            state["model"],
            state["scaler"],
            state["model_type"],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    labels: List[str] = state["labels"]
    top_indices = np.argsort(probs)[::-1][:3]
    top3 = [
        TopPrediction(label=labels[int(idx)], confidence=float(probs[int(idx)]))
        for idx in top_indices
    ]

    return PredictResponse(
        label=top3[0].label,
        confidence=top3[0].confidence,
        top3=top3,
    )


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


if __name__ == "__main__":
    uvicorn.run("web_api.server:app", host="127.0.0.1", port=8000, reload=False)
