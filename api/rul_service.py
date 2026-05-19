from __future__ import annotations

import json
import pickle
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict


class RULPredictionLSTM(nn.Module):
    def __init__(
        self,
        input_size: int = 24,
        hidden_size: int = 96,
        dropout: float = 0.30,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
        )
        self.dropout1 = nn.Dropout(p=dropout)
        self.lstm2 = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
        )
        self.dropout2 = nn.Dropout(p=dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.lstm1(x)
        x = self.dropout1(x)
        x, _ = self.lstm2(x)
        x = self.dropout2(x)
        last_hidden = x[:, -1, :]
        return self.fc(last_hidden)


class SensorPacket(BaseModel):
    engine_id: int
    timestamp: str | None = None
    data: dict[str, float] | None = None

    model_config = ConfigDict(extra="allow")


ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = ROOT / "artifacts" / "deployment"
META_PATH = DEPLOY_DIR / "deployment_metadata.json"

if not META_PATH.exists():
    raise RuntimeError(f"Missing metadata file: {META_PATH}")

with open(META_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

feature_cols: list[str] = metadata["features"]
window_size: int = int(metadata["window_size"])

model_path = ROOT / metadata["model_file"]
scaler_path = ROOT / metadata["scaler_file"]

if not model_path.exists():
    raise RuntimeError(f"Missing model file: {model_path}")
if not scaler_path.exists():
    raise RuntimeError(f"Missing scaler file: {scaler_path}")

with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

device = torch.device("cpu")
model = RULPredictionLSTM(input_size=len(feature_cols))
state = torch.load(model_path, map_location=device)
model.load_state_dict(state)
model.eval()

buffers: dict[int, deque[list[float]]] = defaultdict(lambda: deque(maxlen=window_size))
latest_predictions: dict[int, dict[str, Any]] = {}

app = FastAPI(title="RUL Live Inference API", version="1.0.0")


def _extract_feature_dict(packet: SensorPacket) -> dict[str, float]:
    feature_data = dict(packet.data) if packet.data else {}

    if not feature_data and packet.model_extra:
        for k, v in packet.model_extra.items():
            if k in feature_cols:
                feature_data[k] = float(v)

    missing = [c for c in feature_cols if c not in feature_data]
    if missing:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Missing required feature fields",
                "missing_count": len(missing),
                "missing_fields": missing,
            },
        )

    return {k: float(feature_data[k]) for k in feature_cols}


def _action_from_rul(pred_rul: float, uncertainty: float) -> tuple[str, int]:
    if pred_rul <= 20:
        action = "Immediate inspection"
    elif pred_rul <= 40:
        action = "Plan maintenance in 24-48h"
    elif pred_rul <= 70:
        action = "Schedule maintenance within 7 days"
    else:
        action = "Routine monitoring"

    if uncertainty >= 20 and action != "Immediate inspection":
        action = "Priority review due to high uncertainty"

    priority_order = {
        "Immediate inspection": 1,
        "Priority review due to high uncertainty": 2,
        "Plan maintenance in 24-48h": 3,
        "Schedule maintenance within 7 days": 4,
        "Routine monitoring": 5,
    }
    return action, priority_order[action]


@torch.no_grad()
def _predict_from_buffer(engine_id: int) -> dict[str, Any] | None:
    buffer = buffers[engine_id]
    if len(buffer) < window_size:
        return None

    window = np.asarray(list(buffer), dtype=np.float32)
    window_df = pd.DataFrame(window, columns=feature_cols)
    scaled = scaler.transform(window_df)
    x = torch.tensor(scaled, dtype=torch.float32, device=device).unsqueeze(0)

    mean_pred = float(model(x).squeeze().cpu().item())

    # MC Dropout for uncertainty in live setting.
    mc_preds: list[float] = []
    model.train()
    for _ in range(20):
        pred = float(model(x).squeeze().cpu().item())
        mc_preds.append(pred)
    model.eval()

    pred_std = float(np.std(mc_preds))
    lower_95 = float(mean_pred - 1.96 * pred_std)
    upper_95 = float(mean_pred + 1.96 * pred_std)

    action, priority_rank = _action_from_rul(mean_pred, pred_std)

    result = {
        "engine_id": engine_id,
        "predicted_rul": mean_pred,
        "uncertainty_std": pred_std,
        "lower_95": lower_95,
        "upper_95": upper_95,
        "recommended_action": action,
        "priority_rank": priority_rank,
        "window_size": window_size,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    latest_predictions[engine_id] = result
    return result


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": True,
        "window_size": window_size,
        "feature_count": len(feature_cols),
        "tracked_engines": len(buffers),
        "predictions_available": len(latest_predictions),
    }


@app.get("/schema/features")
def schema_features() -> dict[str, Any]:
    return {
        "window_size": window_size,
        "features": feature_cols,
        "accepted_payload_shapes": [
            {
                "engine_id": 34,
                "timestamp": "2026-04-29T12:30:00Z",
                "data": {"setting_1": 0.0, "setting_2": 0.0, "setting_3": 0.0, "s_1": 0.0, "s_2": 0.0, "...": 0.0},
            },
            {
                "engine_id": 34,
                "timestamp": "2026-04-29T12:30:00Z",
                "setting_1": 0.0,
                "setting_2": 0.0,
                "setting_3": 0.0,
                "s_1": 0.0,
                "s_2": 0.0,
                "s_21": 0.0,
            },
        ],
    }


@app.post("/ingest")
def ingest(packet: SensorPacket) -> dict[str, Any]:
    feature_data = _extract_feature_dict(packet)
    row = [feature_data[c] for c in feature_cols]

    buffers[packet.engine_id].append(row)
    current_len = len(buffers[packet.engine_id])

    prediction = _predict_from_buffer(packet.engine_id)
    if prediction is None:
        return {
            "engine_id": packet.engine_id,
            "status": "warming_up",
            "received_steps": current_len,
            "required_steps": window_size,
        }

    return {
        "engine_id": packet.engine_id,
        "status": "predicted",
        "received_steps": current_len,
        "prediction": prediction,
    }


@app.get("/predict/latest")
def predict_latest(engine_id: int) -> dict[str, Any]:
    if engine_id not in latest_predictions:
        raise HTTPException(status_code=404, detail="No prediction available yet for this engine_id")
    return latest_predictions[engine_id]


@app.post("/predict/batch")
def predict_batch(packets: list[SensorPacket]) -> list[dict[str, Any]]:
    responses = []
    for packet in packets:
        try:
            responses.append(ingest(packet))
        except HTTPException as e:
            responses.append(
                {
                    "engine_id": packet.engine_id,
                    "status": "error",
                    "detail": e.detail,
                }
            )
    return responses
