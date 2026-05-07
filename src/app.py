#!/usr/bin/env python3
"""
vitisense - AGRARIAN Application
Testbed 3 — Smart Vineyards and Sustainable Winery Ecosystems
DATINNOVA S.r.l.

RPi preprocessing container:
  - Receives daily sensor readings
  - Computes feature vectors (rolling windows, lags)
  - Normalises to [0,1] using pre-fitted scaler params
  - Returns serialised float32 payload ready for NB-IoT transmission

No TensorFlow required — numpy only.
Inference runs on the satellite container (OpenVINO + Myriad X).
"""

import json
import struct
import logging
from pathlib import Path
from datetime import date
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vitisense")

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="VITISENSE Preprocessing",
    description=(
        "RPi preprocessing container for VITISENSE. "
        "Computes and serialises feature vectors for NB-IoT uplink "
        "to satellite inference (Myriad X / OpenVINO)."
    ),
    version="1.0.0",
)

# ── Config ────────────────────────────────────────────────────────────────────

MODELS_DIR = Path("/app/models")   # scaler params are here

# NB-IoT payload limits
NBIOT_MAX_BYTES = 200
HEADER_BYTES    = 8   # pilot_id (2B) + timestamp (4B) + CRC16 (2B)

# Feature counts per model (must match training)
N_FEATURES_SOIL   = 34
N_FEATURES_CROP   = 24

# ── Scaler loader ─────────────────────────────────────────────────────────────

def load_scaler(pilot_id: int, model: str) -> dict:
    """
    Load min-max scaler parameters from JSON.
    model: 'soil_status' or 'crop_health'
    """
    path = MODELS_DIR / model / f"pilot{pilot_id}" / "feature_scaler_params.json"
    if not path.exists():
        raise FileNotFoundError(f"Scaler not found: {path}")
    with open(path) as f:
        return json.load(f)


def load_feature_list(pilot_id: int, model: str) -> list[str]:
    path = MODELS_DIR / model / f"pilot{pilot_id}" / "feature_list.json"
    if not path.exists():
        raise FileNotFoundError(f"Feature list not found: {path}")
    with open(path) as f:
        return json.load(f)["features"]


# ── Normalisation ─────────────────────────────────────────────────────────────

def normalise(values: dict[str, float], scaler: dict) -> np.ndarray:
    """
    Apply min-max normalisation to a dict of feature values.
    Returns float32 numpy array in the order defined by scaler keys.
    """
    result = []
    for feat, params in scaler.items():
        v   = values.get(feat, 0.0)
        mn  = params["min"]
        mx  = params["max"]
        rng = mx - mn if mx != mn else 1.0
        result.append(float(np.clip((v - mn) / rng, 0.0, 1.0)))
    return np.array(result, dtype=np.float32)


# ── Serialisation ─────────────────────────────────────────────────────────────

def serialise_payload(features: np.ndarray,
                      pilot_id: int,
                      model_id: int) -> bytes:
    """
    Serialise normalised feature vector to binary payload.
    Format: [float32 × N] + pilot_id (uint16) + model_id (uint16) + CRC16 (uint16) + reserved (uint16)
    All little-endian.
    """
    n = len(features)
    feature_bytes = struct.pack(f"<{n}f", *features.tolist())

    # Simple checksum (XOR of all feature bytes)
    crc = 0
    for b in feature_bytes:
        crc ^= b
    crc = crc & 0xFFFF

    header = struct.pack("<HHHH", pilot_id, model_id, crc, 0)  # 8 bytes
    payload = feature_bytes + header

    return payload


# ── Pydantic models (input schemas) ──────────────────────────────────────────

class SoilStatusInput(BaseModel):
    """
    Pre-computed feature values for the Soil Status model.
    All rolling windows and lags must be computed before calling this endpoint.
    Values are in their original units — normalisation is done here.
    """
    pilot_id: int  # 1 = Cantanhede, 2 = Quinta do Infesto

    # Climate rolling windows
    w7_precipitacao_total_sum:    Optional[float] = 0.0
    w14_precipitacao_total_sum:   Optional[float] = 0.0
    w30_precipitacao_total_sum:   Optional[float] = 0.0
    w7_et0_sum:                   Optional[float] = 0.0
    w14_et0_sum:                  Optional[float] = 0.0
    w30_et0_sum:                  Optional[float] = 0.0
    w7_et0_mean:                  Optional[float] = 0.0
    w14_et0_mean:                 Optional[float] = 0.0
    w30_et0_mean:                 Optional[float] = 0.0
    w7_temperatura_med_mean:      Optional[float] = 15.0
    w14_temperatura_med_mean:     Optional[float] = 15.0
    w30_temperatura_med_mean:     Optional[float] = 15.0
    w7_temperatura_min_mean:      Optional[float] = 10.0
    w7_temperatura_max_mean:      Optional[float] = 20.0
    w7_humidade_med_mean:         Optional[float] = 60.0
    w14_humidade_med_mean:        Optional[float] = 60.0
    w7_radiacao_ativa_mean:       Optional[float] = 0.0
    w14_radiacao_ativa_mean:      Optional[float] = 0.0
    # Autoregressive soil lags
    t_soil_lag1d:                 Optional[float] = 15.0
    t_soil_lag2d:                 Optional[float] = 15.0
    t_soil_lag7d:                 Optional[float] = 15.0
    hum_soil_lag1d:               Optional[float] = 30.0
    hum_soil_lag2d:               Optional[float] = 30.0
    hum_soil_lag7d:               Optional[float] = 30.0
    ec_soil_lag1d:                Optional[float] = 0.0
    ec_soil_lag2d:                Optional[float] = 0.0
    ec_soil_lag7d:                Optional[float] = 0.0
    # EO
    eo_w30_mean_ndvi_mean:        Optional[float] = 0.4
    eo_w90_mean_ndvi_mean:        Optional[float] = 0.4
    eo_w30_mean_ndmi_mean:        Optional[float] = 0.1
    eo_w90_mean_ndmi_mean:        Optional[float] = 0.1
    # Calendar
    doy_sin:                      Optional[float] = 0.0
    doy_cos:                      Optional[float] = 1.0


class CropHealthInput(BaseModel):
    """
    Pre-computed feature values for the Crop Health model (24 features).
    All rolling windows and lags must be computed before calling this endpoint.
    """
    pilot_id: int

    # Temperature mean
    t_med_lag1d:       Optional[float] = 15.0
    t_med_lag7d:       Optional[float] = 15.0
    t_med_w14_mean:    Optional[float] = 15.0
    t_med_w30_mean:    Optional[float] = 15.0
    t_med_w60_mean:    Optional[float] = 15.0
    t_med_w90_mean:    Optional[float] = 15.0
    # Temperature min/max
    t_min_w7_mean:     Optional[float] = 10.0
    t_min_w14_mean:    Optional[float] = 10.0
    t_min_w30_mean:    Optional[float] = 10.0
    t_max_w7_mean:     Optional[float] = 20.0
    t_max_w14_mean:    Optional[float] = 20.0
    t_max_w30_mean:    Optional[float] = 20.0
    # GDD incremental
    gdd_inc_w14_sum:   Optional[float] = 0.0
    gdd_inc_w30_sum:   Optional[float] = 0.0
    gdd_inc_w60_sum:   Optional[float] = 0.0
    gdd_inc_w90_sum:   Optional[float] = 0.0
    # ET0
    et0_lag1d:         Optional[float] = 0.0
    et0_w7_sum:        Optional[float] = 0.0
    et0_w14_sum:       Optional[float] = 0.0
    # Precipitation
    prec_w7_sum:       Optional[float] = 0.0
    prec_w14_sum:      Optional[float] = 0.0
    # Calendar
    doy_sin:           Optional[float] = 0.0
    doy_cos:           Optional[float] = 1.0
    month:             Optional[float] = 1.0


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
async def home():
    return {
        "name":        "vitisense",
        "version":     "1.0.0",
        "status":      "running",
        "description": (
            "VITISENSE preprocessing container. "
            "Computes and serialises feature vectors for NB-IoT uplink "
            "to satellite AI inference on Myriad X."
        ),
        "testbed":     3,
        "organization": "DATINNOVA S.r.l.",
        "models": {
            "soil_status":  f"{N_FEATURES_SOIL} features → {N_FEATURES_SOIL*4+HEADER_BYTES}B payload",
            "crop_health":  f"{N_FEATURES_CROP} features → {N_FEATURES_CROP*4+HEADER_BYTES}B payload",
        },
        "nb_iot_limit_bytes": NBIOT_MAX_BYTES,
    }


@app.get("/health")
async def health():
    """Health check — required by AGRARIAN CI/CD pipeline."""
    return {"status": "healthy"}


@app.post("/process/soil")
async def process_soil(data: SoilStatusInput):
    """
    Normalise soil status features and return serialised NB-IoT payload.

    Input: pre-computed feature values (rolling windows already calculated)
    Output: hex-encoded binary payload + metadata
    """
    try:
        scaler = load_scaler(data.pilot_id, "soil_status")
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    values = data.model_dump(exclude={"pilot_id"})
    features = normalise(values, scaler)

    if len(features) != N_FEATURES_SOIL:
        raise HTTPException(
            status_code=422,
            detail=f"Expected {N_FEATURES_SOIL} features, got {len(features)}"
        )

    payload     = serialise_payload(features, data.pilot_id, model_id=1)
    payload_hex = payload.hex()

    logger.info(
        f"Soil Status P{data.pilot_id}: "
        f"{len(features)} features → {len(payload)} bytes"
    )

    return {
        "pilot_id":      data.pilot_id,
        "model":         "soil_status",
        "n_features":    len(features),
        "payload_bytes": len(payload),
        "nb_iot_ok":     len(payload) <= NBIOT_MAX_BYTES,
        "payload_hex":   payload_hex,
        "features_normalised": features.tolist(),
    }


@app.post("/process/crop")
async def process_crop(data: CropHealthInput):
    """
    Normalise crop health features and return serialised NB-IoT payload.

    Input: pre-computed feature values
    Output: hex-encoded binary payload + metadata
    """
    try:
        scaler = load_scaler(data.pilot_id, "crop_health")
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    values = data.model_dump(exclude={"pilot_id"})
    features = normalise(values, scaler)

    if len(features) != N_FEATURES_CROP:
        raise HTTPException(
            status_code=422,
            detail=f"Expected {N_FEATURES_CROP} features, got {len(features)}"
        )

    payload     = serialise_payload(features, data.pilot_id, model_id=2)
    payload_hex = payload.hex()

    logger.info(
        f"Crop Health P{data.pilot_id}: "
        f"{len(features)} features → {len(payload)} bytes"
    )

    return {
        "pilot_id":      data.pilot_id,
        "model":         "crop_health",
        "n_features":    len(features),
        "payload_bytes": len(payload),
        "nb_iot_ok":     len(payload) <= NBIOT_MAX_BYTES,
        "payload_hex":   payload_hex,
        "features_normalised": features.tolist(),
    }


@app.get("/info/payload")
async def payload_info():
    """Payload size summary for both models."""
    soil_bytes = N_FEATURES_SOIL * 4 + HEADER_BYTES
    crop_bytes = N_FEATURES_CROP * 4 + HEADER_BYTES
    return {
        "nb_iot_limit_bytes": NBIOT_MAX_BYTES,
        "soil_status": {
            "n_features":    N_FEATURES_SOIL,
            "feature_bytes": N_FEATURES_SOIL * 4,
            "header_bytes":  HEADER_BYTES,
            "total_bytes":   soil_bytes,
            "margin_bytes":  NBIOT_MAX_BYTES - soil_bytes,
            "ok":            soil_bytes <= NBIOT_MAX_BYTES,
        },
        "crop_health": {
            "n_features":    N_FEATURES_CROP,
            "feature_bytes": N_FEATURES_CROP * 4,
            "header_bytes":  HEADER_BYTES,
            "total_bytes":   crop_bytes,
            "margin_bytes":  NBIOT_MAX_BYTES - crop_bytes,
            "ok":            crop_bytes <= NBIOT_MAX_BYTES,
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=80)
