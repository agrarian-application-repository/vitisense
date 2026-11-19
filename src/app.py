#!/usr/bin/env python3
"""
vitisense - AGRARIAN Application
Testbed 3 — Smart Vineyards and Sustainable Winery Ecosystems
DATINNOVA S.r.l.

RPi preprocessing container:
  - Receives the daily feature values for one pilot site
  - Normalises them to [0,1] using the min-max parameters fitted at training
  - Serialises them into the binary NB-IoT payload for satellite inference

No TensorFlow required — numpy only.
Inference runs on the satellite container (OpenVINO + Myriad X).

Feature order is never decided here: it is taken from feature_list.json, the same
file used to compile the .unn models, so the vector cannot drift out of alignment
with the model on board.
"""

import base64
import json
import logging
import os
import struct
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vitisense")

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="VITISENSE Preprocessing",
    description=(
        "RPi preprocessing container for VITISENSE. "
        "Normalises and serialises feature vectors for NB-IoT uplink "
        "to satellite inference (Myriad X / OpenVINO)."
    ),
    version="1.1.0",
)

# The decision interface lives beside the preprocessing endpoints: same node,
# same data, one image for the portal to deploy. Its routes are in
# src/dashboard.py so this file stays about payloads.
from dashboard import router as dashboard_router      # noqa: E402

app.include_router(dashboard_router)

# ── Config ────────────────────────────────────────────────────────────────────

MODELS_DIR = Path(os.environ.get("VITISENSE_MODELS_DIR", "/app/models"))
if not MODELS_DIR.exists():                      # local run from the repo root
    MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

NBIOT_MAX_BYTES = 200

# Since 1 October 2026 the payload travels inside a base64 envelope: Sateliot
# asked all Open Call projects for UTF-8 / ASCII payloads, because the NB-IoT
# path handles data as text and replaces every byte that is not valid UTF-8.
# The binary format below is unchanged -- it is wrapped, not replaced -- and the
# on-board container decodes it before inference. Raw payloads were measured
# returning at 233 and 162 bytes instead of 144 and 104.
WIRE_ENCODING = "base64"

# Payload layout (little-endian), as declared to Sateliot:
#   byte 0-1     pilot_id    uint16    1 = Cantanhede, 2 = Quinta do Infesto
#   byte 2-5     timestamp   uint32    epoch UTC, midnight of the feature day
#   byte 6...    features    float32   N values in [0,1], feature_list.json order
#   last 2       crc16       uint16    CRC16-CCITT over everything above
HEADER_BYTES = 6
CRC_BYTES = 2

MODEL_SPEC = {
    "soil": {"dir": "soil_status", "n_features": 34, "payload_bytes": 144},
    "crop": {"dir": "crop_health", "n_features": 24, "payload_bytes": 104},
}

SITES = {1: "Cantanhede", 2: "Quinta do Infesto"}


# ── Model artefacts ───────────────────────────────────────────────────────────

def artefact_dir(model: str, pilot_id: int) -> Path:
    return MODELS_DIR / MODEL_SPEC[model]["dir"] / f"pilot{pilot_id}"


def load_feature_list(model: str, pilot_id: int) -> list[str]:
    """Canonical feature order — the same used to compile the .unn model."""
    path = artefact_dir(model, pilot_id) / "feature_list.json"
    if not path.exists():
        raise FileNotFoundError(f"Feature list not found: {path}")
    with open(path) as f:
        names = json.load(f)["features"]

    expected = MODEL_SPEC[model]["n_features"]
    if len(names) != expected:
        raise ValueError(
            f"feature_list.json for {model} pilot{pilot_id} lists {len(names)} "
            f"features, expected {expected}")
    return names


def load_scaler(model: str, pilot_id: int) -> dict:
    path = artefact_dir(model, pilot_id) / "feature_scaler_params.json"
    if not path.exists():
        raise FileNotFoundError(f"Scaler not found: {path}")
    with open(path) as f:
        return json.load(f)


# ── Normalisation ─────────────────────────────────────────────────────────────

def normalise(values: dict, names: list[str], scaler: dict):
    """
    Min-max normalise the given values, in the order of `names`.

    Returns (vector, out_of_range). A missing feature is an error, never a
    silent zero: the caller is told exactly which names are absent.
    """
    missing = [n for n in names if n not in values or values[n] is None]
    if missing:
        raise KeyError(missing)

    vector = np.empty(len(names), dtype=np.float32)
    out_of_range = []

    for i, name in enumerate(names):
        params = scaler[name]
        low, high = params["min"], params["max"]
        span = high - low if high != low else 1.0
        scaled = (float(values[name]) - low) / span
        if scaled < 0.0 or scaled > 1.0:
            out_of_range.append({
                "feature": name,
                "value": float(values[name]),
                "training_range": [low, high],
                "scaled": round(scaled, 6),
            })
        # The model was trained on [0,1]; clipping keeps the on-board input valid.
        vector[i] = np.float32(min(max(scaled, 0.0), 1.0))

    return vector, out_of_range


# ── Serialisation ─────────────────────────────────────────────────────────────

def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC16-CCITT, polynomial 0x1021, initial value 0xFFFF."""
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def serialise_payload(model: str, pilot_id: int,
                      vector: np.ndarray, timestamp: int) -> bytes:
    body = struct.pack("<HI", pilot_id, timestamp) + struct.pack(
        f"<{len(vector)}f", *vector.tolist())
    payload = body + struct.pack("<H", crc16_ccitt(body))

    expected = MODEL_SPEC[model]["payload_bytes"]
    if len(payload) != expected:
        raise ValueError(f"{model} payload is {len(payload)} bytes, expected {expected}")
    if len(payload) > NBIOT_MAX_BYTES:
        raise ValueError(f"Payload exceeds the NB-IoT limit: {len(payload)} bytes")
    return payload


def to_epoch(day: str | None) -> tuple[int, str]:
    """YYYY-MM-DD -> epoch of midnight UTC. Defaults to the current day."""
    if day is None:
        moment = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0)
    else:
        try:
            moment = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            raise HTTPException(status_code=422,
                                detail=f"Invalid date '{day}', expected YYYY-MM-DD")
    return int(moment.timestamp()), moment.strftime("%Y-%m-%d")


# ── Request schema ────────────────────────────────────────────────────────────

class ProcessRequest(BaseModel):
    """
    Daily feature values for one pilot site.

    Rolling windows and lags are computed upstream; this container normalises
    and serialises them. Feature names must match feature_list.json exactly —
    call GET /features/{model}/{pilot_id} to retrieve the expected names.
    """
    pilot_id: int = Field(..., ge=1, le=2,
                          description="1 = Cantanhede, 2 = Quinta do Infesto")
    date: str | None = Field(None,
                             description="Feature day, YYYY-MM-DD. Defaults to today (UTC)")
    features: dict[str, float] = Field(...,
                                       description="Feature name -> value, in original units")


# ── Shared endpoint logic ─────────────────────────────────────────────────────

def process(model: str, data: ProcessRequest) -> dict:
    try:
        names = load_feature_list(model, data.pilot_id)
        scaler = load_scaler(model, data.pilot_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    try:
        vector, out_of_range = normalise(data.features, names, scaler)
    except KeyError as exc:
        missing = exc.args[0]
        raise HTTPException(
            status_code=422,
            detail={
                "error": f"{len(missing)} of {len(names)} features are missing",
                "missing": missing,
                "hint": f"GET /features/{model}/{data.pilot_id} lists the expected names",
            })

    timestamp, day = to_epoch(data.date)
    try:
        payload = serialise_payload(model, data.pilot_id, vector, timestamp)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    wire = base64.b64encode(payload)

    logger.info("%s P%d %s: %d features -> %d bytes, %d on the wire%s",
                model, data.pilot_id, day, len(vector), len(payload), len(wire),
                f" ({len(out_of_range)} out of training range)" if out_of_range else "")

    return {
        "pilot_id": data.pilot_id,
        "site": SITES[data.pilot_id],
        "model": MODEL_SPEC[model]["dir"],
        "date": day,
        "timestamp": timestamp,
        "n_features": len(vector),
        "payload_bytes": len(payload),
        "wire_encoding": WIRE_ENCODING,
        "wire_bytes": len(wire),
        "nb_iot_ok": len(wire) <= NBIOT_MAX_BYTES,
        "payload_base64": wire.decode("ascii"),
        "payload_hex": payload.hex(),
        "crc16": f"0x{crc16_ccitt(payload[:-CRC_BYTES]):04x}",
        "features_normalised": [round(float(v), 6) for v in vector],
        "out_of_training_range": out_of_range,
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
async def home():
    return {
        "name": "vitisense",
        "version": "1.1.0",
        "status": "running",
        "description": (
            "VITISENSE preprocessing container. "
            "Normalises and serialises feature vectors for NB-IoT uplink "
            "to satellite AI inference on Myriad X."
        ),
        "testbed": 3,
        "organization": "DATINNOVA S.r.l.",
        "models": {
            spec["dir"]: f"{spec['n_features']} features -> {spec['payload_bytes']}B payload"
            for spec in MODEL_SPEC.values()
        },
        "nb_iot_limit_bytes": NBIOT_MAX_BYTES,
        "interface": "/dashboard",
    }


@app.get("/health")
async def health():
    """Health check — required by the AGRARIAN CI/CD pipeline."""
    return {"status": "healthy"}


@app.get("/features/{model}/{pilot_id}")
async def features(model: str, pilot_id: int):
    """The exact feature names expected by /process/{model}, in payload order."""
    if model not in MODEL_SPEC:
        raise HTTPException(status_code=404,
                            detail=f"Unknown model '{model}', expected soil or crop")
    try:
        names = load_feature_list(model, pilot_id)
        scaler = load_scaler(model, pilot_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return {
        "model": MODEL_SPEC[model]["dir"],
        "pilot_id": pilot_id,
        "site": SITES.get(pilot_id),
        "n_features": len(names),
        "features": [
            {"index": i, "name": n,
             "training_min": scaler[n]["min"], "training_max": scaler[n]["max"]}
            for i, n in enumerate(names)
        ],
    }


@app.post("/process/soil")
async def process_soil(data: ProcessRequest):
    """Normalise Soil Status features and return the 144-byte NB-IoT payload."""
    return process("soil", data)


@app.post("/process/crop")
async def process_crop(data: ProcessRequest):
    """Normalise Crop Health features and return the 104-byte NB-IoT payload."""
    return process("crop", data)


@app.get("/info/payload")
async def payload_info():
    """Payload layout and size summary for both models."""
    return {
        "nb_iot_limit_bytes": NBIOT_MAX_BYTES,
        "byte_order": "little-endian",
        "layout": [
            "byte 0-1   pilot_id   uint16",
            "byte 2-5   timestamp  uint32 (epoch UTC, midnight of the feature day)",
            "byte 6..   features   float32 x N, normalised to [0,1]",
            "last 2     crc16      uint16 (CRC16-CCITT, poly 0x1021, init 0xFFFF)",
        ],
        "models": {
            spec["dir"]: {
                "n_features": spec["n_features"],
                "feature_bytes": spec["n_features"] * 4,
                "header_bytes": HEADER_BYTES,
                "crc_bytes": CRC_BYTES,
                "total_bytes": spec["payload_bytes"],
                "margin_bytes": NBIOT_MAX_BYTES - spec["payload_bytes"],
                "ok": spec["payload_bytes"] <= NBIOT_MAX_BYTES,
            }
            for spec in MODEL_SPEC.values()
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=80)
