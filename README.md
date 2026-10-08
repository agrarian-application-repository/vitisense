## VITISENSE

AI-powered daily vineyard management for sustainable viticulture.
The application is designed for testbed 3 and for the precision
fertilisation use case. It was developed by DATINNOVA S.r.l.
in partnership with CONFAGRI.

### Node Type
Edge — Raspberry Pi (ground preprocessing container)

This repository holds the **ground** half of VITISENSE. The other half is the on-board
application that runs the compiled models on the satellite's Myriad X, which is delivered to
UBOTICA through the Open Call 2 SharePoint as a container image rather than from here.

### Application Objective
Preprocessing container for the VITISENSE system. Receives daily
agroclimatic sensor readings, computes rolling-window features,
normalises to [0,1], and serialises the feature vector as a binary
NB-IoT payload for satellite AI inference on the Myriad X VPU.

### Use instructions

```
POST /process/soil            → Soil Status payload, 34 features  (144 B → 192 B on the wire)
POST /process/crop            → Crop Health payload, 24 features  (104 B → 140 B on the wire)
GET  /features/{model}/{pilot} → expected feature names, in payload order
GET  /info/payload            → payload layout and size summary
GET  /health                  → health check
```

`{model}` is `soil` or `crop`; `{pilot}` is `1` (Cantanhede) or `2` (Quinta do Infesto).

Request body:

```json
{
  "pilot_id": 1,
  "date": "2024-12-15",
  "features": { "w7_precipitação_total_sum": 32.19, "T_soil_lag_1d": 12.4, "...": 0.0 }
}
```

Feature names must match `models/<model>/pilot<N>/feature_list.json` exactly — the same
file used to compile the `.unn` models, so the vector cannot drift out of alignment with
the model on board. A missing feature returns HTTP 422 listing the absent names; it is
never silently defaulted. `date` is optional and defaults to the current day (UTC).

Values are sent in their original physical units. The container applies the min-max
parameters fitted at training time (one set per pilot site, as their sensor ranges differ
substantially) and clips to [0,1], which is the range the models were trained on. Any
value falling outside the training range is reported in `out_of_training_range`.

### Payload format

Little-endian, as declared to Sateliot:

```
byte 0-1     pilot_id    uint16    1 = Cantanhede, 2 = Quinta do Infesto
byte 2-5     timestamp   uint32    epoch UTC, midnight of the feature day
byte 6...    features    float32   N values in [0,1], feature_list.json order
last 2       crc16       uint16    CRC16-CCITT, poly 0x1021, init 0xFFFF

Soil Status:  6 + 34×4 + 2 = 144 bytes
Crop Health:  6 + 24×4 + 2 = 104 bytes
```

### Transport envelope

Since **1 October 2026** the payload does not travel as raw binary. Sateliot asked all Open
Call projects to use UTF-8 / ASCII payloads, because the NB-IoT path handles data as text and
replaces every byte that is not valid UTF-8 — raw payloads were measured returning at 233 and
162 bytes instead of 144 and 104, with the damage irreversible.

The binary format above is therefore **wrapped in base64**, not replaced. The on-board
container decodes it before inference, so the structure the model sees is unchanged.

```
Soil Status:  144 bytes → 192 bytes base64
Crop Health:  104 bytes → 140 bytes base64     NB-IoT limit: 200 bytes per message
```

The response carries both: `payload_base64` is what goes on the wire, `payload_hex` is the
binary underneath, kept for inspection. `wire_bytes` is the figure to check against the
200-byte limit.

The two models are distinguished by payload length. Each payload is self-contained: the
satellite is stateless across passes, so `pilot_id` and `timestamp` identify the reading.

### Local run

```bash
pip install -r requirements.txt
VITISENSE_MODELS_DIR=./models uvicorn src.app:app --port 8080
curl http://localhost:8080/features/soil/1
```
