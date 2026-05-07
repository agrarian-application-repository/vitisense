## VITISENSE

AI-powered daily vineyard management for sustainable viticulture.
The application is designed for testbed 3 and for the precision
fertilisation use case. It was developed by DATINNOVA S.r.l.
in partnership with CONFAGRI.

### Node Type
Edge — Raspberry Pi (ground preprocessing container)

### Application Objective
Preprocessing container for the VITISENSE system. Receives daily
agroclimatic sensor readings, computes rolling-window features,
normalises to [0,1], and serialises the feature vector as a binary
NB-IoT payload for satellite AI inference on the Myriad X VPU.

### Use instructions
POST /process/soil  — returns 144-byte NB-IoT payload (Soil Status)
POST /process/crop  — returns 104-byte NB-IoT payload (Crop Health)
GET  /info/payload  — payload size summary
GET  /health        — health check
