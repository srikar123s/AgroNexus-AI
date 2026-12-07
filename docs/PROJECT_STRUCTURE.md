# Project structure

| Path | Responsibility | Dependencies |
| --- | --- | --- |
| `frontend/src/main.jsx`, `frontend/src/App.jsx` | React entry and current farmer/research views | React, `frontend/src/api.js`, styles, static assets |
| `frontend/src/components/CultivationPlan.jsx` | Cultivation history, management plan and field events | Owned farms, cultivation and plan routes |
| `frontend/src/pages/`, `frontend/src/layouts/` | Earlier componentized UI and layout files | React. Preserved for review because the current entry mounts `App.jsx` directly. |
| `backend/main.py` | FastAPI routes, startup and request contracts | Database, authentication, crop recommendation and services |
| `backend/auth.py`, `backend/config.py` | Authentication and process configuration | SQLite user records and environment settings |
| `backend/crop_recommendation/` | Canonical crop catalog, administrative matching, evidence collection, dataset availability and seasonal ranking | Local workbook, local history and climate inputs, published crosswalk and Soil Health Card masters |
| `backend/services/cultivation.py` | Owned records, task creation, active plan retrieval and events | SQLite schema, migration and template registry |
| `backend/services/weather.py` | Provider validation, forecast windows and cache status | Coordinates, Open-Meteo compatible response and SQLite |
| `backend/services/adaptive_engine.py`, `spatial_cnda.py`, `benchmark.py` | V2 decision research and reproducible benchmark | Evidence, scoring configuration, outcomes and ACER records |
| `backend/ml/` | Model adapter interface and deterministic disease evidence | Demo adapters. Local weight files are optional experimental artifacts. |
| `backend/database/` | SQLite schema, migration, initialization and backup | Python SQLite |
| `data/`, `backend/data/` | Local runtime inputs and offline archives, plus the tracked cultivation template registry | Paths, provenance and regeneration procedures in the [dataset registry](DATASET_REGISTRY.md) |
| `scripts/`, `tests/` | Offline processing, comparative evaluation, monitoring and test suites | Python environment, fixtures, and pipeline-specific local inputs |
| `docs/`, `reports/` | User guides, research contracts, and benchmark summaries | Markdown, versioned offline reference and configuration |

## Request and research flows

```mermaid
flowchart LR
    UI["Farmer app"] --> API["FastAPI"]
    API --> Crop["Seasonal crop screening"]
    Crop --> Data["Catalog, district, soil, history and climate"]
    Crop --> Audit["Recommendation audit"]
    API --> Plan["Cultivation service"]
    Plan --> SQL["SQLite and versioned templates"]
    API --> Weather["Coordinate-based forecast"]
    API --> V2["V2 adaptive research and benchmarks"]
    V2 --> Evidence["Evidence and outcomes"]
```

The farmer endpoint `POST /api/crops/recommendations` accepts state, district, budget and acres. It converts acres to hectares internally and applies the existing project calendar as an India-wide seasonal proxy. The ranking service resolves location evidence and exposes gaps. The advanced endpoint `POST /api/evidence/recommend-crops` continues to accept explicit evidence and objectives. Acre conversion uses 0.40468564224 hectares per acre. [NIST units tables](https://www.nist.gov/system/files/documents/2025/12/23/2026_NIST_HB133_AppendixE-20251222.pdf#page=12)

Production records support a reported-cultivation benchmark. `scripts/clean_crop_production.py` audits raw crop history, `scripts/process.py` handles district-boundary matching, and `scripts/build_district_soil_features.py` and `scripts/build_soil_feature_audit.py` process local soil inputs. `scripts/evaluate_crop_history.py` evaluates seasonal baselines using rolling-year and grouped-district splits. The raw archives stay local. Current model adapters perform deterministic demonstration logic. Verified labels, units, and evaluation are required to activate a trained model.

The third-pass reference and provisional profile remain with their contract tests. They run offline on synthetic fixtures. Private review drafts and superseded scripts remain local. [Git tracking policy](GIT_TRACKING_POLICY.md)

Code-only checkouts can start the API and serve endpoints such as health and locations. When crop evidence inputs are missing, the recommendation endpoints return HTTP 503 with setup instructions. Test mocks and synthetic research fixtures are isolated from the application’s crop data loaders.
