# AgroNexus-AI v3.1.0

**AgroNexus-AI** is an evidence-based agricultural decision-support platform for Indian farmers. Using only four required farmer inputs — **State, District, Budget, and Land Area** — it automatically gathers seasonal climate, soil health, crop history, water/groundwater, and market context to produce transparent, ranked crop recommendations, cultivation tracking, field advisory snapshots, and photo-based plant health checks.

> **Status:** `FROZEN_READY` (v3.1.0) · `211 passed, 2 warnings` · Frontend production build passing (`vite v8.2.1`)

---

## Key Features

- **4-Input Crop Recommendations (`Find a crop`):** Automatic season detection, regional climate & 12-nutrient Soil Health Card context, full-history vs. cold-start ML routing, and explicit insufficient-evidence deferral for unknown districts.
- **Transparent Yield, Market & Risk Context:** Physical yield point estimates with 90% intervals and canonical units (`tonnes/ha`, `nuts/ha`, `bales/ha`), historical market references, groundwater/climate/production/economic risk profiles, and honest disclosure when current operational cost data is unverified.
- **Adaptive Decision Engine (A0–A6 & ADIE-1):** Evidence-gated advisory pathways with owner-isolated outcome memory (`ACER`), contextual normalization (`CNDA`), and versioned experience profiles (`ERP`) plus safe rollback to `phase1`.
- **Cultivation & Field Diary (`My crop`):** Track sowing/transplanting dates, tasks, observations, and harvest outcomes per field.
- **Field Advisor:** Weather-weighted next-step snapshots using live Open-Meteo forecasts (with SQLite caching) and optional farmer soil tests.
- **Plant Health (YOLO):** Photo-based screening for **8 supported crops**: Banana, Brinjal, Chilli, Cotton, Groundnut, Onion, Rice, and Tomato.
- **Security & Owner Isolation:** JWT authentication (`AUTH_MODE=required`), rate limiting, strict Pydantic validation, and per-user data isolation.

---

## Architecture

```mermaid
flowchart LR
    UI["React + Vite Frontend<br/>(frontend/src)"] -->|REST + JWT| API["FastAPI Backend<br/>(backend/main.py)"]
    API --> DB["SQLite Persistent DB<br/>(users, farms, ACER, ERP)"]
    API --> ADIE["A0–A6 / ADIE-1 Engine<br/>(src/patent_crop_engine.py)"]
    ADIE --> V2["V2 ExtraTrees Models<br/>(suitability & productivity)"]
    ADIE --> V3["V3 Evidence Adapter<br/>(src/v3_adie_adapter.py)"]
    V3 --> REPO["Unified V3 Repository<br/>(data/processed_v3 & v2)"]
    API --> YOLO["Plant Health YOLO<br/>(8 .pt detectors)"]
    API --> WX["Open-Meteo Weather Cache"]
```

---

## Tech Stack

- **Backend:** Python 3.10, FastAPI, Uvicorn, Pydantic v2, SQLite (WAL-enabled), scikit-learn, NumPy, Pandas, PyArrow, Joblib, Ultralytics YOLO
- **Frontend:** React, Vite v8.2.1, Lucide icons, responsive CSS Grid layout
- **Testing:** pytest (211 tests), live Chrome E2E QA, isolated HTTP security verification

---

## Machine Learning & Data Coverage

- **Canonical crops:** 74 rankable crops (72 with historical production records; 70 model-ready at district/state level)
- **Active runtime models (default `v3_adie1`):**
  - Full-history suitability: `V2_ExtraTreesClassifier_Full` (39 features)
  - Cold-start suitability: `V2_ExtraTreesClassifier_ColdStart` (31 features)
  - Relative productivity full/cold-start: V2 `ExtraTreesRegressor` (48 / 35 features)
  - Physical yield, market reference, and groundwater/climate risk modules
  - Rollback pathway (`phase1`): `models/crop_recommender/`
  - Plant Health: 8 YOLO `.pt` detectors (Banana, Brinjal, Chilli, Cotton, Groundnut, Onion, Rice, Tomato)
- **Evidence sources:** DES/UPAg production, IMD climate (2000–2025), Soil Health Card (738 districts), CGWB 2025 groundwater (691 districts), FAO-56 water parameters, AGMARKNET/CEDA market prices, and DES/state cultivation cost surveys.

---

## Quick Start (Local Development)

### 1. Environment Setup
Copy `.env.example` to `.env` and configure `JWT_SECRET` (never commit `.env`).

### 2. Backend
```powershell
$env:AUTH_MODE='required'
$env:JWT_SECRET='replace-with-a-strong-random-secret'
$env:RESEARCH_LAB_ENABLED='false'
$env:AGRONEXUS_ENGINE_VERSION='v3_adie1'
venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Health check: `GET http://127.0.0.1:8000/api/health` → `{"status":"ok","version":"3.1.0",...}`

### 3. Frontend
```powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

### 4. Tests & Production Build
```powershell
venv\Scripts\python.exe -m pytest -q
cd frontend; npm run build
```

---

## Models, Datasets & Deployment

Large trained model artifacts and agricultural datasets are excluded from Git. See:
- [`reports/audits_and_matrices/RUNTIME_ASSET_MANIFEST.json`](reports/audits_and_matrices/RUNTIME_ASSET_MANIFEST.json) — exact runtime files (`740.95 MB`), SHA-256 checksums, and redistribution status
- [`reports/markdown/DEPLOYMENT_GUIDE.md`](reports/markdown/DEPLOYMENT_GUIDE.md) — Docker, hosting sizing (~4 GB RAM minimum), HTTPS, backups, and `phase1` rollback
- `Dockerfile.backend` & `docker-compose.yml` — containerized backend configuration

---

## Repository Structure

```text
AgroNexus-AI/
├── backend/          # FastAPI API, auth, SQLite DB helpers, YOLO Plant Health, services
├── frontend/         # React + Vite farmer web application
├── src/              # A0–A6/ADIE-1 engine, hybrid ranking, V2/V3 adapters & repositories
├── models/           # Model registries & locally provisioned .joblib / .pt artifacts
├── data/             # Locally provisioned V2/V3 evidence repositories (gitignored)
├── scripts/          # Data, training, and QA helper scripts
├── tests/            # Automated regression suite (211 tests)
├── docs/             # Supporting project documentation
├── reports/          # Technical documentation, QA & organization reports (gitignored)
├── archive/          # Archived legacy files (gitignored)
├── Dockerfile.backend
├── docker-compose.yml
├── .env.example
└── requirements.txt
```

---

## Known Limitations

- Verified **2026 operational cultivation expenditure** is currently unavailable; budget feasibility is explicitly disclosed as unverified for 2026 rather than estimated with fabricated costs.
- Recommendations support agronomic planning and risk awareness — they do **not** guarantee crop yield, market price, or profitability.
- Plant Health photo checks currently cover 8 YOLO crop categories.
- Some upstream government/research datasets carry attribution or separate-download requirements; verify redistribution eligibility in `RUNTIME_ASSET_MANIFEST.json` before public sharing.
