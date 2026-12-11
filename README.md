# AgroNexus AI

**Adaptive Evidence-Driven Agricultural Decision Processing System (`02-IPR-R003`)** connecting India-wide ML crop intelligence with a mathematically verified `A0–A6` evidence, decision, harvest outcome, and bounded adaptation lifecycle.

---

## Key Capabilities
1. **Option A Crop Screening (`/api/crops/recommendations` & `/api/crops/intelligent-recommend`):**
   - Initial farmer interface accepts **only 4 core inputs**: `State`, `District`, `Budget (₹)`, and `Land area (acres)`.
   - Season (`Kharif`/`Rabi`/`Zaid`), 10-year seasonal climate normals (`weighted parquet`), 12-nutrient district Soil Health Card distributions (`soil_category_summary.csv`), and any saved plot lab soil test are acquired automatically under `A0–A1` mandatory/optional readiness gates (`defer` / `basic` / `enhanced`) without denominator shrinkage ($\sum w_i = 1$).
   - Preserves validated ML artifacts (`ExtraTreesClassifier` + Agronomic Suitability Rules, `HistGradientBoostingClassifier` cold-start unseen-district model, and `ExtraTreesRegressor` within-crop productivity prior mapped cleanly to `[0, 100]` dimensionless baseline index) as evidence/candidate generators inside ADIE-1 (`A2–A3`).
   - Discloses explicitly when crop- and season-specific cultivation cost data is unavailable (`"Budget feasibility cannot be verified..."`).
2. **Persistent Cultivation Lifecycle & Harvest ACER Feedback:**
   - Recommends `<= 5` eligible crops -> Farmer confirms planting (`POST /api/cultivations` with optional `decision_batch_id`) -> In-season management (`Field Advisor` + `Plant Health` + `Crop Care` running on `patent_v3`) -> Structured harvest recording (`POST /api/cultivations/{id}/harvest`).
   - Harvest observations emit traceable `A4` ACERs separating **Branch 1 (`R_W(a,c)` contextual relationship updates)** from **Branch 2 (`A5` Stable Reference CNDA -> `A6` 3-block disjoint Hoeffding confirmation `a6_promote`)**.
3. **Isolated Section 8 Simulation & Historical Replay Engine:**
   - `scripts/run_crop_patent_validation.py` reproduces both strictly non-leaking expanding-window Indian historical replay (`2008–2015`) and controlled synthetic Section 8 arms (`B00`, `B10`, `B01`, `B11` + null-world CNDA ablation).

---

## System Architecture & Data Flow

```mermaid
flowchart TD
    F["Farmer Inputs: State, District, Budget, Area (acres)"] --> A0["A0: Evidence Validation & Conflict Check"]
    DB["Local Datasets & Saved Plot Soil Tests"] --> A0
    A0 --> A1["A1: Mandatory Readiness + Fixed-Mass Optional Sufficiency"]
    A1 -->|Mandatory Fail| DEF["DEFER: Insufficient Evidence (Zero Fabrication)"]
    A1 -->|Basic / Enhanced| ML["Candidate Generator: ExtraTrees / ColdStart HGB + Agronomic Rules + ExtraTreesRegressor Prior"]
    ML --> A23["A2/A3 (ADIE-1): Operational R_W(a,c) + Stable Ref Baseline + J(a,c) Utility"]
    A23 --> REC["Ranked Supported Crops (<=5) + Explanations + Versioned Decision"]
    REC --> CULT["Planting Confirmation & Cultivation Lock-in"]
    CULT --> HARV["Harvest Outcome Recording (Area, Production, Unit, Confirmation)"]
    HARV --> A4["A4: ACER Generation & Revision Supersession"]
    A4 -->|Branch 1| RW["Update R_W(a,c) Contextual Memory"]
    A4 -->|Branch 2| A5["A5: Stable Reference CNDA Screening"]
    A5 --> A6["A6: 3-Block Disjoint a6_promote + Bounded ERP Adaptation + Rollback Monitor"]
    RW --> A23
    A6 --> A1
```

---

## Setup, Execution & Validation Commands

### 1. Environment & Database Setup
```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe backend\database\database.py
.\venv\Scripts\python.exe -m backend.crop_recommendation.dataset_setup
```

### 2. Model Training & Recommendation Pipeline (Pre-Trained Artifacts Already Saved Under `models/crop_recommender/`)
```powershell
.\venv\Scripts\python.exe scripts\prepare_recommendation_dataset.py
.\venv\Scripts\python.exe scripts\train_crop_models.py
.\venv\Scripts\python.exe scripts\evaluate_crop_models.py
.\venv\Scripts\python.exe scripts\build_hybrid_recommender.py
.\venv\Scripts\python.exe scripts\generate_recommendations.py
.\venv\Scripts\python.exe scripts\validate_recommendations.py
```

### 3. Patent Validation Experiments (Category B Historical Replay + Category C B00–B11)
```powershell
.\venv\Scripts\python.exe scripts\run_crop_patent_validation.py
```

### 4. Backend & Frontend Startup
```powershell
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000, API docs at /docs)
.\venv\Scripts\python.exe -m uvicorn backend.main:app --reload

# Terminal 2 — React + Vite Frontend (http://localhost:5173)
cd frontend
npm ci
npm run dev
```

### 5. Automated Testing & Frontend Checks
```powershell
.\venv\Scripts\python.exe -B -m pytest -q
cd frontend
npm run lint
npm run build
```

---

## Important Limitations
- Observed historical DES crop production (`1997–2015`) reflects past planted district averages, not counterfactual farm-trial yields.
- District SHC (`2023–25`) records sample category distributions, never farm-level nutrient concentrations in mg/kg.
- Crop/season cultivation input cost registries are incomplete; Option A explicitly reports unverified budget feasibility rather than inventing profitability.
- Software implementation and simulation fidelity do **not** constitute legal patentability or prove real-world farm yield improvement without empirical multi-season field outcomes.
