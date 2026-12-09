# AgroNexus AI

AgroNexus helps farmers screen crop options using available district evidence, record cultivations, and manage season tasks. It also includes a research environment for auditing evidence readiness, intervention decisions, outcomes and adaptive updates.

## Features

- Crop screening from state, district, budget in INR, and land area in acres. The backend selects the season and loads district evidence automatically.
- Owned cultivation records, versioned management templates, tasks, and field activity logs. Guidance availability depends on the reviewed template registry.
- Plant health checks from a camera or uploaded photo, using local models for the crops listed on the Plant health screen.
- Planting-linked photo findings and next-step advice, with confirmed work and follow-ups saved in the field diary. Activity summarizes the farmer's own records.
- Coordinate-based weather with provider, timestamp, and cache status, plus soil category lookups and a separate advanced evidence API.
- An optional Research lab for matched V2 simulator runs, the frozen legacy V2 comparison, and a historical cultivation benchmark.

## Stack and layout

React and Vite provide the UI. FastAPI, SQLite, pandas, and PyArrow support the backend. The local setup was verified with Python 3.12, Node 24, and npm 11.

| Directory | Contents |
| --- | --- |
| `frontend/` | React UI, API client, cultivation screens, and static assets |
| `backend/` | HTTP routes, crop ranking, services, SQL migrations, and ML adapters |
| `data/` | Local crop catalog, historical inputs and optional offline archives |
| `scripts/` | Data processing, validation, reproducibility, and audits |
| `tests/` | API, cultivation, adaptive research and recommendation regressions |
| `docs/`, `reports/` | Architecture, operating instructions and benchmark summaries |

## Local setup

From the repository root, create a Python environment and install the declared dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.\.venv\Scripts\python.exe -m backend.crop_recommendation.dataset_setup
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

On POSIX systems use `./.venv/bin/python` in place of the Windows path. The dataset check reports any missing paths. For a code-only setup, the API can still start and serve health and other endpoints. Its interactive API is at `http://127.0.0.1:8000/docs`.

In another shell, start the frontend.

```powershell
cd frontend
npm ci
npm run dev
```

The frontend defaults to `http://127.0.0.1:8000` for its API. Set `VITE_API_URL` before starting Vite to point it at another backend. [Backend environment template](.env.example)

The backend reads environment variables from the process. Export the relevant values from the template in your shell or deployment configuration. Set `AUTH_MODE=required`, a strong `JWT_SECRET`, and explicit CORS origins for a hosted instance. Treat public hosting as a separate readiness decision.

To enable **Continue with Google**, use the [Google sign-in setup](docs/production-foundations.md#google-sign-in) and put the OAuth client credentials in the ignored root `.env` file.

## Data and models

GitHub distributes the code, tests, and existing reference tables. To enable crop recommendation, place authorized copies of the following inputs under the repository root before starting or restarting the backend.

- `data/agronexus_ecocrop_final_82_crops_with_npk1.csv.xlsx`
- `data/processed/district_climate_features_weighted_2000_2024.parquet`
- `data/processed/crop_climate_integrated_2000_2015.parquet`, or the compatible local archive `data/crop_production_history.csv`. The CSV takes precedence if present.

The three workbook and Parquet files remain local while redistribution rights are unverified. If inputs are missing, crop recommendation returns HTTP 503 with the missing paths. The catalog endpoint requires the workbook. The application has no synthetic data fallback for this workflow. Acquisition guidance, schemas and optional training data are documented in the [dataset registry](docs/DATASET_REGISTRY.md).

The crop engine uses screened evidence and historical cultivation records. Its current model gate keeps yield and climate-risk models inactive.

To enable Plant health, install the photo-check dependencies into the same environment as the backend, then restart it. Keep the project checkpoints under models/ or set PLANT_HEALTH_MODEL_DIR to the server's model directory.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r backend/requirements-plant-health.txt
~~~

The camera uses the browser's permission prompt. Serve the frontend over HTTPS for camera use on a phone. Saved photos can also be uploaded directly. [ML integration details](backend/ml/README.md)

Open **My crop → Check a plant photo** to save the finding against a planting.
Use **My crop → Next step** to request advice from a saved observation or photo
finding. After doing the suggested step, confirm it and record how helpful it
was. The adaptive record measures reported usefulness of monitoring or seeking
advice. Live evidence-profile weights stay fixed pending validation of real
field feedback.

## Research lab

Set the backend process environment variable `RESEARCH_LAB_ENABLED=true` and restart the API. After signing in, open **Research lab** in the sidebar. The setting defaults to off for farmer installations.

The matched V2 replay runs fixed, outcome-only, ERP-only and joint policies on the same synthetic tomato scenarios with the same initial policy and simulated source costs. Each run uses isolated in-memory databases. The comparison reports prediction error for selected actions, simulated outcomes, best feasible choices, evidence cost, abstentions, and learner updates. It gives a descriptive comparison for the selected seed. See the [evaluation plan](docs/project_review/RESEARCH_EVALUATION_PLAN.md) for the separate third-pass experiment and real-field validation requirements.

## Validation

```powershell
.\.venv\Scripts\python.exe -m pytest -q
cd frontend
npm run lint
npm run build
```

On a code-only checkout, the test suite exercises the missing-data response and runs tests that use their own fixtures or tracked reference files. Tests that require the actual crop inputs report a skip until authorized local copies are installed.

Use the [project structure](docs/PROJECT_STRUCTURE.md) for data flow and runtime dependencies, and the [Git tracking policy](docs/GIT_TRACKING_POLICY.md) before introducing large artifacts.
