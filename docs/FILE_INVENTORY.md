# File inventory

This public inventory summarizes repository files by role. Generate the local file-level inventory to review exact paths, byte sizes, known references, Git status, runtime and offline use, and the current destination.

```powershell
python scripts/audit_repository.py
```

The report is written under `archive/.audit/`. It records explicit consumers for known dynamically loaded inputs and checks text references in source and documentation. A missing text reference leaves an uncertain file available for review. The before snapshot inventories generated environments and dependencies by path, while the current report summarizes those directories through policy. The local move manifest maps original paths to archive paths and records SHA-256 values.

| File or path | Purpose | Usage and recommendation |
| --- | --- | --- |
| `.gitignore`, `frontend/.gitignore` | Shared and frontend ignore rules | Development. Track both. |
| `.env.example` | Safe environment template | Development and deployment. Track. |
| `backend/main.py`, `backend/auth.py`, `backend/config.py` | API, authentication and environment settings | Runtime. Track. |
| `backend/services/*.py` | Cultivation, evidence, forecasts, V2 experiments and seeding | Runtime and research. Track. |
| `backend/crop_recommendation/*.py` | Catalog, ranker, and regional evidence | Runtime and evaluation. Track. |
| `backend/crop_recommendation/data/` | Crosswalk and soil evidence | Existing published masters, project crosswalk and legacy reference table remain unchanged. Keep the large village aggregate local. |
| `backend/database/` and `backend/data/` | Schema, migrations, operational helpers and templates | Track code, templates and SQL. Keep local databases and backups out of Git. |
| `frontend/src/`, `frontend/public/` | UI and assets | Track active files and preserved componentized views. |
| `frontend/package.json`, `frontend/package-lock.json`, `backend/requirements.txt` | Dependency installation | Track. Keep installed dependencies locally. |
| `data/` | Raw sources, generated exports and runtime inputs | The catalog workbook and two runtime Parquets remain local pending redistribution clearance. Raw and optional offline inputs remain local. [Dataset registry](DATASET_REGISTRY.md) |
| `models/` | Experimental model checkpoints | Keep locally pending source and compatibility review. |
| `scripts/`, `tests/` | Pipeline, evaluation, regression and audit code | Track. Test fixtures are isolated. Keep raw inputs and temporary databases local. |
| `docs/project_review/` | Review records and offline algorithm reference | Track the Python reference and JSON profile needed by contract tests. Keep review drafts locally. |
| Remaining public `docs/`, selected `reports/` | Architecture, setup, benchmark and implementation reports | Track public developer material and small reproducible summaries. |
| `archive/` | Superseded files, exports, private drafts and detailed audit data | Preserve locally. The move manifest identifies the prior locations. |

The largest files and redistribution candidates are listed in the [dataset registry](DATASET_REGISTRY.md). The [cleanup report](CLEANUP_REPORT.md) records the completed moves and reversal steps.
