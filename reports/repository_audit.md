# AgroNexus-AI Repository Audit & Patent Integration Map

**Workspace Root:** `c:\Users\srikar\Downloads\all projects\AgroNexus-AI`  
**Audit Milestone:** Post-Phase 4 Complete Integration (`02-IPR-R003` Authoritative Patent Specification)

## 1. Core Module Layout

| Layer | File / Module | Purpose & Verification Status |
| :--- | :--- | :--- |
| **Authoritative Patent Core** | `backend/patent_v3/reference.py`, `store.py`, `service.py`, `api.py`, `schema.sql`, `evaluation.py` | Single authoritative implementation of `A0–A6`, Claim 19 audit sampling (`select_audit_attributes`), `OfflineLedger`, immutable SQLite event log, and Section 8 `B00–B11` simulator. |
| **Crop Patent Adapter** | `src/patent_crop_engine.py` | Connects `crop_selection` ERP (`crop_selection-india-v1`) to `patent_v3.reference` A0–A6, maps `ExtraTreesRegressor` `rel_yield_log_z` via bounded `[0, 100]` outcome contract, persists `decision_batch`, `cultivation_link`, `harvest_outcome`, and `acer_record` rows. |
| **Hybrid Crop ML Pipeline** | `src/data_loader.py`, `preprocessing.py`, `climate_analysis.py`, `soil_analysis.py`, `historical_analysis.py`, `crop_suitability.py`, `feature_engineering.py`, `model_training.py`, `model_evaluation.py`, `hybrid_ranking.py`, `explainability.py`, `confidence.py` | Pre-trained & validated ML/Hybrid pipeline (`suitability_full_model.joblib`, `suitability_coldstart_model.joblib`, `productivity_model.joblib`) operating with zero future leakage and optional `as_of_year` replay cutoff. |
| **In-Season Field Advisory** | `backend/services/field_advisor.py`, `backend/services/crop_care.py`, `backend/services/cultivation.py`, `backend/services/evidence_providers.py`, `backend/services/weather.py` | Uses `patent_v3.reference` (`a0_to_a3`, `a5_screen_all`, `a6_promote` 3-block confirmation, `a6_rollback_erp`) with zero runtime imports of retired V2 `adaptive_engine.py`. |
| **Database Migrations** | `backend/database/schema.sql`, `migrations/003_cultivations.sql`, `004_crop_care.sql`, `005_field_advisory.sql`, `006_crop_patent_lifecycle.sql` | Additive idempotent SQLite migrations preserving all historical records cleanly. |
| **Frontend UI** | `frontend/src/components/Workspace.jsx` (`CropFinder`), `CultivationPlan.jsx`, `FieldAdvisor.jsx`, `PlantHealth.jsx`, `ResearchLab.jsx` | Implements **Option A** 4-input Crop Finder (`State`, `District`, `Budget`, `Land area in acres`), auto-acquired regional/saved evidence disclosure, crop lock-in, and structured harvest yield recording. |
| **Legacy V2 Modules (Retired)** | `backend/services/adaptive_engine.py`, `benchmark.py`, `spatial_cnda.py`, `scripts/build_crop_recommender.py` | Retained strictly for reference/historical tests; V2 write endpoints return HTTP `410`; zero live production routes invoke `adaptive_engine.py`. |

## 2. Patent Algorithm Mapping (`02-IPR-R003`)

- **A0 (`a0_grade`, `a0_resolve`):** Temporal/spatial validity, canonical units, numeric conflict check (`>0.10`), zero-vs-missing separation -> active in `patent_v3`, `field_advisor`, `crop_care`, `patent_crop_engine`.
- **A1 (`a1_inclusion`, `a1_pathway`, `a1_next_offer`, `a1_replay`):** Mandatory readiness (`defer`) vs fixed-mass optional sufficiency ($\sum w_i = 1$, no denominator shrinkage), hysteresis, cost-gain provider selection, telemetry (`calls`, `bytes`, `cache`, `ms`).
- **A2 (`a2_context`, `a2_distance2`, `HistoricalContextIndex`):** Separate operational ADIE-1 weights ($1-\eta$ base + $\eta$ ERP) vs static reference geometry ($\eta=0$) with `sklearn.BallTree` and `seq <= cutoff`.
- **A3 (`a3_prior`, `a3_estimate`, `a3_candidate_score`):** Shrinkage contextual estimator $R_W(a, c)$ + expected-utility / risk / cost / uncertainty evaluation.
- **A4 (`OfflineLedger.a4_record`):** Execution-linked outcome verification, deduplication, prospective revision supersession, live & reference deviations.
- **A5 (`a5_screen_all`, `select_audit_attributes`):** Reference-distance CNDA excluding anchor episode + Claim 19 suppressed-attribute audit sampling.
- **A6 (`a6_transfer`, `a6_promote`, `a6_rollback_erp`, `evaluate_deterioration`):** Disjoint 3-block confirmation (`discovery`, `confirmation`, `promotion`), Hoeffding `paired_lower` bounds, bounded `[lower, upper]` + `epoch_total_variation`, CAS versioning, and post-promotion deterioration rollback.
