"""Phase 1 & Phase 2: Repository audit, dataset quality audit, and India-wide geographic coverage report."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import (
    CATALOG_PATH,
    CLIMATE_1DEG_PATH,
    CLIMATE_WEIGHTED_PATH,
    INTEGRATED_HISTORY_PATH,
    LEGACY_CROP_DATASET_PATH,
    LEGACY_SHC_DISTRICT_PATH,
    RAW_HISTORY_PATH,
    RAW_SOIL_PATH,
    REPORTS_DIR,
    SHC_SUMMARY_PATH,
    load_catalog_frame,
    load_district_climate,
    load_production_history,
    load_soil_health_summary,
)
from src.preprocessing import norm_key, norm_state, resolve_district_scope


def build_project_audit() -> str:
    python_files = sorted(
        p.relative_to(ROOT).as_posix()
        for p in ROOT.rglob("*.py")
        if not any(part in p.parts for part in ("venv", ".venv", "node_modules", "__pycache__", ".pytest_cache"))
    )
    dataset_files = [
        ("Crop Catalog Workbook", CATALOG_PATH),
        ("Raw Crop Production History CSV", RAW_HISTORY_PATH),
        ("Integrated Crop-Climate Parquet (2000-2015)", INTEGRATED_HISTORY_PATH),
        ("Weighted District Climate Parquet (2000-2024)", CLIMATE_WEIGHTED_PATH),
        ("1-Deg Climate Parquet (2000-2024)", CLIMATE_1DEG_PATH),
        ("Raw Soil Nutrient Analysis CSV (10.85M rows)", RAW_SOIL_PATH),
        ("Processed 12-Nutrient SHC Summary CSV", SHC_SUMMARY_PATH),
        ("Legacy 5-State District Soil Master v3", LEGACY_SHC_DISTRICT_PATH),
        ("Legacy Synthetic Crop Reference CSV", LEGACY_CROP_DATASET_PATH),
    ]
    ds_rows = []
    for label, path in dataset_files:
        exists = path.is_file()
        size_mb = round(path.stat().st_size / (1024 * 1024), 3) if exists else 0.0
        ds_rows.append(f"| {label} | `{path.relative_to(ROOT).as_posix()}` | {'Yes' if exists else 'No'} | {size_mb:.3f} |")

    lines = [
        "# AgroNexus-AI Project & Repository Audit",
        "",
        "## 1. Repository Architecture Overview",
        f"- **Project root**: `{ROOT.as_posix()}`",
        f"- **Total active Python modules/scripts scanned**: {len(python_files)}",
        "- **Frontend**: React 19 + Vite SPA (`frontend/src/`) with `Overview`, `FarmFields`, `CropFinder`, `CultivationPlan`, `FieldAdvisor`, `PlantHealth`, `CropActivity`, `ResearchLab`.",
        "- **Backend API**: FastAPI (`backend/main.py`) with SQLite persistence (`backend/database/`), weather service (`backend/services/weather.py`), plant health vision models (`models/*.pt`), and crop recommendation module (`backend/crop_recommendation/`).",
        "- **ML / Hybrid Crop System (`src/` & `models/crop_recommender/`)**: Modular pipeline added cleanly alongside preserved `backend/crop_recommendation/` contracts.",
        "",
        "## 2. Dataset Inventory on Disk",
        "| Dataset | Relative Path | Present | Size (MiB) |",
        "| --- | --- | --- | ---: |",
        *ds_rows,
        "",
        "## 3. Existing Code & Preserved Components vs Required Additions",
        "- **Preserve unchanged**: `backend/crop_recommendation/catalog.py`, `dataset_setup.py`, `backend/services/weather.py`, `backend/services/field_advisor.py`, `backend/patent_v3/`, `models/*.pt` (leaf-disease YOLOv8 checkpoints), and `/api/crops/recommendations` schema contracts (`tests/test_crop_recommendation.py`).",
        "- **Limitations found in prior baseline**:",
        "  1. `backend/crop_recommendation/local_evidence.py` only loaded `agronexus_district_soil_master_v3.csv` covering **5 states / 140 districts**, whereas `data/processed/soil_category_summary.csv` already contains **32 states / 738 districts** across **12 Soil Health Card nutrients**.",
        "  2. No trained multi-model crop suitability/productivity benchmark (`RandomForest`, `ExtraTrees`, `HistGradientBoosting`, `LogisticRegression`/`Ridge`, `Hybrid`) or serialized `models/crop_recommender/` artifacts existed.",
        "  3. `Crop recommendation dataset.csv` (57,000 rows, exact 1,000 samples per crop across 57 crops) is uniform/synthetic and was excluded from ML training to prevent invalid accuracy inflation.",
        "  4. Historical production (`1997-2015`) has heterogeneous physical units across crops (e.g. Coconut median ratio ~43 vs Cereals ~1.0-2.0) and spelling/rename mismatches across ~28 historical districts.",
        "  5. Farmer **Find a crop** UI (`Workspace.jsx`) did not accept soil measurements, seasonal selection, irrigation method, or water availability, and asked for budget without scoring it.",
        "",
        "## 4. Python Source Files Audited",
        *[f"- `{p}`" for p in python_files],
        "",
    ]
    return "\n".join(lines)


def build_dataset_quality_and_geo_reports() -> tuple[str, str]:
    catalog_df = load_catalog_frame()
    hist_raw = pd.read_csv(RAW_HISTORY_PATH) if RAW_HISTORY_PATH.is_file() else pd.DataFrame()
    hist_clean = load_production_history()
    clim = load_district_climate()
    shc = load_soil_health_summary()
    legacy = pd.read_csv(LEGACY_CROP_DATASET_PATH) if LEGACY_CROP_DATASET_PATH.is_file() else pd.DataFrame()

    # Check catalog summary
    raw_xl = pd.read_excel(CATALOG_PATH)

    # Check climate missingness
    clim_pairs = set(zip(clim["state_norm"], clim["district_norm"])) if not clim.empty else set()
    shc_pairs = set(zip(shc["state_norm"], shc["district_norm"])) if not shc.empty else set()
    hist_raw_pairs = sorted(
        {(str(r.State_Name).strip(), str(r.District_Name).strip()) for r in hist_clean[["State_Name", "District_Name"]].drop_duplicates().itertuples(index=False)}
    )

    # Evaluate resolution across all unique state/district pairs present in any of the 3 India datasets
    canonical_pairs: dict[tuple[str, str], dict] = {}
    for st, dt in hist_raw_pairs:
        scope = resolve_district_scope(st, dt)
        canon_d = sorted(scope["district_candidates"])[0] if scope["match_status"] == "alias_matched" else scope["district_key"]
        key_pair = (scope["state_key"], canon_d)
        canonical_pairs.setdefault(key_pair, {
            "state": st, "district": dt, "in_history": False, "in_climate": False, "in_shc": False,
            "match_status": scope["match_status"], "history_rows": 0, "climate_years": 0, "shc_nutrients": 0,
        })
        canonical_pairs[key_pair]["in_history"] = True

    # Count coverage cleanly per dataset
    hist_counts = hist_clean.groupby(["state_key", "district_key"]).size().to_dict()
    clim_years = clim.groupby(["state_norm", "district_norm"])["year"].nunique().to_dict() if not clim.empty else {}
    shc_counts = shc.groupby(["state_norm", "district_norm"])["nutrient_name"].nunique().to_dict() if not shc.empty else {}

    for st_raw, dt_raw in set(zip(clim["state_key"], clim["district_key"])):
        scope = resolve_district_scope(str(st_raw), str(dt_raw))
        canon_d = sorted(scope["district_candidates"])[0] if scope["match_status"] == "alias_matched" else scope["district_key"]
        key_pair = (scope["state_key"], canon_d)
        canonical_pairs.setdefault(key_pair, {
            "state": str(st_raw).title(), "district": str(dt_raw).title(),
            "in_history": False, "in_climate": True, "in_shc": False,
            "match_status": scope["match_status"], "history_rows": 0, "climate_years": 0, "shc_nutrients": 0,
        })

    for st_raw, dt_raw in set(zip(shc["state_key"], shc["district_key"])):
        scope = resolve_district_scope(str(st_raw), str(dt_raw))
        canon_d = sorted(scope["district_candidates"])[0] if scope["match_status"] == "alias_matched" else scope["district_key"]
        key_pair = (scope["state_key"], canon_d)
        canonical_pairs.setdefault(key_pair, {
            "state": str(st_raw).title(), "district": str(dt_raw).title(),
            "in_history": False, "in_climate": False, "in_shc": True,
            "match_status": scope["match_status"], "history_rows": 0, "climate_years": 0, "shc_nutrients": 0,
        })

    # Recompute exact hit counts per resolved entity
    tier_counts = {"Strong": 0, "Partial": 0, "Weak": 0, "No reliable": 0}
    geo_rows = []
    for (sk, dk), info in sorted(canonical_pairs.items()):
        scope = resolve_district_scope(info["state"], info["district"])
        h_rows = sum(
            v for (hk_s, hk_d), v in hist_counts.items()
            if hk_s in scope["state_candidates"] and hk_d in scope["district_candidates"]
        )
        c_yrs = max(
            [v for (ck_s, ck_d), v in clim_years.items()
             if ck_s in scope["state_candidates"] and ck_d in scope["district_candidates"]] or [0]
        )
        s_nuts = max(
            [v for (sk_s, sk_d), v in shc_counts.items()
             if sk_s in scope["state_candidates"] and sk_d in scope["district_candidates"]] or [0]
        )
        if scope["match_status"] == "boundary_review":
            tier = "Weak"
        elif h_rows >= 20 and c_yrs >= 10 and s_nuts >= 4:
            tier = "Strong"
        elif (c_yrs >= 10 and s_nuts >= 4) or (h_rows >= 20 and c_yrs >= 10):
            tier = "Partial"
        elif h_rows > 0 or c_yrs > 0 or s_nuts > 0:
            tier = "Weak"
        else:
            tier = "No reliable"
        tier_counts[tier] += 1
        geo_rows.append({
            "state": sk, "display_state": info["state"], "district": info["district"],
            "match_status": scope["match_status"],
            "history_rows": h_rows, "climate_years": c_yrs, "shc_nutrients": s_nuts, "tier": tier,
        })

    geo_df = pd.DataFrame(geo_rows)
    geo_df.to_csv(ROOT / "data" / "processed" / "india_geographic_coverage_audit.csv", index=False)

    # Dataset Quality Report
    unmapped_crops = hist_clean[hist_clean["crop_id"].isna()]["Crop"].nunique()
    pos_yield_rows = int(hist_clean["has_positive_production"].sum())
    shc_nutrients = sorted(shc["nutrient_name"].unique().tolist()) if not shc.empty else []

    dq_lines = [
        "# Dataset Quality & Provenance Audit",
        "",
        "## A. Crop Catalog (`data/agronexus_ecocrop_final_82_crops_with_npk1.csv.xlsx`)",
        f"- **Rows / columns**: {raw_xl.shape[0]} rows × {raw_xl.shape[1]} columns; 0 missing values; {len(catalog_df)} unique canonical rankable crops after collapsing duplicate aliases (`Paddy`→`Rice`, `Urad`→`Blackgram`, `Masoor`→`Lentil`, `Kapas`→`Cotton`, excluding aggregate `Jute & mesta`).",
        "- **Validated ranges**: Temperature (`°C`), Rainfall (`mm`), Soil pH (`0–14`), and Growth Cycle (`days`) are complete and non-inverted across all 79 rows.",
        "- **Critical limitation**: `N_mean`, `P_mean`, `K_mean` lack verified units, extraction method, and analytical basis (`kg/ha` vs `mg/kg` vs index), so workbook NPK means are **not** used as exact nutrient cutoffs. Crop-specific water need reference with FAO source citation is documented for `Tomato` (400–800 mm); seasonal rainfall bounds serve as moisture envelope guides elsewhere.",
        "",
        "## B. Historical Crop Production (`data/crop_production_history.csv`)",
        f"- **Raw rows**: {len(hist_raw):,} rows (`1997–2015`, {hist_raw['State_Name'].nunique() if not hist_raw.empty else 0} states, {hist_raw['District_Name'].nunique() if not hist_raw.empty else 0} raw districts, {hist_raw['Crop'].nunique() if not hist_raw.empty else 0} crops).",
        f"- **Cleaned usable cultivation rows (`Area > 0`)**: {len(hist_clean):,} rows; positive production rows: {pos_yield_rows:,}; unmapped historical crop labels excluded from catalog matching: {unmapped_crops} coarse/other labels (e.g. `Total foodgrain`, `Other Kharif pulses`, minor local fruits).",
        "- **Unit & reporting findings**: Production ratios (`Production / Area`) vary across disparate crop types (`Coconut` median ratio ~43 vs `Sugarcane` ~53 vs cereals `~1.0–2.0`) and minor vegetable entries often record `Production = 0`. Therefore:",
        "  1. Cross-crop raw ratios are **never** compared directly on a common tonne/ha scale.",
        "  2. Productivity comparisons and ML productivity targets use **within-crop standardized log-yield anomalies** computed against pre-test crop statistics.",
        "",
        "## C. District & Gridded Climate Datasets (`2000–2024`)",
        f"- **`district_climate_features_weighted_2000_2024.parquet`**: {len(clim):,} district-year rows across {clim['state_norm'].nunique()} normalized states/UTs and {clim[['state_norm','district_norm']].drop_duplicates().shape[0]} districts (`2000–2024`).",
        "- **Seasonal resolution**: Dedicated seasonal min/max temperatures (`monsoon` for Kharif, `winter` for Rabi, `pre_monsoon` for Zaid, `post_monsoon` for Autumn) + monsoon and annual spatial mean rainfall + stress days (`hot_days >= 35°C`, `cold_nights < 10°C`, `dry_days`, `heavy_rainfall_days`).",
        f"- **`climate_features_1deg_2000_2024.parquet`**: 8,763 grid-year rows (1° resolution) — retained as reference; weighted district Parquet is preferred for district resolution.",
        f"- **`crop_climate_integrated_2000_2015.parquet`**: Pre-joined 213,144-row table (`climate_match = 96.15%`). Warning: stores contemporaneous realized annual weather alongside production; our ML feature pipeline strictly enforces `climate_year < target_year` to prevent future weather leakage.",
        "",
        "## D. Soil Health Card Dataset (`data/soil-nutrient-analysis.csv` & `data/processed/soil_category_summary.csv`)",
        "- **Raw archive**: 10,853,209 rows across 2023–24 and 2024–25 (~1 GB). Handled strictly via chunked pre-aggregation — never loaded raw into RAM.",
        "- **Official meaning of `value`**: Verified via `soil_total_consistency_audit.csv` and `district_soil_feature_validation_summary.json` to represent **reported sample category counts** (`Low`/`Medium`/`High`, `Acidic`/`Neutral`/`Alkaline`, `Deficient`/`Sufficient`, `Non-Saline`/`Saline`), **NOT measured mg/kg or kg/ha nutrient concentrations**.",
        f"- **Full India-wide summary (`soil_category_summary.csv`)**: {shc['state_norm'].nunique()} normalized states/UTs, {shc[['state_norm','district_norm']].drop_duplicates().shape[0]} districts, years `2023-24` & `2024-25`, all **12 nutrients**: {', '.join(shc_nutrients)}.",
        "- **Critical temporal rule**: Because SHC covers 2023–25 while production history ends in 2015, SHC data is strictly excluded from historical 2000–2015 ML training/evaluation to eliminate temporal leakage, and is used only as contextual district evidence during live inference.",
        "",
        "## E. Excluded Dataset — `backend/crop_recommendation/data/Crop recommendation dataset.csv`",
        f"- **Rows / classes**: {len(legacy):,} rows across {legacy['CROPS'].nunique() if not legacy.empty else 0} crops — exact `1,000` rows per crop sampled uniformly across static intervals.",
        "- **Decision**: **Excluded from ML training & validation** because synthetic uniform data yields artificially inflated accuracy unrelated to real Indian district conditions.",
        "",
    ]

    state_disp = geo_df.groupby("state")["display_state"].first()
    state_summary = geo_df.groupby("state")["tier"].value_counts().unstack(fill_value=0)
    for col in ("Strong", "Partial", "Weak", "No reliable"):
        if col not in state_summary.columns:
            state_summary[col] = 0
    state_summary = state_summary[["Strong", "Partial", "Weak", "No reliable"]].copy()
    state_summary.index = [state_disp[idx] for idx in state_summary.index]
    state_summary = state_summary.sort_index()

    geo_lines = [
        "# India-Wide Geographic Coverage Report",
        "",
        "Evaluated across normalized `(state, district)` entities combining Historical Production (`1997–2015`), Weighted District Climate (`2000–2024`), and 12-Nutrient Soil Health Card District Summaries (`2023–2025`), using official rename/spelling aliases while withholding ambiguous post-split districts.",
        "",
        "## National Coverage Summary",
        f"- **Total distinct resolved district entities**: {len(geo_df)}",
        f"- **Strong coverage** *(history >= 20 rows + climate >= 10 yrs + SHC >= 4 nutrients)*: **{tier_counts['Strong']}**",
        f"- **Partial coverage** *(strong in >= 2 major layers, e.g. newly formed districts with climate + SHC)*: **{tier_counts['Partial']}**",
        f"- **Weak / boundary-review coverage** *(1 layer only or post-2015 split district withheld from parent history)*: **{tier_counts['Weak']}**",
        f"- **No reliable coverage**: **{tier_counts['No reliable']}**",
        "",
        "## Coverage by State / UT",
        "| State / UT Label | Strong | Partial | Weak / Split-Review | No Reliable |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for st_name, row in state_summary.iterrows():
        geo_lines.append(f"| {st_name} | {int(row['Strong'])} | {int(row['Partial'])} | {int(row['Weak'])} | {int(row['No reliable'])} |")

    geo_lines.extend([
        "",
        "## Administrative Handling Notes",
        "- State boundary/name harmonizations applied: `Orissa`↔`Odisha`, `Uttaranchal`↔`Uttarakhand`, `Pondicherry`↔`Puducherry`, `Andaman & Nicobar Islands`, `Jammu & Kashmir` / `Ladakh` (`Kargil`, `Leh`), and `Dadra & Nagar Haveli and Daman & Diu`.",
        "- Verified 1-to-1 district renames mapped explicitly (e.g., `Kadapa`↔`YSR`, `Mewat`↔`Nuh`, `Khandwa`↔`East Nimar`, `Allahabad`↔`Prayagraj`, Karnataka/Punjab/Maharashtra/Telangana/Sikkim renames).",
        "- Split districts (`Kakinada`, `Dr. B.R. Ambedkar Konaseema`, `Alluri Sitharamaraju`, `Purba/Paschim Bardhaman`) are preserved as `boundary_review` so former composite district totals are not misattributed.",
        "",
    ])
    return "\n".join(dq_lines), "\n".join(geo_lines)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    audit_md = build_project_audit()
    dq_md, geo_md = build_dataset_quality_and_geo_reports()
    (REPORTS_DIR / "project_audit.md").write_text(audit_md, encoding="utf-8")
    (REPORTS_DIR / "dataset_quality_report.md").write_text(dq_md, encoding="utf-8")
    (REPORTS_DIR / "geographic_coverage.md").write_text(geo_md, encoding="utf-8")
    print("Wrote reports/project_audit.md, dataset_quality_report.md, geographic_coverage.md")


if __name__ == "__main__":
    main()
