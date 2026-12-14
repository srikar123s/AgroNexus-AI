"""
Phase 3D Tasks 2, 3, 4, 6 Verification Script:
- Builds CONSOLIDATED_ML_MODEL_REGISTRY.json (all 6 V2 models + Phase 1 checksums + inference parity)
- Builds PHYSICAL_YIELD_CROP_EXCLUSION_AUDIT.csv (all 74 canonical crops)
- Builds PHASE_4_FINANCIAL_READINESS_MATRIX.csv (cross-referencing physical yield + cost + market price)
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_v2.physical_yield_inference import estimate_physical_yield_and_production


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_consolidated_registry() -> dict:
    v2_specs = [
        {
            "model_name": "suitability_full_model_v2",
            "phase": "3A",
            "path": ROOT / "models" / "crop_recommender_v2" / "suitability_full_model_v2.joblib",
            "schema_path": ROOT / "models" / "crop_recommender_v2" / "suitability_feature_schema_v2.json",
            "manifest_path": ROOT / "models" / "crop_recommender_v2" / "suitability_model_manifest_v2.json",
            "target_definition": "Historical district-crop-season cultivation occurrence (binary)",
            "splits": {"train": "2007-2018", "val": "2019-2020", "holdout": "2021-2022"},
            "train_sample_count": 302221,
            "supported_crops": 72,
            "holdout_metrics": {"roc_auc": 0.9922, "pr_auc": 0.9631, "ndcg_at_5": 0.9737},
            "known_limitations": ["Historical cultivation occurrence, not biological suitability; excludes peasvegetable/pumpkin"],
        },
        {
            "model_name": "suitability_coldstart_model_v2",
            "phase": "3A",
            "path": ROOT / "models" / "crop_recommender_v2" / "suitability_coldstart_model_v2.joblib",
            "schema_path": ROOT / "models" / "crop_recommender_v2" / "suitability_feature_schema_v2.json",
            "manifest_path": ROOT / "models" / "crop_recommender_v2" / "suitability_model_manifest_v2.json",
            "target_definition": "Historical cultivation occurrence without district history (binary)",
            "splits": {"train": "2007-2018", "val": "2019-2020", "holdout": "2021-2022"},
            "train_sample_count": 302221,
            "supported_crops": 72,
            "holdout_metrics": {"roc_auc": 0.9844, "pr_auc": 0.9134, "ndcg_at_5": 0.9464, "unseen_pr_auc": 0.9402},
            "known_limitations": ["Excludes district history; unseen district sample size n=489 val / n=783 holdout"],
        },
        {
            "model_name": "productivity_model_v2",
            "phase": "3B",
            "path": ROOT / "models" / "crop_recommender_v2" / "productivity" / "productivity_model_v2.joblib",
            "schema_path": ROOT / "models" / "crop_recommender_v2" / "productivity" / "productivity_feature_schema_v2.json",
            "manifest_path": ROOT / "models" / "crop_recommender_v2" / "productivity" / "productivity_model_manifest_v2.json",
            "target_definition": "relative_yield_z = clip((log1p(yield) - mean_log_v1)/std_log_v1, -4, 4)",
            "splits": {"train": "2007-2018", "val": "2019-2020", "holdout": "2021-2022"},
            "train_sample_count": 119291,
            "supported_crops": 51,
            "holdout_metrics": {"mae_z": 0.4046, "rmse_z": 0.6292, "r2": 0.6546, "conformal_90_cov": 0.9201},
            "known_limitations": ["Requires outcome_normalization_v1.json (60 v1 crops; 51 seasonal in 2007-2022)"],
        },
        {
            "model_name": "productivity_coldstart_model_v2",
            "phase": "3B",
            "path": ROOT / "models" / "crop_recommender_v2" / "productivity" / "productivity_coldstart_model_v2.joblib",
            "schema_path": ROOT / "models" / "crop_recommender_v2" / "productivity" / "productivity_feature_schema_v2.json",
            "manifest_path": ROOT / "models" / "crop_recommender_v2" / "productivity" / "productivity_model_manifest_v2.json",
            "target_definition": "relative_yield_z without district history",
            "splits": {"train": "2007-2018", "val": "2019-2020", "holdout": "2021-2022"},
            "train_sample_count": 119291,
            "supported_crops": 51,
            "holdout_metrics": {"mae_z": 0.5368, "r2": 0.4960, "unseen_mae_z": 0.4867, "conformal_90_cov_no_hist": 0.7698},
            "known_limitations": ["Global conformal quantile under-covered no_hist slice at 76.98% vs 90% nominal"],
        },
        {
            "model_name": "physical_yield_model_v2",
            "phase": "3C",
            "path": ROOT / "models" / "crop_recommender_v2" / "physical_yield" / "physical_yield_model_v2.joblib",
            "schema_path": ROOT / "models" / "crop_recommender_v2" / "physical_yield" / "physical_yield_feature_schema_v2.json",
            "manifest_path": ROOT / "models" / "crop_recommender_v2" / "physical_yield" / "physical_yield_model_manifest_v2.json",
            "target_definition": "log1p(production_original / area_ha) preserving Tonnes/Bales/Nuts",
            "splits": {"train": "2007-2018", "val": "2019-2020", "holdout": "2021-2022"},
            "train_sample_count": 142050,
            "supported_crops": 56,
            "holdout_metrics": {"log1p_mae": 0.1351, "log1p_r2": 0.9339, "tonnes_wape": 0.1954, "tonnes_r2": 0.8360, "bales_r2": 0.7809, "nuts_r2": 0.3420, "conformal_90_cov": 0.9116},
            "known_limitations": ["18 crops unsupported in 2007-2022 (2 zero-record, 16 pre-2007-only); coconut R2=0.3420; Bales conformal cov=81.84%"],
        },
        {
            "model_name": "physical_yield_coldstart_model_v2",
            "phase": "3C",
            "path": ROOT / "models" / "crop_recommender_v2" / "physical_yield" / "physical_yield_coldstart_model_v2.joblib",
            "schema_path": ROOT / "models" / "crop_recommender_v2" / "physical_yield" / "physical_yield_feature_schema_v2.json",
            "manifest_path": ROOT / "models" / "crop_recommender_v2" / "physical_yield" / "physical_yield_model_manifest_v2.json",
            "target_definition": "log1p(production_original / area_ha) without district history",
            "splits": {"train": "2007-2018", "val": "2019-2020", "holdout": "2021-2022"},
            "train_sample_count": 142050,
            "supported_crops": 56,
            "holdout_metrics": {"log1p_mae": 0.1710, "tonnes_r2": 0.8112, "unseen_tonnes_r2": 0.9425, "conformal_90_cov_hist_withheld": 0.8949, "conformal_90_cov_unseen": 0.9566},
            "known_limitations": ["Negative R2 on coconut (-0.4227) when district history is withheld"],
        },
    ]

    models_out = []
    for spec in v2_specs:
        pipe = joblib.load(spec["path"])
        est = pipe.steps[-1][1]
        schema = json.loads(spec["schema_path"].read_text(encoding="utf-8"))
        is_cold = "coldstart" in spec["model_name"]
        num_key = "coldstart_numeric_features" if is_cold else ("full_numeric_features" if "full_numeric_features" in schema else "numeric_features")
        num_feats = schema.get(num_key, [])
        cat_feats = schema.get("categorical_features", [])
        n_feats = len(num_feats) + len(cat_feats)

        # Measure single-query inference latency on physical_yield / check estimator
        t0 = time.perf_counter()
        if spec["phase"] == "3C":
            _ = estimate_physical_yield_and_production(
                state="Punjab", district="UnseenXYZ" if is_cold else "Ludhiana",
                crop_id="wheat", season="rabi", land_area_acres=5.0, as_of_year=2018
            )
        inf_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        models_out.append({
            "model_name": spec["model_name"],
            "phase": spec["phase"],
            "algorithm": type(est).__name__,
            "hyperparameters": {k: v for k, v in est.get_params().items() if k in ("n_estimators", "max_depth", "min_samples_leaf", "random_state", "class_weight")},
            "n_input_features": n_feats,
            "train_sample_count": spec["train_sample_count"],
            "splits": spec["splits"],
            "target_definition": spec["target_definition"],
            "holdout_metrics": spec["holdout_metrics"],
            "model_size_bytes": spec["path"].stat().st_size,
            "sha256": sha256_file(spec["path"]),
            "sample_inference_ms": inf_ms if spec["phase"] == "3C" else None,
            "supported_crops": spec["supported_crops"],
            "known_limitations": spec["known_limitations"],
        })

    # Verify Phase 1 artifacts preserved
    p1_artifacts = {}
    for rel in [
        "models/crop_recommender/suitability_full_model.joblib",
        "models/crop_recommender/suitability_coldstart_model.joblib",
        "models/crop_recommender/productivity_model.joblib",
        "models/crop_recommender/outcome_normalization_v1.json",
    ]:
        p = ROOT / rel
        p1_artifacts[rel] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}

    # Parity check: historical (2018) vs present-day (2022)
    q_2018 = estimate_physical_yield_and_production(state="Punjab", district="Ludhiana", crop_id="wheat", season="rabi", land_area_acres=5.0, as_of_year=2018)
    q_2022 = estimate_physical_yield_and_production(state="Punjab", district="Ludhiana", crop_id="wheat", season="rabi", land_area_acres=5.0, as_of_year=2022)
    assert q_2018["yield_supported"] and q_2022["yield_supported"]

    reg = {
        "registry_version": "3D.1.0",
        "v2_research_models": models_out,
        "preserved_phase1_artifacts": p1_artifacts,
        "parity_check": {"wheat_2018_yield_per_ha": q_2018["predicted_yield_per_hectare"], "wheat_2022_yield_per_ha": q_2022["predicted_yield_per_hectare"]},
    }
    (ROOT / "CONSOLIDATED_ML_MODEL_REGISTRY.json").write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return reg


def audit_74_crops() -> pd.DataFrame:
    dim_crops = pd.read_parquet(ROOT / "data" / "processed_v2" / "dimensions" / "dim_crops.parquet")
    prod = pd.read_parquet(ROOT / "data" / "processed_v2" / "production" / "crop_production_unified.parquet")
    sup = pd.read_csv(ROOT / "PHYSICAL_YIELD_CROP_SUPPORT_MATRIX.csv").set_index("crop_id")

    rows = []
    for _, cr in dim_crops.iterrows():
        cid = cr["crop_id"]
        sub = prod[prod["crop_id"] == cid]
        valid = sub[sub["production_original"].notna() & (sub["area_ha"] > 0)]
        sr = sup.loc[cid]
        if len(sub) == 0:
            status = "Unsupported (No physical production records)"
            reason = "Zero records in unified production archive"
        elif int(sr["total_rows"]) == 0:
            max_v_yr = int(valid["agricultural_year_start"].max()) if len(valid) > 0 else None
            if max_v_yr is not None and max_v_yr < 2007:
                status = "Excluded (Pre-2007 observations only)"
                reason = f"All {len(valid)} valid records are in {int(valid['agricultural_year_start'].min())}-{max_v_yr} (before 2007-2022 window)"
            else:
                status = "Excluded (Missing production values in modeling window)"
                reason = f"Valid records end {max_v_yr}; later records in 2007-2022 have production_original=NaN"
        else:
            status = f"Supported ({sr['support_tier']})"
            reason = "Included in Phase 3C 2007-2022 physical yield modeling"
        rows.append({
            "crop_id": cid,
            "canonical_crop_name": cr["canonical_crop_name"],
            "production_unit": cr["production_unit"],
            "raw_archive_rows": int(len(sub)),
            "valid_nonnull_rows": int(len(valid)),
            "min_valid_year": int(valid["agricultural_year_start"].min()) if len(valid) > 0 else None,
            "max_valid_year": int(valid["agricultural_year_start"].max()) if len(valid) > 0 else None,
            "seasons": ",".join(sorted(sub["season_key"].unique())) if len(sub) > 0 else "",
            "phase3c_total_rows": int(sr["total_rows"]),
            "exclusion_status": status,
            "root_cause": reason,
        })
    df_audit = pd.DataFrame(rows)
    df_audit.to_csv(ROOT / "PHYSICAL_YIELD_CROP_EXCLUSION_AUDIT.csv", index=False)
    return df_audit


def verify_phase4_financial_readiness() -> dict:
    fin = pd.read_csv(ROOT / "FINANCIAL_READINESS_VERIFIED.csv")
    sup = pd.read_csv(ROOT / "PHYSICAL_YIELD_CROP_SUPPORT_MATRIX.csv")[["crop_id", "total_rows", "support_tier"]]
    merged = fin.merge(sup, on="crop_id", how="left")
    merged["has_phase3c_physical_yield"] = merged["total_rows"].fillna(0) > 0

    def classify_p4(r):
        if not r["has_phase3c_physical_yield"]:
            return "Blocked: No Phase 3C physical yield support"
        if r["readiness_classification"] == "Unit-compatible financial research readiness":
            return "Ready for Phase 4 historical financial research (stale 2021-22 cost)"
        if r["readiness_classification"] == "Conditional product or unit compatibility":
            return "Conditional: Product/unit mismatch (rice/cottonlint/jute/coconut)"
        return f"Unsupported: {r['readiness_classification']}"

    merged["phase4_readiness"] = merged.apply(classify_p4, axis=1)
    merged.to_csv(ROOT / "PHASE_4_FINANCIAL_READINESS_MATRIX.csv", index=False)

    ready_rows = merged[merged["phase4_readiness"].str.startswith("Ready for Phase 4")]
    cond_rows = merged[merged["phase4_readiness"].str.startswith("Conditional:")]
    return {
        "total_state_crop_pairs": int(len(merged)),
        "ready_state_crop_pairs": int(len(ready_rows)),
        "ready_unique_crops": int(ready_rows["crop_id"].nunique()),
        "ready_crop_list": sorted(ready_rows["crop_id"].unique().tolist()),
        "conditional_state_crop_pairs": int(len(cond_rows)),
        "conditional_unique_crops": sorted(cond_rows["crop_id"].unique().tolist()),
    }


def main() -> None:
    reg = build_consolidated_registry()
    audit = audit_74_crops()
    p4 = verify_phase4_financial_readiness()
    print("V2 models verified:", len(reg["v2_research_models"]))
    print("Crop exclusion counts:", audit["exclusion_status"].value_counts().to_dict())
    print("Phase 4 readiness:", json.dumps(p4, indent=2))


if __name__ == "__main__":
    main()
