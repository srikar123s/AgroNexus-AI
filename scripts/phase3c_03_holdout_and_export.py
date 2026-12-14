"""
Phase 3C Checkpoints 7-8: Frozen Holdout (2021-2022) Single-Pass Evaluation
and Export of All 7 Physical Yield Research Artifacts under
models/crop_recommender_v2/physical_yield/.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.phase3c_02_benchmark_and_ablate import (
    ALL_COLD_NUM,
    ALL_FULL_NUM,
    CAT_FEATS,
    compute_metrics,
    make_pipeline,
)

PY_MODELS = ROOT / "models" / "crop_recommender_v2" / "physical_yield"
PY_MODELS.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def conformal_quantiles(y_true_log: np.ndarray, y_pred_log: np.ndarray, scale: np.ndarray) -> dict[str, float]:
    r = np.abs(y_true_log - y_pred_log) / scale
    n = len(r)
    q80 = float(np.quantile(r, min(1.0, np.ceil(0.80 * (n + 1)) / n)))
    q90 = float(np.quantile(r, min(1.0, np.ceil(0.90 * (n + 1)) / n)))
    return {"q80": round(q80, 6), "q90": round(q90, 6), "calib_n": int(n)}


def conformal_coverage(y_true_log: np.ndarray, y_pred_log: np.ndarray, scale: np.ndarray, q80: float, q90: float) -> dict[str, float]:
    r = np.abs(y_true_log - y_pred_log) / scale
    return {
        "n": int(len(r)),
        "cov80": round(float(np.mean(r <= q80)), 4),
        "cov90": round(float(np.mean(r <= q90)), 4),
    }


def main() -> None:
    df = pd.read_parquet(ROOT / "PHYSICAL_YIELD_TRAINING_DATASET_V2.parquet")
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    holdout = df[df["split"] == "holdout"].copy()
    holdout_unseen = holdout[holdout["is_unseen_district"] == 1].copy()
    legacy = df[df["is_legacy_2014_15"] == 1].copy()

    # 1. Fit frozen models on train (2007-2018)
    t0 = time.perf_counter()
    full_model = make_pipeline("et", ALL_FULL_NUM, CAT_FEATS)
    full_model.fit(train[ALL_FULL_NUM + CAT_FEATS], train["log_physical_yield"].to_numpy())
    full_fit_s = round(time.perf_counter() - t0, 2)

    t0 = time.perf_counter()
    cold_model = make_pipeline("et", ALL_COLD_NUM, CAT_FEATS)
    cold_model.fit(train[ALL_COLD_NUM + CAT_FEATS], train["log_physical_yield"].to_numpy())
    cold_fit_s = round(time.perf_counter() - t0, 2)

    # Duan smearing on train
    tr_pred_full_log = full_model.predict(train[ALL_FULL_NUM + CAT_FEATS])
    tr_pred_cold_log = cold_model.predict(train[ALL_COLD_NUM + CAT_FEATS])
    duan_full = round(float(np.mean(np.exp(train["log_physical_yield"].to_numpy() - tr_pred_full_log))), 6)
    duan_cold = round(float(np.mean(np.exp(train["log_physical_yield"].to_numpy() - tr_pred_cold_log))), 6)

    # 2. Calibrate conformal quantiles on full val (2019-2020)
    val_scale = np.maximum(val["train_crop_std_log"].to_numpy(dtype=float), 0.15)
    val_true_log = val["log_physical_yield"].to_numpy(dtype=float)
    val_pred_full_log = full_model.predict(val[ALL_FULL_NUM + CAT_FEATS])
    val_pred_cold_log = cold_model.predict(val[ALL_COLD_NUM + CAT_FEATS])

    conf_full = conformal_quantiles(val_true_log, val_pred_full_log, val_scale)
    conf_cold = conformal_quantiles(val_true_log, val_pred_cold_log, val_scale)

    # 3. Single-pass sealed holdout (2021-2022) evaluation
    ho_true_log = holdout["log_physical_yield"].to_numpy(dtype=float)
    ho_scale = np.maximum(holdout["train_crop_std_log"].to_numpy(dtype=float), 0.15)

    ho_pred_full_log = full_model.predict(holdout[ALL_FULL_NUM + CAT_FEATS])
    ho_pred_cold_log = cold_model.predict(holdout[ALL_COLD_NUM + CAT_FEATS])
    ho_pred_full_phys = np.clip(np.expm1(ho_pred_full_log), 0.0, None)
    ho_pred_cold_phys = np.clip(np.expm1(ho_pred_cold_log), 0.0, None)

    m_ho_full = compute_metrics(holdout, ho_pred_full_phys, "holdout_full_et")
    m_ho_cold = compute_metrics(holdout, ho_pred_cold_phys, "holdout_cold_hist_withheld_et")

    # Baselines on holdout for comparison
    s_med_ho = holdout["state_crop_season_prior_yield"].fillna(holdout["crop_prior_median_yield"]).fillna(0.0).to_numpy()
    d_med_ho = np.where(holdout["prior_median_yield_per_ha"].notna(), holdout["prior_median_yield_per_ha"].to_numpy(), s_med_ho)
    m_ho_base_state = compute_metrics(holdout, s_med_ho, "holdout_state_crop_season_median")
    m_ho_base_dist = compute_metrics(holdout, d_med_ho, "holdout_district_crop_season_median")

    # Unseen districts in holdout
    ho_u_true_log = holdout_unseen["log_physical_yield"].to_numpy(dtype=float)
    ho_u_scale = np.maximum(holdout_unseen["train_crop_std_log"].to_numpy(dtype=float), 0.15)
    ho_u_pred_cold_log = cold_model.predict(holdout_unseen[ALL_COLD_NUM + CAT_FEATS])
    m_ho_unseen_cold = compute_metrics(holdout_unseen, np.clip(np.expm1(ho_u_pred_cold_log), 0.0, None), "holdout_unseen_cold_et")
    s_med_ho_u = holdout_unseen["state_crop_season_prior_yield"].fillna(holdout_unseen["crop_prior_median_yield"]).fillna(0.0).to_numpy()
    m_ho_unseen_state = compute_metrics(holdout_unseen, s_med_ho_u, "holdout_unseen_state_baseline")

    # Legacy 2014-2015
    m_legacy_full = compute_metrics(legacy, np.clip(np.expm1(full_model.predict(legacy[ALL_FULL_NUM + CAT_FEATS])), 0.0, None), "legacy_2014_15_full_et")

    # Conformal coverage on holdout
    cov_ho_full = conformal_coverage(ho_true_log, ho_pred_full_log, ho_scale, conf_full["q80"], conf_full["q90"])
    cov_ho_cold = conformal_coverage(ho_true_log, ho_pred_cold_log, ho_scale, conf_cold["q80"], conf_cold["q90"])
    cov_ho_unseen_cold = conformal_coverage(ho_u_true_log, ho_u_pred_cold_log, ho_u_scale, conf_cold["q80"], conf_cold["q90"])

    cov_by_unit_full = {}
    for unit in ["Tonne/Hectare", "Bales/Hectare", "Nuts/Hectare"]:
        mu = (holdout["yield_unit"] == unit).to_numpy()
        if mu.sum() > 0:
            cov_by_unit_full[unit] = conformal_coverage(ho_true_log[mu], ho_pred_full_log[mu], ho_scale[mu], conf_full["q80"], conf_full["q90"])

    # 4. Export all 7 artifacts
    full_path = PY_MODELS / "physical_yield_model_v2.joblib"
    cold_path = PY_MODELS / "physical_yield_coldstart_model_v2.joblib"
    joblib.dump(full_model, full_path, compress=3)
    joblib.dump(cold_model, cold_path, compress=3)

    schema_obj = {
        "schema_version": "2.0.0",
        "full_numeric_features": ALL_FULL_NUM,
        "coldstart_numeric_features": ALL_COLD_NUM,
        "categorical_features": CAT_FEATS,
        "target": "log1p(physical_yield_per_ha)",
        "inverse_transform": "expm1(predicted_log_yield)",
        "units_preserved": ["Tonne/Hectare", "Bales/Hectare", "Nuts/Hectare"],
    }
    (PY_MODELS / "physical_yield_feature_schema_v2.json").write_text(json.dumps(schema_obj, indent=2), encoding="utf-8")

    # Crop support & scaling parameters (fitted strictly on train <= 2018)
    dim_crops = pd.read_parquet(ROOT / "data" / "processed_v2" / "dimensions" / "dim_crops.parquet")
    tr_crop_stats = train.groupby("crop_id").agg(
        train_count=("log_physical_yield", "count"),
        train_crop_mean_log=("log_physical_yield", "mean"),
        train_crop_std_log=("train_crop_std_log", "first"),
        yield_unit=("yield_unit", "first"),
        production_unit=("production_unit", "first"),
        median_yield_per_ha=("physical_yield_per_ha", "median"),
    ).reset_index()
    tr_map = {r["crop_id"]: r for r in tr_crop_stats.to_dict("records")}

    crop_support = {}
    for _, cr in dim_crops.iterrows():
        cid = cr["crop_id"]
        if cid in tr_map:
            r = tr_map[cid]
            crop_support[cid] = {
                "canonical_crop_name": cr["canonical_crop_name"],
                "supported": True,
                "production_unit": r["production_unit"],
                "yield_unit": r["yield_unit"],
                "train_count": int(r["train_count"]),
                "train_crop_mean_log": round(float(r["train_crop_mean_log"]), 6),
                "train_crop_std_log": round(float(max(r["train_crop_std_log"], 0.15)), 6),
                "train_median_yield_per_ha": round(float(r["median_yield_per_ha"]), 4),
            }
        else:
            crop_support[cid] = {
                "canonical_crop_name": cr["canonical_crop_name"],
                "supported": False,
                "reason": "no_physical_production_records" if cid in ("peasvegetable", "pumpkin") else "pre_2007_only_no_modeling_window_records",
            }
    (PY_MODELS / "physical_yield_crop_support_v2.json").write_text(json.dumps(crop_support, indent=2), encoding="utf-8")

    preproc_obj = {
        "contract_version": "2.0.0",
        "target_transform": "log1p(production_original / area_ha)",
        "inverse_transform": "max(0.0, expm1(pred_log))",
        "duan_smearing_train": {"full": duan_full, "cold": duan_cold},
        "acre_to_hectare": 0.40468564224,
        "season_mapping": {"kharif": "kharif", "autumn": "kharif", "rabi": "rabi", "winter": "rabi", "summer": "summer", "whole_year": "whole_year"},
        "coldstart_routing_rule": "Route to coldstart model when prior_obs_count == 0 or lag1_yield_per_ha is null",
        "unsupported_crops": ["peasvegetable", "pumpkin"],
    }
    (PY_MODELS / "physical_yield_preprocessing_contract_v2.json").write_text(json.dumps(preproc_obj, indent=2), encoding="utf-8")

    unc_obj = {
        "contract_version": "2.0.0",
        "method": "crop_std_scaled_split_conformal_log1p",
        "calibration_split": "val (2019-2020)",
        "scale_floor": 0.15,
        "full_history": conf_full,
        "cold_start": conf_cold,
        "holdout_coverage_full": cov_ho_full,
        "holdout_coverage_cold": cov_ho_cold,
        "holdout_coverage_unseen_cold": cov_ho_unseen_cold,
        "holdout_coverage_by_unit_full": cov_by_unit_full,
    }
    (PY_MODELS / "physical_yield_uncertainty_contract_v2.json").write_text(json.dumps(unc_obj, indent=2), encoding="utf-8")

    manifest_obj = {
        "model_family": "physical_yield_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "research_only_not_deployed",
        "algorithm": "ExtraTreesRegressor(n_estimators=80, max_depth=22, min_samples_leaf=2, random_state=42)",
        "splits": {"train": "2007-2018", "val": "2019-2020", "holdout": "2021-2022"},
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "holdout_rows": int(len(holdout)),
        "crops_supported": int(len(tr_map)),
        "artifacts": {
            "full_model": {"path": str(full_path.relative_to(ROOT)), "size_bytes": full_path.stat().st_size, "sha256": sha256_file(full_path), "fit_s": full_fit_s},
            "coldstart_model": {"path": str(cold_path.relative_to(ROOT)), "size_bytes": cold_path.stat().st_size, "sha256": sha256_file(cold_path), "fit_s": cold_fit_s},
        },
    }
    (PY_MODELS / "physical_yield_model_manifest_v2.json").write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")

    ho_eval = {
        "holdout_metrics": [m_ho_full, m_ho_cold, m_ho_base_dist, m_ho_base_state, m_ho_unseen_cold, m_ho_unseen_state, m_legacy_full],
        "conformal_holdout": {"full": cov_ho_full, "cold": cov_ho_cold, "unseen_cold": cov_ho_unseen_cold, "by_unit_full": cov_by_unit_full},
    }
    (PY_MODELS / "holdout_evaluation.json").write_text(json.dumps(ho_eval, indent=2), encoding="utf-8")
    print("Holdout & Export Complete!")
    print(json.dumps(ho_eval, indent=2))


if __name__ == "__main__":
    main()
