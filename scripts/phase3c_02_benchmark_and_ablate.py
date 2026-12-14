"""
Phase 3C Checkpoints 3-6: Baselines, Modeling Strategies, Model Benchmarking,
9-Stage Feature Ablation, Cold-Start Evaluation, and Conformal Calibration.

Strictly uses train (2007-2018) and val (2019-2020). Holdout (2021-2022) is
NEVER accessed or evaluated here.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PY_MODELS = ROOT / "models" / "crop_recommender_v2" / "physical_yield"
PY_MODELS.mkdir(parents=True, exist_ok=True)

HIST_YIELD_FEATS = [
    "lag1_yield_per_ha",
    "lag2_yield_per_ha",
    "lag1_log_yield",
    "lag2_log_yield",
    "prev_cal_yr_yield_per_ha",
    "prior_obs_count",
    "prior_mean_yield_per_ha",
    "prior_median_yield_per_ha",
    "prior_std_yield_per_ha",
    "prior_trend_yield_per_ha",
    "years_since_last_yield",
    "state_crop_season_prior_yield",
    "crop_prior_median_yield",
]
HIST_AREA_FEATS = [
    "lag1_log_area",
    "prior_median_log_area",
    "prior_area_cv",
    "lag1_area_share",
]
CLIMATE_FEATS = [
    "prev_yr_tmean_c",
    "prev_yr_rain_mm",
    "prev_yr_hot_days",
    "temp_anomaly_prev_yr",
    "seas_tmean_prior",
    "seas_rain_prior",
    "rain_cv_10yr",
    "hot_days_10yr",
    "cold_nights_10yr",
    "dry_days_10yr",
    "heavy_rain_days_10yr",
]
AGRONOMIC_FEATS = [
    "temp_min",
    "temp_max",
    "rain_min",
    "rain_max",
    "ph_min",
    "ph_max",
    "duration_min",
    "duration_max",
    "temp_suitability_fit",
    "rain_suitability_fit",
    "duration_suitability_fit",
]
IRR_FEATS = [
    "reg_net_irrigated_ha_prior",
    "reg_tubewell_share_prior",
    "reg_canal_share_prior",
    "has_regional_irrigation_prior",
]
FAO_FEATS = [
    "kc_mid",
    "fao56_root_depth_m",
    "fao56_has_params",
]
FRESH_FEATS = [
    "irr_evidence_age_yrs",
    "clim_years_prior",
    "seas_rain_cov_prior",
]
CAT_FEATS = ["canon_state", "season_key", "crop_id"]

ALL_FULL_NUM = HIST_YIELD_FEATS + HIST_AREA_FEATS + CLIMATE_FEATS + AGRONOMIC_FEATS + IRR_FEATS + FAO_FEATS + FRESH_FEATS
ALL_COLD_NUM = ["state_crop_season_prior_yield", "crop_prior_median_yield"] + CLIMATE_FEATS + AGRONOMIC_FEATS + IRR_FEATS + FAO_FEATS + FRESH_FEATS


def compute_metrics(df_eval: pd.DataFrame, y_pred: np.ndarray, label: str) -> dict:
    y_true = df_eval["physical_yield_per_ha"].to_numpy(dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    log_true = np.log1p(y_true)
    log_pred = np.log1p(y_pred)
    std_log = np.maximum(df_eval["train_crop_std_log"].to_numpy(dtype=float), 0.15)
    norm_z_err = np.abs(log_true - log_pred) / std_log

    out = {
        "model": label,
        "n_rows": int(len(df_eval)),
        "log1p_mae": round(float(mean_absolute_error(log_true, log_pred)), 4),
        "log1p_rmse": round(float(root_mean_squared_error(log_true, log_pred)), 4),
        "log1p_r2": round(float(r2_score(log_true, log_pred)), 4),
        "norm_z_mae": round(float(np.mean(norm_z_err)), 4),
    }

    for unit, col_prefix in [("Tonne/Hectare", "tonnes"), ("Bales/Hectare", "bales"), ("Nuts/Hectare", "nuts")]:
        m = (df_eval["yield_unit"] == unit).to_numpy()
        if m.sum() == 0:
            continue
        yt, yp = y_true[m], y_pred[m]
        denom = float(np.sum(np.abs(yt)))
        wape = float(np.sum(np.abs(yt - yp)) / denom) if denom > 0 else np.nan
        out[f"{col_prefix}_n"] = int(m.sum())
        out[f"{col_prefix}_mae"] = round(float(mean_absolute_error(yt, yp)), 4)
        out[f"{col_prefix}_medae"] = round(float(median_absolute_error(yt, yp)), 4)
        out[f"{col_prefix}_rmse"] = round(float(root_mean_squared_error(yt, yp)), 4)
        out[f"{col_prefix}_wape"] = round(wape, 4)
        out[f"{col_prefix}_r2"] = round(float(r2_score(yt, yp)), 4) if np.std(yt) > 1e-9 else None
    return out


def make_pipeline(algo: str, num_cols: list[str], cat_cols: list[str]) -> Pipeline:
    if algo == "ridge":
        pre = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])
        return Pipeline([("pre", pre), ("reg", Ridge(alpha=10.0, random_state=42))])
    elif algo in ("rf", "et"):
        pre = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ])
        if algo == "rf":
            reg = RandomForestRegressor(n_estimators=60, max_depth=18, min_samples_leaf=3, n_jobs=-1, random_state=42)
        else:
            reg = ExtraTreesRegressor(n_estimators=80, max_depth=22, min_samples_leaf=2, n_jobs=-1, random_state=42)
        return Pipeline([("pre", pre), ("reg", reg)])
    elif algo == "hgb":
        pre = ColumnTransformer([
            ("num", "passthrough", num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ])
        reg = HistGradientBoostingRegressor(max_iter=200, max_depth=10, learning_rate=0.06, min_samples_leaf=20, random_state=42)
        return Pipeline([("pre", pre), ("reg", reg)])
    raise ValueError(algo)


def eval_baselines(val: pd.DataFrame) -> list[dict]:
    results = []
    c_med = val["crop_prior_median_yield"].fillna(0.0).to_numpy()
    s_med = val["state_crop_season_prior_yield"].fillna(val["crop_prior_median_yield"]).fillna(0.0).to_numpy()
    d_med = val["prior_median_yield_per_ha"].fillna(val["state_crop_season_prior_yield"]).fillna(val["crop_prior_median_yield"]).fillna(0.0).to_numpy()
    lag1 = val["lag1_yield_per_ha"].fillna(val["state_crop_season_prior_yield"]).fillna(val["crop_prior_median_yield"]).fillna(0.0).to_numpy()
    lag2 = np.where(val["lag2_yield_per_ha"].notna(), val["lag2_yield_per_ha"].to_numpy(), lag1)
    pmean = np.where(val["prior_mean_yield_per_ha"].notna(), val["prior_mean_yield_per_ha"].to_numpy(), lag1)
    recency = np.where(val["lag1_yield_per_ha"].notna(), 0.6 * lag1 + 0.3 * lag2 + 0.1 * pmean, s_med)
    trend = np.where(val["lag1_yield_per_ha"].notna() & val["lag2_yield_per_ha"].notna(), np.clip(lag1 + 0.5 * (lag1 - lag2), 0.0, None), lag1)

    for name, pred in [
        ("B1_crop_median", c_med),
        ("B2_state_crop_season_median", s_med),
        ("B3_district_crop_season_median", d_med),
        ("B4_prev_available_yield", lag1),
        ("B5_recency_weighted_yield", recency),
        ("B6_trend_extrapolation", trend),
    ]:
        results.append(compute_metrics(val, pred, name))

    # B7: Inverse-transformed Phase 3B productivity_model_v2 (for the 60 v1 crops)
    norm_v1 = json.loads((ROOT / "models" / "crop_recommender" / "outcome_normalization_v1.json").read_text(encoding="utf-8"))
    crop_stats = norm_v1["crops"]
    v1_crops = set(crop_stats.keys())
    val_v1 = val[val["crop_id"].isin(v1_crops)].copy()

    schema_3b = json.loads((ROOT / "models" / "crop_recommender_v2" / "productivity" / "productivity_feature_schema_v2.json").read_text(encoding="utf-8"))
    p3b_model = joblib.load(ROOT / "models" / "crop_recommender_v2" / "productivity" / "productivity_model_v2.joblib")

    v1_mean = val_v1["crop_id"].map(lambda c: crop_stats[c]["mean_log"]).to_numpy()
    v1_std = val_v1["crop_id"].map(lambda c: crop_stats[c]["std_log"]).to_numpy()

    def to_z(col_log: pd.Series) -> np.ndarray:
        return np.where(col_log.notna(), np.clip((col_log.to_numpy() - v1_mean) / v1_std, -4.0, 4.0), np.nan)

    X3b = pd.DataFrame(index=val_v1.index)
    X3b["lag1_rel_yield_z"] = to_z(val_v1["lag1_log_yield"])
    X3b["lag2_rel_yield_z"] = to_z(val_v1["lag2_log_yield"])
    X3b["prev_cal_yr_rel_yield_z"] = to_z(np.log1p(val_v1["prev_cal_yr_yield_per_ha"]))
    X3b["prior_mean_rel_yield_z"] = to_z(np.log1p(val_v1["prior_mean_yield_per_ha"]))
    X3b["prior_median_rel_yield_z"] = to_z(np.log1p(val_v1["prior_median_yield_per_ha"]))
    X3b["prior_std_rel_yield_z"] = np.where(val_v1["prior_std_yield_per_ha"].notna(), val_v1["prior_std_yield_per_ha"] / np.maximum(val_v1["prior_mean_yield_per_ha"], 1.0), np.nan)
    X3b["prior_trend_rel_yield_z"] = X3b["lag1_rel_yield_z"] - X3b["prior_mean_rel_yield_z"]
    X3b["state_crop_season_prior_z"] = to_z(np.log1p(val_v1["state_crop_season_prior_yield"]))
    for c in schema_3b["full_numeric_features"] + schema_3b["categorical_features"]:
        if c not in X3b.columns:
            X3b[c] = val_v1[c]
    X3b = X3b[schema_3b["full_numeric_features"] + schema_3b["categorical_features"]]

    pred_z = p3b_model.predict(X3b)
    pred_phys_3b = np.clip(np.expm1(v1_mean + v1_std * pred_z), 0.0, None)
    results.append(compute_metrics(val_v1, pred_phys_3b, "B7_phase3b_inverse_v1_subset"))
    return results


def main() -> None:
    df = pd.read_parquet(ROOT / "PHYSICAL_YIELD_TRAINING_DATASET_V2.parquet")
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    val_unseen = val[val["is_unseen_district"] == 1].copy()

    print(f"Loaded train={len(train):,}, val={len(val):,}, val_unseen={len(val_unseen):,}")

    all_rows = []
    # 1. Baselines
    base_res = eval_baselines(val)
    all_rows.extend(base_res)
    print("Baselines done:", len(base_res))

    # 2. Modeling Strategies (ExtraTrees probe)
    X_tr = train[ALL_FULL_NUM + CAT_FEATS]
    X_va = val[ALL_FULL_NUM + CAT_FEATS]

    # S1 & S2: Global log1p + Duan smearing
    t0 = time.perf_counter()
    m_log = make_pipeline("et", ALL_FULL_NUM, CAT_FEATS)
    m_log.fit(X_tr, train["log_physical_yield"].to_numpy())
    tr_pred_log = m_log.predict(X_tr)
    duan_global = float(np.mean(np.exp(train["log_physical_yield"].to_numpy() - tr_pred_log)))
    duan_global_safe = min(duan_global, 1.5)
    va_pred_log = m_log.predict(X_va)
    all_rows.append(compute_metrics(val, np.expm1(va_pred_log), "S1_global_log1p_et"))
    all_rows.append(compute_metrics(val, np.clip(np.expm1(va_pred_log) * duan_global_safe, 0.0, None), f"S2_global_log1p_duan({duan_global_safe:.3f})_et"))
    print(f"S1/S2 done in {time.perf_counter()-t0:.1f}s (raw duan={duan_global:.4f})")

    # S3: Unit-specific log1p models
    t0 = time.perf_counter()
    pred_s3 = np.zeros(len(val), dtype=float)
    for unit in ["Tonne/Hectare", "Bales/Hectare", "Nuts/Hectare"]:
        mtr = (train["yield_unit"] == unit).to_numpy()
        mva = (val["yield_unit"] == unit).to_numpy()
        if mtr.sum() == 0 or mva.sum() == 0:
            continue
        mu = make_pipeline("et", ALL_FULL_NUM, CAT_FEATS)
        mu.fit(X_tr.iloc[mtr], train.iloc[mtr]["log_physical_yield"].to_numpy())
        pred_s3[mva] = np.expm1(mu.predict(X_va.iloc[mva]))
    all_rows.append(compute_metrics(val, pred_s3, "S3_unit_specific_log1p_et"))
    print(f"S3 done in {time.perf_counter()-t0:.1f}s")

    # S4: Crop-normalized z target with inverse transform
    t0 = time.perf_counter()
    m_z = make_pipeline("et", ALL_FULL_NUM, CAT_FEATS)
    m_z.fit(X_tr, train["train_norm_z"].to_numpy())
    pred_va_z = m_z.predict(X_va)
    va_log_from_z = val["train_crop_mean_log"].to_numpy() + val["train_crop_std_log"].to_numpy() * pred_va_z
    all_rows.append(compute_metrics(val, np.expm1(va_log_from_z), "S4_crop_norm_z_inv_et"))
    print(f"S4 done in {time.perf_counter()-t0:.1f}s")

    # S5: Direct physical yield on Tonnes/Hectare only
    t0 = time.perf_counter()
    mtr_t = (train["yield_unit"] == "Tonne/Hectare").to_numpy()
    mva_t = (val["yield_unit"] == "Tonne/Hectare").to_numpy()
    m_dir = make_pipeline("et", ALL_FULL_NUM, CAT_FEATS)
    m_dir.fit(X_tr.iloc[mtr_t], train.iloc[mtr_t]["physical_yield_per_ha"].to_numpy())
    all_rows.append(compute_metrics(val.iloc[mva_t], m_dir.predict(X_va.iloc[mva_t]), "S5_direct_tonnes_only_et"))
    print(f"S5 done in {time.perf_counter()-t0:.1f}s")

    # 3. Model Family Benchmarking (Full-History & Cold-Start on log1p target)
    bench_details = {}
    for scope, num_cols in [("full", ALL_FULL_NUM), ("cold", ALL_COLD_NUM)]:
        for algo in ["ridge", "rf", "et", "hgb"]:
            t0 = time.perf_counter()
            pipe = make_pipeline(algo, num_cols, CAT_FEATS)
            pipe.fit(train[num_cols + CAT_FEATS], train["log_physical_yield"].to_numpy())
            fit_s = time.perf_counter() - t0
            t1 = time.perf_counter()
            pred_va = np.expm1(pipe.predict(val[num_cols + CAT_FEATS]))
            inf_ms = (time.perf_counter() - t1) * 1000.0 / len(val)
            m = compute_metrics(val, pred_va, f"M_{scope}_{algo}_log1p")
            m["fit_s"] = round(fit_s, 2)
            m["inf_ms_per_row"] = round(inf_ms, 5)
            all_rows.append(m)
            if scope == "cold" and len(val_unseen) > 0:
                pred_u = np.expm1(pipe.predict(val_unseen[num_cols + CAT_FEATS]))
                all_rows.append(compute_metrics(val_unseen, pred_u, f"M_{scope}_{algo}_val_unseen"))
            bench_details[f"{scope}_{algo}"] = m
            print(f"Model {scope}_{algo} done in {fit_s:.1f}s: log1p_mae={m['log1p_mae']}, tonnes_r2={m.get('tonnes_r2')}")

    # 4. 9-Stage Controlled Feature Ablation (ExtraTrees on log1p)
    ablation_stages = [
        ("A1_hist_yield_only", HIST_YIELD_FEATS),
        ("A2_climate_only", CLIMATE_FEATS),
        ("A3_agronomic_only", AGRONOMIC_FEATS),
        ("A4_hist_yield_plus_climate", HIST_YIELD_FEATS + CLIMATE_FEATS),
        ("A5_hist_yield_plus_agronomic", HIST_YIELD_FEATS + AGRONOMIC_FEATS),
        ("A6_plus_hist_area", HIST_YIELD_FEATS + CLIMATE_FEATS + AGRONOMIC_FEATS + HIST_AREA_FEATS),
        ("A7_plus_irrigation", HIST_YIELD_FEATS + CLIMATE_FEATS + AGRONOMIC_FEATS + HIST_AREA_FEATS + IRR_FEATS),
        ("A8_plus_fao56", HIST_YIELD_FEATS + CLIMATE_FEATS + AGRONOMIC_FEATS + HIST_AREA_FEATS + IRR_FEATS + FAO_FEATS),
        ("A9_full_validated", ALL_FULL_NUM),
    ]
    for st_name, cols in ablation_stages:
        pipe = make_pipeline("et", cols, CAT_FEATS)
        pipe.fit(train[cols + CAT_FEATS], train["log_physical_yield"].to_numpy())
        pred_va = np.expm1(pipe.predict(val[cols + CAT_FEATS]))
        all_rows.append(compute_metrics(val, pred_va, st_name))

    # 5. Cold-start comparison on val_unseen + history-withheld val
    et_full = make_pipeline("et", ALL_FULL_NUM, CAT_FEATS).fit(train[ALL_FULL_NUM + CAT_FEATS], train["log_physical_yield"].to_numpy())
    et_cold = make_pipeline("et", ALL_COLD_NUM, CAT_FEATS).fit(train[ALL_COLD_NUM + CAT_FEATS], train["log_physical_yield"].to_numpy())

    val_masked = val.copy()
    for c in [x for x in HIST_YIELD_FEATS + HIST_AREA_FEATS if x not in ("state_crop_season_prior_yield", "crop_prior_median_yield")]:
        val_masked[c] = np.nan
    all_rows.append(compute_metrics(val_masked, np.expm1(et_full.predict(val_masked[ALL_FULL_NUM + CAT_FEATS])), "CS_full_masked_hist_withheld"))
    all_rows.append(compute_metrics(val, np.expm1(et_cold.predict(val[ALL_COLD_NUM + CAT_FEATS])), "CS_dedicated_cold_hist_withheld"))
    if len(val_unseen) > 0:
        all_rows.append(compute_metrics(val_unseen, np.expm1(et_full.predict(val_unseen[ALL_FULL_NUM + CAT_FEATS])), "CS_full_on_val_unseen"))
        all_rows.append(compute_metrics(val_unseen, np.expm1(et_cold.predict(val_unseen[ALL_COLD_NUM + CAT_FEATS])), "CS_dedicated_cold_on_val_unseen"))
        s_med_u = val_unseen["state_crop_season_prior_yield"].fillna(val_unseen["crop_prior_median_yield"]).fillna(0.0).to_numpy()
        all_rows.append(compute_metrics(val_unseen, s_med_u, "CS_state_baseline_on_val_unseen"))

    # 6. Split-conformal uncertainty calibration on val (crop-std-scaled log1p residuals)
    # Using val split into 50% calib / 50% check by year (2019 calib -> 2020 check)
    cal_mask = (val["Crop_Year"] == 2019).to_numpy()
    chk_mask = (val["Crop_Year"] == 2020).to_numpy()

    def calibrate_conformal(pred_log_val: np.ndarray, true_log_val: np.ndarray, scale_val: np.ndarray, tag: str) -> dict:
        r_cal = np.abs(true_log_val[cal_mask] - pred_log_val[cal_mask]) / scale_val[cal_mask]
        r_chk = np.abs(true_log_val[chk_mask] - pred_log_val[chk_mask]) / scale_val[chk_mask]
        n_c = len(r_cal)
        q80 = float(np.quantile(r_cal, min(1.0, np.ceil(0.80 * (n_c + 1)) / n_c)))
        q90 = float(np.quantile(r_cal, min(1.0, np.ceil(0.90 * (n_c + 1)) / n_c)))
        cov80 = float(np.mean(r_chk <= q80))
        cov90 = float(np.mean(r_chk <= q90))
        return {"tag": tag, "q80": round(q80, 4), "q90": round(q90, 4), "val_2020_cov80": round(cov80, 4), "val_2020_cov90": round(cov90, 4)}

    scale_val = np.maximum(val["train_crop_std_log"].to_numpy(dtype=float), 0.15)
    true_log_val = val["log_physical_yield"].to_numpy(dtype=float)
    conf_full = calibrate_conformal(et_full.predict(val[ALL_FULL_NUM + CAT_FEATS]), true_log_val, scale_val, "full_et")
    conf_cold = calibrate_conformal(et_cold.predict(val[ALL_COLD_NUM + CAT_FEATS]), true_log_val, scale_val, "cold_et")

    pd.DataFrame(all_rows).to_csv(ROOT / "PHYSICAL_YIELD_MODEL_BENCHMARKS.csv", index=False)
    summary = {"conformal_val_calibration": {"full": conf_full, "cold": conf_cold}, "benchmarks": all_rows}
    (PY_MODELS / "validation_experiments.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Checkpoints 3-6 complete! Conformal val:", conf_full, conf_cold)


if __name__ == "__main__":
    main()
