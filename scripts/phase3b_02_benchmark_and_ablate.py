"""
Phase 3B Checkpoints 3, 4, 5, 6: Baselines, ML Regressors, Ablation, Cold-Start & Uncertainty.
STRICTLY uses train (2007-2018) and val (2019-2020). NEVER touches holdout (2021-2022).

Outputs:
  - PRODUCTIVITY_MODEL_BENCHMARKS.csv
  - models/crop_recommender_v2/productivity/validation_experiments.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROD_MODELS = ROOT / "models" / "crop_recommender_v2" / "productivity"
PROD_MODELS.mkdir(parents=True, exist_ok=True)

HIST_PROD_FEATS = [
    "lag1_rel_yield_z", "lag2_rel_yield_z", "prev_cal_yr_rel_yield_z",
    "prior_mean_rel_yield_z", "prior_median_rel_yield_z", "prior_std_rel_yield_z",
    "prior_trend_rel_yield_z", "prior_obs_count", "years_since_last_yield",
    "state_crop_season_prior_z",
]
HIST_AREA_FEATS = ["lag1_log_area", "prior_median_log_area", "prior_area_cv", "lag1_area_share"]
CLIM_FEATS = [
    "prev_yr_tmean_c", "prev_yr_rain_mm", "prev_yr_hot_days", "temp_anomaly_prev_yr",
    "seas_tmean_prior", "seas_rain_prior", "rain_cv_10yr", "hot_days_10yr",
    "cold_nights_10yr", "dry_days_10yr", "heavy_rain_days_10yr",
]
AGRO_FEATS = [
    "temp_min", "temp_max", "rain_min", "rain_max", "ph_min", "ph_max",
    "duration_min", "duration_max", "temp_suitability_fit", "rain_suitability_fit",
    "duration_suitability_fit", "kc_mid", "fao56_has_params",
]
IRR_FEATS = ["reg_net_irrigated_ha_prior", "reg_tubewell_share_prior", "reg_canal_share_prior", "has_regional_irrigation_prior", "irr_evidence_age_yrs"]
FRESH_FEATS = ["clim_years_prior", "seas_rain_cov_prior"]
CAT_FEATS = ["canon_state", "season_key", "crop_id"]

FULL_NUM_V2 = HIST_PROD_FEATS + HIST_AREA_FEATS + CLIM_FEATS + AGRO_FEATS + IRR_FEATS + FRESH_FEATS
COLD_NUM_V2 = ["state_crop_season_prior_z"] + CLIM_FEATS + AGRO_FEATS + IRR_FEATS + FRESH_FEATS

P1_NUM = [
    "lag1_rel_yield_z", "lag2_rel_yield_z", "prior_mean_rel_yield_z", "prior_obs_count", "lag1_log_area",
    "prev_yr_tmean_c", "prev_yr_rain_mm", "prev_yr_hot_days", "temp_anomaly_prev_yr",
    "seas_tmean_prior", "seas_rain_prior", "rain_cv_10yr", "hot_days_10yr", "dry_days_10yr",
    "temp_suitability_fit", "rain_suitability_fit", "temp_min", "temp_max", "rain_min", "rain_max", "ph_min", "ph_max",
]


def make_pre(num_cols: list[str], cat_cols: list[str], mode: str) -> ColumnTransformer:
    if mode == "linear":
        return ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])
    if mode == "hgb":
        return ColumnTransformer([
            ("num", "passthrough", num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ])
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
    ])


def eval_reg(y_true_z: np.ndarray, y_pred_z: np.ndarray) -> dict:
    y_pred_clip = np.clip(y_pred_z, -4.0, 4.0)
    clipped_pct = float(((y_pred_z < -4.0) | (y_pred_z > 4.0)).mean() * 100.0)
    idx_true = np.clip(50.0 + 12.5 * y_true_z, 0.0, 100.0)
    idx_pred = np.clip(50.0 + 12.5 * y_pred_clip, 0.0, 100.0)

    sp = float(spearmanr(y_true_z, y_pred_clip).statistic) if np.std(y_pred_clip) > 1e-9 else 0.0
    pe = float(pearsonr(y_true_z, y_pred_clip).statistic) if np.std(y_pred_clip) > 1e-9 else 0.0
    return {
        "n": int(len(y_true_z)),
        "mae_z": round(float(mean_absolute_error(y_true_z, y_pred_clip)), 5),
        "rmse_z": round(float(np.sqrt(mean_squared_error(y_true_z, y_pred_clip))), 5),
        "medae_z": round(float(median_absolute_error(y_true_z, y_pred_clip)), 5),
        "r2_z": round(float(r2_score(y_true_z, y_pred_clip)), 5),
        "bias_z": round(float(np.mean(y_pred_clip - y_true_z)), 5),
        "mae_idx": round(float(mean_absolute_error(idx_true, idx_pred)), 3),
        "rmse_idx": round(float(np.sqrt(mean_squared_error(idx_true, idx_pred))), 3),
        "spearman": round(sp, 5),
        "pearson": round(pe, 5),
        "clipped_pct": round(clipped_pct, 3),
    }


def main() -> None:
    df = pd.read_parquet(ROOT / "PRODUCTIVITY_TRAINING_DATASET_V2.parquet")
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    val_unseen = val[val["is_unseen_district"] == 1].copy()

    y_tr = train["relative_yield_z"].to_numpy(dtype=float)
    y_val = val["relative_yield_z"].to_numpy(dtype=float)
    y_val_u = val_unseen["relative_yield_z"].to_numpy(dtype=float)

    rows = []

    # 1. Baselines on val
    print("=== Checkpoint 3: Baselines on val (2019-2020) ===")
    st_fill = val["state_crop_season_prior_z"].fillna(0.0).to_numpy()
    dist_med = val["prior_median_rel_yield_z"].fillna(val["state_crop_season_prior_z"]).fillna(0.0).to_numpy()
    prev_avail = val["lag1_rel_yield_z"].fillna(val["state_crop_season_prior_z"]).fillna(0.0).to_numpy()
    rec_w = (0.6 * val["lag1_rel_yield_z"].fillna(val["prior_mean_rel_yield_z"]) + 0.4 * val["prior_mean_rel_yield_z"]).fillna(val["state_crop_season_prior_z"]).fillna(0.0).to_numpy()

    for name, pred in [
        ("GlobalCropRefZeroBaseline", np.zeros_like(y_val)),
        ("StateCropSeasonMeanBaseline", st_fill),
        ("DistrictCropSeasonMedianBaseline", dist_med),
        ("PrevAvailableRelYieldBaseline", prev_avail),
        ("RecencyWeightedPriorBaseline", rec_w),
    ]:
        m = eval_reg(y_val, pred)
        rows.append({"scope": "Full_Val", "model": name, "train_time_s": 0.0, **m})
        print(f"  {name:36s} | MAE_z={m['mae_z']:.4f} RMSE_z={m['rmse_z']:.4f} R2={m['r2_z']:.4f} MAE_idx={m['mae_idx']:.2f}")

    # Phase 1 Deployed ExtraTreesRegressor on val
    p1_mdl = joblib.load(ROOT / "models" / "crop_recommender" / "productivity_model.joblib")
    p1_preds = p1_mdl.predict(val[P1_NUM + CAT_FEATS])
    m_p1 = eval_reg(y_val, p1_preds)
    rows.append({"scope": "Full_Val", "model": "Phase1_Deployed_ET", "train_time_s": 0.0, **m_p1})
    print(f"  {'Phase1_Deployed_ET':36s} | MAE_z={m_p1['mae_z']:.4f} RMSE_z={m_p1['rmse_z']:.4f} R2={m_p1['r2_z']:.4f} MAE_idx={m_p1['mae_idx']:.2f}")

    # Phase 1 Architecture Retrained on V2 2007-2018
    p1_re = Pipeline([("pre", make_pre(P1_NUM, CAT_FEATS, "tree")), ("clf", ExtraTreesRegressor(n_estimators=100, max_depth=22, min_samples_leaf=3, n_jobs=-1, random_state=42))])
    t0 = time.perf_counter()
    p1_re.fit(train[P1_NUM + CAT_FEATS], y_tr)
    tr_s = time.perf_counter() - t0
    m_p1r = eval_reg(y_val, p1_re.predict(val[P1_NUM + CAT_FEATS]))
    rows.append({"scope": "Full_Val", "model": "Phase1_Arch_ET_Retrained_V2Data", "train_time_s": round(tr_s, 2), **m_p1r})
    print(f"  {'Phase1_Arch_ET_Retrained_V2Data':36s} | MAE_z={m_p1r['mae_z']:.4f} RMSE_z={m_p1r['rmse_z']:.4f} R2={m_p1r['r2_z']:.4f} MAE_idx={m_p1r['mae_idx']:.2f}")

    # 2. Checkpoint 4: Candidate ML Regressors on V2 Full & Cold-Start
    print("\n=== Checkpoint 4: Candidate ML Regressors ===")
    cands = [
        ("RidgeRegression", "linear", lambda n: Ridge(alpha=1.0, random_state=42)),
        ("RandomForestRegressor", "tree", lambda n: RandomForestRegressor(n_estimators=100, max_depth=18, min_samples_leaf=5, n_jobs=-1, random_state=42)),
        ("ExtraTreesRegressor", "tree", lambda n: ExtraTreesRegressor(n_estimators=100, max_depth=22, min_samples_leaf=3, n_jobs=-1, random_state=42)),
        ("HistGradientBoostingRegressor", "hgb", lambda n: HistGradientBoostingRegressor(max_iter=250, max_depth=8, learning_rate=0.05, l2_regularization=1.0, categorical_features=[n, n + 1, n + 2], random_state=42)),
    ]

    trained = {}
    for scope, num_cols in [("Full_Val", FULL_NUM_V2), ("ColdStart_Val", COLD_NUM_V2)]:
        fcols = num_cols + CAT_FEATS
        for alg, mode, fn in cands:
            pipe = Pipeline([("pre", make_pre(num_cols, CAT_FEATS, mode)), ("reg", fn(len(num_cols)))])
            t0 = time.perf_counter()
            pipe.fit(train[fcols], y_tr)
            tr_s = time.perf_counter() - t0
            preds = pipe.predict(val[fcols])
            m = eval_reg(y_val, preds)
            rows.append({"scope": scope, "model": f"{alg}_V2", "train_time_s": round(tr_s, 2), **m})
            print(f"  [{scope:13s}] {alg:30s} | MAE_z={m['mae_z']:.4f} RMSE_z={m['rmse_z']:.4f} R2={m['r2_z']:.4f} ({tr_s:.1f}s)")
            trained[(scope, alg)] = (pipe, preds)
            if scope == "ColdStart_Val":
                mu = eval_reg(y_val_u, pipe.predict(val_unseen[fcols]))
                rows.append({"scope": "ColdStart_Unseen", "model": f"{alg}_V2", "train_time_s": round(tr_s, 2), **mu})

    # 3. Checkpoint 5: 9-Stage Feature Ablation (using HistGradientBoostingRegressor)
    print("\n=== Checkpoint 5: Feature Ablation (HGB) ===")
    ab_stages = [
        ("1_HistProd_Only", HIST_PROD_FEATS),
        ("2_Climate_Only", CLIM_FEATS),
        ("3_Agronomic_Only", AGRO_FEATS),
        ("4_HistProd_Climate", HIST_PROD_FEATS + CLIM_FEATS),
        ("5_HistProd_Agro", HIST_PROD_FEATS + AGRO_FEATS),
        ("6_Plus_HistArea", HIST_PROD_FEATS + CLIM_FEATS + AGRO_FEATS + HIST_AREA_FEATS),
        ("7_Plus_Irrigation", HIST_PROD_FEATS + CLIM_FEATS + AGRO_FEATS + HIST_AREA_FEATS + IRR_FEATS),
        ("8_Plus_Freshness_Full", FULL_NUM_V2),
    ]
    ab_out = []
    for sname, ncols in ab_stages:
        fcols = ncols + CAT_FEATS
        pipe = Pipeline([
            ("pre", make_pre(ncols, CAT_FEATS, "hgb")),
            ("reg", HistGradientBoostingRegressor(max_iter=200, max_depth=8, learning_rate=0.05, categorical_features=[len(ncols), len(ncols) + 1, len(ncols) + 2], random_state=42)),
        ])
        pipe.fit(train[fcols], y_tr)
        m = eval_reg(y_val, pipe.predict(val[fcols]))
        ab_out.append({"stage": sname, "n_features": len(fcols), **m})
        print(f"  {sname:24s} ({len(fcols):2d} feats) | MAE_z={m['mae_z']:.4f} RMSE_z={m['rmse_z']:.4f} R2={m['r2_z']:.4f}")

    # 4. Checkpoint 6: Split-Conformal Prediction Intervals on val residuals (best Full model)
    best_full_preds = trained[("Full_Val", "ExtraTreesRegressor")][1]
    resids = np.abs(y_val - best_full_preds)
    has_hist = (val["prior_obs_count"] > 0).to_numpy()
    q80_all = float(np.quantile(resids, 0.80))
    q90_all = float(np.quantile(resids, 0.90))
    q90_hist = float(np.quantile(resids[has_hist], 0.90))
    q90_nohist = float(np.quantile(resids[~has_hist], 0.90))

    unc_stats = {
        "q80_halfwidth_z": round(q80_all, 4),
        "q90_halfwidth_z": round(q90_all, 4),
        "q90_halfwidth_with_hist_z": round(q90_hist, 4),
        "q90_halfwidth_no_hist_z": round(q90_nohist, 4),
        "q90_halfwidth_idx": round(q90_all * 12.5, 2),
        "val_coverage_90": round(float((resids <= q90_all).mean()), 4),
    }
    print("\n=== Checkpoint 6: Conformal Uncertainty (val) ===", unc_stats)

    pd.DataFrame(rows).to_csv(ROOT / "PRODUCTIVITY_MODEL_BENCHMARKS.csv", index=False)
    (PROD_MODELS / "validation_experiments.json").write_text(json.dumps({"ablation": ab_out, "uncertainty": unc_stats}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
