"""
Phase 3B Checkpoints 7, 8, 9: Freeze Selected Regressors, Evaluate Holdout (2021-2022),
Run Isolated ADIE-1 Compatibility Replay, and Export models/crop_recommender_v2/productivity/.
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
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.phase3b_02_benchmark_and_ablate import (
    CAT_FEATS,
    COLD_NUM_V2,
    FULL_NUM_V2,
    P1_NUM,
    eval_reg,
    make_pre,
)

PROD_MODELS = ROOT / "models" / "crop_recommender_v2" / "productivity"
PROD_MODELS.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    df = pd.read_parquet(ROOT / "PRODUCTIVITY_TRAINING_DATASET_V2.parquet")
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    hold = df[df["split"] == "holdout"].copy()
    hold_unseen = hold[hold["is_unseen_district"] == 1].copy()
    legacy = df[df["is_legacy_2014_15"] == 1].copy()

    y_tr = train["relative_yield_z"].to_numpy(dtype=float)
    y_hold = hold["relative_yield_z"].to_numpy(dtype=float)
    y_hold_u = hold_unseen["relative_yield_z"].to_numpy(dtype=float)
    y_leg = legacy["relative_yield_z"].to_numpy(dtype=float)

    val_exp = json.loads((PROD_MODELS / "validation_experiments.json").read_text(encoding="utf-8"))
    unc = val_exp["uncertainty"]

    FROZEN_CFG = {
        "full_algorithm": "ExtraTreesRegressor",
        "coldstart_algorithm": "ExtraTreesRegressor",
        "hyperparameters": {"n_estimators": 100, "max_depth": 22, "min_samples_leaf": 3, "random_state": 42},
        "full_features": FULL_NUM_V2 + CAT_FEATS,
        "coldstart_features": COLD_NUM_V2 + CAT_FEATS,
        "conformal_q90_with_hist_z": unc["q90_halfwidth_with_hist_z"],
        "conformal_q90_no_hist_z": unc["q90_halfwidth_no_hist_z"],
    }
    cfg_sha = hashlib.sha256(json.dumps(FROZEN_CFG, sort_keys=True).encode()).hexdigest()

    full_cols = FROZEN_CFG["full_features"]
    cold_cols = FROZEN_CFG["coldstart_features"]

    full_pipe = Pipeline([
        ("pre", make_pre(FULL_NUM_V2, CAT_FEATS, "tree")),
        ("reg", ExtraTreesRegressor(n_estimators=100, max_depth=22, min_samples_leaf=3, n_jobs=-1, random_state=42)),
    ])
    t0 = time.perf_counter()
    full_pipe.fit(train[full_cols], y_tr)
    full_tr_s = time.perf_counter() - t0

    cold_pipe = Pipeline([
        ("pre", make_pre(COLD_NUM_V2, CAT_FEATS, "tree")),
        ("reg", ExtraTreesRegressor(n_estimators=100, max_depth=22, min_samples_leaf=3, n_jobs=-1, random_state=42)),
    ])
    t0 = time.perf_counter()
    cold_pipe.fit(train[cold_cols], y_tr)
    cold_tr_s = time.perf_counter() - t0

    # Evaluate ONCE on Holdout (2021-2022)
    p1_mdl = joblib.load(ROOT / "models" / "crop_recommender" / "productivity_model.joblib")
    v2_hold_preds = full_pipe.predict(hold[full_cols])
    v2_cold_preds = cold_pipe.predict(hold[cold_cols])
    v2_cold_u_preds = cold_pipe.predict(hold_unseen[cold_cols])
    p1_hold_preds = p1_mdl.predict(hold[P1_NUM + CAT_FEATS])
    p1_hold_u_preds = p1_mdl.predict(hold_unseen[P1_NUM + CAT_FEATS])

    hold_results = {
        "V2_Full_ET_Holdout": eval_reg(y_hold, v2_hold_preds),
        "V2_Cold_ET_Holdout": eval_reg(y_hold, v2_cold_preds),
        "V2_Cold_ET_Unseen_Holdout": eval_reg(y_hold_u, v2_cold_u_preds),
        "Phase1_Full_ET_Holdout": eval_reg(y_hold, p1_hold_preds),
        "Phase1_Cold_Unseen_Holdout": eval_reg(y_hold_u, p1_hold_u_preds),
        "Baseline_StateMean_Holdout": eval_reg(y_hold, hold["state_crop_season_prior_z"].fillna(0.0).to_numpy()),
        "Baseline_PrevAvail_Holdout": eval_reg(y_hold, hold["lag1_rel_yield_z"].fillna(hold["state_crop_season_prior_z"]).fillna(0.0).to_numpy()),
        "V2_Full_ET_Legacy_2014_15": eval_reg(y_leg, full_pipe.predict(legacy[full_cols])),
    }
    print("=== Checkpoint 7: Sealed Holdout (2021-2022) ===")
    for k, m in hold_results.items():
        print(f"  {k:30s} | MAE_z={m['mae_z']:.4f} RMSE_z={m['rmse_z']:.4f} R2={m['r2_z']:.4f} MAE_idx={m['mae_idx']:.2f}")

    # Conformal coverage on Holdout
    has_hist_h = (hold["prior_obs_count"] > 0).to_numpy()
    hw_h = np.where(has_hist_h, unc["q90_halfwidth_with_hist_z"], unc["q90_halfwidth_no_hist_z"])
    cov90_h = float((np.abs(y_hold - v2_hold_preds) <= hw_h).mean())
    cov90_hist = float((np.abs(y_hold[has_hist_h] - v2_hold_preds[has_hist_h]) <= unc["q90_halfwidth_with_hist_z"]).mean())
    cov90_nohist = float((np.abs(y_hold[~has_hist_h] - v2_hold_preds[~has_hist_h]) <= unc["q90_halfwidth_no_hist_z"]).mean())
    print(f"  Holdout 90% Conformal Coverage: overall={cov90_h:.4f}, with_hist={cov90_hist:.4f}, no_hist={cov90_nohist:.4f}")

    # Checkpoint 8: Isolated ADIE-1 Compatibility Replay on Holdout
    # Empirical Bayes posterior: y_hat = (prior_strength * ml_prior + sum_ctx_y) / (prior_strength + n_eff)
    # Using district-season prior observations (n_eff = prior_obs_count, sum_ctx_y = prior_obs_count * prior_mean_rel_yield_z)
    # with authoritative prior_strength = 4.0 (Phase 1 default)
    prior_strength = 4.0
    n_eff = hold["prior_obs_count"].to_numpy(dtype=float)
    ctx_mean = hold["prior_mean_rel_yield_z"].fillna(0.0).to_numpy(dtype=float)
    sum_ctx = n_eff * ctx_mean

    adie_no_ml = sum_ctx / np.maximum(prior_strength + n_eff, 1e-6)
    adie_p1 = (prior_strength * p1_hold_preds + sum_ctx) / (prior_strength + n_eff)
    adie_v2 = (prior_strength * v2_hold_preds + sum_ctx) / (prior_strength + n_eff)

    adie_results = {
        "1_Phase1_ML_Prior_Only": eval_reg(y_hold, p1_hold_preds),
        "2_V2_ML_Prior_Only": eval_reg(y_hold, v2_hold_preds),
        "3_Contextual_Without_ML": eval_reg(y_hold, adie_no_ml),
        "4_ADIE1_With_Phase1_Prior": eval_reg(y_hold, adie_p1),
        "5_ADIE1_With_V2_Prior": eval_reg(y_hold, adie_v2),
    }
    print("\n=== Checkpoint 8: Isolated ADIE-1 Compatibility (Holdout 2021-2022) ===")
    for k, m in adie_results.items():
        print(f"  {k:28s} | MAE_z={m['mae_z']:.4f} RMSE_z={m['rmse_z']:.4f} R2={m['r2_z']:.4f}")

    # Checkpoint 9: Export Artifacts
    full_path = PROD_MODELS / "productivity_model_v2.joblib"
    cold_path = PROD_MODELS / "productivity_coldstart_model_v2.joblib"
    joblib.dump(full_pipe, full_path, compress=3)
    joblib.dump(cold_pipe, cold_path, compress=3)

    norm_path = ROOT / "models" / "crop_recommender" / "outcome_normalization_v1.json"
    schema = {
        "schema_version": "2.0.0",
        "full_numeric_features": FULL_NUM_V2,
        "coldstart_numeric_features": COLD_NUM_V2,
        "categorical_features": CAT_FEATS,
        "target": "relative_yield_z (clipped [-4, 4]) & productivity_index (50 + 12.5*z)",
        "normalization_version": "des_pre2012_log1p_ddof1_clip4_v1",
        "normalization_sha256": sha256_file(norm_path),
    }
    (PROD_MODELS / "productivity_feature_schema_v2.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    contract = {
        "contract_version": "2.0.0",
        "numeric_imputation": "median (fit on train 2007-2018 only)",
        "categorical_encoding": "OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)",
        "clip_z_bounds": [-4.0, 4.0],
        "index_formula": "50.0 + 12.5 * relative_yield_z (clipped [0, 100])",
    }
    (PROD_MODELS / "productivity_preprocessing_contract_v2.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")

    unc_contract = {
        "uncertainty_method": "split_conformal_empirical_residuals_val_2019_2020",
        "q80_halfwidth_z": unc["q80_halfwidth_z"],
        "q90_halfwidth_with_hist_z": unc["q90_halfwidth_with_hist_z"],
        "q90_halfwidth_no_hist_z": unc["q90_halfwidth_no_hist_z"],
        "holdout_empirical_coverage_90": round(cov90_h, 4),
        "holdout_coverage_90_with_hist": round(cov90_hist, 4),
        "holdout_coverage_90_no_hist": round(cov90_nohist, 4),
    }
    (PROD_MODELS / "productivity_uncertainty_contract_v2.json").write_text(json.dumps(unc_contract, indent=2), encoding="utf-8")

    manifest = {
        "manifest_version": "2.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "frozen_config_sha256": cfg_sha,
        "normalization_version": "des_pre2012_log1p_ddof1_clip4_v1",
        "normalization_sha256": sha256_file(norm_path),
        "train_period": "2007-2018",
        "val_period": "2019-2020",
        "holdout_period": "2021-2022",
        "full_model_bytes": full_path.stat().st_size,
        "coldstart_model_bytes": cold_path.stat().st_size,
        "full_train_time_s": round(full_tr_s, 2),
        "coldstart_train_time_s": round(cold_tr_s, 2),
        "holdout_results": hold_results,
        "adie1_compatibility": adie_results,
        "uncertainty": unc_contract,
    }
    (PROD_MODELS / "productivity_model_manifest_v2.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nExported all Phase 3B artifacts to models/crop_recommender_v2/productivity/")


if __name__ == "__main__":
    main()
