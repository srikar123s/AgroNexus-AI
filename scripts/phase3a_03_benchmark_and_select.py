"""
Phase 3A Checkpoints 3, 4, 5: Baselines, ML Benchmarks, Ablation, Hybrid Scoring & Calibration.
STRICTLY uses train (2007-2018) and val (2019-2020). NEVER touches holdout (2021-2022).

Outputs:
  - SUITABILITY_MODEL_BENCHMARKS.csv
  - models/crop_recommender_v2/validation_experiment_results.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, log_loss, precision_score, recall_score, roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

V2_MODELS = ROOT / "models" / "crop_recommender_v2"
V2_MODELS.mkdir(parents=True, exist_ok=True)

HIST_FEATS = [
    "hist_years_count", "hist_years_since_last", "hist_recency_sum", "hist_freq_ratio",
    "hist_mean_area_log", "hist_area_share", "hist_med_rel_yield",
]
PREV_FEATS = ["state_season_prevalence", "national_season_prevalence"]
CLIM_FEATS = [
    "seas_tmean_prior", "seas_rain_prior", "rain_cv_10yr", "hot_days_10yr",
    "cold_nights_10yr", "dry_days_10yr", "heavy_rain_days_10yr",
    "prev_yr_tmean_c", "prev_yr_rain_mm",
]
AGRO_FEATS = [
    "temp_suitability_fit", "rain_suitability_fit", "temp_center_dev_c", "rain_center_dev_mm",
    "duration_suitability_fit", "crop_ph_mid", "crop_duration_mid", "kc_mid", "fao56_has_params",
]
IRR_FEATS = ["reg_net_irrigated_ha_prior", "reg_tubewell_share_prior", "reg_canal_share_prior", "has_regional_irrigation_prior"]
FRESH_FEATS = ["clim_years_prior", "hist_reporting_years", "seas_rain_cov_prior"]
SEASON_FLAGS = ["is_kharif", "is_rabi", "is_summer"]
CAT_FEATS = ["season_key", "crop_id"]

FULL_NUM_V2 = HIST_FEATS + PREV_FEATS + CLIM_FEATS + AGRO_FEATS + IRR_FEATS + FRESH_FEATS + SEASON_FLAGS
COLD_NUM_V2 = PREV_FEATS + CLIM_FEATS + AGRO_FEATS + IRR_FEATS + ["clim_years_prior", "seas_rain_cov_prior"] + SEASON_FLAGS

# Phase 1 feature list for fair retraining comparison
P1_FULL_NUM = [
    "hist_years_count", "hist_years_since_last", "hist_recency_sum", "hist_freq_ratio",
    "hist_med_rel_yield", "hist_mean_area_log", "state_season_prevalence", "national_season_prevalence",
    "seas_tmean_prior", "seas_rain_prior", "rain_cv_10yr", "hot_days_10yr", "cold_nights_10yr",
    "dry_days_10yr", "heavy_rain_days_10yr", "temp_suitability_fit", "rain_suitability_fit",
    "temp_center_dev_c", "rain_center_dev_mm", "duration_suitability_fit", "crop_ph_mid",
    "crop_duration_mid", "is_kharif", "is_rabi", "is_summer",
]
P1_COLD_NUM = [c for c in P1_FULL_NUM if not c.startswith("hist_")]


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


def agro_rule_score(df: pd.DataFrame) -> np.ndarray:
    t = df["temp_suitability_fit"].to_numpy(dtype=float)
    r = df["rain_suitability_fit"].to_numpy(dtype=float)
    d = df["duration_suitability_fit"].to_numpy(dtype=float)
    num = np.where(np.isfinite(t), 0.45 * t, 0.0) + np.where(np.isfinite(r), 0.35 * r, 0.0) + 0.20 * d
    den = np.where(np.isfinite(t), 0.45, 0.0) + np.where(np.isfinite(r), 0.35, 0.0) + 0.20
    return (num / den) / 100.0


def hybrid_score(df: pd.DataFrame, probs: np.ndarray, alpha: float, power: float = 1.0) -> np.ndarray:
    agro = agro_rule_score(df)
    ml_term = np.power(np.clip(probs, 0.0, 1.0), power)
    raw = alpha * ml_term + (1.0 - alpha) * agro
    t_fit = df["temp_suitability_fit"].to_numpy(dtype=float)
    gate = np.where(np.isfinite(t_fit) & (t_fit < 25.0), 0.55 + 0.45 * (t_fit / 25.0), 1.0)
    return raw * gate


def eval_metrics(df: pd.DataFrame, scores: np.ndarray) -> dict:
    y = df["label"].to_numpy(dtype=int)
    s = np.clip(np.nan_to_num(scores, nan=0.0), 1e-7, 1.0 - 1e-7)
    preds = (s >= 0.5).astype(int)

    # Classification metrics
    roc = float(roc_auc_score(y, s))
    pr = float(average_precision_score(y, s))
    prec = float(precision_score(y, preds, zero_division=0))
    rec = float(recall_score(y, preds, zero_division=0))
    f1 = float(f1_score(y, preds, zero_division=0))
    ll = float(log_loss(y, s))
    brier = float(brier_score_loss(y, s))

    # Ranking metrics grouped by (canon_state, canon_district, season_key, Crop_Year)
    tmp = pd.DataFrame({
        "g": df["canon_state"].astype(str) + "|" + df["canon_district"].astype(str) + "|" + df["season_key"].astype(str) + "|" + df["Crop_Year"].astype(str),
        "y": y,
        "s": s,
    }).sort_values(["g", "s"], ascending=[True, False])

    p1s, p3s, p5s, r5s, n3s, n5s, mrrs, map5s = [], [], [], [], [], [], [], []
    for _, grp in tmp.groupby("g", sort=False):
        yv = grp["y"].to_numpy()
        n_pos = int(yv.sum())
        if n_pos == 0:
            continue
        p1s.append(float(yv[:1].mean()))
        p3s.append(float(yv[:3].mean()))
        p5s.append(float(yv[:5].mean()))
        r5s.append(float(yv[:5].sum() / n_pos))

        # DCG / NDCG
        disc3 = 1.0 / np.log2(np.arange(2, 2 + min(3, len(yv))))
        idcg3 = float((np.ones(min(3, n_pos)) / np.log2(np.arange(2, 2 + min(3, n_pos)))).sum())
        n3s.append(float((yv[:3] * disc3).sum() / idcg3) if idcg3 > 0 else 0.0)

        disc5 = 1.0 / np.log2(np.arange(2, 2 + min(5, len(yv))))
        idcg5 = float((np.ones(min(5, n_pos)) / np.log2(np.arange(2, 2 + min(5, n_pos)))).sum())
        n5s.append(float((yv[:5] * disc5).sum() / idcg5) if idcg5 > 0 else 0.0)

        pos_idx = np.where(yv == 1)[0]
        mrrs.append(float(1.0 / (pos_idx[0] + 1)))

        # MAP@5
        hits = 0
        ap_sum = 0.0
        for rank_i in range(min(5, len(yv))):
            if yv[rank_i] == 1:
                hits += 1
                ap_sum += hits / (rank_i + 1)
        map5s.append(ap_sum / min(5, n_pos))

    return {
        "roc_auc": round(roc, 5),
        "pr_auc": round(pr, 5),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "f1": round(f1, 5),
        "log_loss": round(ll, 5),
        "brier": round(brier, 5),
        "p_at_1": round(float(np.mean(p1s)), 5),
        "p_at_3": round(float(np.mean(p3s)), 5),
        "p_at_5": round(float(np.mean(p5s)), 5),
        "r_at_5": round(float(np.mean(r5s)), 5),
        "ndcg_at_3": round(float(np.mean(n3s)), 5),
        "ndcg_at_5": round(float(np.mean(n5s)), 5),
        "mrr": round(float(np.mean(mrrs)), 5),
        "map_at_5": round(float(np.mean(map5s)), 5),
        "queries_evaluated": len(p5s),
    }


def main() -> None:
    df = pd.read_parquet(ROOT / "SUITABILITY_TRAINING_DATASET_V2.parquet")
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    val_unseen = val[val["is_unseen_district"] == 1].copy()
    y_train = train["label"].to_numpy(dtype=int)

    benchmarks = []

    # 1. Statistical & Rule Baselines on val
    print("=== Checkpoint 3: Baselines on val (2019-2020) ===")
    baselines = {
        "RuleBasedAgronomicOnly": agro_rule_score(val),
        "HistoricalFrequencyBaseline": np.clip(val["hist_freq_ratio"].to_numpy(), 0, 1),
        "RecencyWeightedHistoryBaseline": np.clip(val["hist_recency_sum"].to_numpy() / max(float(train["hist_recency_sum"].max()), 1.0), 0, 1),
        "StateSeasonPrevalenceBaseline": np.clip(val["state_season_prevalence"].to_numpy(), 0, 1),
        "NationalSeasonPrevalenceBaseline": np.clip(val["national_season_prevalence"].to_numpy(), 0, 1),
    }
    for name, sc in baselines.items():
        m = eval_metrics(val, sc)
        benchmarks.append({"scope": "Full_Val", "model": name, "train_time_s": 0.0, "infer_ms": 0.0, **m})
        print(f"  {name:34s} | ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} NDCG@5={m['ndcg_at_5']:.4f} P@5={m['p_at_5']:.4f}")

    # Existing Phase 1 deployed artifacts evaluated out-of-time on val
    p1_full = joblib.load(ROOT / "models" / "crop_recommender" / "suitability_full_model.joblib")
    p1_cold = joblib.load(ROOT / "models" / "crop_recommender" / "suitability_coldstart_model.joblib")
    for name, mdl, cols, sub_df, scope in [
        ("Phase1_Deployed_Full_ET", p1_full, P1_FULL_NUM + CAT_FEATS, val, "Full_Val"),
        ("Phase1_Deployed_Cold_HGB", p1_cold, P1_COLD_NUM + CAT_FEATS, val, "ColdStart_Val"),
        ("Phase1_Deployed_Cold_HGB_Unseen", p1_cold, P1_COLD_NUM + CAT_FEATS, val_unseen, "ColdStart_Unseen"),
    ]:
        t0 = time.perf_counter()
        probs = mdl.predict_proba(sub_df[cols])[:, 1]
        inf_ms = (time.perf_counter() - t0) * 1000.0
        m = eval_metrics(sub_df, probs)
        benchmarks.append({"scope": scope, "model": name, "train_time_s": 0.0, "infer_ms": round(inf_ms, 1), **m})
        print(f"  {name:34s} | ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} NDCG@5={m['ndcg_at_5']:.4f} P@5={m['p_at_5']:.4f}")

    # 2. Checkpoint 4: Candidate ML Models (Full-History & Cold-Start)
    print("\n=== Checkpoint 4: Candidate ML Models (Full_Val & ColdStart_Val) ===")
    candidates = [
        ("LogisticRegression", "linear", lambda n: LogisticRegression(max_iter=300, C=1.0, random_state=42)),
        ("RandomForestClassifier", "tree", lambda n: RandomForestClassifier(n_estimators=100, max_depth=18, min_samples_leaf=5, n_jobs=-1, random_state=42)),
        ("ExtraTreesClassifier", "tree", lambda n: ExtraTreesClassifier(n_estimators=100, max_depth=22, min_samples_leaf=3, n_jobs=-1, random_state=42)),
        ("HistGradientBoostingClassifier", "hgb", lambda n: HistGradientBoostingClassifier(max_iter=200, max_depth=8, learning_rate=0.06, l2_regularization=1.0, categorical_features=[n, n + 1], random_state=42)),
    ]

    trained_models = {}
    for scope_name, num_cols, eval_df in [
        ("Full_Val", FULL_NUM_V2, val),
        ("ColdStart_Val", COLD_NUM_V2, val),
    ]:
        feat_cols = num_cols + CAT_FEATS
        for alg_name, mode, est_fn in candidates:
            pipe = Pipeline([("pre", make_pre(num_cols, CAT_FEATS, mode)), ("clf", est_fn(len(num_cols)))])
            t0 = time.perf_counter()
            pipe.fit(train[feat_cols], y_train)
            tr_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            probs = pipe.predict_proba(eval_df[feat_cols])[:, 1]
            inf_ms = (time.perf_counter() - t1) * 1000.0

            m = eval_metrics(eval_df, probs)
            benchmarks.append({"scope": scope_name, "model": f"{alg_name}_V2", "train_time_s": round(tr_s, 2), "infer_ms": round(inf_ms, 1), **m})
            print(f"  [{scope_name:13s}] {alg_name:30s} | ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} NDCG@5={m['ndcg_at_5']:.4f} Brier={m['brier']:.4f} ({tr_s:.1f}s)")
            trained_models[(scope_name, alg_name)] = (pipe, probs)

            if scope_name == "ColdStart_Val":
                probs_u = pipe.predict_proba(val_unseen[feat_cols])[:, 1]
                mu = eval_metrics(val_unseen, probs_u)
                benchmarks.append({"scope": "ColdStart_Unseen", "model": f"{alg_name}_V2", "train_time_s": round(tr_s, 2), "infer_ms": 0.0, **mu})

    # Also evaluate Phase 1 architecture retrained on V2 2007-2018
    p1_retrain = Pipeline([("pre", make_pre(P1_FULL_NUM, CAT_FEATS, "tree")), ("clf", ExtraTreesClassifier(n_estimators=100, max_depth=22, min_samples_leaf=3, n_jobs=-1, random_state=42))])
    t0 = time.perf_counter()
    p1_retrain.fit(train[P1_FULL_NUM + CAT_FEATS], y_train)
    tr_s = time.perf_counter() - t0
    m_p1r = eval_metrics(val, p1_retrain.predict_proba(val[P1_FULL_NUM + CAT_FEATS])[:, 1])
    benchmarks.append({"scope": "Full_Val", "model": "Phase1_Arch_ET_Retrained_V2Data", "train_time_s": round(tr_s, 2), "infer_ms": 0.0, **m_p1r})

    # 3. Checkpoint 5A: Controlled Feature Ablation (using HistGradientBoostingClassifier)
    print("\n=== Checkpoint 5A: Feature Ablation on Full_Val (HGB) ===")
    ablation_groups = [
        ("1_Hist_Only", HIST_FEATS + CAT_FEATS),
        ("2_Climate_Only", CLIM_FEATS + SEASON_FLAGS + CAT_FEATS),
        ("3_Agronomic_Only", AGRO_FEATS + SEASON_FLAGS + CAT_FEATS),
        ("4_Hist_Climate", HIST_FEATS + CLIM_FEATS + SEASON_FLAGS + CAT_FEATS),
        ("5_Hist_Climate_Agro", HIST_FEATS + PREV_FEATS + CLIM_FEATS + AGRO_FEATS + SEASON_FLAGS + CAT_FEATS),
        ("6_Plus_Irrigation", HIST_FEATS + PREV_FEATS + CLIM_FEATS + AGRO_FEATS + IRR_FEATS + SEASON_FLAGS + CAT_FEATS),
        ("7_Plus_Freshness_Full", FULL_NUM_V2 + CAT_FEATS),
    ]
    ablation_results = []
    for gname, gcols in ablation_groups:
        gnum = [c for c in gcols if c not in CAT_FEATS]
        pipe = Pipeline([
            ("pre", make_pre(gnum, CAT_FEATS, "hgb")),
            ("clf", HistGradientBoostingClassifier(max_iter=150, max_depth=8, learning_rate=0.06, categorical_features=[len(gnum), len(gnum) + 1], random_state=42)),
        ])
        pipe.fit(train[gcols], y_train)
        m = eval_metrics(val, pipe.predict_proba(val[gcols])[:, 1])
        ablation_results.append({"ablation_group": gname, "n_features": len(gcols), **m})
        print(f"  {gname:24s} ({len(gcols):2d} feats) | ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} NDCG@5={m['ndcg_at_5']:.4f} Brier={m['brier']:.4f}")

    # 4. Checkpoint 5B: Hybrid Alpha/Power & Calibration on best Full & Cold-Start models (HGB)
    best_full_probs = trained_models[("Full_Val", "HistGradientBoostingClassifier")][1]
    best_cold_probs = trained_models[("ColdStart_Val", "HistGradientBoostingClassifier")][1]

    hybrid_sweep = []
    for alpha in [0.80, 0.88, 0.92, 0.95, 1.00]:
        for power in [0.85, 1.00, 1.15]:
            mh = eval_metrics(val, hybrid_score(val, best_full_probs, alpha=alpha, power=power))
            hybrid_sweep.append({"scope": "Full_Val", "alpha": alpha, "power": power, **mh})

    # Calibration curve (10 bins) for HGB Full
    y_val = val["label"].to_numpy(dtype=int)
    prob_true, prob_pred = calibration_curve(y_val, best_full_probs, n_bins=10, strategy="uniform")
    ece = float(np.mean(np.abs(prob_true - prob_pred)))

    pd.DataFrame(benchmarks).to_csv(ROOT / "SUITABILITY_MODEL_BENCHMARKS.csv", index=False)
    exp_out = {
        "ablation": ablation_results,
        "hybrid_sweep": hybrid_sweep,
        "calibration_hgb_full": {
            "ece_10bin": round(ece, 5),
            "prob_true": [round(float(x), 4) for x in prob_true],
            "prob_pred": [round(float(x), 4) for x in prob_pred],
        },
    }
    (V2_MODELS / "validation_experiment_results.json").write_text(json.dumps(exp_out, indent=2), encoding="utf-8")
    print(f"\nSaved SUITABILITY_MODEL_BENCHMARKS.csv ({len(benchmarks)} rows) and validation_experiment_results.json (ECE={ece:.4f})")


if __name__ == "__main__":
    main()
