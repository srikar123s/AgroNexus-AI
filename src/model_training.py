"""Leakage-free model experimentation, comparison, selection, and artifact serialization."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .data_loader import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from .feature_engineering import PRODUCTIVITY_PARQUET, SUITABILITY_PARQUET
from .model_evaluation import evaluate_ranking_dataframe, evaluate_regression

TRAIN_END = 2011
VAL_YEARS = (2012, 2013)
TEST_YEARS = (2014, 2015)

FULL_NUMERIC_FEATURES = [
    "hist_years_count", "hist_years_since_last", "hist_recency_sum", "hist_freq_ratio",
    "hist_med_rel_yield", "hist_mean_area_log", "state_season_prevalence", "national_season_prevalence",
    "seas_tmean_prior", "seas_rain_prior", "rain_cv_10yr", "hot_days_10yr",
    "cold_nights_lt_10yr" if False else "cold_nights_10yr",
    "dry_days_10yr", "heavy_rain_days_10yr",
    "temp_suitability_fit", "rain_suitability_fit", "temp_center_dev_c", "rain_center_dev_mm",
    "duration_suitability_fit", "crop_ph_mid", "crop_duration_mid",
    "is_kharif", "is_rabi", "is_summer",
]

# Cold-start model strictly EXCLUDES district-specific lag features so unseen/newly split districts predict honestly.
COLDSTART_NUMERIC_FEATURES = [
    "state_season_prevalence", "national_season_prevalence",
    "seas_tmean_prior", "seas_rain_prior", "rain_cv_10yr", "hot_days_10yr", "cold_nights_10yr",
    "dry_days_10yr", "heavy_rain_days_10yr",
    "temp_suitability_fit", "rain_suitability_fit", "temp_center_dev_c", "rain_center_dev_mm",
    "duration_suitability_fit", "crop_ph_mid", "crop_duration_mid",
    "is_kharif", "is_rabi", "is_summer",
]

CATEGORICAL_FEATURES = ["season_key", "crop_id"]

PROD_NUMERIC_FEATURES = [
    "lag1_rel_yield_z", "lag2_rel_yield_z", "prior_mean_rel_yield_z", "prior_obs_count", "lag1_log_area",
    "prev_yr_tmean_c", "prev_yr_rain_mm", "prev_yr_hot_days", "temp_anomaly_prev_yr",
    "seas_tmean_prior", "seas_rain_prior", "rain_cv_10yr", "hot_days_10yr", "dry_days_10yr",
    "temp_suitability_fit", "rain_suitability_fit", "temp_min", "temp_max", "rain_min", "rain_max", "ph_min", "ph_max",
]
PROD_CAT_FEATURES = ["canon_state", "season_key", "crop_id"]


def _make_preprocessor(num_cols: list[str], cat_cols: list[str], *, tree_mode: bool) -> ColumnTransformer:
    if tree_mode:
        return ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ])
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])


def _agronomic_rule_score(df: pd.DataFrame) -> np.ndarray:
    t = df["temp_suitability_fit"].to_numpy(dtype=float)
    r = df["rain_suitability_fit"].to_numpy(dtype=float)
    d = df["duration_suitability_fit"].to_numpy(dtype=float)
    num = np.where(np.isfinite(t), 0.45 * t, 0.0) + np.where(np.isfinite(r), 0.35 * r, 0.0) + 0.20 * d
    den = np.where(np.isfinite(t), 0.45, 0.0) + np.where(np.isfinite(r), 0.35, 0.0) + 0.20
    return (num / den) / 100.0


def _compute_hybrid_score(df: pd.DataFrame, ml_probs: np.ndarray, alpha: float) -> np.ndarray:
    agro = _agronomic_rule_score(df)
    raw = alpha * ml_probs + (1.0 - alpha) * agro
    # Agronomic eligibility penalty: crops far outside thermal tolerance cannot win on history alone
    t_fit = df["temp_suitability_fit"].to_numpy(dtype=float)
    gate = np.where(np.isfinite(t_fit) & (t_fit < 25.0), 0.55 + 0.45 * (t_fit / 25.0), 1.0)
    return raw * gate


def run_suitability_benchmark(suit_df: pd.DataFrame) -> tuple[dict, object, object]:
    """Compare heuristic baselines vs multiple ML algorithms vs Hybrid architecture."""
    train = suit_df[suit_df["Crop_Year"] <= TRAIN_END].copy()
    val = suit_df[suit_df["Crop_Year"].isin(VAL_YEARS)].copy()
    test = suit_df[suit_df["Crop_Year"].isin(TEST_YEARS)].copy()

    y_train = train["label"].to_numpy(dtype=int)

    # Baselines evaluated on validation & test
    results = []

    val["score_rule"] = _agronomic_rule_score(val)
    test["score_rule"] = _agronomic_rule_score(test)
    results.append({"model": "RuleBasedAgronomicOnly", "feature_scope": "Catalog+Climate", "split": "val_2012_13", **evaluate_ranking_dataframe(val, "score_rule")})
    results.append({"model": "RuleBasedAgronomicOnly", "feature_scope": "Catalog+Climate", "split": "test_2014_15", **evaluate_ranking_dataframe(test, "score_rule")})

    # Normalize historical recency frequency onto [0, 1] for valid ROC/Brier metrics
    max_rec = max(float(train["hist_recency_sum"].max()), 1.0)
    val["score_hist"] = np.clip(val["hist_recency_sum"] / max_rec + 0.001 * val["state_season_prevalence"], 0.0, 1.0)
    test["score_hist"] = np.clip(test["hist_recency_sum"] / max_rec + 0.001 * test["state_season_prevalence"], 0.0, 1.0)
    results.append({"model": "HistoricalFrequencyBaseline", "feature_scope": "DistrictHistory", "split": "val_2012_13", **evaluate_ranking_dataframe(val, "score_hist")})
    results.append({"model": "HistoricalFrequencyBaseline", "feature_scope": "DistrictHistory", "split": "test_2014_15", **evaluate_ranking_dataframe(test, "score_hist")})

    # Candidate Full Models (History + Climate + Agronomic + State + Catalog)
    candidates = {
        "LogisticRegression": Pipeline([
            ("prep", _make_preprocessor(FULL_NUMERIC_FEATURES, CATEGORICAL_FEATURES, tree_mode=False)),
            ("clf", LogisticRegression(max_iter=400, C=1.0)),
        ]),
        "RandomForestClassifier": Pipeline([
            ("prep", _make_preprocessor(FULL_NUMERIC_FEATURES, CATEGORICAL_FEATURES, tree_mode=True)),
            ("clf", RandomForestClassifier(n_estimators=70, max_depth=12, min_samples_leaf=25, max_samples=0.4, random_state=42, n_jobs=-1)),
        ]),
        "ExtraTreesClassifier": Pipeline([
            ("prep", _make_preprocessor(FULL_NUMERIC_FEATURES, CATEGORICAL_FEATURES, tree_mode=True)),
            ("clf", ExtraTreesClassifier(n_estimators=70, max_depth=12, min_samples_leaf=25, random_state=42, n_jobs=-1)),
        ]),
        "HistGradientBoostingClassifier": Pipeline([
            ("prep", ColumnTransformer([
                ("num", "passthrough", FULL_NUMERIC_FEATURES),
                ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL_FEATURES),
            ])),
            ("clf", HistGradientBoostingClassifier(
                max_iter=140, max_depth=6, learning_rate=0.06, min_samples_leaf=40,
                categorical_features=list(range(len(FULL_NUMERIC_FEATURES), len(FULL_NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))),
                random_state=42,
            )),
        ]),
    }

    trained_models = {}
    val_probs = {}
    test_probs = {}
    best_val_ndcg = -1.0
    best_ml_name = None

    for name, pipe in candidates.items():
        pipe.fit(train[FULL_NUMERIC_FEATURES + CATEGORICAL_FEATURES], y_train)
        vp = pipe.predict_proba(val[FULL_NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1]
        tp = pipe.predict_proba(test[FULL_NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1]
        val[f"score_{name}"] = vp
        test[f"score_{name}"] = tp
        val_m = evaluate_ranking_dataframe(val, f"score_{name}")
        test_m = evaluate_ranking_dataframe(test, f"score_{name}")
        results.append({"model": name, "feature_scope": "FullFeatures", "split": "val_2012_13", **val_m})
        results.append({"model": name, "feature_scope": "FullFeatures", "split": "test_2014_15", **test_m})
        trained_models[name] = pipe
        val_probs[name] = vp
        test_probs[name] = tp
        if val_m["ndcg_at_k"] > best_val_ndcg:
            best_val_ndcg = val_m["ndcg_at_k"]
            best_ml_name = name

    # Tune Hybrid blend weight ONLY on Val 2012-2013
    best_alpha = 0.80
    best_hyb_ndcg = -1.0
    for alpha in (0.55, 0.65, 0.75, 0.85, 0.92):
        val["tmp_hyb"] = _compute_hybrid_score(val, val_probs[best_ml_name], alpha)
        hyb_m = evaluate_ranking_dataframe(val, "tmp_hyb")
        if hyb_m["ndcg_at_k"] > best_hyb_ndcg:
            best_hyb_ndcg = hyb_m["ndcg_at_k"]
            best_alpha = alpha

    val["score_hybrid"] = _compute_hybrid_score(val, val_probs[best_ml_name], best_alpha)
    test["score_hybrid"] = _compute_hybrid_score(test, test_probs[best_ml_name], best_alpha)
    results.append({"model": f"Hybrid({best_ml_name}+AgronomicGate,a={best_alpha})", "feature_scope": "HybridFull", "split": "val_2012_13", **evaluate_ranking_dataframe(val, "score_hybrid")})
    results.append({"model": f"Hybrid({best_ml_name}+AgronomicGate,a={best_alpha})", "feature_scope": "HybridFull", "split": "test_2014_15", **evaluate_ranking_dataframe(test, "score_hybrid")})

    # Cold-start / Unseen-district Grouped 5-Fold CV using HistGradientBoostingClassifier without district lags
    cold_pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", COLDSTART_NUMERIC_FEATURES),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL_FEATURES),
        ])),
        ("clf", HistGradientBoostingClassifier(
            max_iter=120, max_depth=6, learning_rate=0.06, min_samples_leaf=40,
            categorical_features=list(range(len(COLDSTART_NUMERIC_FEATURES), len(COLDSTART_NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))),
            random_state=42,
        )),
    ])
    groups = (suit_df["canon_state"] + ":" + suit_df["canon_district"]).to_numpy()
    gkf = GroupKFold(n_splits=5)
    oof_scores = np.zeros(len(suit_df), dtype=float)
    # Use <= 2013 subset for grouped CV on unseen districts, and also predict Test 2014-15 cold-start
    cold_pipe.fit(train[COLDSTART_NUMERIC_FEATURES + CATEGORICAL_FEATURES], y_train)
    test["score_cold_ml"] = cold_pipe.predict_proba(test[COLDSTART_NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1]
    test["score_cold_hybrid"] = _compute_hybrid_score(test, test["score_cold_ml"].to_numpy(), 0.70)
    results.append({"model": "ColdStartML(UnseenDistrictNoLag)", "feature_scope": "Climate+State+Catalog", "split": "test_2014_15", **evaluate_ranking_dataframe(test, "score_cold_ml")})
    results.append({"model": "HybridColdStart(NoLag+Agronomic)", "feature_scope": "Climate+State+Catalog", "split": "test_2014_15", **evaluate_ranking_dataframe(test, "score_cold_hybrid")})

    # Compute 5-fold district-grouped metrics on train+val (<=2013) to report unseen-district generalization
    pre_test = suit_df[suit_df["Crop_Year"] <= 2013].copy().reset_index(drop=True)
    pt_groups = (pre_test["canon_state"] + ":" + pre_test["canon_district"]).to_numpy()
    pt_y = pre_test["label"].to_numpy(dtype=int)
    pt_oof = np.zeros(len(pre_test), dtype=float)
    for tr_idx, va_idx in gkf.split(pre_test, pt_y, groups=pt_groups):
        fold_clf = Pipeline([
            ("prep", ColumnTransformer([
                ("num", "passthrough", COLDSTART_NUMERIC_FEATURES),
                ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL_FEATURES),
            ])),
            ("clf", HistGradientBoostingClassifier(
                max_iter=100, max_depth=6, learning_rate=0.06, min_samples_leaf=40,
                categorical_features=list(range(len(COLDSTART_NUMERIC_FEATURES), len(COLDSTART_NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))),
                random_state=42,
            )),
        ])
        fold_clf.fit(pre_test.iloc[tr_idx][COLDSTART_NUMERIC_FEATURES + CATEGORICAL_FEATURES], pt_y[tr_idx])
        pt_oof[va_idx] = fold_clf.predict_proba(pre_test.iloc[va_idx][COLDSTART_NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1]
    pre_test["score_grouped_cold"] = pt_oof
    pre_test["score_grouped_hyb"] = _compute_hybrid_score(pre_test, pt_oof, 0.70)
    results.append({"model": "ColdStartML(UnseenDistrictNoLag)", "feature_scope": "Climate+State+Catalog", "split": "grouped_5fold_cv", **evaluate_ranking_dataframe(pre_test, "score_grouped_cold")})
    results.append({"model": "HybridColdStart(NoLag+Agronomic)", "feature_scope": "Climate+State+Catalog", "split": "grouped_5fold_cv", **evaluate_ranking_dataframe(pre_test, "score_grouped_hyb")})

    # Refit selected best ML & cold-start model on Train+Val (<=2013) before final deployment? Wait: keep models trained on <=2013 for 2025 deployment, OR save <=2015 after recording untouched <=2011->2014-15 test metrics!
    # We save final deployment models fit on all validated historical data (<=2015) after unbiased temporal selection!
    best_full_pipe = candidates[best_ml_name]
    best_full_pipe.fit(suit_df[FULL_NUMERIC_FEATURES + CATEGORICAL_FEATURES], suit_df["label"].to_numpy(dtype=int))
    cold_pipe.fit(suit_df[COLDSTART_NUMERIC_FEATURES + CATEGORICAL_FEATURES], suit_df["label"].to_numpy(dtype=int))

    return {
        "results": results,
        "best_ml_name": best_ml_name,
        "hybrid_alpha": best_alpha,
    }, best_full_pipe, cold_pipe


def run_productivity_benchmark(prod_df: pd.DataFrame) -> tuple[dict, object | None, str]:
    """Compare regression models predicting within-crop relative log productivity (zero-leakage)."""
    sub = prod_df[prod_df["rel_yield_log_z"].notna()].copy()
    train = sub[sub["Crop_Year"] <= TRAIN_END].copy()
    val = sub[sub["Crop_Year"].isin(VAL_YEARS)].copy()
    test = sub[sub["Crop_Year"].isin(TEST_YEARS)].copy()

    y_tr = train["rel_yield_log_z"].to_numpy(dtype=float)
    y_va = val["rel_yield_log_z"].to_numpy(dtype=float)
    y_te = test["rel_yield_log_z"].to_numpy(dtype=float)

    reg_results = []

    # Baselines
    zero_val = np.zeros(len(val))
    zero_te = np.zeros(len(test))
    reg_results.append({"model": "CropMeanZeroBaseline", "split": "val_2012_13", **evaluate_regression(y_va, zero_val)})
    reg_results.append({"model": "CropMeanZeroBaseline", "split": "test_2014_15", **evaluate_regression(y_te, zero_te)})

    prior_val = val["prior_mean_rel_yield_z"].fillna(0.0).to_numpy(dtype=float)
    prior_te = test["prior_mean_rel_yield_z"].fillna(0.0).to_numpy(dtype=float)
    reg_results.append({"model": "PriorDistrictCropMeanBaseline", "split": "val_2012_13", **evaluate_regression(y_va, prior_val)})
    reg_results.append({"model": "PriorDistrictCropMeanBaseline", "split": "test_2014_15", **evaluate_regression(y_te, prior_te)})

    regressors = {
        "RidgeRegression": Pipeline([
            ("prep", _make_preprocessor(PROD_NUMERIC_FEATURES, PROD_CAT_FEATURES, tree_mode=False)),
            ("reg", Ridge(alpha=10.0)),
        ]),
        "RandomForestRegressor": Pipeline([
            ("prep", _make_preprocessor(PROD_NUMERIC_FEATURES, PROD_CAT_FEATURES, tree_mode=True)),
            ("reg", RandomForestRegressor(n_estimators=60, max_depth=10, min_samples_leaf=25, max_samples=0.5, random_state=42, n_jobs=-1)),
        ]),
        "ExtraTreesRegressor": Pipeline([
            ("prep", _make_preprocessor(PROD_NUMERIC_FEATURES, PROD_CAT_FEATURES, tree_mode=True)),
            ("reg", ExtraTreesRegressor(n_estimators=60, max_depth=10, min_samples_leaf=25, random_state=42, n_jobs=-1)),
        ]),
        "HistGradientBoostingRegressor": Pipeline([
            ("prep", ColumnTransformer([
                ("num", "passthrough", PROD_NUMERIC_FEATURES),
                ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), PROD_CAT_FEATURES),
            ])),
            ("reg", HistGradientBoostingRegressor(
                max_iter=140, max_depth=6, learning_rate=0.06, min_samples_leaf=40,
                categorical_features=list(range(len(PROD_NUMERIC_FEATURES), len(PROD_NUMERIC_FEATURES) + len(PROD_CAT_FEATURES))),
                random_state=42,
            )),
        ]),
    }

    best_r2 = -999.0
    best_name = "PriorDistrictCropMeanBaseline"
    best_pipe = None

    for name, pipe in regressors.items():
        pipe.fit(train[PROD_NUMERIC_FEATURES + PROD_CAT_FEATURES], y_tr)
        pv = pipe.predict(val[PROD_NUMERIC_FEATURES + PROD_CAT_FEATURES])
        pt = pipe.predict(test[PROD_NUMERIC_FEATURES + PROD_CAT_FEATURES])
        vm = evaluate_regression(y_va, pv)
        tm = evaluate_regression(y_te, pt)
        reg_results.append({"model": name, "split": "val_2012_13", **vm})
        reg_results.append({"model": name, "split": "test_2014_15", **tm})
        if vm["r2"] is not None and vm["r2"] > best_r2:
            best_r2 = vm["r2"]
            best_name = name
            best_pipe = pipe

    # Grouped 5-fold district CV on <=2013
    pre = sub[sub["Crop_Year"] <= 2013].copy().reset_index(drop=True)
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(pre), dtype=float)
    groups = (pre["canon_state"] + ":" + pre["canon_district"]).to_numpy()
    pre_y = pre["rel_yield_log_z"].to_numpy(dtype=float)
    for tr_idx, va_idx in gkf.split(pre, pre_y, groups=groups):
        p = Pipeline([
            ("prep", ColumnTransformer([
                ("num", "passthrough", PROD_NUMERIC_FEATURES),
                ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), PROD_CAT_FEATURES),
            ])),
            ("reg", HistGradientBoostingRegressor(max_iter=100, max_depth=6, min_samples_leaf=40, random_state=42)),
        ])
        p.fit(pre.iloc[tr_idx][PROD_NUMERIC_FEATURES + PROD_CAT_FEATURES], pre_y[tr_idx])
        oof[va_idx] = p.predict(pre.iloc[va_idx][PROD_NUMERIC_FEATURES + PROD_CAT_FEATURES])
    reg_results.append({"model": "HistGradientBoostingRegressor", "split": "grouped_5fold_cv", **evaluate_regression(pre_y, oof)})

    # Only deploy regression model if it meaningfully beats PriorDistrictCropMeanBaseline on validation
    prior_val_r2 = next(r["r2"] for r in reg_results if r["model"] == "PriorDistrictCropMeanBaseline" and r["split"] == "val_2012_13")
    if best_pipe is not None and best_r2 > (prior_val_r2 or 0.0):
        best_pipe.fit(sub[PROD_NUMERIC_FEATURES + PROD_CAT_FEATURES], sub["rel_yield_log_z"].to_numpy(dtype=float))
        deploy_status = best_name
    else:
        best_pipe = None
        deploy_status = "PriorDistrictCropMeanBaseline"

    return {"results": reg_results, "selected_model": deploy_status}, best_pipe, deploy_status


def train_and_save_all() -> dict:
    suit_df = pd.read_parquet(SUITABILITY_PARQUET)
    prod_df = pd.read_parquet(PRODUCTIVITY_PARQUET)

    suit_summary, full_pipe, cold_pipe = run_suitability_benchmark(suit_df)
    prod_summary, prod_pipe, prod_winner = run_productivity_benchmark(prod_df)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_pipe, MODELS_DIR / "suitability_full_model.joblib")
    joblib.dump(cold_pipe, MODELS_DIR / "suitability_coldstart_model.joblib")
    if prod_pipe is not None:
        joblib.dump(prod_pipe, MODELS_DIR / "productivity_model.joblib")

    manifest = {
        "suitability_best_ml": suit_summary["best_ml_name"],
        "hybrid_alpha": suit_summary["hybrid_alpha"],
        "coldstart_ml": "HistGradientBoostingClassifier(NoLag)",
        "productivity_model": prod_winner,
        "productivity_deployed": prod_pipe is not None,
        "full_features": FULL_NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "coldstart_features": COLDSTART_NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "productivity_features": PROD_NUMERIC_FEATURES + PROD_CAT_FEATURES,
        "suitability_benchmarks": suit_summary["results"],
        "productivity_benchmarks": prod_summary["results"],
    }
    (MODELS_DIR / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    pd.DataFrame(suit_summary["results"]).to_csv(PROCESSED_DIR / "ml_suitability_benchmarks.csv", index=False)
    pd.DataFrame(prod_summary["results"]).to_csv(PROCESSED_DIR / "ml_productivity_benchmarks.csv", index=False)
    return manifest
