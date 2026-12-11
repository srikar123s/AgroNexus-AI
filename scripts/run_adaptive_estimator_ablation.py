"""
Controlled Adaptive Estimator Ablation Study (Development 2000-2011 & Validation 2012-2013 ONLY).
Evaluates why MLSupportedPatentContextual differs from ExpandingWindowExtraTreesML without
peeking at or tuning on held-out 2014-2015 data, and without auto-deploying parameter changes.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.patent_v3 import reference as engine
from src.data_loader import load_catalog_frame, load_production_history
from src.feature_engineering import _canonicalize_history_scope
from src.model_training import PROD_CAT_FEATURES
from src.patent_crop_engine import CROP_OUTCOME_METRIC, CROP_PROFILE_ID, build_crop_selection_profile, rel_yield_z_to_index
from scripts.run_crop_patent_validation import CAUSAL_NUM_FEATURES, _build_seasonal_climate_lookup, _prepare_causal_year_datasets


def _ctx_from_row(row: pd.Series) -> tuple[tuple[str, float], ...]:
    t_norm = max(0.0, min(1.0, (float(row["seas_tmean_prior"] if pd.notna(row["seas_tmean_prior"]) else 26.0) - 5.0) / 35.0))
    r_norm = max(0.0, min(1.0, float(row["seas_rain_prior"] if pd.notna(row["seas_rain_prior"]) else 600.0) / 2500.0))
    hist_score = min(1.0, float(row["prior_obs_count"] if pd.notna(row["prior_obs_count"]) else 0.0) / 10.0)
    lag_z = float(row["prior_mean_rel_yield_z"]) if pd.notna(row["prior_mean_rel_yield_z"]) else 0.0
    lag_norm = max(0.0, min(1.0, (lag_z + 4.0) / 8.0))
    return (
        ("district_scope", 1.0),
        ("seasonal_climate", round(0.5 * t_norm + 0.5 * r_norm, 4)),
        ("season_calendar", 1.0 if row["season_key"] == "kharif" else 0.5),
        ("district_history", round(0.5 * hist_score + 0.5 * lag_norm, 4)),
    )


def _build_replay_df() -> pd.DataFrame:
    hist_raw = _canonicalize_history_scope(load_production_history())
    clim_lookup = _build_seasonal_climate_lookup()
    catalog_df = load_catalog_frame()
    catalog_map = {
        r["crop_id"]: {
            "temp_min": float(r["temp_min"]), "temp_max": float(r["temp_max"]),
            "rain_min": float(r["rain_min"]), "rain_max": float(r["rain_max"]),
            "ph_min": float(r["ph_min"]), "ph_max": float(r["ph_max"]),
        }
        for _, r in catalog_df.iterrows()
    }
    target_states = {
        "andhrapradesh", "telangana", "tamilnadu", "karnataka",
        "maharashtra", "punjab", "uttarpradesh", "madhyapradesh",
    }
    pre2007 = hist_raw[
        (hist_raw["Crop_Year"] <= 2006) & hist_raw["has_positive_production"]
        & hist_raw["crop_id"].notna() & hist_raw["canon_state"].isin(target_states)
    ].copy()
    dist_counts = (
        pre2007.groupby(["canon_state", "canon_district"]).size().reset_index(name="n")
        .sort_values(["canon_state", "n"], ascending=[True, False]).groupby("canon_state").head(3)
    )
    selected_pairs = set(zip(dist_counts["canon_state"], dist_counts["canon_district"]))
    top_crops = (
        pre2007[pre2007.apply(lambda r: (r["canon_state"], r["canon_district"]) in selected_pairs, axis=1)]["crop_id"]
        .value_counts().head(8).index.tolist()
    )

    frames = []
    for t in range(2000, 2014):  # Strictly up to Val 2013 (zero 2014-2015 test peeking)
        tr_df, ev_df, _ = _prepare_causal_year_datasets(
            hist_raw, clim_lookup, catalog_map, t, target_states, selected_pairs, top_crops,
        )
        if tr_df.empty or ev_df.empty:
            continue
        avail_num = [c for c in CAUSAL_NUM_FEATURES if tr_df[c].notna().any()]
        pre = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), avail_num),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), PROD_CAT_FEATURES),
        ])
        pipe = Pipeline([
            ("prep", pre),
            ("reg", ExtraTreesRegressor(n_estimators=40, max_depth=16, min_samples_leaf=3, random_state=42, n_jobs=1)),
        ])
        pipe.fit(tr_df[avail_num + PROD_CAT_FEATURES], tr_df["rel_yield_log_z"])
        ev_df = ev_df.sort_values(["canon_state", "canon_district", "crop_id"]).copy()
        ev_df["pred_ml_index"] = pd.Series(pipe.predict(ev_df[avail_num + PROD_CAT_FEATURES])).map(rel_yield_z_to_index).to_numpy()
        ev_df["y_true_index"] = ev_df["rel_yield_log_z"].map(rel_yield_z_to_index)
        frames.append(ev_df)
    return pd.concat(frames, ignore_index=True)


def _eval_config(
    replay_df: pd.DataFrame,
    *,
    sigma: float,
    prior_strength: float,
    scope_mode: str,
    use_ml_prior: bool,
    eval_years: set[int],
) -> dict:
    base_profile = build_crop_selection_profile()
    prof = json.loads(json.dumps(base_profile))
    prof["geometry"]["sigma"] = sigma
    prof["geometry"]["sigma_ref"] = sigma
    prof["geometry"]["prior_strength"] = prior_strength
    opt_weights = {"district_history": 0.30, "district_shc_soil": 0.18, "plot_soil_test": 0.28, "water_irrigation": 0.14, "cultivation_cost_budget": 0.10}

    cases_by_pt: dict[tuple, list[engine.Case]] = {}
    seq = 1
    rows = []
    for yr in sorted(replay_df["Crop_Year"].unique()):
        yr_df = replay_df[replay_df["Crop_Year"] == yr]
        cutoff = seq - 1
        snap = {k: tuple(v) for k, v in cases_by_pt.items()}
        yr_commit: list[engine.Case] = []
        for _, r in yr_df.iterrows():
            cid = str(r["crop_id"])
            ctx = _ctx_from_row(r)
            loc_key = f"{r['canon_state']}|{r['canon_district']}" if scope_mode == "same_district" else "india_replay"
            pt = (CROP_PROFILE_ID, loc_key, cid, "cultivate_crop", 1, CROP_OUTCOME_METRIC)
            past = snap.get(pt, ())
            y_true = float(r["y_true_index"])
            ml_idx = float(r["pred_ml_index"])
            prior_val = ml_idx if use_ml_prior else (engine.a3_prior(past, cutoff, pt, prof) or 50.0)
            est = engine.a3_estimate(ctx, past, cutoff, pt, opt_weights, prior_val, prof, mode="adie")
            pred = float(est.mean) if est.mean is not None else prior_val
            if int(yr) in eval_years:
                rows.append({
                    "y_true": y_true, "pred": pred, "ml_pred": ml_idx,
                    "prior_obs_count": int(r["prior_obs_count"]) if pd.notna(r.get("prior_obs_count")) else 0,
                    "groups": int(est.groups),
                })
            yr_commit.append(engine.Case(
                episode=f"abl-{yr}-{r['canon_district']}-{cid}-{seq}",
                revision=1, seq=seq, group=f"dist:{r['canon_state']}|{r['canon_district']}",
                partition=pt, context=ctx, y=y_true, residual_ref=y_true - 50.0,
                eligible=True, quality=1.0,
            ))
            seq += 1
        for c in yr_commit:
            cases_by_pt.setdefault(c.partition, []).append(c)

    edf = pd.DataFrame(rows)
    err = np.abs(edf["y_true"] - edf["pred"])
    sq = (edf["y_true"] - edf["pred"]) ** 2
    cs = edf[edf["prior_obs_count"] == 0]
    lo = edf[(edf["prior_obs_count"] >= 1) & (edf["prior_obs_count"] <= 2)]
    hi = edf[edf["prior_obs_count"] >= 3]
    return {
        "N": int(len(edf)),
        "mae": round(float(err.mean()), 4),
        "rmse": round(float(np.sqrt(sq.mean())), 4),
        "coldstart_mae": round(float(np.abs(cs["y_true"] - cs["pred"]).mean()), 4) if len(cs) else None,
        "low_support_mae": round(float(np.abs(lo["y_true"] - lo["pred"]).mean()), 4) if len(lo) else None,
        "high_support_mae": round(float(np.abs(hi["y_true"] - hi["pred"]).mean()), 4) if len(hi) else None,
    }


def main() -> None:
    cache_p = ROOT / "data" / "processed" / "_ablation_replay_cache_2000_2013.parquet"
    if cache_p.is_file():
        replay_df = pd.read_parquet(cache_p)
    else:
        replay_df = _build_replay_df()
        replay_df.to_parquet(cache_p, index=False)
    eval_years = {2012, 2013}
    ml_sub = replay_df[replay_df["Crop_Year"].isin(eval_years)]
    ml_only_mae = round(float(np.abs(ml_sub["y_true_index"] - ml_sub["pred_ml_index"]).mean()), 4)
    ml_only_rmse = round(float(np.sqrt(((ml_sub["y_true_index"] - ml_sub["pred_ml_index"]) ** 2).mean())), 4)
    print(f"ML-Only Prior Baseline (Val 2012-13, N={len(ml_sub)}): MAE={ml_only_mae}, RMSE={ml_only_rmse}")

    configs = [
        ("ContextualOnly(sigma=0.15,ps=5,cross)", 0.15, 5.0, "cross_district", False),
        ("ML+Context_Default(sigma=0.15,ps=5,cross)", 0.15, 5.0, "cross_district", True),
        ("ML+Context(sigma=0.15,ps=15,cross)", 0.15, 15.0, "cross_district", True),
        ("ML+Context(sigma=0.15,ps=30,cross)", 0.15, 30.0, "cross_district", True),
        ("ML+Context(sigma=0.15,ps=50,cross)", 0.15, 50.0, "cross_district", True),
        ("ML+Context(sigma=0.05,ps=15,cross)", 0.05, 15.0, "cross_district", True),
        ("ML+Context(sigma=0.10,ps=15,cross)", 0.10, 15.0, "cross_district", True),
        ("ML+Context(sigma=0.25,ps=15,cross)", 0.25, 15.0, "cross_district", True),
        ("ML+Context_SameDistrict(sigma=0.15,ps=5)", 0.15, 5.0, "same_district", True),
        ("ML+Context_SameDistrict(sigma=0.15,ps=15)", 0.15, 15.0, "same_district", True),
    ]
    results = [{
        "config": "MLOnly_ExpandingExtraTrees", "sigma": None, "prior_strength": None,
        "scope": "district_lag_ml", "use_ml_prior": True,
        "N": int(len(ml_sub)), "mae": ml_only_mae, "rmse": ml_only_rmse,
        "coldstart_mae": None, "low_support_mae": None, "high_support_mae": None,
    }]
    for label, sig, ps, sc, uml in configs:
        m = _eval_config(replay_df, sigma=sig, prior_strength=ps, scope_mode=sc, use_ml_prior=uml, eval_years=eval_years)
        results.append({"config": label, "sigma": sig, "prior_strength": ps, "scope": sc, "use_ml_prior": uml, **m})
        print(f"  {label:42s} MAE={m['mae']:.4f} RMSE={m['rmse']:.4f} (CS={m['coldstart_mae']}, Lo={m['low_support_mae']}, Hi={m['high_support_mae']})")

    out_path = ROOT / "data" / "processed" / "adaptive_estimator_ablation.csv"
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
