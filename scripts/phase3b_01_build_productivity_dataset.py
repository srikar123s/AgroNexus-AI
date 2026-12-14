"""
Phase 3B Checkpoint 2: Target Audit & Leakage-Safe Productivity Dataset Construction.
Uses outcome_normalization_v1.json without modifying or recalculating reference stats.

Outputs:
  - PRODUCTIVITY_TRAINING_DATASET_V2.parquet
  - PRODUCTIVITY_FEATURE_REGISTRY_V2.csv
  - models/crop_recommender_v2/productivity/target_audit_stats.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_catalog_frame
from src.preprocessing import resolve_district_scope
from src.shared_features import compute_duration_fit, compute_seasonal_rain_bounds_vectorized

V2 = ROOT / "data" / "processed_v2"
PROD_MODELS = ROOT / "models" / "crop_recommender_v2" / "productivity"
PROD_MODELS.mkdir(parents=True, exist_ok=True)

SEASON_MAP = {"kharif": "kharif", "autumn": "kharif", "rabi": "rabi", "winter": "rabi", "summer": "summer"}


def _vectorized_range_fit(values: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    width = np.maximum(high - low, 1e-6)
    mid = (low + high) / 2.0
    half = width / 2.0
    inside = (values >= low) & (values <= high)
    dist = np.where(values < low, low - values, values - high)
    score = np.where(
        inside,
        100.0 - 15.0 * np.abs(values - mid) / half,
        np.maximum(0.0, 75.0 - 75.0 * dist / np.maximum(width, 1.0)),
    )
    return np.where(np.isfinite(values), score, np.nan)


def main() -> None:
    norm = json.loads((ROOT / "models" / "crop_recommender" / "outcome_normalization_v1.json").read_text(encoding="utf-8"))
    norm_crops = norm["crops"]
    z_low, z_high = norm["z_clip"]
    idx_center = norm["index_scale"]["center"]
    idx_slope = norm["index_scale"]["slope"]
    idx_low = norm["index_scale"]["lower"]
    idx_high = norm["index_scale"]["upper"]

    prod = pd.read_parquet(V2 / "production" / "crop_production_unified.parquet")
    clim = pd.read_parquet(V2 / "climate" / "district_climate_unified_2000_2025.parquet")
    irr_s = pd.read_parquet(V2 / "water" / "irrigation_source_district.parquet")
    fao = pd.read_parquet(V2 / "water" / "crop_water_requirements.parquet")
    cat = load_catalog_frame()

    # Track unsupported crops & unit checks
    all_prod_crops = sorted(prod["crop_id"].unique())
    unsupported_norm = sorted(set(all_prod_crops) - set(norm_crops.keys()))
    print("Production crops in v1 norm:", len(set(all_prod_crops) & set(norm_crops.keys())), "| Unsupported:", unsupported_norm)

    # Filter to seasonal records + valid non-null production (>= 0) + crops in v1 norm
    prod_s = prod[prod["season_key"].isin(SEASON_MAP)].copy()
    prod_s["season_std"] = prod_s["season_key"].map(SEASON_MAP)
    prod_s = prod_s.rename(columns={"agricultural_year_start": "Crop_Year"})

    missing_prod_cnt = int(prod_s["production_original"].isna().sum())
    zero_prod_cnt = int((prod_s["production_original"] == 0).sum())
    prod_s = prod_s[prod_s["production_original"].notna() & prod_s["crop_id"].isin(norm_crops)].copy()

    # Resolve canonical state/district
    pairs_p = prod_s[["state_name", "district_name"]].drop_duplicates()
    pmap = {}
    for row in pairs_p.itertuples(index=False):
        sc = resolve_district_scope(row.state_name, row.district_name)
        cd = sorted(sc["district_candidates"])[0] if sc["match_status"] == "alias_matched" else sc["district_key"]
        pmap[(row.state_name, row.district_name)] = (sc["state_key"], cd)
    prod_s["canon_state"] = [pmap[(s, d)][0] for s, d in zip(prod_s["state_name"], prod_s["district_name"])]
    prod_s["canon_district"] = [pmap[(s, d)][1] for s, d in zip(prod_s["state_name"], prod_s["district_name"])]

    # Aggregate sub-seasons (e.g., Autumn+Kharif) cleanly by summing area & production
    pa = prod_s.groupby(["canon_state", "canon_district", "season_std", "Crop_Year", "crop_id"], as_index=False).agg(
        area_ha=("area_ha", "sum"),
        production_original=("production_original", "sum"),
        production_unit=("production_unit", "first"),
    ).rename(columns={"season_std": "season_key"})

    # Compute exact v1 normalized target
    pa["yield_ratio"] = pa["production_original"] / pa["area_ha"]
    pa["log_yield"] = np.log1p(pa["yield_ratio"])
    mean_logs = pa["crop_id"].map(lambda c: norm_crops[c]["mean_log"])
    std_logs = pa["crop_id"].map(lambda c: norm_crops[c]["std_log"])
    raw_z = (pa["log_yield"] - mean_logs) / std_logs
    pa["relative_yield_z"] = np.clip(raw_z, z_low, z_high)
    pa["is_target_clipped"] = (raw_z < z_low) | (raw_z > z_high)
    pa["productivity_index"] = np.clip(idx_center + idx_slope * pa["relative_yield_z"], idx_low, idx_high)

    # District-season total area per year (for lagged area share)
    dt_area = pa.groupby(["canon_state", "canon_district", "season_key", "Crop_Year"], as_index=False)["area_ha"].sum().rename(columns={"area_ha": "dist_seas_area"})
    pa = pa.merge(dt_area, on=["canon_state", "canon_district", "season_key", "Crop_Year"], how="left")
    pa["area_share"] = np.where(pa["dist_seas_area"] > 0, pa["area_ha"] / pa["dist_seas_area"], np.nan)

    # Sort chronologically for exact lag computation
    pa = pa.sort_values(["canon_state", "canon_district", "season_key", "crop_id", "Crop_Year"]).reset_index(drop=True)

    # Compute strictly causal lags within each (canon_state, canon_district, season_key, crop_id)
    grp_cols = ["canon_state", "canon_district", "season_key", "crop_id"]
    g = pa.groupby(grp_cols, sort=False)

    pa["lag1_rel_yield_z"] = g["relative_yield_z"].shift(1)
    pa["lag2_rel_yield_z"] = g["relative_yield_z"].shift(2)
    prev_yr = g["Crop_Year"].shift(1)
    pa["years_since_last_yield"] = pa["Crop_Year"] - prev_yr
    pa["prev_cal_yr_rel_yield_z"] = np.where(pa["years_since_last_yield"] == 1, pa["lag1_rel_yield_z"], np.nan)

    # Strictly prior expanding stats (shift(1) before expanding!)
    pa["prior_obs_count"] = g.cumcount()
    pa["prior_mean_rel_yield_z"] = g["relative_yield_z"].transform(lambda s: s.shift(1).expanding().mean())
    pa["prior_median_rel_yield_z"] = g["relative_yield_z"].transform(lambda s: s.shift(1).expanding().median())
    pa["prior_std_rel_yield_z"] = g["relative_yield_z"].transform(lambda s: s.shift(1).expanding().std())
    pa["prior_trend_rel_yield_z"] = pa["lag1_rel_yield_z"] - pa["prior_mean_rel_yield_z"]

    pa["lag1_log_area"] = g["area_ha"].transform(lambda s: np.log1p(s.shift(1)))
    pa["prior_median_log_area"] = g["area_ha"].transform(lambda s: np.log1p(s.shift(1)).expanding().median())
    pa["prior_area_cv"] = g["area_ha"].transform(lambda s: s.shift(1).expanding().std() / np.maximum(s.shift(1).expanding().mean(), 1e-6))
    pa["lag1_area_share"] = g["area_share"].shift(1)

    # Climate canonicalization
    pairs_c = clim[["state_key", "district_key"]].drop_duplicates()
    cmap = {}
    for row in pairs_c.itertuples(index=False):
        sc = resolve_district_scope(str(row.state_key), str(row.district_key))
        cd = sorted(sc["district_candidates"])[0] if sc["match_status"] == "alias_matched" else sc["district_key"]
        cmap[(row.state_key, row.district_key)] = (sc["state_key"], cd)
    clim["canon_state"] = [cmap[(s, d)][0] for s, d in zip(clim["state_key"], clim["district_key"])]
    clim["canon_district"] = [cmap[(s, d)][1] for s, d in zip(clim["state_key"], clim["district_key"])]
    clim = clim[clim["valid_day_fraction"].fillna(0.0) >= 0.75].sort_values("year").drop_duplicates(["canon_state", "canon_district", "year"], keep="last")

    # Regional irrigation canonicalization (2-yr lag)
    irr_s["irr_avail_year"] = irr_s["agricultural_year"].str.slice(0, 4).astype(int) + 2
    irr_s = irr_s[~irr_s["is_provisional"]].copy()
    pairs_i = irr_s[["state_key", "district_key"]].drop_duplicates()
    imap = {}
    for row in pairs_i.itertuples(index=False):
        sc = resolve_district_scope(str(row.state_key), str(row.district_key))
        cd = sorted(sc["district_candidates"])[0] if sc["match_status"] == "alias_matched" else sc["district_key"]
        imap[(row.state_key, row.district_key)] = (sc["state_key"], cd)
    irr_s["canon_state"] = [imap[(s, d)][0] for s, d in zip(irr_s["state_key"], irr_s["district_key"])]
    irr_s["canon_district"] = [imap[(s, d)][1] for s, d in zip(irr_s["state_key"], irr_s["district_key"])]
    irr_s["tubewell_share"] = np.where(irr_s["net_irrigated_area_ha"] > 0, irr_s["net_tubewell_ha"].fillna(0) / irr_s["net_irrigated_area_ha"], np.nan)
    irr_s["canal_share"] = np.where(irr_s["net_irrigated_area_ha"] > 0, irr_s["net_canal_total_ha"].fillna(0) / irr_s["net_irrigated_area_ha"], np.nan)

    cat_sub = cat.merge(fao[["crop_id", "kc_mid"]].assign(fao56_has_params=1), on="crop_id", how="left")
    cat_sub["fao56_has_params"] = cat_sub["fao56_has_params"].fillna(0).astype(int)

    target_years = list(range(2007, 2023))
    train_districts = set(zip(pa[pa["Crop_Year"] <= 2018]["canon_state"], pa[pa["Crop_Year"] <= 2018]["canon_district"]))

    parts = []
    for yr in target_years:
        sub = pa[pa["Crop_Year"] == yr].copy()
        if sub.empty:
            continue

        # State-crop-season trailing mean z strictly < yr
        st_prior = pa[pa["Crop_Year"] < yr].groupby(["canon_state", "season_key", "crop_id"], as_index=False)["relative_yield_z"].mean().rename(
            columns={"relative_yield_z": "state_crop_season_prior_z"}
        )
        sub = sub.merge(st_prior, on=["canon_state", "season_key", "crop_id"], how="left")

        # Climate strictly < yr
        c_prior = clim[(clim["year"] < yr) & (clim["year"] >= yr - 10)]
        c_agg = c_prior.groupby(["canon_state", "canon_district"], as_index=False).agg(
            clim_years_prior=("year", "count"),
            tmean_10yr=("annual_tmean_c", "mean"),
            kharif_tmean_10yr=("annual_tmean_c", "mean"),
            rabi_tmean_10yr=("annual_tmin_c", "mean"),
            summer_tmean_10yr=("annual_tmax_c", "mean"),
            kharif_rain_10yr=("kharif_rainfall_mm", "mean"),
            rabi_rain_10yr=("rabi_rainfall_mm", "mean"),
            summer_rain_10yr=("summer_rainfall_mm", "mean"),
            annual_rain_10yr=("annual_rainfall_mm", "mean"),
            annual_rain_sd_10yr=("annual_rainfall_mm", "std"),
            hot_days_10yr=("hot_days_tmax_ge_35c", "mean"),
            cold_nights_10yr=("cold_nights_tmin_lt_10c", "mean"),
            dry_days_10yr=("dry_days_spatial_mean", "mean"),
            heavy_rain_days_10yr=("heavy_rain_days_spatial_mean", "mean"),
            kharif_rain_cov_prior=("kharif_rain_coverage", "mean"),
            rabi_rain_cov_prior=("rabi_rain_coverage", "mean"),
            summer_rain_cov_prior=("summer_rain_coverage", "mean"),
        )
        c_agg["rain_cv_10yr"] = np.where(c_agg["annual_rain_10yr"] > 0, c_agg["annual_rain_sd_10yr"].fillna(0) / c_agg["annual_rain_10yr"], np.nan)
        c_prev = clim[clim["year"] == yr - 1][["canon_state", "canon_district", "annual_tmean_c", "annual_rainfall_mm", "hot_days_tmax_ge_35c"]].rename(
            columns={"annual_tmean_c": "prev_yr_tmean_c", "annual_rainfall_mm": "prev_yr_rain_mm", "hot_days_tmax_ge_35c": "prev_yr_hot_days"}
        )
        c_feat = c_agg.merge(c_prev, on=["canon_state", "canon_district"], how="left")
        c_feat["temp_anomaly_prev_yr"] = c_feat["prev_yr_tmean_c"] - c_feat["tmean_10yr"]

        sub = sub.merge(c_feat, on=["canon_state", "canon_district"], how="inner")
        if sub.empty:
            continue

        sk = sub["season_key"]
        sub["seas_tmean_prior"] = np.where(sk == "kharif", sub["kharif_tmean_10yr"], np.where(sk == "rabi", sub["rabi_tmean_10yr"], sub["summer_tmean_10yr"]))
        sub["seas_rain_prior"] = np.where(sk == "kharif", sub["kharif_rain_10yr"], np.where(sk == "rabi", sub["rabi_rain_10yr"], sub["summer_rain_10yr"]))
        sub["seas_rain_cov_prior"] = np.where(sk == "kharif", sub["kharif_rain_cov_prior"], np.where(sk == "rabi", sub["rabi_rain_cov_prior"], sub["summer_rain_cov_prior"]))

        # Irrigation strictly <= yr
        i_prior = irr_s[irr_s["irr_avail_year"] <= yr].sort_values("irr_avail_year").drop_duplicates(["canon_state", "canon_district"], keep="last")
        i_feat = i_prior[["canon_state", "canon_district", "net_irrigated_area_ha", "tubewell_share", "canal_share", "irr_avail_year"]].rename(
            columns={
                "net_irrigated_area_ha": "reg_net_irrigated_ha_prior",
                "tubewell_share": "reg_tubewell_share_prior",
                "canal_share": "reg_canal_share_prior",
            }
        )
        sub = sub.merge(i_feat, on=["canon_state", "canon_district"], how="left")
        sub["has_regional_irrigation_prior"] = sub["reg_net_irrigated_ha_prior"].notna().astype(int)
        sub["irr_evidence_age_yrs"] = yr - sub["irr_avail_year"]

        # Agronomic & FAO-56
        sub = sub.merge(cat_sub[["crop_id", "temp_min", "temp_max", "rain_min", "rain_max", "ph_min", "ph_max", "duration_min", "duration_max", "kc_mid", "fao56_has_params"]], on="crop_id", how="left")
        sub["temp_suitability_fit"] = _vectorized_range_fit(sub["seas_tmean_prior"].to_numpy(), sub["temp_min"].to_numpy(), sub["temp_max"].to_numpy())
        r_low, r_high = compute_seasonal_rain_bounds_vectorized(sub["rain_min"], sub["rain_max"], sub["season_key"], sub["duration_min"], sub["duration_max"])
        sub["rain_suitability_fit"] = _vectorized_range_fit(sub["seas_rain_prior"].to_numpy(), r_low, r_high)
        sub["duration_suitability_fit"] = [compute_duration_fit(s, d1, d2) for s, d1, d2 in zip(sub["season_key"], sub["duration_min"], sub["duration_max"])]

        sub["is_unseen_district"] = [0 if (s, d) in train_districts else 1 for s, d in zip(sub["canon_state"], sub["canon_district"])]
        sub["split"] = "train" if yr <= 2018 else ("val" if yr <= 2020 else "holdout")
        sub["is_legacy_2014_15"] = int(yr in (2014, 2015))
        parts.append(sub)

    df_out = pd.concat(parts, ignore_index=True)
    df_out.to_parquet(ROOT / "PRODUCTIVITY_TRAINING_DATASET_V2.parquet", index=False)

    stats = {
        "rows_total": len(df_out),
        "splits": df_out["split"].value_counts().to_dict(),
        "crops_supported": int(df_out["crop_id"].nunique()),
        "unsupported_crops_not_in_v1_norm": unsupported_norm,
        "missing_production_excluded": missing_prod_cnt,
        "genuine_zero_yield_included": int((df_out["production_original"] == 0).sum()),
        "clipped_targets_count": int(df_out["is_target_clipped"].sum()),
        "clipped_targets_pct": round(float(df_out["is_target_clipped"].mean() * 100), 3),
        "unseen_district_rows_val": int(df_out[(df_out["split"] == "val") & (df_out["is_unseen_district"] == 1)].shape[0]),
        "unseen_district_rows_holdout": int(df_out[(df_out["split"] == "holdout") & (df_out["is_unseen_district"] == 1)].shape[0]),
    }
    (PROD_MODELS / "target_audit_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("Productivity V2 Dataset:", json.dumps(stats, indent=2))

    # Feature Registry
    reg = []
    for c in df_out.columns:
        reg.append({"feature_name": c, "dtype": str(df_out[c].dtype), "missing_pct": round(float(df_out[c].isna().mean() * 100), 2)})
    pd.DataFrame(reg).to_csv(ROOT / "PRODUCTIVITY_FEATURE_REGISTRY_V2.csv", index=False)


if __name__ == "__main__":
    main()
