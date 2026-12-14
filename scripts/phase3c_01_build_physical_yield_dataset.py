"""
Phase 3C Checkpoint 2: Construct Physical Yield Target & Leakage-Safe V2 Dataset.
Covers all 72 crops with physical production records (including Whole Year crops),
preserving Tonnes/Hectare, Bales/Hectare, and Nuts/Hectare separately.

Outputs:
  - PHYSICAL_YIELD_TRAINING_DATASET_V2.parquet
  - PHYSICAL_YIELD_FEATURE_REGISTRY_V2.csv
  - PHYSICAL_YIELD_CROP_SUPPORT_MATRIX.csv
  - models/crop_recommender_v2/physical_yield/target_audit_stats.json
"""
from __future__ import annotations

import json
import re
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
PY_MODELS = ROOT / "models" / "crop_recommender_v2" / "physical_yield"
PY_MODELS.mkdir(parents=True, exist_ok=True)

SEASON_MAP = {
    "kharif": "kharif",
    "autumn": "kharif",
    "rabi": "rabi",
    "winter": "rabi",
    "summer": "summer",
    "whole_year": "whole_year",
}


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


def parse_root_mid(val) -> float:
    if pd.isna(val):
        return np.nan
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(val))]
    return float(np.mean(nums)) if nums else np.nan


def main() -> None:
    prod = pd.read_parquet(V2 / "production" / "crop_production_unified.parquet")
    clim = pd.read_parquet(V2 / "climate" / "district_climate_unified_2000_2025.parquet")
    irr_s = pd.read_parquet(V2 / "water" / "irrigation_source_district.parquet")
    fao = pd.read_parquet(V2 / "water" / "crop_water_requirements.parquet")
    cat = load_catalog_frame()
    dim_crops = pd.read_parquet(V2 / "dimensions" / "dim_crops.parquet")

    prod_s = prod[prod["season_key"].isin(SEASON_MAP)].copy()
    prod_s["season_std"] = prod_s["season_key"].map(SEASON_MAP)
    prod_s = prod_s.rename(columns={"agricultural_year_start": "Crop_Year"})

    missing_prod_cnt = int(prod_s["production_original"].isna().sum())
    prod_s = prod_s[prod_s["production_original"].notna()].copy()

    # Canonicalize state/district
    pairs_p = prod_s[["state_name", "district_name"]].drop_duplicates()
    pmap = {}
    for row in pairs_p.itertuples(index=False):
        sc = resolve_district_scope(row.state_name, row.district_name)
        cd = sorted(sc["district_candidates"])[0] if sc["match_status"] == "alias_matched" else sc["district_key"]
        pmap[(row.state_name, row.district_name)] = (sc["state_key"], cd)
    prod_s["canon_state"] = [pmap[(s, d)][0] for s, d in zip(prod_s["state_name"], prod_s["district_name"])]
    prod_s["canon_district"] = [pmap[(s, d)][1] for s, d in zip(prod_s["state_name"], prod_s["district_name"])]

    # Aggregate sub-seasons (Autumn+Kharif, Winter+Rabi) by summing area & production
    pa = prod_s.groupby(["canon_state", "canon_district", "season_std", "Crop_Year", "crop_id"], as_index=False).agg(
        area_ha=("area_ha", "sum"),
        production_original=("production_original", "sum"),
        production_unit=("production_unit", "first"),
        yield_unit=("yield_unit", "first"),
    ).rename(columns={"season_std": "season_key"})

    pa["physical_yield_per_ha"] = pa["production_original"] / pa["area_ha"]
    pa["log_physical_yield"] = np.log1p(pa["physical_yield_per_ha"])

    # District-season total area per year (for lagged area share)
    dt_area = pa.groupby(["canon_state", "canon_district", "season_key", "Crop_Year"], as_index=False)["area_ha"].sum().rename(columns={"area_ha": "dist_seas_area"})
    pa = pa.merge(dt_area, on=["canon_state", "canon_district", "season_key", "Crop_Year"], how="left")
    pa["area_share"] = np.where(pa["dist_seas_area"] > 0, pa["area_ha"] / pa["dist_seas_area"], np.nan)

    # Sort chronologically for causal lags
    pa = pa.sort_values(["canon_state", "canon_district", "season_key", "crop_id", "Crop_Year"]).reset_index(drop=True)
    grp_cols = ["canon_state", "canon_district", "season_key", "crop_id"]
    g = pa.groupby(grp_cols, sort=False)

    pa["lag1_yield_per_ha"] = g["physical_yield_per_ha"].shift(1)
    pa["lag2_yield_per_ha"] = g["physical_yield_per_ha"].shift(2)
    pa["lag1_log_yield"] = np.log1p(pa["lag1_yield_per_ha"])
    pa["lag2_log_yield"] = np.log1p(pa["lag2_yield_per_ha"])
    prev_yr = g["Crop_Year"].shift(1)
    pa["years_since_last_yield"] = pa["Crop_Year"] - prev_yr
    pa["prev_cal_yr_yield_per_ha"] = np.where(pa["years_since_last_yield"] == 1, pa["lag1_yield_per_ha"], np.nan)

    pa["prior_obs_count"] = g.cumcount()
    pa["prior_mean_yield_per_ha"] = g["physical_yield_per_ha"].transform(lambda s: s.shift(1).expanding().mean())
    pa["prior_median_yield_per_ha"] = g["physical_yield_per_ha"].transform(lambda s: s.shift(1).expanding().median())
    pa["prior_std_yield_per_ha"] = g["physical_yield_per_ha"].transform(lambda s: s.shift(1).expanding().std())
    pa["prior_trend_yield_per_ha"] = pa["lag1_yield_per_ha"] - pa["prior_mean_yield_per_ha"]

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

    fao_sub = fao[["crop_id", "kc_mid", "max_root_depth_m"]].copy()
    fao_sub["fao56_root_depth_m"] = fao_sub["max_root_depth_m"].map(parse_root_mid)
    fao_sub["fao56_has_params"] = 1
    cat_sub = cat.merge(fao_sub[["crop_id", "kc_mid", "fao56_root_depth_m", "fao56_has_params"]], on="crop_id", how="left")
    cat_sub["fao56_has_params"] = cat_sub["fao56_has_params"].fillna(0).astype(int)

    target_years = list(range(2007, 2023))
    train_districts = set(zip(pa[pa["Crop_Year"] <= 2018]["canon_state"], pa[pa["Crop_Year"] <= 2018]["canon_district"]))

    parts = []
    for yr in target_years:
        sub = pa[pa["Crop_Year"] == yr].copy()
        if sub.empty:
            continue

        # State-crop-season & Crop-level prior medians strictly < yr
        prior_all = pa[pa["Crop_Year"] < yr]
        st_prior = prior_all.groupby(["canon_state", "season_key", "crop_id"], as_index=False)["physical_yield_per_ha"].median().rename(
            columns={"physical_yield_per_ha": "state_crop_season_prior_yield"}
        )
        cr_prior = prior_all.groupby("crop_id", as_index=False)["physical_yield_per_ha"].median().rename(
            columns={"physical_yield_per_ha": "crop_prior_median_yield"}
        )
        sub = sub.merge(st_prior, on=["canon_state", "season_key", "crop_id"], how="left")
        sub = sub.merge(cr_prior, on="crop_id", how="left")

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
        sub["seas_tmean_prior"] = np.where(sk == "kharif", sub["kharif_tmean_10yr"], np.where(sk == "rabi", sub["rabi_tmean_10yr"], np.where(sk == "summer", sub["summer_tmean_10yr"], sub["tmean_10yr"])))
        sub["seas_rain_prior"] = np.where(sk == "kharif", sub["kharif_rain_10yr"], np.where(sk == "rabi", sub["rabi_rain_10yr"], np.where(sk == "summer", sub["summer_rain_10yr"], sub["annual_rain_10yr"])))
        sub["seas_rain_cov_prior"] = np.where(sk == "kharif", sub["kharif_rain_cov_prior"], np.where(sk == "rabi", sub["rabi_rain_cov_prior"], np.where(sk == "summer", sub["summer_rain_cov_prior"], sub["kharif_rain_cov_prior"])))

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
        sub = sub.merge(cat_sub[["crop_id", "temp_min", "temp_max", "rain_min", "rain_max", "ph_min", "ph_max", "duration_min", "duration_max", "kc_mid", "fao56_root_depth_m", "fao56_has_params"]], on="crop_id", how="left")
        sub["temp_suitability_fit"] = _vectorized_range_fit(sub["seas_tmean_prior"].to_numpy(), sub["temp_min"].to_numpy(), sub["temp_max"].to_numpy())
        # For whole_year, map to annual rain bounds directly
        sk_for_rain = np.where(sub["season_key"] == "whole_year", "kharif", sub["season_key"])
        r_low, r_high = compute_seasonal_rain_bounds_vectorized(sub["rain_min"], sub["rain_max"], pd.Series(sk_for_rain, index=sub.index), sub["duration_min"], sub["duration_max"])
        r_low = np.where(sub["season_key"] == "whole_year", sub["rain_min"].to_numpy(), r_low)
        r_high = np.where(sub["season_key"] == "whole_year", sub["rain_max"].to_numpy(), r_high)
        sub["rain_suitability_fit"] = _vectorized_range_fit(sub["seas_rain_prior"].to_numpy(), r_low, r_high)
        sub["duration_suitability_fit"] = [
            100.0 if s == "whole_year" else compute_duration_fit(s, d1, d2)
            for s, d1, d2 in zip(sub["season_key"], sub["duration_min"], sub["duration_max"])
        ]

        sub["is_unseen_district"] = [0 if (s, d) in train_districts else 1 for s, d in zip(sub["canon_state"], sub["canon_district"])]
        sub["split"] = "train" if yr <= 2018 else ("val" if yr <= 2020 else "holdout")
        sub["is_legacy_2014_15"] = int(yr in (2014, 2015))
        parts.append(sub)

    df_out = pd.concat(parts, ignore_index=True)

    # Fit train-only crop log scaling stats (strictly split == 'train' <= 2018)
    tr_stats = df_out[df_out["split"] == "train"].groupby("crop_id")["log_physical_yield"].agg(
        train_crop_mean_log="mean",
        train_crop_std_log=lambda s: float(s.std(ddof=1)) if len(s) > 1 and float(s.std(ddof=1)) > 1e-6 else 0.5,
    ).reset_index()
    df_out = df_out.merge(tr_stats, on="crop_id", how="left")
    df_out["train_crop_std_log"] = df_out["train_crop_std_log"].fillna(0.5)
    df_out["train_norm_z"] = (df_out["log_physical_yield"] - df_out["train_crop_mean_log"]) / df_out["train_crop_std_log"]

    df_out.to_parquet(ROOT / "PHYSICAL_YIELD_TRAINING_DATASET_V2.parquet", index=False)

    # Feature Registry
    reg = [{"feature_name": c, "dtype": str(df_out[c].dtype), "missing_pct": round(float(df_out[c].isna().mean() * 100), 2)} for c in df_out.columns]
    pd.DataFrame(reg).to_csv(ROOT / "PHYSICAL_YIELD_FEATURE_REGISTRY_V2.csv", index=False)

    # 74-Crop Support Matrix
    sup_rows = []
    for _, cr in dim_crops.iterrows():
        cid = cr["crop_id"]
        sub_c = df_out[df_out["crop_id"] == cid]
        n_tr = int((sub_c["split"] == "train").sum())
        n_val = int((sub_c["split"] == "val").sum())
        n_ho = int((sub_c["split"] == "holdout").sum())
        sup_rows.append({
            "crop_id": cid,
            "canonical_crop_name": cr["canonical_crop_name"],
            "production_unit": cr["production_unit"],
            "train_rows": n_tr,
            "val_rows": n_val,
            "holdout_rows": n_ho,
            "total_rows": len(sub_c),
            "support_tier": "Unsupported" if len(sub_c) == 0 else ("High (>=500)" if len(sub_c) >= 500 else ("Medium (100-499)" if len(sub_c) >= 100 else "Low (<100)")),
        })
    pd.DataFrame(sup_rows).to_csv(ROOT / "PHYSICAL_YIELD_CROP_SUPPORT_MATRIX.csv", index=False)

    stats = {
        "rows_total": len(df_out),
        "splits": df_out["split"].value_counts().to_dict(),
        "crops_supported": int(df_out["crop_id"].nunique()),
        "unsupported_crops": ["peasvegetable", "pumpkin"],
        "units": df_out.groupby("yield_unit")["crop_id"].nunique().to_dict(),
        "missing_production_excluded": missing_prod_cnt,
        "genuine_zero_yield_included": int((df_out["production_original"] == 0).sum()),
        "unseen_district_rows_val": int(df_out[(df_out["split"] == "val") & (df_out["is_unseen_district"] == 1)].shape[0]),
        "unseen_district_rows_holdout": int(df_out[(df_out["split"] == "holdout") & (df_out["is_unseen_district"] == 1)].shape[0]),
    }
    (PY_MODELS / "target_audit_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("Physical Yield V2 Dataset:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
