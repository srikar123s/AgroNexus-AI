"""
Phase 3A Checkpoint 2: Build Leakage-Safe V2 Suitability & Cold-Start Training Datasets.
Uses data/processed_v2/ (production 1997-2022, climate 2000-2025, irrigation 2016-2025, FAO-56).
Does NOT modify data/processed/ or Phase 1 models.

Outputs:
  - SUITABILITY_TRAINING_DATASET_V2.parquet
  - COLDSTART_TRAINING_DATASET_V2.parquet
  - SUITABILITY_FEATURE_REGISTRY_V2.csv
"""
from __future__ import annotations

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
MAIN_SEASONS = ("kharif", "rabi", "summer")
SEASON_MAP = {
    "kharif": "kharif",
    "autumn": "kharif",
    "rabi": "rabi",
    "winter": "rabi",
    "summer": "summer",
}

HIST_COLS = [
    "hist_years_count",
    "hist_years_since_last",
    "hist_recency_sum",
    "hist_freq_ratio",
    "hist_mean_area_log",
    "hist_area_share",
    "hist_med_rel_yield",
    "hist_reporting_years",
]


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
    prod = pd.read_parquet(V2 / "production" / "crop_production_unified.parquet")
    clim = pd.read_parquet(V2 / "climate" / "district_climate_unified_2000_2025.parquet")
    irr_s = pd.read_parquet(V2 / "water" / "irrigation_source_district.parquet")
    fao = pd.read_parquet(V2 / "water" / "crop_water_requirements.parquet")
    cat = load_catalog_frame()

    # Map production seasons (keep Kharif/Autumn->kharif, Rabi/Winter->rabi, Summer->summer; exclude Whole Year from seasonal classification)
    prod = prod[prod["season_key"].isin(SEASON_MAP)].copy()
    prod["season_std"] = prod["season_key"].map(SEASON_MAP)
    prod = prod.rename(columns={"agricultural_year_start": "Crop_Year"})

    # Resolve canonical state/district aliases using Phase 1 resolve_district_scope
    pairs_p = prod[["state_name", "district_name"]].drop_duplicates()
    pmap = {}
    for row in pairs_p.itertuples(index=False):
        sc = resolve_district_scope(row.state_name, row.district_name)
        cd = sorted(sc["district_candidates"])[0] if sc["match_status"] == "alias_matched" else sc["district_key"]
        pmap[(row.state_name, row.district_name)] = (sc["state_key"], cd)
    prod["canon_state"] = [pmap[(s, d)][0] for s, d in zip(prod["state_name"], prod["district_name"])]
    prod["canon_district"] = [pmap[(s, d)][1] for s, d in zip(prod["state_name"], prod["district_name"])]

    # Aggregate multiple sub-seasons (e.g., Autumn+Kharif) into unique (canon_state, canon_district, season_std, Crop_Year, crop_id)
    prod_agg = prod.groupby(["canon_state", "canon_district", "season_std", "Crop_Year", "crop_id"], as_index=False).agg(
        area_ha=("area_ha", "sum"),
        yield_per_ha=("yield_per_ha", "median"),
    )
    prod_agg = prod_agg.rename(columns={"season_std": "season_key"})

    # Canonicalize climate districts
    pairs_c = clim[["state_key", "district_key"]].drop_duplicates()
    cmap = {}
    for row in pairs_c.itertuples(index=False):
        sc = resolve_district_scope(str(row.state_key), str(row.district_key))
        cd = sorted(sc["district_candidates"])[0] if sc["match_status"] == "alias_matched" else sc["district_key"]
        cmap[(row.state_key, row.district_key)] = (sc["state_key"], cd)
    clim["canon_state"] = [cmap[(s, d)][0] for s, d in zip(clim["state_key"], clim["district_key"])]
    clim["canon_district"] = [cmap[(s, d)][1] for s, d in zip(clim["state_key"], clim["district_key"])]
    clim = clim[clim["valid_day_fraction"].fillna(0.0) >= 0.75].sort_values("year").drop_duplicates(["canon_state", "canon_district", "year"], keep="last")

    # Canonicalize regional irrigation (strictly <= year - 2)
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

    # Active 72 crops with physical production history (exclude peasvegetable & pumpkin from fabricated positives)
    active_crops = sorted(prod_agg["crop_id"].unique())
    cat_sub = cat[cat["crop_id"].isin(active_crops)].copy()
    cat_sub = cat_sub.merge(fao[["crop_id", "kc_mid"]].assign(fao56_has_params=1), on="crop_id", how="left")
    cat_sub["fao56_has_params"] = cat_sub["fao56_has_params"].fillna(0).astype(int)
    cat_sub["crop_ph_mid"] = (cat_sub["ph_min"] + cat_sub["ph_max"]) / 2.0
    cat_sub["crop_duration_mid"] = (cat_sub["duration_min"] + cat_sub["duration_max"]) / 2.0

    # Target years 2007..2022 (gives >=7 yrs climate warmup from 2000, >=10 yrs prod warmup from 1997)
    target_years = list(range(2007, 2023))

    # Pre-index positive lookup
    pos_set = set(zip(prod_agg["canon_state"], prod_agg["canon_district"], prod_agg["season_key"], prod_agg["Crop_Year"], prod_agg["crop_id"]))
    train_districts = set(zip(prod_agg[prod_agg["Crop_Year"] <= 2018]["canon_state"], prod_agg[prod_agg["Crop_Year"] <= 2018]["canon_district"]))

    # District-season total area per year (for area share)
    dist_yr_area = prod_agg.groupby(["canon_state", "canon_district", "season_key", "Crop_Year"], as_index=False)["area_ha"].sum().rename(columns={"area_ha": "dist_seas_area"})
    prod_agg = prod_agg.merge(dist_yr_area, on=["canon_state", "canon_district", "season_key", "Crop_Year"], how="left")
    prod_agg["area_share"] = np.where(prod_agg["dist_seas_area"] > 0, prod_agg["area_ha"] / prod_agg["dist_seas_area"], 0.0)

    # Precompute active reporting queries per year
    active_queries = prod_agg[prod_agg["Crop_Year"].isin(target_years)][["canon_state", "canon_district", "season_key", "Crop_Year"]].drop_duplicates()
    print(f"Active (district, season, year) queries across 2007-2022: {len(active_queries):,}")

    # Build year-by-year strictly < t features
    all_parts = []
    for yr in target_years:
        q_yr = active_queries[active_queries["Crop_Year"] == yr].copy()
        if q_yr.empty:
            continue

        # 1. Trailing climate strictly < yr (10-yr window [yr-10, yr-1])
        c_prior = clim[(clim["year"] < yr) & (clim["year"] >= yr - 10)]
        c_agg = c_prior.groupby(["canon_state", "canon_district"], as_index=False).agg(
            clim_years_prior=("year", "count"),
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
        c_prev = clim[clim["year"] == yr - 1][["canon_state", "canon_district", "annual_tmean_c", "annual_rainfall_mm"]].rename(
            columns={"annual_tmean_c": "prev_yr_tmean_c", "annual_rainfall_mm": "prev_yr_rain_mm"}
        )
        c_feat = c_agg.merge(c_prev, on=["canon_state", "canon_district"], how="left")

        q_yr = q_yr.merge(c_feat, on=["canon_state", "canon_district"], how="inner")
        if q_yr.empty:
            continue

        # Map seasonal climate prior
        sk = q_yr["season_key"]
        q_yr["seas_tmean_prior"] = np.where(sk == "kharif", q_yr["kharif_tmean_10yr"], np.where(sk == "rabi", q_yr["rabi_tmean_10yr"], q_yr["summer_tmean_10yr"]))
        q_yr["seas_rain_prior"] = np.where(sk == "kharif", q_yr["kharif_rain_10yr"], np.where(sk == "rabi", q_yr["rabi_rain_10yr"], q_yr["summer_rain_10yr"]))
        q_yr["seas_rain_cov_prior"] = np.where(sk == "kharif", q_yr["kharif_rain_cov_prior"], np.where(sk == "rabi", q_yr["rabi_rain_cov_prior"], q_yr["summer_rain_cov_prior"]))

        # 2. Regional irrigation strictly available at or before yr (irr_avail_year <= yr)
        i_prior = irr_s[irr_s["irr_avail_year"] <= yr].sort_values("irr_avail_year").drop_duplicates(["canon_state", "canon_district"], keep="last")
        i_feat = i_prior[["canon_state", "canon_district", "net_irrigated_area_ha", "gross_irrigated_area_ha", "tubewell_share", "canal_share"]].rename(
            columns={
                "net_irrigated_area_ha": "reg_net_irrigated_ha_prior",
                "gross_irrigated_area_ha": "reg_gross_irrigated_ha_prior",
                "tubewell_share": "reg_tubewell_share_prior",
                "canal_share": "reg_canal_share_prior",
            }
        )
        q_yr = q_yr.merge(i_feat, on=["canon_state", "canon_district"], how="left")
        q_yr["has_regional_irrigation_prior"] = q_yr["reg_net_irrigated_ha_prior"].notna().astype(int)

        # 3. Historical cultivation features strictly < yr
        p_prior = prod_agg[prod_agg["Crop_Year"] < yr]
        # Reporting years per district-season
        rep_cnt = p_prior.groupby(["canon_state", "canon_district", "season_key"], as_index=False)["Crop_Year"].nunique().rename(columns={"Crop_Year": "hist_reporting_years"})
        q_yr = q_yr.merge(rep_cnt, on=["canon_state", "canon_district", "season_key"], how="left")
        q_yr["hist_reporting_years"] = q_yr["hist_reporting_years"].fillna(0).astype(int)

        p_prior = p_prior.copy()
        p_prior["recency_w"] = 0.85 ** (yr - p_prior["Crop_Year"])
        # Relative yield percentile within (state, crop, season) prior to yr
        p_prior["rel_yield_pct"] = p_prior.groupby(["canon_state", "crop_id", "season_key"])["yield_per_ha"].rank(pct=True)

        h_agg = p_prior.groupby(["canon_state", "canon_district", "season_key", "crop_id"], as_index=False).agg(
            hist_years_count=("Crop_Year", "nunique"),
            last_yr=("Crop_Year", "max"),
            hist_recency_sum=("recency_w", "sum"),
            hist_mean_area_log=("area_ha", lambda s: float(np.log1p(s).mean())),
            hist_area_share=("area_share", "mean"),
            hist_med_rel_yield=("rel_yield_pct", "median"),
        )
        h_agg["hist_years_since_last"] = yr - h_agg["last_yr"]

        # State-season & national-season prevalence strictly < yr
        st_tot = p_prior.groupby(["canon_state", "season_key"], as_index=False).agg(st_ds=("Crop_Year", "size"))
        st_crop = p_prior.groupby(["canon_state", "season_key", "crop_id"], as_index=False).agg(st_c=("Crop_Year", "size"))
        st_prev = st_crop.merge(st_tot, on=["canon_state", "season_key"])
        st_prev["state_season_prevalence"] = st_prev["st_c"] / st_prev["st_ds"]

        nat_tot = p_prior.groupby("season_key", as_index=False).agg(nat_ds=("Crop_Year", "size"))
        nat_crop = p_prior.groupby(["season_key", "crop_id"], as_index=False).agg(nat_c=("Crop_Year", "size"))
        nat_prev = nat_crop.merge(nat_tot, on="season_key")
        nat_prev["national_season_prevalence"] = nat_prev["nat_c"] / nat_prev["nat_ds"]

        # Cross-join active queries x 72 active crops
        cand = q_yr.merge(cat_sub, how="cross")
        cand = cand.merge(h_agg.drop(columns=["last_yr"]), on=["canon_state", "canon_district", "season_key", "crop_id"], how="left")
        cand["hist_years_count"] = cand["hist_years_count"].fillna(0).astype(int)
        cand["hist_years_since_last"] = cand["hist_years_since_last"].fillna(99.0)
        cand["hist_recency_sum"] = cand["hist_recency_sum"].fillna(0.0)
        cand["hist_freq_ratio"] = np.where(cand["hist_reporting_years"] > 0, cand["hist_years_count"] / cand["hist_reporting_years"], 0.0)
        cand["hist_mean_area_log"] = cand["hist_mean_area_log"].fillna(0.0)
        cand["hist_area_share"] = cand["hist_area_share"].fillna(0.0)

        cand = cand.merge(st_prev[["canon_state", "season_key", "crop_id", "state_season_prevalence"]], on=["canon_state", "season_key", "crop_id"], how="left")
        cand = cand.merge(nat_prev[["season_key", "crop_id", "national_season_prevalence"]], on=["season_key", "crop_id"], how="left")
        cand["state_season_prevalence"] = cand["state_season_prevalence"].fillna(0.0)
        cand["national_season_prevalence"] = cand["national_season_prevalence"].fillna(0.0)

        # Agronomic compatibility
        cand["temp_suitability_fit"] = _vectorized_range_fit(cand["seas_tmean_prior"].to_numpy(), cand["temp_min"].to_numpy(), cand["temp_max"].to_numpy())
        r_low, r_high = compute_seasonal_rain_bounds_vectorized(
            cand["rain_min"], cand["rain_max"],
            cand["season_key"], cand["duration_min"], cand["duration_max"],
        )
        cand["rain_suitability_fit"] = _vectorized_range_fit(cand["seas_rain_prior"].to_numpy(), r_low, r_high)
        cand["temp_center_dev_c"] = np.abs(cand["seas_tmean_prior"] - (cand["temp_min"] + cand["temp_max"]) / 2.0)
        cand["rain_center_dev_mm"] = np.abs(cand["seas_rain_prior"] - (r_low + r_high) / 2.0)
        cand["duration_suitability_fit"] = [
            compute_duration_fit(s, d1, d2)
            for s, d1, d2 in zip(cand["season_key"], cand["duration_min"], cand["duration_max"])
        ]

        cand["is_kharif"] = (cand["season_key"] == "kharif").astype(int)
        cand["is_rabi"] = (cand["season_key"] == "rabi").astype(int)
        cand["is_summer"] = (cand["season_key"] == "summer").astype(int)

        cand["label"] = [
            1 if (s, d, sk_i, yr, cid) in pos_set else 0
            for s, d, sk_i, cid in zip(cand["canon_state"], cand["canon_district"], cand["season_key"], cand["crop_id"])
        ]
        cand["is_unseen_district"] = [
            0 if (s, d) in train_districts else 1
            for s, d in zip(cand["canon_state"], cand["canon_district"])
        ]
        cand["split"] = "train" if yr <= 2018 else ("val" if yr <= 2020 else "holdout")
        cand["is_legacy_2014_15"] = int(yr in (2014, 2015))
        all_parts.append(cand)
        print(f"  Year {yr}: rows={len(cand):,}, positives={int(cand['label'].sum()):,}, unseen_dist_rows={int(cand['is_unseen_district'].sum()):,}", flush=True)

    full_df = pd.concat(all_parts, ignore_index=True)
    full_df.to_parquet(ROOT / "SUITABILITY_TRAINING_DATASET_V2.parquet", index=False)

    cs_df = full_df.drop(columns=HIST_COLS)
    cs_df.to_parquet(ROOT / "COLDSTART_TRAINING_DATASET_V2.parquet", index=False)

    print(f"\nSaved SUITABILITY_TRAINING_DATASET_V2.parquet: {full_df.shape}, splits={full_df['split'].value_counts().to_dict()}")
    print(f"Saved COLDSTART_TRAINING_DATASET_V2.parquet: {cs_df.shape}")

    # Feature Registry V2
    reg_rows = []
    for col in full_df.columns:
        if col in ("canon_state", "canon_district", "season_key", "Crop_Year", "crop_id", "crop_name", "label", "split", "is_unseen_district", "is_legacy_2014_15"):
            grp = "Identifier/Target/Split"
        elif col in HIST_COLS:
            grp = "A_Historical_Cultivation"
        elif col in ("state_season_prevalence", "national_season_prevalence"):
            grp = "B_State_National_Patterns"
        elif "rain" in col or "tmean" in col or "days" in col or "nights" in col or "clim_" in col or "prev_yr" in col:
            grp = "C_Climate_Prior"
        elif "suitability" in col or "center_dev" in col or col in ("temp_min","temp_max","rain_min","rain_max","ph_min","ph_max","duration_min","duration_max","crop_ph_mid","crop_duration_mid","kc_mid","fao56_has_params"):
            grp = "D_Agronomic_FAO56"
        elif "reg_" in col or "irrigation" in col:
            grp = "E_Regional_Irrigation"
        else:
            grp = "F_Season_Context"
        reg_rows.append({
            "feature_name": col,
            "feature_group": grp,
            "dtype": str(full_df[col].dtype),
            "in_full_model": col not in ("canon_state","canon_district","Crop_Year","crop_name","label","split","is_unseen_district","is_legacy_2014_15"),
            "in_coldstart_model": col not in HIST_COLS and col not in ("canon_state","canon_district","Crop_Year","crop_name","label","split","is_unseen_district","is_legacy_2014_15"),
            "leakage_cutoff": "< Crop_Year (<= Crop_Year - 2 for DES LUS irrigation)",
        })
    pd.DataFrame(reg_rows).to_csv(ROOT / "SUITABILITY_FEATURE_REGISTRY_V2.csv", index=False)


if __name__ == "__main__":
    main()
