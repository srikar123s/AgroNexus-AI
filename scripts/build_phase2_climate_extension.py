"""
Phase 2D Task 2: Isolated District-Level Seasonal Climate Extension (2025)
Reuses Phase 1 spatial overlap weights and cross-year Rabi convention (Oct-Dec 2024 + Jan-Mar 2025).
Does NOT modify production climate files in data/processed/.

Outputs:
  - data/staging_phase2/climate/district_climate_extension_2025.parquet
  - data/staging_phase2/climate/climate_extension_summary.json
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import netcdf_file

ROOT = Path(__file__).resolve().parents[1]
RAW_CLIM = ROOT / "data" / "raw" / "phase2" / "climate"
OLD_RAIN = ROOT / "data" / "rainfall"
OLD_TMIN = ROOT / "data" / "min_temp"
OLD_TMAX = ROOT / "data" / "max_temp"
BASE_CLIM_PATH = ROOT / "data" / "processed" / "district_climate_features_weighted_2000_2024.parquet"
OUT_DIR = ROOT / "data" / "staging_phase2" / "climate"
OUT_PARQUET = OUT_DIR / "district_climate_extension_2025.parquet"
OUT_SUMMARY = OUT_DIR / "climate_extension_summary.json"


def read_rain_nc(nc_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[date]]:
    with netcdf_file(str(nc_path), "r", mmap=False) as f:
        lons = np.array(f.variables["LONGITUDE"][:], dtype=float)
        lats = np.array(f.variables["LATITUDE"][:], dtype=float)
        tvals = np.array(f.variables["TIME"][:], dtype=float)
        rain = np.array(f.variables["RAINFALL"][:], dtype=np.float32)
    origin = date(1900, 12, 31)
    dates = [origin + timedelta(days=int(round(tv))) for tv in tvals]
    rain[(rain < 0) | (~np.isfinite(rain))] = np.nan
    return lons, lats, rain, dates


def read_temp_grd(grd_path: Path, year: int) -> tuple[np.ndarray, list[date]]:
    is_leap = (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))
    n_days = 366 if is_leap else 365
    arr = np.fromfile(str(grd_path), dtype=np.float32)
    arr = arr.reshape(n_days, 31, 31).copy()
    arr[(arr >= 90.0) | (~np.isfinite(arr))] = np.nan
    dates = [date(year, 1, 1) + timedelta(days=i) for i in range(n_days)]
    return arr, dates


def build_cell_map(districts_df: pd.DataFrame, lons: np.ndarray, lats: np.ndarray, land_mask: np.ndarray, box_deg: float) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    land_flat = land_mask.ravel()
    lat_flat = lat_grid.ravel()
    lon_flat = lon_grid.ravel()
    land_idx = np.where(land_flat)[0]
    mappings = []
    for row in districts_df.itertuples(index=False):
        glat, glon = float(row.grid_latitude), float(row.grid_longitude)
        in_box = land_flat & (np.abs(lat_flat - glat) <= box_deg) & (np.abs(lon_flat - glon) <= box_deg)
        c_idx = np.where(in_box)[0]
        if len(c_idx) == 0:
            d2 = (lat_flat[land_idx] - glat) ** 2 + (lon_flat[land_idx] - glon) ** 2
            c_idx = np.array([land_idx[int(np.argmin(d2))]])
            w = np.array([1.0], dtype=float)
        else:
            d = np.sqrt((lat_flat[c_idx] - glat) ** 2 + (lon_flat[c_idx] - glon) ** 2)
            w = 1.0 / np.maximum(d, 0.125)
            w = w / w.sum()
        mappings.append((str(row.state_key), str(row.district_key), c_idx, w))
    return mappings


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_clim = pd.read_parquet(BASE_CLIM_PATH)
    districts_df = base_clim[["state_key", "district_key", "grid_latitude", "grid_longitude"]].drop_duplicates(subset=["state_key", "district_key"]).reset_index(drop=True)

    # 2000-2024 baseline climatology per district
    clim_base = base_clim.groupby(["state_key", "district_key"], as_index=False).agg(
        hist_ann_rain_mean=("annual_rainfall_mm_spatial_mean", "mean"),
        hist_ann_rain_std=("annual_rainfall_mm_spatial_mean", "std"),
        hist_tmean=("mean_temp_c", "mean") if "mean_temp_c" in base_clim.columns else ("temp_mean_c", "mean") if "temp_mean_c" in base_clim.columns else ("annual_rainfall_mm_spatial_mean", "count"),
    )

    # Read 2024 (Oct-Dec for cross-year Rabi) and 2025
    lons_r, lats_r, r24, d24_r = read_rain_nc(OLD_RAIN / "RF25_ind2024_rfp25.nc")
    _, _, r25, d25_r = read_rain_nc(RAW_CLIM / "RF25_ind2025_rfp25.nc")

    tmin24, d24_t = read_temp_grd(OLD_TMIN / "Mintemp_MinT_2024.GRD", 2024)
    tmax24, _ = read_temp_grd(OLD_TMAX / "Maxtemp_MaxT_2024.GRD", 2024)
    tmin25, d25_t = read_temp_grd(RAW_CLIM / "Mintemp_MinT_2025.GRD", 2025)
    tmax25, _ = read_temp_grd(RAW_CLIM / "Maxtemp_MaxT_2025.GRD", 2025)

    lons_t = np.arange(67.5, 98.0, 1.0)
    lats_t = np.arange(7.5, 38.0, 1.0)

    rain_mask = np.isfinite(r25).mean(axis=0) > 0.5
    temp_mask = np.isfinite(tmin25).mean(axis=0) > 0.5

    r_map = build_cell_map(districts_df, lons_r, lats_r, rain_mask, 0.5)
    t_map = build_cell_map(districts_df, lons_t, lats_t, temp_mask, 1.0)

    # Flatten daily arrays
    r24_f = r24.reshape(r24.shape[0], -1)
    r25_f = r25.reshape(r25.shape[0], -1)
    tmin24_f = tmin24.reshape(tmin24.shape[0], -1)
    tmax24_f = tmax24.reshape(tmax24.shape[0], -1)
    tmin25_f = tmin25.reshape(tmin25.shape[0], -1)
    tmax25_f = tmax25.reshape(tmax25.shape[0], -1)

    m24_r = np.array([d.month for d in d24_r])
    m25_r = np.array([d.month for d in d25_r])
    m24_t = np.array([d.month for d in d24_t])
    m25_t = np.array([d.month for d in d25_t])

    # Season slices
    r_seasons = {
        "annual": r25_f,
        "kharif": r25_f[(m25_r >= 6) & (m25_r <= 9)],
        "rabi": np.vstack([r24_f[m24_r >= 10], r25_f[m25_r <= 3]]),
        "summer": r25_f[(m25_r >= 3) & (m25_r <= 5)],
        "post_monsoon": r25_f[m25_r >= 10],
    }
    t_seasons = {
        "annual": (tmin25_f, tmax25_f),
        "kharif": (tmin25_f[(m25_t >= 6) & (m25_t <= 9)], tmax25_f[(m25_t >= 6) & (m25_t <= 9)]),
        "rabi": (np.vstack([tmin24_f[m24_t >= 10], tmin25_f[m25_t <= 3]]), np.vstack([tmax24_f[m24_t >= 10], tmax25_f[m25_t <= 3]])),
        "summer": (tmin25_f[(m25_t >= 3) & (m25_t <= 5)], tmax25_f[(m25_t >= 3) & (m25_t <= 5)]),
    }

    t_lookup = {(s, d): (c, w) for s, d, c, w in t_map}
    base_lookup = clim_base.set_index(["state_key", "district_key"]).to_dict(orient="index")

    out_rows = []
    for s_key, d_key, rc, rw in r_map:
        tc, tw = t_lookup[(s_key, d_key)]
        rec = {"state_key": s_key, "district_key": d_key, "year": 2025}

        # Rainfall metrics per season
        for sname, arr in r_seasons.items():
            # Weighted daily series across district cells
            sub = arr[:, rc]
            valid_cell = np.isfinite(sub).mean(axis=0) >= 0.75
            if valid_cell.any():
                w_ok = rw[valid_cell] / rw[valid_cell].sum()
                daily_r = np.nansum(sub[:, valid_cell] * w_ok, axis=1)
                cov = float(np.isfinite(sub[:, valid_cell]).mean())
                rec[f"{sname}_rainfall_mm"] = round(float(np.sum(daily_r)), 3)
                rec[f"{sname}_rain_coverage"] = round(cov, 4)
                if sname == "annual":
                    rec["dry_days_lt_2_5mm"] = int((daily_r < 2.5).sum())
                    rec["heavy_rain_days_ge_64_5mm"] = int((daily_r >= 64.5).sum())
            else:
                rec[f"{sname}_rainfall_mm"] = None
                rec[f"{sname}_rain_coverage"] = 0.0
                if sname == "annual":
                    rec["dry_days_lt_2_5mm"] = None
                    rec["heavy_rain_days_ge_64_5mm"] = None

        # Temperature metrics per season
        for sname, (tmin_arr, tmax_arr) in t_seasons.items():
            smin = tmin_arr[:, tc]
            smax = tmax_arr[:, tc]
            ok = (np.isfinite(smin).mean(axis=0) >= 0.75) & (np.isfinite(smax).mean(axis=0) >= 0.75)
            if ok.any():
                w_ok = tw[ok] / tw[ok].sum()
                d_min = np.nansum(smin[:, ok] * w_ok, axis=1)
                d_max = np.nansum(smax[:, ok] * w_ok, axis=1)
                d_mean = 0.5 * (d_min + d_max)
                rec[f"{sname}_tmin_c"] = round(float(np.mean(d_min)), 3)
                rec[f"{sname}_tmax_c"] = round(float(np.mean(d_max)), 3)
                rec[f"{sname}_tmean_c"] = round(float(np.mean(d_mean)), 3)
                if sname == "annual":
                    rec["hot_days_ge_40c"] = int((d_max >= 40.0).sum())
                    rec["cold_nights_le_10c"] = int((d_min <= 10.0).sum())
            else:
                rec[f"{sname}_tmin_c"] = None
                rec[f"{sname}_tmax_c"] = None
                rec[f"{sname}_tmean_c"] = None
                if sname == "annual":
                    rec["hot_days_ge_40c"] = None
                    rec["cold_nights_le_10c"] = None

        # Rainfall anomaly vs 2000-2024 climatology
        b = base_lookup.get((s_key, d_key), {})
        h_mean = b.get("hist_ann_rain_mean")
        if h_mean and h_mean > 0 and rec["annual_rainfall_mm"] is not None:
            rec["annual_rain_anomaly_pct"] = round((rec["annual_rainfall_mm"] - h_mean) / h_mean * 100.0, 2)
        else:
            rec["annual_rain_anomaly_pct"] = None

        out_rows.append(rec)

    df_out = pd.DataFrame(out_rows)
    df_out.to_parquet(OUT_PARQUET, index=False)

    summary = {
        "year": 2025,
        "districts": len(df_out),
        "annual_rain_valid": int(df_out["annual_rainfall_mm"].notna().sum()),
        "rabi_rain_valid": int(df_out["rabi_rainfall_mm"].notna().sum()),
        "annual_temp_valid": int(df_out["annual_tmean_c"].notna().sum()),
        "median_annual_rain_mm": round(float(df_out["annual_rainfall_mm"].median()), 2),
        "median_kharif_rain_mm": round(float(df_out["kharif_rainfall_mm"].median()), 2),
        "median_rabi_rain_mm": round(float(df_out["rabi_rainfall_mm"].median()), 2),
        "median_annual_tmean_c": round(float(df_out["annual_tmean_c"].median()), 2),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PARQUET}: {df_out.shape}")
    print("Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
