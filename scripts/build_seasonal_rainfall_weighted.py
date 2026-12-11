"""
Extract genuine daily -> seasonal district rainfall (2000-2024)
from raw IMD 0.25-deg NetCDF files (data/rainfall/RF25_ind*.nc).

Reconciled Crop-Calendar Definitions (IMD + DES + AgroNexus):
  - Kharif (Monsoon): Jun 1 - Sep 30 of year t (122 days)
  - Rabi (Cross-Year): Oct 1 of year (t - 1) - Mar 31 of year t (182/183 days; no future leakage)
  - Summer / Zaid (Pre-Monsoon): Mar 1 - May 31 of year t (92 days)
  - Post-Monsoon (Autumn): Oct 1 - Dec 31 of year t (92 days)
  - Annual: Jan 1 - Dec 31 of year t (365/366 days)
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import netcdf_file

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAINFALL_DIR = DATA_DIR / "rainfall"
PROCESSED_DIR = DATA_DIR / "processed"
BACKUP_CLIMATE_PATH = PROCESSED_DIR / "_backup_pre_phase1" / "district_climate_features_weighted_2000_2024.parquet"
WEIGHTED_CLIMATE_PATH = PROCESSED_DIR / "district_climate_features_weighted_2000_2024.parquet"
SEASONAL_PARQUET_OUT = PROCESSED_DIR / "district_seasonal_rainfall_weighted_2000_2024.parquet"


def _read_nc_year(year: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[date]]:
    nc_path = RAINFALL_DIR / f"RF25_ind{year}_rfp25.nc"
    with netcdf_file(str(nc_path), "r", mmap=False) as f:
        lons = np.array(f.variables["LONGITUDE"][:], dtype=float)
        lats = np.array(f.variables["LATITUDE"][:], dtype=float)
        time_vals = np.array(f.variables["TIME"][:], dtype=float)
        rain = np.array(f.variables["RAINFALL"][:], dtype=np.float32)

    origin = date(1900, 12, 31)
    dates = [origin + timedelta(days=int(round(tv))) for tv in time_vals]
    rain[(rain < 0) | (~np.isfinite(rain))] = np.nan
    return lons, lats, rain, dates


def _build_district_cell_map(
    districts_df: pd.DataFrame, lons: np.ndarray, lats: np.ndarray, land_mask: np.ndarray
) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """
    Map each of the 733 districts to 0.25-deg IMD land grid cells inside the +-0.5-deg
    box around (grid_latitude, grid_longitude) with inverse-distance weights (fallback: nearest land cell).
    """
    lon_grid, lat_grid = np.meshgrid(lons, lats)  # (129, 135)
    land_flat = land_mask.ravel()
    lat_flat = lat_grid.ravel()
    lon_flat = lon_grid.ravel()
    land_idx = np.where(land_flat)[0]

    mappings: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for row in districts_df.itertuples(index=False):
        glat = float(row.grid_latitude)
        glon = float(row.grid_longitude)
        in_box = (
            land_flat
            & (np.abs(lat_flat - glat) <= 0.5)
            & (np.abs(lon_flat - glon) <= 0.5)
        )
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
    base_clim = pd.read_parquet(BACKUP_CLIMATE_PATH if BACKUP_CLIMATE_PATH.is_file() else WEIGHTED_CLIMATE_PATH)
    districts_df = (
        base_clim[["state_key", "district_key", "grid_latitude", "grid_longitude"]]
        .drop_duplicates(subset=["state_key", "district_key"])
        .reset_index(drop=True)
    )

    lons0, lats0, rain0, _ = _read_nc_year(2000)
    land_mask = np.isfinite(rain0).mean(axis=0) > 0.5
    mappings = _build_district_cell_map(districts_df, lons0, lats0, land_mask)
    print(f"Mapped {len(mappings)} districts across {len(lats0)}x{len(lons0)} IMD rainfall grid.")

    prev_oct_dec_rain: np.ndarray | None = None
    prev_oct_dec_days: int = 0

    rows = []
    for yr in range(2000, 2025):
        _, _, rain, dates = _read_nc_year(yr)
        n_days, ny, nx = rain.shape
        rain_flat = rain.reshape(n_days, ny * nx)

        months = np.array([d.month for d in dates])
        m_kharif = (months >= 6) & (months <= 9)
        m_summer = (months >= 3) & (months <= 5)
        m_post = (months >= 10) & (months <= 12)
        m_jan_mar = (months >= 1) & (months <= 3)

        def _agg(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
            sub = rain_flat[mask]
            exp_days = int(mask.sum())
            val_cnt = np.isfinite(sub).sum(axis=0).astype(float)
            total = np.nansum(sub, axis=0)
            total[val_cnt == 0] = np.nan
            return total, val_cnt / max(exp_days, 1), exp_days

        ann_sum, ann_cov, _ = _agg(np.ones(n_days, dtype=bool))
        kha_sum, kha_cov, _ = _agg(m_kharif)
        sum_sum, sum_cov, _ = _agg(m_summer)
        post_sum, post_cov, _ = _agg(m_post)

        # Cross-year Rabi: Oct 1 (yr - 1) through Mar 31 (yr)
        jm_sum, jm_cov, jm_days = _agg(m_jan_mar)
        if prev_oct_dec_rain is not None:
            od_sum = np.nansum(prev_oct_dec_rain, axis=0)
            od_cnt = np.isfinite(prev_oct_dec_rain).sum(axis=0).astype(float)
            od_sum[od_cnt == 0] = np.nan
            rabi_sum = np.where(np.isfinite(od_sum) & np.isfinite(jm_sum), od_sum + jm_sum, np.nan)
            rabi_exp = prev_oct_dec_days + jm_days
            rabi_cov = (od_cnt + (jm_cov * jm_days)) / max(rabi_exp, 1)
        else:
            rabi_sum = np.full(ny * nx, np.nan, dtype=float)
            rabi_cov = np.full(ny * nx, jm_days / 183.0, dtype=float)

        prev_oct_dec_rain = rain_flat[m_post].copy()
        prev_oct_dec_days = int(m_post.sum())

        def _w_mean(vals: np.ndarray, covs: np.ndarray, c_idx: np.ndarray, w: np.ndarray) -> tuple[float | None, float]:
            v = vals[c_idx]
            c = covs[c_idx]
            ok = np.isfinite(v) & (c >= 0.75)
            cov_w = float(np.sum(c * w))
            if not ok.any():
                return None, round(cov_w, 4)
            w_ok = w[ok] / w[ok].sum()
            return round(float(np.sum(v[ok] * w_ok)), 3), round(cov_w, 4)

        for s_key, d_key, c_idx, w in mappings:
            ann_m, ann_c = _w_mean(ann_sum, ann_cov, c_idx, w)
            kha_m, kha_c = _w_mean(kha_sum, kha_cov, c_idx, w)
            rab_m, rab_c = _w_mean(rabi_sum, rabi_cov, c_idx, w)
            sum_m, sum_c = _w_mean(sum_sum, sum_cov, c_idx, w)
            pst_m, pst_c = _w_mean(post_sum, post_cov, c_idx, w)
            rows.append({
                "state_key": s_key,
                "district_key": d_key,
                "year": yr,
                "annual_rainfall_recomputed_mm": ann_m,
                "kharif_rainfall_mm_spatial_mean": kha_m,
                "kharif_rain_coverage": kha_c,
                "rabi_rainfall_mm_spatial_mean": rab_m,
                "rabi_rain_coverage": rab_c,
                "summer_rainfall_mm_spatial_mean": sum_m,
                "summer_rain_coverage": sum_c,
                "post_monsoon_rainfall_mm_spatial_mean": pst_m,
                "post_monsoon_rain_coverage": pst_c,
                "seasonal_rain_cells_used": int(len(c_idx)),
            })

    seas_df = pd.DataFrame(rows)
    seas_df.to_parquet(SEASONAL_PARQUET_OUT, index=False)
    print(f"Saved {SEASONAL_PARQUET_OUT} ({len(seas_df)} rows)")

    drop_existing = [c for c in seas_df.columns if c not in ("state_key", "district_key", "year") and c in base_clim.columns]
    clim_clean = base_clim.drop(columns=drop_existing) if drop_existing else base_clim
    merged = clim_clean.merge(seas_df, on=["state_key", "district_key", "year"], how="left")
    merged.to_parquet(WEIGHTED_CLIMATE_PATH, index=False)
    print(f"Updated {WEIGHTED_CLIMATE_PATH}: shape={merged.shape}")

    chk = merged.dropna(subset=[
        "annual_rainfall_mm_spatial_mean", "annual_rainfall_recomputed_mm",
        "monsoon_rainfall_mm_spatial_mean", "kharif_rainfall_mm_spatial_mean",
    ])
    ann_corr = chk["annual_rainfall_mm_spatial_mean"].corr(chk["annual_rainfall_recomputed_mm"])
    mon_corr = chk["monsoon_rainfall_mm_spatial_mean"].corr(chk["kharif_rainfall_mm_spatial_mean"])
    print(f"Matched rows: {len(chk)} | Correlation annual={ann_corr:.6f}, monsoon/kharif={mon_corr:.6f}")
    print("Rabi valid rows (2001-2024):", int(merged["rabi_rainfall_mm_spatial_mean"].notna().sum()))
    print("Summer valid rows (2000-2024):", int(merged["summer_rainfall_mm_spatial_mean"].notna().sum()))


if __name__ == "__main__":
    main()
