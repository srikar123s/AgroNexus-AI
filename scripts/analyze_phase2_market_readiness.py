"""
Phase 2C: Build 74-Crop Market Price Coverage Matrix, Source Registry,
and Historical Price Forecasting Readiness Metrics.

Outputs:
  - MARKET_PRICE_COVERAGE_MATRIX.csv
  - MARKET_PRICE_SOURCE_REGISTRY.csv
  - data/staging_phase2/market_prices/forecasting_readiness_stats.json
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "data" / "staging_phase2" / "market_prices"
COST_STD = ROOT / "data" / "staging_phase2" / "cultivation_cost_standardized.csv"
COST_MAT = ROOT / "CULTIVATION_COST_COVERAGE_MATRIX.csv"
MAP_CSV = ROOT / "MARKET_COMMODITY_MAPPING.csv"
SUIT_PARQUET = ROOT / "data" / "processed" / "ml_suitability_dataset.parquet"

OUT_MATRIX = ROOT / "MARKET_PRICE_COVERAGE_MATRIX.csv"
OUT_REGISTRY = ROOT / "MARKET_PRICE_SOURCE_REGISTRY.csv"
OUT_READINESS = STAGE_DIR / "forecasting_readiness_stats.json"


def main() -> None:
    ms = pd.read_parquet(SUIT_PARQUET, columns=["crop_id", "crop_name"]).drop_duplicates().sort_values("crop_id")
    cost_df = pd.read_csv(COST_STD, usecols=["crop_id", "state_key"]).dropna().drop_duplicates()
    cost_states_by_crop = cost_df.groupby("crop_id")["state_key"].apply(set).to_dict()

    cmap = pd.read_csv(MAP_CSV)
    active_map = cmap[~cmap["Mapping Status"].isin(["Processed product mismatch", "Unsupported"])]
    compat_by_crop = active_map.groupby("Crop ID")["Production Unit Compatibility"].first().to_dict()
    status_by_crop = active_map.groupby("Crop ID")["Mapping Status"].first().to_dict()

    # Aggregate crop-level stats across all 11 clean Parquet years
    crop_stats: dict[str, dict] = {}
    all_states, all_districts, all_markets = set(), set(), set()

    # Also collect monthly median prices for forecasting readiness
    monthly_parts = []

    for yr in range(2016, 2027):
        p = STAGE_DIR / f"year={yr}" / "data.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(
            p,
            columns=[
                "crop_id", "state_key", "district_key", "market_id",
                "observation_date", "original_price_unit", "modal_price_inr_per_quintal", "variety"
            ],
        )
        all_states.update(df["state_key"].unique())
        all_districts.update(df["district_key"].unique())
        all_markets.update(df["market_id"].unique())

        for cid, g in df.groupby("crop_id"):
            st = crop_stats.setdefault(cid, {
                "obs": 0,
                "min_dt": "9999-99-99",
                "max_dt": "0000-00-00",
                "states": set(),
                "districts": set(),
                "markets": set(),
                "units": set(),
            })
            st["obs"] += len(g)
            dmin = g["observation_date"].min()
            dmax = g["observation_date"].max()
            if dmin < st["min_dt"]:
                st["min_dt"] = dmin
            if dmax > st["max_dt"]:
                st["max_dt"] = dmax
            st["states"].update(g["state_key"].unique())
            st["districts"].update(g["district_key"].unique())
            st["markets"].update(g["market_id"].unique())
            st["units"].update(g["original_price_unit"].unique())

        # Monthly aggregation for crops with non-null INR/Quintal
        valid = df[df["modal_price_inr_per_quintal"].notna()].copy()
        valid["ym"] = valid["observation_date"].str.slice(0, 7)
        mg = valid.groupby(["crop_id", "ym"], as_index=False).agg(
            median_price=("modal_price_inr_per_quintal", "median"),
            obs=("modal_price_inr_per_quintal", "size"),
        )
        monthly_parts.append(mg)

    # Build 74-crop Market Price Coverage Matrix
    mat_rows = []
    ready_count = 0
    partial_count = 0
    for _, r in ms.iterrows():
        cid = r["crop_id"]
        cname = r["crop_name"]
        st = crop_stats.get(cid)
        cost_states = cost_states_by_crop.get(cid, set())
        has_cost = len(cost_states) > 0

        if st and st["obs"] > 0:
            overlap_states = sorted(cost_states & st["states"]) if has_cost else []
            m_status = status_by_crop.get(cid, "")
            compat = compat_by_crop.get(cid, "")
            if has_cost and len(overlap_states) > 0 and m_status == "Verified direct mapping":
                fin_ready = f"Ready ({len(overlap_states)} overlapping cost+price states)"
                ready_count += 1
            elif has_cost and len(overlap_states) > 0:
                fin_ready = f"Conditional ({len(overlap_states)} states; {m_status})"
                partial_count += 1
            elif has_cost:
                fin_ready = "No state overlap between cost & price"
            else:
                fin_ready = "Missing cultivation cost (Phase 2B)"

            lims = []
            if m_status != "Verified direct mapping":
                lims.append(m_status)
            if not has_cost:
                lims.append("No DES cultivation cost in Phase 2B")
            lims.append("Arrival quantity unavailable in HF/data.gov.in historical API")

            mat_rows.append({
                "Crop ID": cid,
                "Crop Name": cname,
                "Market Price Available": "Yes",
                "Historical Price Available": "Yes",
                "Earliest Date": st["min_dt"],
                "Latest Date": st["max_dt"],
                "Number of Observations": st["obs"],
                "States Covered": len(st["states"]),
                "Districts Covered": len(st["districts"]),
                "Markets Covered": len(st["markets"]),
                "Verified Price Unit": "; ".join(sorted(st["units"])),
                "Production Unit Compatibility": compat,
                "Cost Data Available": f"Yes ({len(cost_states)} states)" if has_cost else "No",
                "Financial Readiness": fin_ready,
                "Limitations": "; ".join(lims),
            })
        else:
            mat_rows.append({
                "Crop ID": cid,
                "Crop Name": cname,
                "Market Price Available": "No",
                "Historical Price Available": "No",
                "Earliest Date": "",
                "Latest Date": "",
                "Number of Observations": 0,
                "States Covered": 0,
                "Districts Covered": 0,
                "Markets Covered": 0,
                "Verified Price Unit": "",
                "Production Unit Compatibility": "N/A",
                "Cost Data Available": f"Yes ({len(cost_states)} states)" if has_cost else "No",
                "Financial Readiness": "Unavailable",
                "Limitations": "No AGMARKNET 2016-2026 observations",
            })

    mdf = pd.DataFrame(mat_rows)
    mdf.to_csv(OUT_MATRIX, index=False)
    print(f"Saved {OUT_MATRIX}: {(mdf['Market Price Available']=='Yes').sum()}/74 crops with market prices; {ready_count} Ready, {partial_count} Conditional")
    print(f"Overall unique geography: {len(all_states)} states, {len(all_districts)} districts, {len(all_markets)} markets")

    # Forecasting readiness stats (seasonality, volatility, trend)
    m_all = pd.concat(monthly_parts, ignore_index=True)
    m_all["year"] = m_all["ym"].str.slice(0, 4).astype(int)
    m_all["month"] = m_all["ym"].str.slice(5, 7).astype(int)

    readiness = {
        "overall": {
            "states": len(all_states),
            "districts": len(all_districts),
            "markets": len(all_markets),
            "crops_with_prices": int((mdf["Market Price Available"] == "Yes").sum()),
            "crops_cost_price_ready": ready_count,
            "crops_cost_price_conditional": partial_count,
        },
        "crops": {},
    }

    for cid, g in m_all.groupby("crop_id"):
        g = g.sort_values("ym")
        # Monthly seasonality index (ratio to annual mean) -> CV across 12 calendar months
        ann = g.groupby("year")["median_price"].transform("mean")
        g["rel"] = g["median_price"] / ann
        cal_m = g.groupby("month")["rel"].mean()
        seasonality_cv = float(cal_m.std() / cal_m.mean()) if len(cal_m) >= 6 else None
        peak_month = int(cal_m.idxmax()) if len(cal_m) > 0 else None
        trough_month = int(cal_m.idxmin()) if len(cal_m) > 0 else None

        # Long-term trend: 2016 vs 2025 median price
        p16 = g[g["year"] == 2016]["median_price"].median()
        p25 = g[g["year"] == 2025]["median_price"].median()
        pct_change = float((p25 - p16) / p16 * 100.0) if pd.notna(p16) and pd.notna(p25) and p16 > 0 else None

        # MoM volatility (std of log returns)
        rets = np.log(g["median_price"]).diff().dropna()
        mom_vol = float(rets.std() * 100.0) if len(rets) > 12 else None

        readiness["crops"][cid] = {
            "months_observed": int(g["ym"].nunique()),
            "median_2016": round(float(p16), 2) if pd.notna(p16) else None,
            "median_2025": round(float(p25), 2) if pd.notna(p25) else None,
            "trend_2016_to_2025_pct": round(pct_change, 2) if pct_change is not None else None,
            "seasonality_cv": round(seasonality_cv, 4) if seasonality_cv is not None else None,
            "peak_month": peak_month,
            "trough_month": trough_month,
            "mom_volatility_pct": round(mom_vol, 2) if mom_vol is not None else None,
        }

    OUT_READINESS.write_text(json.dumps(readiness, indent=2), encoding="utf-8")
    print(f"Saved {OUT_READINESS}")

    # Source Registry
    reg = [
        {
            "source_id": "HF_AGMARKNET_2016_2026",
            "source_name": "AGMARKNET Daily Mandi Prices 2016-2026 (HF Parquet Mirror of data.gov.in)",
            "publisher": "AGMARKNET / data.gov.in (GODL-India), packaged by Dhivakar Naidu Sunkari / Manas Khandelwal",
            "url": "https://huggingface.co/datasets/DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026",
            "date_coverage": "2016-01-01 to 2026-04-21",
            "auth_required": "No",
            "rate_limits_or_caps": "None (direct Parquet download)",
            "arrival_qty_available": "No",
            "price_unit": "INR/Quintal (Coconut mixed)",
            "status": "Acquired & Verified (44.53M raw -> 30.79M clean mapped rows)",
            "local_path": "data/raw/phase2/market_prices/hf_agmarknet_2016_2026/",
        },
        {
            "source_id": "DATAGOV_CURRENT_DAILY",
            "source_name": "data.gov.in Current Daily Price of Various Commodities (9ef84268-d588-465a-a308-a864a43d0070)",
            "publisher": "Directorate of Marketing & Inspection (DMI), MoA&FW",
            "url": "https://data.gov.in/resource/current-daily-price-various-commodities-various-markets-mandi",
            "date_coverage": "Current day only (11/12/2026; 16,437 total records)",
            "auth_required": "API Key (public sample key capped at 10 rows/request; personal key free via data.gov.in)",
            "rate_limits_or_caps": "10 rows max with public demo key",
            "arrival_qty_available": "No",
            "price_unit": "INR/Quintal",
            "status": "Sample Acquired (10 rows; full daily requires personal DATA_GOV_API_KEY)",
            "local_path": "data/raw/phase2/market_prices/datagovin_current_daily_2026_12_11.csv",
        },
        {
            "source_id": "DATAGOV_VARIETY_HIST",
            "source_name": "data.gov.in Variety-wise Daily Market Prices Data (35985678-0d79-46b4-9ed6-6f13308a1d24)",
            "publisher": "Directorate of Marketing & Inspection (DMI), MoA&FW",
            "url": "https://data.gov.in/resource/variety-wise-daily-market-prices-data-commodity",
            "date_coverage": "2001 to 2026 (83,645,159 total records)",
            "auth_required": "API Key (public sample key capped at 10 rows/request; filtered queries may time out)",
            "rate_limits_or_caps": "10 rows max with public demo key",
            "arrival_qty_available": "No",
            "price_unit": "INR/Quintal",
            "status": "Verified via API sample; bulk acquired via GODL Parquet mirror",
            "local_path": "",
        },
        {
            "source_id": "EXISTING_MANDI_HISTORY_50",
            "source_name": "Existing Repo Mandi History (data/raw/mandi_history_50/)",
            "publisher": "data.gov.in API (prior Phase 1 acquisition)",
            "url": "https://data.gov.in/",
            "date_coverage": "2001-2026 (incomplete: 29/30 files capped at <=20,000 rows; 20 crops had 0 rows)",
            "auth_required": "Previously acquired",
            "rate_limits_or_caps": "Capped at 20k rows/crop in prior script",
            "arrival_qty_available": "No",
            "price_unit": "INR/Quintal",
            "status": "Preserved untouched; superseded for 2016-2026 by complete Parquet archive",
            "local_path": "data/raw/mandi_history_50/",
        },
        {
            "source_id": "AGMARKNET_PORTAL",
            "source_name": "AGMARKNET 2.0 Web Portal",
            "publisher": "DMI, Ministry of Agriculture & Farmers Welfare",
            "url": "https://agmarknet.gov.in/",
            "date_coverage": "Historical & Daily",
            "auth_required": "Web SPA (React); api.agmarknet.gov.in returns 404",
            "rate_limits_or_caps": "No public unauthenticated REST bulk endpoint",
            "arrival_qty_available": "Yes (on web UI)",
            "price_unit": "INR/Quintal",
            "status": "Checked (SPA only; upstream data mirrored on data.gov.in)",
            "local_path": "",
        },
        {
            "source_id": "ENAM_TRADING",
            "source_name": "eNAM Trading Details",
            "publisher": "SFAC / Ministry of Agriculture",
            "url": "https://www.enam.gov.in/web/trading-details",
            "date_coverage": "Daily eNAM mandis",
            "auth_required": "No",
            "rate_limits_or_caps": "Returned HTTP 502 Bad Gateway during check",
            "arrival_qty_available": "Yes (when online)",
            "price_unit": "INR/Quintal",
            "status": "Blocked (HTTP 502 Bad Gateway)",
            "local_path": "",
        },
        {
            "source_id": "UPAG_PORTAL",
            "source_name": "UPAg Portal (agmarknet & enam data-share APIs)",
            "publisher": "DA&FW",
            "url": "https://upag.gov.in/",
            "date_coverage": "2022-2026",
            "auth_required": "OAuth2PasswordBearer required for /sources/agmarknet and /sources/enam",
            "rate_limits_or_caps": "10,000 records/request (authenticated)",
            "arrival_qty_available": "Yes (in authenticated API schema)",
            "price_unit": "Rs/Qtl",
            "status": "Blocked (Requires OAuth2 credentials)",
            "local_path": "",
        },
    ]
    pd.DataFrame(reg).to_csv(OUT_REGISTRY, index=False)
    print(f"Saved {OUT_REGISTRY} ({len(reg)} sources)")


if __name__ == "__main__":
    main()
