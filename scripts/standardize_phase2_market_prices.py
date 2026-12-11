"""
Phase 2C: Standardize 2016-2026 AGMARKNET Market Prices to Partitioned Parquet
and Perform Comprehensive Data Quality Audit + Quarantine.

Outputs:
  - data/staging_phase2/market_prices/year=<YYYY>/data.parquet
  - data/staging_phase2/market_prices/quarantined/year=<YYYY>.parquet
  - data/staging_phase2/market_prices/quality_audit_stats.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HF_DIR = ROOT / "data" / "raw" / "phase2" / "market_prices" / "hf_agmarknet_2016_2026"
MAP_CSV = ROOT / "MARKET_COMMODITY_MAPPING.csv"
STAGE_DIR = ROOT / "data" / "staging_phase2" / "market_prices"
QUAR_DIR = STAGE_DIR / "quarantined"
STATS_JSON = STAGE_DIR / "quality_audit_stats.json"

SOURCE_NAME = "AGMARKNET via data.gov.in / HuggingFace Mirror (GODL-India)"
SOURCE_URL = "https://huggingface.co/datasets/DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026"
PUB_DATE = "2026-04"
RETRIEVAL_DATE = "2026-12-11"


def slugify_series(s: pd.Series) -> pd.Series:
    return (
        s.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )


def main() -> None:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    QUAR_DIR.mkdir(parents=True, exist_ok=True)

    cmap = pd.read_csv(MAP_CSV)
    active = cmap[~cmap["Mapping Status"].isin(["Processed product mismatch", "Unsupported"])].copy()
    active["Commodity_Code"] = active["Commodity Code"].astype(int)
    active = active[["Crop ID", "Original Commodity", "Commodity_Code", "Product Form", "Mapping Status"]].drop_duplicates(
        subset=["Original Commodity", "Commodity_Code"]
    )
    active = active.rename(columns={
        "Crop ID": "crop_id",
        "Original Commodity": "Commodity",
        "Product Form": "product_form",
        "Mapping Status": "mapping_status",
    })

    yearly_stats = {}
    totals = {
        "raw_rows_scanned": 0,
        "mapped_rows": 0,
        "clean_rows": 0,
        "quarantined_rows": 0,
        "exact_dups_removed": 0,
        "key_dups_flagged": 0,
        "quarantine_reasons": {},
    }

    for yr in range(2016, 2027):
        fpath = HF_DIR / f"mandi_daily_{yr}.parquet"
        if not fpath.exists():
            continue

        df_raw = pd.read_parquet(fpath)
        raw_n = len(df_raw)
        totals["raw_rows_scanned"] += raw_n

        # Inner join on mapped (Commodity, Commodity_Code)
        df = df_raw.merge(active, on=["Commodity", "Commodity_Code"], how="inner")
        mapped_n = len(df)
        totals["mapped_rows"] += mapped_n

        # Parse dates
        dt = pd.to_datetime(df["Arrival_Date"], errors="coerce")
        invalid_dt = dt.isna()

        # Numeric checks
        pmin = pd.to_numeric(df["Min_Price"], errors="coerce")
        pmax = pd.to_numeric(df["Max_Price"], errors="coerce")
        pmod = pd.to_numeric(df["Modal_Price"], errors="coerce")

        non_pos = (pmin <= 0) | (pmax <= 0) | (pmod <= 0) | pmin.isna() | pmax.isna() | pmod.isna()
        min_gt_max = (~non_pos) & (pmin > pmax)
        mod_out_range = (~non_pos) & (~min_gt_max) & ((pmod < pmin) | (pmod > pmax))
        extreme_out = (~non_pos) & (pmod > 200000.0)

        # Build quarantine reason
        reason = pd.Series("", index=df.index)
        reason = reason.where(~invalid_dt, reason + "invalid_date;")
        reason = reason.where(~non_pos, reason + "non_positive_or_null_price;")
        reason = reason.where(~min_gt_max, reason + "min_gt_max;")
        reason = reason.where(~mod_out_range, reason + "modal_outside_min_max;")
        reason = reason.where(~extreme_out, reason + "extreme_outlier_gt_200k;")

        is_quar = reason != ""
        df["observation_date"] = dt.dt.strftime("%Y-%m-%d")

        # Standardize schema
        std = pd.DataFrame({
            "state_key": slugify_series(df["State"]),
            "district_key": slugify_series(df["District"]),
            "market_id": slugify_series(df["State"]) + "__" + slugify_series(df["Market"]),
            "market_name": df["Market"].astype(str).str.strip(),
            "crop_id": df["crop_id"],
            "original_commodity": df["Commodity"],
            "commodity_code": df["Commodity_Code"].astype(int),
            "variety": df["Variety"].fillna("").astype(str).str.strip(),
            "grade": df["Grade"].fillna("").astype(str).str.strip(),
            "product_form": df["product_form"],
            "observation_date": df["observation_date"],
            "min_price_original": pmin,
            "max_price_original": pmax,
            "modal_price_original": pmod,
            "original_price_unit": np.where(df["crop_id"] == "coconut", "Mixed (INR/Quintal or INR/1000 Nuts)", "INR/Quintal"),
            "modal_price_inr_per_kg": np.where(df["crop_id"] == "coconut", np.nan, np.round(pmod / 100.0, 4)),
            "modal_price_inr_per_quintal": np.where(df["crop_id"] == "coconut", np.nan, pmod),
            "arrival_quantity": np.nan,
            "arrival_unit": None,
            "source_name": SOURCE_NAME,
            "source_url": SOURCE_URL,
            "publication_date": PUB_DATE,
            "retrieval_date": RETRIEVAL_DATE,
            "verification_status": np.where(df["mapping_status"] == "Ambiguous mapping", "Verified_Ambiguous_Unit_Or_Form", "Verified_AGMARKNET_GODL"),
        })

        quar_df = std[is_quar].copy()
        quar_df["quarantine_reason"] = reason[is_quar].str.rstrip(";")

        clean_df = std[~is_quar].copy()
        exact_dups = int(clean_df.duplicated().sum())
        if exact_dups > 0:
            clean_df = clean_df.drop_duplicates()

        key_cols = ["state_key", "district_key", "market_id", "crop_id", "original_commodity", "variety", "grade", "observation_date"]
        key_dups = int(clean_df.duplicated(subset=key_cols).sum())

        # Write partitioned Parquet
        yr_dir = STAGE_DIR / f"year={yr}"
        yr_dir.mkdir(parents=True, exist_ok=True)
        clean_df.to_parquet(yr_dir / "data.parquet", index=False, compression="snappy")
        if len(quar_df) > 0:
            quar_df.to_parquet(QUAR_DIR / f"year={yr}.parquet", index=False, compression="snappy")

        # Update stats
        q_counts = quar_df["quarantine_reason"].value_counts().to_dict()
        for k, v in q_counts.items():
            totals["quarantine_reasons"][k] = totals["quarantine_reasons"].get(k, 0) + int(v)

        totals["clean_rows"] += len(clean_df)
        totals["quarantined_rows"] += len(quar_df)
        totals["exact_dups_removed"] += exact_dups
        totals["key_dups_flagged"] += key_dups

        yearly_stats[str(yr)] = {
            "raw_rows": raw_n,
            "mapped_rows": mapped_n,
            "clean_rows": len(clean_df),
            "quarantined_rows": len(quar_df),
            "exact_dups_removed": exact_dups,
            "key_dups_flagged": key_dups,
            "crops": int(clean_df["crop_id"].nunique()),
            "states": int(clean_df["state_key"].nunique()),
            "districts": int(clean_df["district_key"].nunique()),
            "markets": int(clean_df["market_id"].nunique()),
        }
        print(
            f"Year {yr}: raw={raw_n:,} -> mapped={mapped_n:,} -> clean={len(clean_df):,} | "
            f"quarantined={len(quar_df):,} | crops={clean_df['crop_id'].nunique()} | mkts={clean_df['market_id'].nunique()}",
            flush=True,
        )

    out_stats = {"totals": totals, "by_year": yearly_stats}
    STATS_JSON.write_text(json.dumps(out_stats, indent=2), encoding="utf-8")
    print(f"\nDONE! Total clean standardized rows: {totals['clean_rows']:,}, quarantined: {totals['quarantined_rows']:,}")


if __name__ == "__main__":
    main()
