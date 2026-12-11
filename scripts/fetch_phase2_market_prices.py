"""
Phase 2C: Resumable Acquisition of AGMARKNET Daily Mandi Prices (2016-2026)
from verified HuggingFace mirror of data.gov.in resource 35985678-0d79-46b4-9ed6-6f13308a1d24
(GODL-India), plus official data.gov.in current daily snapshot (9ef84268-d588-465a-a308-a864a43d0070).

Saves progress to data/raw/phase2/market_prices/download_progress.json after every file.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "phase2" / "market_prices"
HF_DIR = RAW_DIR / "hf_agmarknet_2016_2026"
PROGRESS_PATH = RAW_DIR / "download_progress.json"

HF_BASE = "https://huggingface.co/datasets/DHIVAKARNAIDUSUNKARI/mandi-india-daily-prices-2001-2026/resolve/main/data/mandi_daily_by_year"
YEARS = list(range(2016, 2027))


def save_progress(prog: dict) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    prog["updated_at"] = datetime.now(timezone.utc).isoformat()
    PROGRESS_PATH.write_text(json.dumps(prog, indent=2), encoding="utf-8")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    HF_DIR.mkdir(parents=True, exist_ok=True)

    # Migrate sample files if they were created in scratch/brain earlier
    brain_raw = Path(r"C:\Users\srikar\.gemini\antigravity\brain\c85c161e-ebb8-41db-8f5f-20d063896789\data\raw\phase2\market_prices")
    if brain_raw.exists():
        for src in [
            brain_raw / "datagovin_current_daily_2026_12_11.csv",
            brain_raw / "hf_agmarknet_2016_2026" / "mandi_daily_2026.parquet",
        ]:
            if src.exists():
                dest = HF_DIR / src.name if "hf_agmarknet" in str(src) else RAW_DIR / src.name
                if not dest.exists():
                    shutil.move(str(src), str(dest))

    prog = json.loads(PROGRESS_PATH.read_text()) if PROGRESS_PATH.exists() else {"hf_years": {}}
    if "hf_years" not in prog:
        prog["hf_years"] = {}

    sess = requests.Session()
    sess.headers.update({"User-Agent": "AgroNexus-Phase2C/1.0"})

    for yr in YEARS:
        yr_str = str(yr)
        fname = f"mandi_daily_{yr}.parquet"
        dest = HF_DIR / fname
        if prog["hf_years"].get(yr_str, {}).get("status") == "completed" and dest.exists():
            print(f"{fname}: already completed ({prog['hf_years'][yr_str]['rows']:,} rows)")
            continue

        url = f"{HF_BASE}/{fname}"
        print(f"Downloading {fname}...", flush=True)
        try:
            with sess.get(url, stream=True, timeout=180) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(".parquet.part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                tmp.replace(dest)

            # Verify Parquet integrity & row count
            df_yr = pd.read_parquet(dest, columns=["Arrival_Date", "Commodity", "State"])
            prog["hf_years"][yr_str] = {
                "status": "completed",
                "url": url,
                "bytes": dest.stat().st_size,
                "rows": int(len(df_yr)),
                "states": int(df_yr["State"].nunique()),
                "commodities": int(df_yr["Commodity"].nunique()),
                "min_date": str(df_yr["Arrival_Date"].min())[:10],
                "max_date": str(df_yr["Arrival_Date"].max())[:10],
            }
            save_progress(prog)
            print(f"  -> {len(df_yr):,} rows, {df_yr['Commodity'].nunique()} commodities, {prog['hf_years'][yr_str]['min_date']}..{prog['hf_years'][yr_str]['max_date']}")
        except Exception as exc:
            prog["hf_years"][yr_str] = {"status": "failed", "url": url, "error": str(exc)}
            save_progress(prog)
            print(f"  -> FAILED: {exc}")


if __name__ == "__main__":
    main()
