"""
Phase 2D Task 3 & 4: Acquire DESAGRI LUS District-Wise Source & Crop Irrigation Data (2016-2025)
from:
  - https://data.desagri.gov.in/weblus/lus-source-irrigated-area-report-web
  - https://data.desagri.gov.in/weblus/lus-crop-irrigated-area-report-web

Saves raw per-year CSVs into data/raw/phase2/irrigation/, updates download_progress.json
after every year, and builds standardized staged Parquet in data/staging_phase2/irrigation/.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "phase2" / "irrigation"
STAGE_DIR = ROOT / "data" / "staging_phase2" / "irrigation"
PROG_PATH = RAW_DIR / "download_progress.json"

SRC_URL = "https://data.desagri.gov.in/weblus/lus-source-irrigated-area-report-web"
SRC_POST = "https://data.desagri.gov.in/lus/report/lus-source-irrigated-area"
CROP_URL = "https://data.desagri.gov.in/weblus/lus-crop-irrigated-area-report-web"
CROP_POST = "https://data.desagri.gov.in/lus/report/lus-crop-irrigated-area"

YEARS = list(range(2016, 2026))


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


def clean_num(val: str) -> float | None:
    s = str(val).strip().replace(",", "")
    if not s or s in ("-", "NA", "N.A.", "nil", "Nil"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_thead_grid(thead) -> list[list[str]]:
    trs = thead.find_all("tr")
    grid: list[dict[int, str]] = []
    for r_idx, tr in enumerate(trs):
        while len(grid) <= r_idx:
            grid.append({})
        c_idx = 0
        for cell in tr.find_all(["th", "td"]):
            while c_idx in grid[r_idx]:
                c_idx += 1
            rs = int(cell.get("rowspan") or 1)
            cs = int(cell.get("colspan") or 1)
            txt = " ".join(cell.get_text(" ", strip=True).split())
            for dr in range(rs):
                while len(grid) <= r_idx + dr:
                    grid.append({})
                for dc in range(cs):
                    grid[r_idx + dr][c_idx + dc] = txt
            c_idx += cs
    max_c = max(max(row.keys()) for row in grid if row) + 1
    cols = []
    for c in range(max_c):
        parts = []
        for r in range(len(grid)):
            v = grid[r].get(c, "").strip()
            if v and (not parts or parts[-1] != v):
                parts.append(v)
        cols.append(parts)
    return cols


def parse_lus_table(raw_html: str) -> tuple[list[list[str]], list[dict]]:
    soup = BeautifulSoup(raw_html, "html.parser")
    thead = soup.find("thead")
    tbody = soup.find("tbody")
    if not thead or not tbody:
        return [], []
    cols = parse_thead_grid(thead)
    rows = []
    cur_state = ""
    for tr in tbody.find_all("tr"):
        tds = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        if not tds:
            continue
        if len(tds) == 1 and tds[0].lower().startswith("state:"):
            cur_state = tds[0].split(":", 1)[1].strip()
            continue
        if tds[0].lower().startswith("total of ") or tds[0].lower().startswith("grand total") or "no data" in tds[0].lower():
            continue
        # District row: [S.No., District, val1, val2, ...]
        if len(tds) >= 3:
            dist = re.sub(r"\s+Total$", "", tds[1].strip(), flags=re.I)
            rows.append({"state": cur_state, "district": dist, "vals": tds[2:]})
    return cols, rows


def save_progress(prog: dict) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    prog["updated_at"] = datetime.now(timezone.utc).isoformat()
    PROG_PATH.write_text(json.dumps(prog, indent=2), encoding="utf-8")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    prog = json.loads(PROG_PATH.read_text()) if PROG_PATH.exists() else {"source_irrigated": {}, "crop_irrigated": {}}

    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0 Safari/537.36"})
    r0 = sess.get(SRC_URL, timeout=30)
    r0.raise_for_status()
    tok = re.search(r'id="hdnrltoken"[^>]*value="([^"]+)"', r0.text).group(1)

    # 1. Source-wise irrigated area (2016-2025)
    src_frames = []
    for yr in YEARS:
        yr_str = f"{yr}-{str(yr+1)[-2:]}"
        out_csv = RAW_DIR / f"desagri_source_irrigated_{yr}.csv"
        if prog["source_irrigated"].get(str(yr), {}).get("status") == "completed" and out_csv.exists():
            src_frames.append(pd.read_csv(out_csv))
            continue
        print(f"Fetching LUS source-irrigated {yr_str}...", flush=True)
        resp = sess.post(
            SRC_POST,
            data={"fltrstates": "0", "fltryear": str(yr), "fltrrptformat": "exl", "_token": tok},
            headers={"X-Requested-With": "XMLHttpRequest", "Referer": SRC_URL},
            timeout=90,
        )
        cols, rows = parse_lus_table(resp.text)
        recs = []
        for r in rows:
            v = r["vals"]
            if len(v) < 18:
                continue
            recs.append({
                "state": r["state"],
                "district": r["district"],
                "agricultural_year": yr_str,
                "net_canal_govt_ha": clean_num(v[0]),
                "net_canal_pvt_ha": clean_num(v[1]),
                "net_canal_total_ha": clean_num(v[2]),
                "net_tank_ha": clean_num(v[3]),
                "net_tubewell_ha": clean_num(v[4]),
                "net_other_well_ha": clean_num(v[5]),
                "net_well_total_ha": clean_num(v[6]),
                "net_other_source_ha": clean_num(v[7]),
                "net_irrigated_area_ha": clean_num(v[8]),
                "gross_canal_govt_ha": clean_num(v[9]),
                "gross_canal_pvt_ha": clean_num(v[10]),
                "gross_canal_total_ha": clean_num(v[11]),
                "gross_tank_ha": clean_num(v[12]),
                "gross_tubewell_ha": clean_num(v[13]),
                "gross_other_well_ha": clean_num(v[14]),
                "gross_well_total_ha": clean_num(v[15]),
                "gross_other_source_ha": clean_num(v[16]),
                "gross_irrigated_area_ha": clean_num(v[17]),
            })
        df_yr = pd.DataFrame(recs)
        df_yr.to_csv(out_csv, index=False)
        src_frames.append(df_yr)
        prog["source_irrigated"][str(yr)] = {"status": "completed", "rows": len(df_yr), "states": int(df_yr["state"].nunique()) if len(df_yr) else 0}
        save_progress(prog)
        print(f"  -> {len(df_yr)} district rows")
        time.sleep(0.3)

    df_src_all = pd.concat(src_frames, ignore_index=True)
    df_src_all.to_csv(RAW_DIR / "desagri_source_irrigated_2016_2025.csv", index=False)

    # 2. Crop-wise irrigated area (2016-2025)
    crop_frames = []
    # Canonical crop mapping from DESAGRI LUS crop headers
    LUS_CROP_MAP = {
        "rice": "rice",
        "jowar": "jowar",
        "bajra": "bajra",
        "maize": "maize",
        "ragi": "ragi",
        "wheat": "wheat",
        "barley": "barley",
        "gram": "gram",
        "arhar(tur)": "arhartur",
        "sugarcane": "sugarcane",
        "groundnut": "groundnut",
        "rapeseed & mustard": "rapeseedmustard",
        "sesamum": "sesamum",
        "linseed": "linseed",
        "soyabean": "soyabean",
        "sunflower": "sunflower",
        "cotton": "cottonlint",
        "tobacco": "tobacco",
        "potato": "potato",
        "onion": "onion",
        "turmeric": "turmeric",
        "chillies": "drychillies",
        "ginger": "ginger",
        "garlic": "garlic",
        "coriander": "coriander",
        "banana": "banana",
        "mango": "mango",
        "grapes": "grapes",
        "coconut": "coconut",
        "cashewnut": "cashewnut",
        "tapioca": "tapioca",
        "tomato": "tomato",
        "brinjal": "brinjal",
        "cabbage": "cabbage",
        "cauliflower": "cauliflower",
        "bhindi": "bhindi",
    }
    SEASONS = {"autumn", "winter", "summer", "kharif", "rabi"}

    for yr in YEARS:
        yr_str = f"{yr}-{str(yr+1)[-2:]}"
        out_csv = RAW_DIR / f"desagri_crop_irrigated_{yr}.csv"
        if prog["crop_irrigated"].get(str(yr), {}).get("status") == "completed" and out_csv.exists():
            crop_frames.append(pd.read_csv(out_csv))
            continue
        print(f"Fetching LUS crop-irrigated {yr_str}...", flush=True)
        resp = sess.post(
            CROP_POST,
            data={"fltrstates": "0", "fltryear": str(yr), "fltrrptformat": "exl", "_token": tok},
            headers={"X-Requested-With": "XMLHttpRequest", "Referer": CROP_URL},
            timeout=120,
        )
        cols, rows = parse_lus_table(resp.text)
        # Build column metadata for cols[2:]
        col_meta = []
        for idx, parts in enumerate(cols[2:]):
            # Clean parts: drop title (index 0) and trailing col number
            clean_p = [p for p in parts[1:] if not p.isdigit() and not p.startswith("(")]
            if not clean_p:
                col_meta.append(None)
                continue
            last_l = clean_p[-1].lower()
            if last_l in SEASONS:
                season = last_l
                crop_lbl = clean_p[-2] if len(clean_p) >= 2 else ""
            elif last_l.startswith("total (") and len(clean_p) >= 2:
                season = "total"
                crop_lbl = clean_p[-2]
            else:
                season = "total"
                crop_lbl = clean_p[-1]
            if crop_lbl.lower().startswith("total "):
                col_meta.append(None)
                continue
            cid = LUS_CROP_MAP.get(crop_lbl.lower())
            if cid:
                col_meta.append((idx, crop_lbl, cid, season))
            else:
                col_meta.append(None)

        active_meta = [m for m in col_meta if m is not None]
        recs = []
        for r in rows:
            vals = r["vals"]
            for idx, crop_lbl, cid, season in active_meta:
                if idx >= len(vals):
                    continue
                v = clean_num(vals[idx])
                if v is None:
                    continue
                recs.append({
                    "state": r["state"],
                    "district": r["district"],
                    "agricultural_year": yr_str,
                    "original_crop": crop_lbl,
                    "crop_id": cid,
                    "season_key": season,
                    "crop_irrigated_area_ha": v,
                })
        df_yr = pd.DataFrame(recs)
        df_yr.to_csv(out_csv, index=False)
        crop_frames.append(df_yr)
        prog["crop_irrigated"][str(yr)] = {
            "status": "completed",
            "rows": len(df_yr),
            "crops": int(df_yr["crop_id"].nunique()) if len(df_yr) else 0,
        }
        save_progress(prog)
        print(f"  -> {len(df_yr):,} crop-district-season irrigation rows")
        time.sleep(0.3)

    df_crop_all = pd.concat(crop_frames, ignore_index=True)
    df_crop_all.to_csv(RAW_DIR / "desagri_crop_irrigated_2016_2025.csv", index=False)

    # 3. Build Task 4 standardized staged Parquet files
    src_std = df_src_all.copy()
    src_std["state_key"] = src_std["state"].map(slugify)
    src_std["district_key"] = src_std["district"].map(slugify)
    src_std["geographic_level"] = "district"
    src_std["source_name"] = "DESAGRI LUS Source-wise Irrigated Area"
    src_std["source_url"] = SRC_URL
    src_std["publication_date"] = "2026"
    src_std["verification_status"] = "Verified_Official_DES_LUS"
    src_std.to_parquet(STAGE_DIR / "irrigation_source_district_2016_2025.parquet", index=False)

    crop_std = df_crop_all.copy()
    crop_std["state_key"] = crop_std["state"].map(slugify)
    crop_std["district_key"] = crop_std["district"].map(slugify)
    crop_std["geographic_level"] = "district"
    crop_std["source_name"] = "DESAGRI LUS Crop-wise Irrigated Area"
    crop_std["source_url"] = CROP_URL
    crop_std["publication_date"] = "2026"
    crop_std["verification_status"] = "Verified_Official_DES_LUS"
    crop_std.to_parquet(STAGE_DIR / "irrigation_crop_district_2016_2025.parquet", index=False)

    print(f"\nDONE! Source-wise: {len(src_std):,} rows | Crop-wise: {len(crop_std):,} rows ({crop_std['crop_id'].nunique()} canonical crops)")


if __name__ == "__main__":
    main()
