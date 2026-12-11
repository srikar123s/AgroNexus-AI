"""
Phase 2A: Acquire District-wise Crop Production (APY) Data (2016-2022)
from Directorate of Economics and Statistics (DES), Ministry of Agriculture
& Farmers Welfare: https://data.desagri.gov.in/website/crops-apy-report-web

Saves per-state CSVs and progress in data/raw/phase2/production/ after each state,
then combines into data/raw/phase2/production/desagri_apy_district_2016_2022.csv.
"""
from __future__ import annotations

import html as html_lib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw" / "phase2" / "production"
STATE_DIR = OUT_DIR / "desagri_by_state"
PROGRESS_PATH = OUT_DIR / "download_progress.json"
COMBINED_CSV = OUT_DIR / "desagri_apy_district_2016_2022.csv"

BASE_URL = "https://data.desagri.gov.in/website/crops-apy-report-web"
POST_URL = "https://data.desagri.gov.in/report/crop/horizontal_crop_vertical_year"


def clean_num(val: str) -> float | None:
    s = val.strip().replace(",", "")
    if not s or s == "-":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def strip_prefix_num(val: str) -> str:
    return re.sub(r"^\d+\.\s*", "", val.strip())


def extract_unit(header: str) -> str:
    m = re.search(r"\(([^)]+)\)", header)
    return m.group(1).strip() if m else ""


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_progress() -> dict:
    if PROGRESS_PATH.exists():
        return json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    return {"source": BASE_URL, "years": "2016-2022", "states": {}}


def save_progress(prog: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prog["updated_at"] = datetime.now(timezone.utc).isoformat()
    PROGRESS_PATH.write_text(json.dumps(prog, indent=2), encoding="utf-8")


def parse_desagri_html(raw_html: str) -> list[dict]:
    soup = BeautifulSoup(raw_html, "html.parser")
    table = soup.find("table", id="apyreport") or soup.find("table")
    if not table:
        return []

    thead = table.find("thead")
    tbody = table.find("tbody")
    if not thead or not tbody:
        return []

    hdr_rows = thead.find_all("tr")
    if len(hdr_rows) < 3:
        return []

    # Row 0: State, District, Year (rowspan=3), then Crops with colspan
    row0_cells = hdr_rows[0].find_all(["th", "td"])
    if len(row0_cells) <= 3:
        return []
    crops_expanded: list[str] = []
    for cell in row0_cells[3:]:
        crop_name = " ".join(cell.get_text(strip=True).split())
        colspan = int(cell.get("colspan") or 1)
        crops_expanded.extend([crop_name] * colspan)

    # Row 1: Seasons with colspan=3
    row1_cells = hdr_rows[1].find_all(["th", "td"])
    seasons_expanded: list[str] = []
    for cell in row1_cells:
        season_name = " ".join(cell.get_text(strip=True).split())
        colspan = int(cell.get("colspan") or 1)
        seasons_expanded.extend([season_name] * colspan)

    # Row 2: Metric headers (Area (...), Production (...), Yield (...))
    row2_cells = [" ".join(c.get_text(strip=True).split()) for c in hdr_rows[2].find_all(["th", "td"])]

    if not (len(crops_expanded) == len(seasons_expanded) == len(row2_cells)):
        raise ValueError(
            f"Header mismatch: crops={len(crops_expanded)}, seasons={len(seasons_expanded)}, metrics={len(row2_cells)}"
        )

    num_triplets = len(row2_cells) // 3
    triplets = []
    for i in range(num_triplets):
        idx = i * 3
        triplets.append({
            "crop": crops_expanded[idx],
            "season": seasons_expanded[idx],
            "area_unit": extract_unit(row2_cells[idx]),
            "prod_unit": extract_unit(row2_cells[idx + 1]),
            "yield_unit": extract_unit(row2_cells[idx + 2]),
        })

    # Parse tbody with rowspan tracking for State (col 0) and District (col 1)
    records: list[dict] = []
    state_rem = 0
    dist_rem = 0
    cur_state = ""
    cur_dist = ""

    for tr in tbody.find_all("tr"):
        cells = tr.find_all(["td", "th"])
        if not cells:
            continue

        pos = 0
        if state_rem == 0:
            cur_state = strip_prefix_num(" ".join(cells[pos].get_text(strip=True).split()))
            state_rem = int(cells[pos].get("rowspan") or 1)
            pos += 1

        if dist_rem == 0:
            cur_dist = strip_prefix_num(" ".join(cells[pos].get_text(strip=True).split()))
            dist_rem = int(cells[pos].get("rowspan") or 1)
            pos += 1

        year_str = " ".join(cells[pos].get_text(strip=True).split())
        pos += 1

        state_rem -= 1
        dist_rem -= 1

        # Extract start year integer (e.g. "2022 - 2023" -> 2022)
        ym = re.match(r"(\d{4})", year_str)
        crop_year = int(ym.group(1)) if ym else None

        data_cells = cells[pos:]
        if len(data_cells) < num_triplets * 3:
            continue

        for i, t in enumerate(triplets):
            c_idx = i * 3
            a_txt = data_cells[c_idx].get_text(strip=True)
            p_txt = data_cells[c_idx + 1].get_text(strip=True)
            y_txt = data_cells[c_idx + 2].get_text(strip=True)

            area_val = clean_num(a_txt)
            prod_val = clean_num(p_txt)
            yield_val = clean_num(y_txt)

            if area_val is None and prod_val is None and yield_val is None:
                continue

            records.append({
                "State": cur_state,
                "District": cur_dist,
                "Agricultural_Year": year_str,
                "Crop_Year": crop_year,
                "Season": t["season"],
                "Crop": t["crop"],
                "Area": area_val,
                "Area_Unit": t["area_unit"],
                "Production": prod_val,
                "Production_Unit": t["prod_unit"],
                "Yield": yield_val,
                "Yield_Unit": t["yield_unit"],
            })

    return records


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    prog = load_progress()

    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    })

    r0 = session.get(BASE_URL, timeout=30)
    r0.raise_for_status()
    tok_m = re.search(r'id="hdnrltoken"[^>]*value="([^"]+)"', r0.text)
    if not tok_m:
        raise RuntimeError("CSRF token #hdnrltoken not found on DESAGRI page")
    token = tok_m.group(1)

    sel_m = re.search(r'<select[^>]*id="fltrstates"[^>]*>(.*?)</select>', r0.text, flags=re.S | re.I)
    if not sel_m:
        raise RuntimeError("State select #fltrstates not found")

    states = []
    for val, label in re.findall(r'<option[^>]*value="([^"]*)"[^>]*>(.*?)</option>', sel_m.group(1), flags=re.S | re.I):
        val = val.strip()
        label = html_lib.unescape(" ".join(re.sub(r"<[^>]+>", "", label).split()))
        if val:
            states.append((val, label))

    print(f"Found {len(states)} states/UTs on DESAGRI.")

    for state_id, state_name in states:
        existing = prog["states"].get(state_id)
        if existing and existing.get("status") in ("completed", "empty"):
            continue

        print(f"Fetching state {state_id} ({state_name})...", flush=True)
        try:
            resp = session.post(
                POST_URL,
                data={
                    "reportformat": "horizontal_crop_vertical_year",
                    "fltrstates[]": state_id,
                    "fltrdistricts[]": "all",
                    "fltrcrops[]": "",
                    "fltrseason[]": "",
                    "fltrstartyear": "2016",
                    "fltrendyear": "2022",
                    "fltrrptformat": "exl",
                    "_token": token,
                },
                headers={
                    "X-Requested-With": "XMLHttpRequest",
                    "Referer": BASE_URL,
                    "Origin": "https://data.desagri.gov.in",
                },
                timeout=120,
            )
            resp.raise_for_status()
            rows = parse_desagri_html(resp.text)
            csv_path = STATE_DIR / f"{state_id}_{slugify(state_name)}.csv"
            if rows:
                df_st = pd.DataFrame(rows)
                df_st.to_csv(csv_path, index=False)
                prog["states"][state_id] = {
                    "state_name": state_name,
                    "status": "completed",
                    "raw_bytes": len(resp.text),
                    "rows": int(len(df_st)),
                    "districts": int(df_st["District"].nunique()),
                    "crops": int(df_st["Crop"].nunique()),
                    "years": sorted(df_st["Agricultural_Year"].unique().tolist()),
                    "csv_file": str(csv_path.relative_to(ROOT)),
                }
                print(f"  -> {len(df_st)} rows, {df_st['District'].nunique()} districts, {df_st['Crop'].nunique()} crops")
            else:
                prog["states"][state_id] = {
                    "state_name": state_name,
                    "status": "empty",
                    "raw_bytes": len(resp.text),
                    "rows": 0,
                }
                print(f"  -> 0 rows (empty response, {len(resp.text)} bytes)")
            save_progress(prog)
            time.sleep(0.4)
        except Exception as exc:
            prog["states"][state_id] = {
                "state_name": state_name,
                "status": "failed",
                "error": str(exc),
            }
            save_progress(prog)
            print(f"  -> FAILED: {exc}")

    # Combine all completed state CSVs
    csv_files = sorted(STATE_DIR.glob("*.csv"))
    if csv_files:
        dfs = [pd.read_csv(f) for f in csv_files]
        combined = pd.concat(dfs, ignore_index=True)
        combined.to_csv(COMBINED_CSV, index=False)
        print(f"\nCombined CSV written: {COMBINED_CSV} ({len(combined)} rows, {combined['State'].nunique()} states, {combined['District'].nunique()} districts)")
    else:
        print("\nNo state CSVs found to combine.")


if __name__ == "__main__":
    main()
