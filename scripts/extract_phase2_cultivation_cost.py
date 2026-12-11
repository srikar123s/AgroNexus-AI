"""
Phase 2B: Extract & Standardize DES Comprehensive Scheme Cultivation Cost Data
from official DA&FW Excel workbooks:
  - data/raw/phase2/cultivation_cost/Crop-year-wise-2020-21-2.xlsx
  - data/raw/phase2/cultivation_cost/CS-Consolidated-Crop-year-wise-2021-22-4.xlsx

Outputs:
  - data/staging_phase2/cultivation_cost_standardized.csv
"""
from __future__ import annotations

import re
from pathlib import Path
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "phase2" / "cultivation_cost"
OUT_CSV = ROOT / "data" / "staging_phase2" / "cultivation_cost_standardized.csv"

ACRE_PER_HECTARE = 0.40468564224
RETRIEVAL_DATE = "2026-12-11"

WORKBOOKS = [
    {
        "filename": "Crop-year-wise-2020-21-2.xlsx",
        "year": "2020-21",
        "url": "https://desagri.gov.in/wp-content/uploads/2023/04/Crop-year-wise-2020-21-2.xlsx",
        "pub_date": "2023-04",
    },
    {
        "filename": "CS-Consolidated-Crop-year-wise-2021-22-4.xlsx",
        "year": "2021-22",
        "url": "https://desagri.gov.in/wp-content/uploads/2023/06/CS-Consolidated-Crop-year-wise-2021-22-4.xlsx",
        "pub_date": "2023-06",
    },
]

CROP_TO_ID = {
    "Paddy": "rice",
    "Maize": "maize",
    "Jowar": "jowar",
    "Bajra": "bajra",
    "Ragi": "ragi",
    "Wheat": "wheat",
    "Barley": "barley",
    "Arhar": "arhartur",
    "Moong": "moonggreengram",
    "Urad": "blackgram",
    "Gram": "gram",
    "Lentil": "lentil",
    "Groundnut": "groundnut",
    "Soyabean": "soyabean",
    "Sunflower": "sunflower",
    "Sesamum": "sesamum",
    "R&M": "rapeseedmustard",
    "R & M": "rapeseedmustard",
    "Nigerseed": None,  # Not in 74-crop canonical catalog
    "Safflower": "safflower",
    "Cotton": "cottonlint",
    "Onion": "onion",
    "Potato": "potato",
    "Sugarcane": "sugarcane",
    "Jute": "jute",
    "Coconut AP": "coconut",
    "Coconut Karnataka": "coconut",
    "Coconut Kerala": "coconut",
    "Coconut Tamil Nadu": "coconut",
}

STATE_FIX = {
    "Maharastra": "Maharashtra",
    "Orissa": "Odisha",
    "Chhatisgarh": "Chhattisgarh",
    "Chattisgarh": "Chhattisgarh",
    "Uttrakhand": "Uttarakhand",
    "Uttaranchal": "Uttarakhand",
    "Tamilnadu": "Tamil Nadu",
    "Andra Pradesh": "Andhra Pradesh",
}


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


def clean_num(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace(",", "")
    if not s or s in ("-", "NA", "N.A.", "nil", "Nil"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def norm_state(name: str) -> str:
    s = " ".join(str(name).split())
    return STATE_FIX.get(s, s)


def extract_sheet(ws, sheet_name: str, wb_meta: dict) -> list[dict]:
    rows = list(ws.iter_rows(values_only=True))
    if len(rows) < 10:
        return []

    is_coconut = sheet_name.lower().startswith("coconut")
    orig_crop = "Coconut" if is_coconut else ("R&M" if sheet_name == "R & M" else sheet_name)
    crop_id = CROP_TO_ID.get(sheet_name)

    # Locate header row with 'Sl no' / 'Sl No'
    hdr_idx = None
    for idx, r in enumerate(rows[:10]):
        if r and r[0] is not None and str(r[0]).strip().lower().replace(".", "") in ("sl no", "slno"):
            hdr_idx = idx
            break
    if hdr_idx is None:
        return []

    hdr_row = rows[hdr_idx]
    if is_coconut:
        # Coconut sheets have 1 state in col 3 with Age Group 1, 2, 3 in cols 3, 4, 5
        # Use Age Group 3 (bearing palms) at col 5
        state_name = norm_state(str(hdr_row[3]))
        state_cols = [(5, state_name)]
    else:
        state_cols = []
        for col_idx in range(3, len(hdr_row)):
            cell_val = hdr_row[col_idx]
            if cell_val is not None and str(cell_val).strip():
                st = norm_state(str(cell_val))
                if st.lower() not in ("all india", "total", "average"):
                    state_cols.append((col_idx, st))

    records: list[dict] = []
    cur_section = None
    cur_unit = None
    cur_parent_item = None

    for r in rows[hdr_idx + 1:]:
        if not r or not any(r):
            continue
        sl = str(r[0]).strip() if r[0] is not None else ""
        item = " ".join(str(r[1]).split()) if len(r) > 1 and r[1] is not None else ""
        sub = " ".join(str(r[2]).split()) if len(r) > 2 and r[2] is not None else ""

        # Detect Section I cost concepts & units
        item_l = item.lower()
        if "cost of cultivation" in item_l and "rs./hectare" in item_l:
            cur_section = "cultivation_concept"
            cur_unit = "INR/Hectare"
            cur_parent_item = "Total_Cultivation_Cost"
        elif "total cost of production" in item_l and "rs./nut" in item_l:
            cur_section = "production_concept_total"
            cur_unit = "INR/Nut"
            cur_parent_item = "Total_Production_Cost_Incl_Est"
        elif "cost of production" in item_l and "rs./nut" in item_l:
            cur_section = "production_concept"
            cur_unit = "INR/Nut"
            cur_parent_item = "Total_Production_Cost_Excl_Est"
        elif "cost of production" in item_l and "rs./qtl" in item_l:
            cur_section = "production_concept"
            cur_unit = "INR/Quintal"
            cur_parent_item = "Total_Production_Cost"
        elif "establishment cost (annuity)" in item_l:
            cur_section = "establishment_annuity"
            cur_unit = "INR/Hectare"
            cur_parent_item = "Establishment_Cost_Annuity"
        elif "value of main product" in item_l or "material & labour input" in item_l:
            cur_section = "other_metrics"
            cur_unit = None
            continue
        elif sl == "II" or "item wise breakup of cost of cultivation" in item_l:
            cur_section = "itemized"
            cur_unit = "INR/Hectare"
            cur_parent_item = None
            continue

        if cur_section in (None, "other_metrics"):
            continue

        if cur_section in ("cultivation_concept", "production_concept", "production_concept_total"):
            if not sub:
                continue
            concept = sub.replace("C2 Revised", "C2_Revised")
            component = cur_parent_item
        elif cur_section == "establishment_annuity":
            concept = "Annuity"
            component = "Establishment_Cost_Annuity"
        elif cur_section == "itemized":
            if item_l in ("age group", ""):
                if not sub:
                    continue
            # Use Sl no prefix to preserve parent group for sub-items (11.1.x, 11.2.x, etc.)
            sl_parts = sl.split(".")
            if len(sl_parts) == 3 and sl_parts[2] == "1":
                cur_parent_item = item
                sub_label = sub or item
                component = f"{cur_parent_item} - {sub_label}" if sub else cur_parent_item
            elif len(sl_parts) == 3 and cur_parent_item:
                sub_label = sub or item
                component = f"{cur_parent_item} - {sub_label}"
            else:
                cur_parent_item = item or cur_parent_item
                if cur_parent_item and sub:
                    component = f"{cur_parent_item} - {sub}"
                elif cur_parent_item:
                    component = cur_parent_item
                elif sub:
                    component = sub
                else:
                    continue
            # Skip non-cost rows if any
            if "derived yield" in component.lower():
                continue
            concept = "Itemized"
        else:
            continue

        for col_idx, st_name in state_cols:
            if col_idx >= len(r):
                continue
            val = clean_num(r[col_idx])
            if val is None:
                continue

            cost_ha = val if cur_unit == "INR/Hectare" else None
            cost_acre = round(cost_ha * ACRE_PER_HECTARE, 4) if cost_ha is not None else None

            records.append({
                "state": st_name,
                "state_key": slugify(st_name),
                "district": None,
                "district_key": None,
                "original_crop_name": orig_crop,
                "crop_id": crop_id,
                "agricultural_year": wb_meta["year"],
                "season": None,
                "geographic_level": "state",
                "cost_concept": concept,
                "cost_component": component,
                "original_cost_value": round(val, 4),
                "original_cost_unit": cur_unit,
                "cost_inr_per_hectare": round(cost_ha, 4) if cost_ha is not None else None,
                "cost_inr_per_acre": cost_acre,
                "estimate_type": "Observed_Historical",
                "source_name": "DES Comprehensive Scheme (DA&FW)",
                "source_url": wb_meta["url"],
                "publication_date": wb_meta["pub_date"],
                "retrieval_date": RETRIEVAL_DATE,
                "source_file": f"data/raw/phase2/cultivation_cost/{wb_meta['filename']}",
                "verification_status": "Verified_Official_Excel",
            })

    return records


def main() -> None:
    all_records: list[dict] = []
    for wb_meta in WORKBOOKS:
        path = RAW_DIR / wb_meta["filename"]
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        wb_count = 0
        for sname in wb.sheetnames:
            recs = extract_sheet(wb[sname], sname, wb_meta)
            all_records.extend(recs)
            wb_count += len(recs)
        print(f"{wb_meta['filename']} ({wb_meta['year']}): {wb_count} records across {len(wb.sheetnames)} sheets")

    df = pd.DataFrame(all_records)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved standardized CSV: {OUT_CSV} ({len(df)} rows, {df['crop_id'].nunique()} canonical crops, {df['state'].nunique()} states)")


if __name__ == "__main__":
    main()
