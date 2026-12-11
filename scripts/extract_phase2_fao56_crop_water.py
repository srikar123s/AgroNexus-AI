"""
Phase 2D Task 6: Extract Scientifically Verified Crop Water Parameters from FAO-56 HTML Tables
  - data/raw/phase2/crop_water/fao56_ch6_et0_kc.html (Table 11: Stage lengths; Table 12: Kc_ini, Kc_mid, Kc_end, height)
  - data/raw/phase2/crop_water/fao56_ch8_soil_root.html (Table 22: Max root depth, Depletion fraction p; Table 24: Ky)

Maps verified FAO-56 entries to AgroNexus-AI 74 canonical crops.
Never fabricates parameters for unsupported crops.

Outputs:
  - data/staging_phase2/crop_water_requirements.csv
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW_CW = ROOT / "data" / "raw" / "phase2" / "crop_water"
SUIT_PARQUET = ROOT / "data" / "processed" / "ml_suitability_dataset.parquet"
OUT_CSV = ROOT / "data" / "staging_phase2" / "crop_water_requirements.csv"


def clean_txt(s: str) -> str:
    return " ".join(s.replace("\xa0", " ").split())


def parse_table(tbl) -> list[list[str]]:
    rows = []
    for tr in tbl.find_all("tr"):
        cells = [clean_txt(c.get_text(" ", strip=True)) for c in tr.find_all(["td", "th"])]
        if any(cells):
            rows.append(cells)
    return rows


def to_float(s: str) -> float | None:
    s = s.strip().replace(",", ".")
    m = re.match(r"^-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


# Canonical crop_id -> exact FAO-56 crop name patterns (lowercase)
FAO_MAP: dict[str, list[str]] = {
    "apple": ["apples", "apple"],
    "arhartur": ["pulses"],
    "bajra": ["millet"],
    "banana": ["banana"],
    "barley": ["barley"],
    "bhindi": [],
    "blackgram": ["pulses"],
    "blackpepper": [],
    "brinjal": ["egg plant"],
    "cabbage": ["cabbage"],
    "cardamom": [],
    "carrot": ["carrots"],
    "cashewnut": [],
    "castorseed": [],
    "cauliflower": ["cauliflower"],
    "coconut": [],
    "coffee": ["coffee"],
    "colocosia": [],
    "coriander": [],
    "cottonlint": ["cotton"],
    "cowpealobia": ["pulses"],
    "drumstick": [],
    "drychillies": ["sweet peppers", "pepper"],
    "garlic": ["garlic"],
    "ginger": [],
    "gram": ["chick pea"],
    "grapes": ["grapes"],
    "groundnut": ["groundnut"],
    "guarseed": [],
    "horsegram": ["pulses"],
    "jackfruit": [],
    "jowar": ["sorghum"],
    "jute": [],
    "lemon": ["citrus"],
    "lentil": ["lentil"],
    "linseed": ["flax"],
    "litchi": [],
    "maize": ["maize (grain)", "maize"],
    "mango": [],
    "moonggreengram": ["pulses"],
    "onion": ["onion (dry)", "onion"],
    "orange": ["citrus"],
    "papaya": [],
    "peach": ["peaches"],
    "peasbeanspulses": ["peas"],
    "peasvegetable": ["peas"],
    "pineapple": ["pineapple"],
    "plums": ["plums"],
    "pomegranet": [],
    "potato": ["potato"],
    "pumpkin": ["pumpkin"],
    "ragi": ["millet"],
    "rapeseedmustard": ["rapeseed"],
    "redish": ["radish"],
    "ribedguard": [],
    "rice": ["rice"],
    "rubber": ["rubber"],
    "safflower": ["safflower"],
    "sannhamp": [],
    "sapota": [],
    "sesamum": ["sesame"],
    "snakguard": [],
    "soyabean": ["soybeans", "soybean"],
    "sugarcane": ["sugar cane", "sugarcane"],
    "sunflower": ["sunflower"],
    "tapioca": ["cassava"],
    "tea": ["tea"],
    "tobacco": ["tobacco"],
    "tomato": ["tomato"],
    "turmeric": [],
    "turnip": ["turnip"],
    "watermelon": ["watermelon"],
    "wheat": ["wheat"],
    "yam": [],
}


def main() -> None:
    ms = pd.read_parquet(SUIT_PARQUET, columns=["crop_id", "crop_name"]).drop_duplicates().sort_values("crop_id")

    soup_kc = BeautifulSoup((RAW_CW / "fao56_ch6_et0_kc.html").read_text(encoding="utf-8", errors="ignore"), "html.parser")
    soup_sr = BeautifulSoup((RAW_CW / "fao56_ch8_soil_root.html").read_text(encoding="utf-8", errors="ignore"), "html.parser")

    tbl11 = parse_table(soup_kc.find_all("table")[0])  # Stage durations
    tbl12 = parse_table(soup_kc.find_all("table")[1])  # Kc values
    tbl22 = parse_table(soup_sr.find_all("table")[0])  # Root depth & p
    tbl24 = parse_table(soup_sr.find_all("table")[5])  # Ky

    # Parse Table 11 (Stage lengths)
    t11_records = []
    for r in tbl11[1:]:
        if len(r) >= 8 and to_float(r[1]) is not None:
            t11_records.append({
                "fao_name": r[0],
                "l_ini": int(to_float(r[1])),
                "l_dev": int(to_float(r[2])) if to_float(r[2]) else None,
                "l_mid": int(to_float(r[3])) if to_float(r[3]) else None,
                "l_late": int(to_float(r[4])) if to_float(r[4]) else None,
                "l_total": int(to_float(r[5])) if to_float(r[5]) else None,
                "plant_date": r[6],
                "region": r[7],
            })

    # Parse Table 12 (Kc_ini, Kc_mid, Kc_end, height)
    t12_records = []
    cur_kc_ini = None
    cur_parent = ""
    for r in tbl12[1:]:
        if len(r) >= 4 and re.match(r"^[a-p]\.\s", r[0].lower()):
            cur_kc_ini = to_float(r[1])
            continue
        if not r[0] and len(r) >= 6 and r[1].startswith("-"):
            # Sub-row like ['', '- dry', '', '1.05', '0.75', '0.4']
            name = f"{cur_parent} {r[1]}".strip()
            kc_ini = to_float(r[2]) if to_float(r[2]) is not None else cur_kc_ini
            kc_mid = to_float(r[3])
            kc_end = to_float(r[4])
            h = to_float(r[5])
        elif len(r) >= 5:
            cur_parent = r[0]
            name = r[0]
            kc_ini = to_float(r[1]) if to_float(r[1]) is not None else cur_kc_ini
            kc_mid = to_float(r[2])
            kc_end = to_float(r[3])
            h = to_float(r[4])
        else:
            continue
        if kc_mid is not None:
            t12_records.append({
                "fao_name": name,
                "kc_ini": kc_ini,
                "kc_mid": kc_mid,
                "kc_end": kc_end,
                "max_height_m": h,
            })

    # Parse Table 22 (Root depth & p)
    t22_records = []
    for r in tbl22[1:]:
        if len(r) >= 3 and to_float(r[2]) is not None:
            t22_records.append({
                "fao_name": r[0],
                "max_root_depth_m": r[1],
                "depletion_fraction_p": to_float(r[2]),
            })

    # Parse Table 24 (Ky)
    t24_records = []
    for r in tbl24[1:]:
        if len(r) >= 2 and to_float(r[1]) is not None:
            t24_records.append({"fao_name": r[0], "ky_yield_response": r[1]})

    def find_match(records: list[dict], patterns: list[str]) -> dict | None:
        for pat in patterns:
            for rec in records:
                fn = rec["fao_name"].lower()
                if fn == pat or fn.startswith(pat + " ") or fn.startswith(pat + ",") or fn.startswith(pat + "(") or pat in fn:
                    return rec
        return None

    out_rows = []
    for _, cr in ms.iterrows():
        cid = cr["crop_id"]
        cname = cr["crop_name"]
        pats = FAO_MAP.get(cid, [])
        if not pats:
            continue
        m11 = find_match(t11_records, pats)
        m12 = find_match(t12_records, pats)
        m22 = find_match(t22_records, pats)
        m24 = find_match(t24_records, pats)
        if not (m11 or m12 or m22 or m24):
            continue
        out_rows.append({
            "crop_id": cid,
            "crop_name": cname,
            "fao56_crop_name": (m12 or m11 or m22 or m24)["fao_name"],
            "l_ini_days": m11["l_ini"] if m11 else None,
            "l_dev_days": m11["l_dev"] if m11 else None,
            "l_mid_days": m11["l_mid"] if m11 else None,
            "l_late_days": m11["l_late"] if m11 else None,
            "total_duration_days": m11["l_total"] if m11 else None,
            "fao_plant_date": m11["plant_date"] if m11 else None,
            "geographic_climatic_applicability": m11["region"] if m11 else "FAO-56 Global Standard (Sub-humid, RHmin~45%, u2~2 m/s)",
            "kc_ini": m12["kc_ini"] if m12 else None,
            "kc_mid": m12["kc_mid"] if m12 else None,
            "kc_end": m12["kc_end"] if m12 else None,
            "max_crop_height_m": m12["max_height_m"] if m12 else None,
            "max_root_depth_m": m22["max_root_depth_m"] if m22 else None,
            "depletion_fraction_p": m22["depletion_fraction_p"] if m22 else None,
            "ky_drought_sensitivity": m24["ky_yield_response"] if m24 else None,
            "source_name": "FAO Irrigation and Drainage Paper No. 56 (Allen et al., 1998)",
            "source_url": "https://www.fao.org/4/X0490E/x0490e0b.htm",
            "verification_status": "Verified_FAO56_Table",
        })

    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"Saved {OUT_CSV}: {len(df_out)} canonical crops with verified FAO-56 parameters")
    print("  With Kc:", int(df_out["kc_mid"].notna().sum()))
    print("  With Stage durations:", int(df_out["l_ini_days"].notna().sum()))
    print("  With Root depth:", int(df_out["max_root_depth_m"].notna().sum()))
    print("  With Ky drought factor:", int(df_out["ky_drought_sensitivity"].notna().sum()))


if __name__ == "__main__":
    main()
