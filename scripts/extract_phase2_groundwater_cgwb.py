"""
Phase 2D Task 5: Extract & Verify CGWB Dynamic Ground Water Resources of India (2025)
from data/raw/phase2/groundwater/GWRA_2025.pdf:
  - Annexure I (State-wise, bcm)
  - Annexure II (District-wise, Ham + Stage of Extraction %)

Outputs:
  - data/staging_phase2/groundwater/cgwb_state_groundwater_2025.csv
  - data/staging_phase2/groundwater/cgwb_district_groundwater_2025.parquet
  - data/staging_phase2/groundwater/cgwb_district_groundwater_2025.csv
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd
import PyPDF2

ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = ROOT / "data" / "raw" / "phase2" / "groundwater" / "GWRA_2025.pdf"
OUT_DIR = ROOT / "data" / "staging_phase2" / "groundwater"

NUM_COLS = [
    "recharge_monsoon_rain",
    "recharge_monsoon_other",
    "recharge_nonmonsoon_rain",
    "recharge_nonmonsoon_other",
    "total_annual_recharge",
    "total_natural_discharges",
    "annual_extractable_resource",
    "extraction_irrigation",
    "extraction_industrial",
    "extraction_domestic",
    "total_annual_extraction",
    "domestic_allocation_2025",
    "net_gw_availability_future",
    "stage_of_extraction_pct",
]


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


def parse_annexure_rows(pages_text: list[str], is_district: bool) -> list[dict]:
    records = []
    cur_state = ""
    # Join lines where district name wrapped onto next line before numbers
    buf = ""
    for txt in pages_text:
        # Detect state header in uppercase at bottom/top of page (in Annexure II, state name appears in ALL CAPS)
        for line in txt.splitlines():
            s = line.strip()
            if not s:
                continue
            # Skip headers/footers
            if any(k in s.lower() for k in [
                "national compilation", "dynamic ground water", "recharge from",
                "1 2 3 4 5", "annexure", "total ", "grand total", "s.no", "name of"
            ]):
                continue
            if is_district and s.isupper() and len(s) > 2 and not re.search(r"\d", s):
                # State name header on page
                cur_state = s.title()
                continue

            # Match: <sno><Name> <14 numbers>
            candidate = (buf + " " + s).strip() if buf else s
            m = re.match(r"^(\d+)\s*([A-Za-z][A-Za-z\s\.\-\&\(\)/']+?)\s+((?:-?\d+(?:\.\d+)?\s+){13}-?\d+(?:\.\d+)?)\s*$", candidate)
            if m:
                buf = ""
                name = " ".join(m.group(2).split())
                nums = [float(x) for x in m.group(3).split()]
                rec = {
                    "state": cur_state if is_district else name,
                    "state_key": slugify(cur_state if is_district else name),
                    "district": name if is_district else None,
                    "district_key": slugify(name) if is_district else None,
                    "unit": "Ham" if is_district else "bcm",
                    "assessment_year": 2025,
                    "source_name": "CGWB Dynamic Ground Water Resources of India 2025",
                    "source_url": "https://cgwb.gov.in/GWRA/GWRA_2025.pdf",
                }
                for col, val in zip(NUM_COLS, nums):
                    rec[col] = val
                records.append(rec)
            else:
                # Check if line starts with S.No + partial name (wrapped)
                if re.match(r"^\d+\s*[A-Za-z]", s) and len(re.findall(r"-?\d+\.\d+", s)) < 14:
                    buf = s
                else:
                    buf = ""
    return records


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_bytes = PDF_PATH.read_bytes().lstrip(b"\r\n")
    reader = PyPDF2.PdfReader(io.BytesIO(raw_bytes), strict=False)

    # Annexure I: PDF pages 169-170 (0-indexed 168-169)
    ann1_texts = [(reader.pages[p].extract_text() or "") for p in range(168, 170)]
    st_recs = parse_annexure_rows(ann1_texts, is_district=False)
    df_st = pd.DataFrame(st_recs)
    df_st.to_csv(OUT_DIR / "cgwb_state_groundwater_2025.csv", index=False)

    # Annexure II: PDF pages 173-210 (0-indexed 172-209)
    ann2_texts = [(reader.pages[p].extract_text() or "") for p in range(172, 210)]
    dist_recs = parse_annexure_rows(ann2_texts, is_district=True)
    df_dist = pd.DataFrame(dist_recs)

    # Verify Stage of Extraction consistency
    valid = df_dist[df_dist["annual_extractable_resource"] > 0].copy()
    calc_stage = valid["total_annual_extraction"] / valid["annual_extractable_resource"] * 100.0
    max_diff = float((calc_stage - valid["stage_of_extraction_pct"]).abs().max())

    df_dist.to_parquet(OUT_DIR / "cgwb_district_groundwater_2025.parquet", index=False)
    df_dist.to_csv(OUT_DIR / "cgwb_district_groundwater_2025.csv", index=False)

    print(f"State-wise Annexure I: {len(df_st)} states/UTs")
    print(f"District-wise Annexure II: {len(df_dist)} districts across {df_dist['state'].nunique()} states/UTs")
    print(f"Max Stage-of-Extraction math diff: {max_diff:.4f}%")
    print(f"Stage of Extraction summary: min={df_dist['stage_of_extraction_pct'].min():.2f}%, median={df_dist['stage_of_extraction_pct'].median():.2f}%, max={df_dist['stage_of_extraction_pct'].max():.2f}%")


if __name__ == "__main__":
    main()
