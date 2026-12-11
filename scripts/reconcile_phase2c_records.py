"""
Phase 2D Task 0: Mutually Exclusive Record Reconciliation for Phase 2C (44,534,617 raw records).
Outputs:
  - MARKET_PRICE_RECORD_RECONCILIATION.csv
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AG_JSON = Path(r"C:\Users\srikar\.gemini\antigravity\brain\c85c161e-ebb8-41db-8f5f-20d063896789\scratch\agmarknet_commodities_2016_2026.json")
MAP_CSV = ROOT / "MARKET_COMMODITY_MAPPING.csv"
STATS_JSON = ROOT / "data" / "staging_phase2" / "market_prices" / "quality_audit_stats.json"
OUT_CSV = ROOT / "MARKET_PRICE_RECORD_RECONCILIATION.csv"


def main() -> None:
    ag = pd.DataFrame(json.loads(AG_JSON.read_text(encoding="utf-8")))
    cmap = pd.read_csv(MAP_CSV)
    stats = json.loads(STATS_JSON.read_text(encoding="utf-8"))["totals"]

    ag["Commodity_Code"] = ag["Commodity_Code"].astype(int)
    raw_total = int(ag["rows"].sum())

    # Active mappings vs Processed product mismatch
    active = cmap[~cmap["Mapping Status"].isin(["Processed product mismatch", "Unsupported"])].copy()
    active["Commodity_Code"] = active["Commodity Code"].astype(int)
    active_keys = set(zip(active["Original Commodity"], active["Commodity_Code"]))

    proc = cmap[cmap["Mapping Status"] == "Processed product mismatch"].copy()
    proc["Commodity_Code"] = proc["Commodity Code"].astype(int)
    proc_keys = set(zip(proc["Original Commodity"], proc["Commodity_Code"]))

    ambig_keys = set(
        zip(
            active[active["Mapping Status"] == "Ambiguous mapping"]["Original Commodity"],
            active[active["Mapping Status"] == "Ambiguous mapping"]["Commodity_Code"],
        )
    )
    conv_keys = set(
        zip(
            active[active["Mapping Status"] == "Verified mapping requiring unit conversion"]["Original Commodity"],
            active[active["Mapping Status"] == "Verified mapping requiring unit conversion"]["Commodity_Code"],
        )
    )

    ag["key"] = list(zip(ag["Commodity"], ag["Commodity_Code"]))
    mapped_raw = int(ag[ag["key"].isin(active_keys)]["rows"].sum())
    proc_raw = int(ag[ag["key"].isin(proc_keys) & ~ag["key"].isin(active_keys)]["rows"].sum())
    unsup_raw = int(ag[~ag["key"].isin(active_keys) & ~ag["key"].isin(proc_keys)]["rows"].sum())

    # Verify mutually exclusive partition of raw_total
    assert mapped_raw + proc_raw + unsup_raw == raw_total, (mapped_raw, proc_raw, unsup_raw, raw_total)
    assert mapped_raw == stats["mapped_rows"], (mapped_raw, stats["mapped_rows"])

    # Within mapped_raw: clean vs quarantined
    clean_total = int(stats["clean_rows"])
    quar_nonpos = int(stats["quarantine_reasons"].get("non_positive_or_null_price", 0))
    quar_extreme = int(stats["quarantine_reasons"].get("extreme_outlier_gt_200k", 0))
    exact_dups = int(stats["exact_dups_removed"])
    assert clean_total + quar_nonpos + quar_extreme + exact_dups == mapped_raw

    # Split clean_total mutually exclusively across Direct, Unit-Conversion, and Ambiguous
    # Count quarantined rows per mapping category from quarantined parquets
    quar_dir = ROOT / "data" / "staging_phase2" / "market_prices" / "quarantined"
    quar_ambig = 0
    quar_conv = 0
    for qf in sorted(quar_dir.glob("year=*.parquet")):
        qdf = pd.read_parquet(qf, columns=["original_commodity", "commodity_code"])
        qkeys = list(zip(qdf["original_commodity"], qdf["commodity_code"].astype(int)))
        quar_ambig += sum(1 for k in qkeys if k in ambig_keys)
        quar_conv += sum(1 for k in qkeys if k in conv_keys)

    ambig_raw = int(ag[ag["key"].isin(ambig_keys)]["rows"].sum())
    conv_raw = int(ag[ag["key"].isin(conv_keys)]["rows"].sum())
    clean_ambig = ambig_raw - quar_ambig
    clean_conv = conv_raw - quar_conv
    clean_direct = clean_total - clean_ambig - clean_conv

    rows = [
        {
            "category": "Accepted — Verified Direct Mapping",
            "disposition": "Staged Clean",
            "record_count": clean_direct,
            "pct_of_raw": round(clean_direct / raw_total * 100, 4),
            "notes": "Clean INR/Quintal records for 64 direct-mapped canonical crops",
        },
        {
            "category": "Accepted — Verified Mapping Requiring Unit Conversion",
            "disposition": "Staged Clean",
            "record_count": clean_conv,
            "pct_of_raw": round(clean_conv / raw_total * 100, 4),
            "notes": "Paddy (rice), Cotton (kapas->lint 170kg bale), Jute (180kg bale)",
        },
        {
            "category": "Accepted (Flagged) — Ambiguous Mapping",
            "disposition": "Staged Clean (Flagged)",
            "record_count": clean_ambig,
            "pct_of_raw": round(clean_ambig / raw_total * 100, 4),
            "notes": "Coconut (mixed INR/Qtl & INR/1000 Nuts), Ginger (Green), Turmeric, Cashewnuts, Coffee, Tea",
        },
        {
            "category": "Quarantined — Invalid Observations (Non-Positive or Null Price)",
            "disposition": "Quarantined",
            "record_count": quar_nonpos,
            "pct_of_raw": round(quar_nonpos / raw_total * 100, 4),
            "notes": "Min/Max/Modal <= 0 or NaN; never imputed as 0",
        },
        {
            "category": "Quarantined — Extreme Price Outliers (> 200,000 INR/Qtl)",
            "disposition": "Quarantined",
            "record_count": quar_extreme,
            "pct_of_raw": round(quar_extreme / raw_total * 100, 4),
            "notes": "Modal price > 200,000 INR/Qtl separated for manual review",
        },
        {
            "category": "Quarantined — Exact Duplicate Removals",
            "disposition": "Removed",
            "record_count": exact_dups,
            "pct_of_raw": round(exact_dups / raw_total * 100, 4),
            "notes": "0 exact duplicate rows found",
        },
        {
            "category": "Excluded — Processed-Product Mismatches",
            "disposition": "Excluded",
            "record_count": proc_raw,
            "pct_of_raw": round(proc_raw / raw_total * 100, 4),
            "notes": "14 processed/milled/by-product commodities (milled Rice, Sugar, Copra, Dals, Green Chilli, etc.)",
        },
        {
            "category": "Excluded — Unsupported Non-Catalog Commodities",
            "disposition": "Excluded",
            "record_count": unsup_raw,
            "pct_of_raw": round(unsup_raw / raw_total * 100, 4),
            "notes": "AGMARKNET commodities outside the 74-crop canonical catalog (e.g. Arecanut, Bottle Gourd, Fish, etc.)",
        },
    ]

    rdf = pd.DataFrame(rows)
    total_reconciled = int(rdf["record_count"].sum())
    assert total_reconciled == raw_total, (total_reconciled, raw_total)
    rdf.to_csv(OUT_CSV, index=False)
    print(rdf.to_string(index=False))
    print(f"\nRECONCILED TOTAL: {total_reconciled:,} == RAW TOTAL: {raw_total:,} (EXACT MATCH)")


if __name__ == "__main__":
    main()
