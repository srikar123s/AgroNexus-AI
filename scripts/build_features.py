"""Build validated climate/soil/historical feature datasets without future leakage."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_engineering import build_feature_datasets


def main() -> None:
    suit_df, prod_df, audit_df = build_feature_datasets()
    print(f"Suitability panel rows: {len(suit_df):,} | positives: {int(suit_df['label'].sum()):,}")
    print(f"Productivity regression rows: {len(prod_df):,}")
    print(f"Feature audit rows: {len(audit_df)}")


if __name__ == "__main__":
    main()
