"""Run the Section 8 matched B00/B10/B01/B11 validation experiment and print JSON results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.patent_v3.evaluation import run_matched_validation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Section 8 matched B00-B11 validation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--null-world", action="store_true")
    args = parser.parse_args()

    report = run_matched_validation(seed=args.seed, replicates=args.replicates, null_world=args.null_world)
    print(json.dumps({k: v for k, v in report.items() if k != "replicates_detail"}, indent=2))


if __name__ == "__main__":
    main()
