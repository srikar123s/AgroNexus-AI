"""Prepare cleaned historical + district climate/soil readiness artifacts."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_project import main as run_audit
from scripts.build_features import main as run_features


def main() -> None:
    run_audit()
    run_features()


if __name__ == "__main__":
    main()
