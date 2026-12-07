"""Write a local, path-only audit of source files, datasets and archives."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
GENERATED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
                  ".audit", "dist", "dist-ssr"}
SOURCE_SUFFIXES = {".py", ".jsx", ".js", ".css", ".json", ".sql", ".md", ".txt", ".svg", ".html"}
RUNTIME_DATA = {
    "data/agronexus_ecocrop_final_82_crops_with_npk1.csv.xlsx": ["backend/crop_recommendation/catalog.py", "scripts/build_crop_recommender.py"],
    "data/processed/crop_climate_integrated_2000_2015.parquet": ["backend/crop_recommendation/local_evidence.py", "scripts/evaluate_crop_history.py", "scripts/prepare_crop_yield.py"],
    "data/processed/district_climate_features_weighted_2000_2024.parquet": ["backend/crop_recommendation/local_evidence.py", "scripts/build_crop_recommender.py"],
    "backend/crop_recommendation/data/agronexus_district_soil_master_v3.csv": ["backend/crop_recommendation/local_evidence.py", "backend/services/evidence_providers.py"],
    "backend/crop_recommendation/data/agronexus_village_soil_master_v4.csv": ["backend/crop_recommendation/local_evidence.py", "backend/services/evidence_providers.py"],
    "backend/crop_recommendation/data/district_crosswalk.json": ["backend/crop_recommendation/local_evidence.py"],
    "backend/data/cultivation_templates.json": ["backend/services/cultivation.py"],
}
OFFLINE_DATA = {
    "data/crop_production_history.csv": ["backend/crop_recommendation/local_evidence.py", "scripts/clean_crop_production.py"],
    "data/soil-nutrient-analysis.csv": ["backend/services/evidence_providers.py", "scripts/build_district_soil_features.py", "scripts/build_soil_feature_audit.py"],
    "data/boundaries/district_nwic.GeoJSON": ["scripts/process.py"],
}


def git_paths(*args):
    output = subprocess.check_output(["git", *args], cwd=ROOT)
    return {path for path in os.fsdecode(output).split("\0") if path}


def files():
    for base, directories, names in os.walk(ROOT, followlinks=False):
        directories[:] = sorted(set(directories) - GENERATED_DIRS)
        for name in sorted(names):
            yield Path(base, name)


def role(path):
    if path in RUNTIME_DATA:
        return "runtime reference", True, True, False, path.endswith((".parquet", "_master_v3.csv", "_master_v4.csv"))
    if path in OFFLINE_DATA:
        return "source dataset", False, True, False, False
    if path.startswith("archive/"):
        return "preserved archive", False, False, False, None
    if path.startswith("models/"):
        return "experimental checkpoint", False, False, False, True
    if path.startswith("data/processed/"):
        return "derived data or audit output", False, None, False, True
    if path.startswith("data/"):
        return "local research data", False, True, False, None
    if path.startswith("backend/crop_recommendation/weather_cache/") or path.endswith((".db", ".db-wal", ".db-shm")):
        return "local generated state", False, False, False, True
    if path.startswith("backend/crop_recommendation/data/"):
        return "preserved dataset or auxiliary aggregate", False, None, False, None
    if path.startswith("docs/project_review/") and path.endswith(("third_pass_reference.py", "third_pass_profile.json")):
        return "offline research contract", False, False, True, False
    if path.startswith(("docs/", "reports/")) or path.lower().endswith(".md"):
        return "project documentation or report", False, False, True, None
    if path.startswith(("tests/", "scripts/")):
        return "validation or processing utility", False, path.startswith("scripts/"), True, False
    if path.startswith(("frontend/src/pages/", "frontend/src/layouts/")):
        return "preserved UI component", None, False, True, False
    if path.startswith(("backend/", "frontend/src/", "frontend/public/")):
        return "application source or static asset", True, False, True, False
    return "configuration, local file or build manifest", None, False, True, path.endswith("package-lock.json")


def inventory():
    tracked = git_paths("ls-files", "-z")
    candidates = git_paths("ls-files", "-o", "--exclude-standard", "-z")
    paths = {file.relative_to(ROOT).as_posix(): file for file in files()}
    references = {}
    for name, file in paths.items():
        if name.startswith(("backend/", "frontend/", "scripts/", "tests/", "docs/")) and file.suffix in SOURCE_SUFFIXES:
            if file.stat().st_size < 300_000:
                references[name] = file.read_text(encoding="utf-8", errors="replace")
    references_by_path = defaultdict(set)
    for name in paths:
        references_by_path[name].update(RUNTIME_DATA.get(name, OFFLINE_DATA.get(name, [])))
        basename = Path(name).name
        if len(basename) > 5 and not name.startswith("archive/"):
            references_by_path[name].update(source for source, content in references.items()
                                            if source != name and basename in content)
    for name, file in sorted(paths.items()):
        purpose, runtime, training, development, generated = role(name)
        status = "tracked" if name in tracked else "candidate" if name in candidates else "ignored"
        dependents = sorted(references_by_path[name])
        yield {
            "path": name, "bytes": file.lstat().st_size, "purpose": purpose,
            "runtime": runtime, "training_or_offline": training, "development": development, "generated": generated,
            "git": status, "recommendation": "keep local" if status == "ignored" else "track",
            "destination": name,
            "usage": "referenced" if dependents else "runtime" if runtime else "preserved or review",
            "reason": "root and nested ignore policy" if status == "ignored" else purpose,
            "reference_matches": dependents,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "archive/.audit/file-inventory.json")
    options = parser.parse_args()
    rows = list(inventory())
    counts = dict(Counter(row["git"] for row in rows))
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps({"counts": counts, "files": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
