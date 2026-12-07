"""Summarize recent crop ranking coverage from a local SQLite database."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def summarize(records):
    statuses, confidence, crops, districts, missing = (Counter() for _ in range(5))
    for row in records:
        snapshot = json.loads(row["payload"])
        statuses[snapshot["status"]] += 1
        location = snapshot["location"]
        districts[f"{location['state']} / {location['district']}"] += 1
        evidence = snapshot["evidence"]
        if evidence["soil"]["status"] == "unavailable":
            missing["soil_categories"] += 1
        if not evidence["history"]["rows"]:
            missing["seasonal_history"] += 1
        if evidence["climate"]["status"] == "unavailable":
            missing["historical_climate"] += 1
        if not evidence["model"]["deployed"]:
            missing["validated_model"] += 1
        for crop in snapshot["recommendations"]:
            if "rank" in crop:
                crops[crop["crop_id"]] += 1
                confidence[crop["confidence"]] += 1
    count = sum(statuses.values())
    return {
        "requests": count, "status_counts": statuses, "district_request_counts": districts,
        "ranked_crop_counts": crops, "ranked_confidence_counts": confidence,
        "missing_signal_fraction": {signal: value / count for signal, value in missing.items()},
        "model_error_and_drift": "unavailable_without_deployed_model_and_confirmed_targets",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--limit", type=int, default=1000)
    options = parser.parse_args()
    if not 1 <= options.limit <= 100_000:
        parser.error("--limit must be between 1 and 100000")
    with closing(sqlite3.connect(f"{options.database.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        snapshots = db.execute(
            "SELECT payload FROM crop_recommendation_audits ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (options.limit,),
        )
        print(json.dumps(summarize(snapshots), indent=2))


if __name__ == "__main__":
    main()
