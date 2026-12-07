"""Evaluate cultivation-record baselines without using realized future features."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.crop_recommendation.india_recommender import _history_score, _history_support
from backend.crop_recommendation.local_evidence import history_data

METHODS = ("national_season_frequency", "state_season_frequency", "district_persistence")
DEVELOPMENT_YEARS = range(2010, 2013)
TEST_YEARS = range(2013, 2016)
FOLDS = 5


def district_fold(state, district):
    digest = hashlib.sha256(f"{state}:{district}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % FOLDS


def _top_k(counts, k):
    return [crop for crop, _ in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:k]]


def _train(records, year, fold, k):
    national, state, local = defaultdict(Counter), defaultdict(Counter), defaultdict(dict)
    for state_name, district, season, recorded_year, crops in records:
        if recorded_year >= year or (fold is not None and district_fold(state_name, district) == fold):
            continue
        national[season].update(crops)
        state[state_name, season].update(crops)
        local[state_name, district, season][recorded_year] = crops
    national_rankings = {season: _top_k(counts, k) for season, counts in national.items()}
    state_rankings = {scope: _top_k(counts, k) for scope, counts in state.items()}
    local_rankings = {}
    for scope, archive in local.items():
        years = sorted(archive)[-10:]
        crop_years = defaultdict(list)
        for record_year in years:
            for crop in archive[record_year]:
                crop_years[crop].append(record_year)
        local_rankings[scope] = _top_k(
            {crop: _history_score(history, years, year, False) * _history_support(history, year)
             for crop, history in crop_years.items()}, k,
        )
    return national_rankings, state_rankings, local_rankings


def _metrics(predictions, actual, k):
    hits = [int(crop in actual) for crop in predictions]
    discounted = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(actual), k)))
    return {
        "precision_at_k": sum(hits) / k, "recall_at_k": sum(hits) / len(actual), "ndcg_at_k": discounted / ideal,
        "mean_reciprocal_rank_at_k": next((1 / (rank + 1) for rank, hit in enumerate(hits) if hit), 0),
        "top_1_hit_rate": hits[0] if hits else 0,
        "top_3_hit_rate": int(any(hits[:3])),
        "query_coverage": int(bool(predictions)),
    }


def evaluate(records, years, *, grouped, k):
    totals = defaultdict(Counter)
    query_count = 0
    query_districts = set()
    per_year = Counter()
    recommended = defaultdict(set)
    for year in years:
        for fold in range(FOLDS) if grouped else (None,):
            national, state, local = _train(records, year, fold, k)
            for state_name, district, season, recorded_year, crops in records:
                if recorded_year != year or (fold is not None and district_fold(state_name, district) != fold):
                    continue
                query_count += 1
                per_year[year] += 1
                query_districts.add((state_name, district))
                predictions = (national.get(season, []), state.get((state_name, season), []),
                               local.get((state_name, district, season), []))
                for method, candidates in zip(METHODS, predictions):
                    totals[method].update(_metrics(candidates, crops, k))
                    recommended[method].update(candidates)
    return {
        "queries": query_count, "districts": len(query_districts), "queries_per_year": dict(per_year),
        "metrics": {method: {**{metric: round(value / query_count, 5) for metric, value in values.items()},
                             "distinct_crops_recommended": len(recommended[method])}
                    for method, values in totals.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a small JSON benchmark summary.")
    options = parser.parse_args()
    frame = history_data()
    eligible = frame.dropna(subset=["_crop"])
    grouped = eligible.groupby(["_state", "_district", "_season", "Crop_Year"])["_crop"].agg(frozenset)
    records = [(*scope[:3], int(scope[3]), crops) for scope, crops in grouped.items()]
    if not records:
        parser.error("The historical occurrence archive is unavailable.")
    k = 5
    result = {
        "target": "A positive-area crop record in the subsequent district-season-year archive.",
        "limitations": ["Measures reported cultivation occurrence. No yield, crop success, causal effect, or probability is estimated.",
                        "Archive gaps can affect both observed positives and apparent negatives.",
                        "Grouped evaluation holds all records from the test districts out of training. A local-only method abstains there.",
                        "This compares occurrence baselines. No results from this benchmark promote a serving ML model."],
        "source": frame.attrs["source"], "source_sha256": frame.attrs["sha256"], "k": k,
        "development_rolling": evaluate(records, DEVELOPMENT_YEARS, grouped=False, k=k),
        "test_rolling": evaluate(records, TEST_YEARS, grouped=False, k=k),
        "test_rolling_grouped": evaluate(records, TEST_YEARS, grouped=True, k=k),
    }
    payload = json.dumps(result, indent=2)
    if options.output:
        options.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
