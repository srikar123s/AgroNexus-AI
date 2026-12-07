# Crop Recommendation Model Comparison

## Validation design

The available historical production data was split temporally: training through 2011 and test years 2012-2015. This avoids future production records influencing the historical-frequency baseline or annual climate aggregation.

## Results

| Method | District-season groups | Precision at 5 | Recall at 5 | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Historical-frequency baseline | 1,878 | 0.750 | 0.682 | Agreement with subsequently recorded cultivation. |
| Annual climate-only environmental ranking | 1,878 | 0.139 | 0.097 | Agreement with subsequently recorded cultivation. |

The historical-frequency baseline is materially stronger on this evaluation. Annual temperature and rainfall are retained as transparent agronomic eligibility/suitability evidence because recorded cultivation alone is not proof of present suitability.

## Current final architecture

Use the data-backed transparent hybrid ranker exposed by
`backend/crop_recommendation/india_recommender.py`:

1. Use the canonical 79-crop catalog, including temperature, rainfall, pH, growth-cycle,
   and N/P/K reference columns.
2. Apply season-specific observed climate features and recent 2015-2024 climate as a
   planning baseline; this is not a future climate forecast.
3. Add local district/season production evidence, median/mean yield context, observation
   count, and observed years.
4. Compare catalog N/P/K demand ranks with Soil Health Card low/medium/high categories.
   Category shares and sample counts are not converted into nutrient concentrations.
5. Evaluate a `HistGradientBoostingRegressor` with a 2011/2012 temporal split. The model
   is gated out of ranking when held-out R2 is non-positive; the current model is therefore
   reported as evaluated but not deployed.
6. Report climate variability, coverage, historical district match, model status, and
   limitations with every recommendation.
7. Keep budget and land area outside agronomic suitability ranking.

The score is a hybrid suitability ranking score, not a probability or guaranteed yield. The
existing Wheat Rabi yield-ratio pilot is excluded from final ranking because source production
and area units remain unverified. Missing location evidence produces a limited-confidence
result; the engine does not substitute another district or fabricate farmer soil measurements.
The direct Open-Meteo weather endpoint returns units, coordinates, timestamp, cache/freshness
state, and a six-hour precipitation-probability window. Name-only location requests use the
regional estimate when a verified coordinate cannot be obtained.
