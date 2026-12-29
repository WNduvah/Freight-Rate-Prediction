# Freight Rate Prediction

Predicts the rate of freight loads for November and December 2025 from loads dated January to October 2025.

## Approach
- Target: log of rate per mile, multiplied back by distance
- Model: average of two LightGBM models (with and without `market_index`)
- Validation: three time-ordered folds and an unseen-city test
- Result: average MAE $124 across the folds (baseline $219); $136 on held-out cities

## Setup
Python 3.11 or 3.12. On macOS, LightGBM may also need `brew install libomp`.

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    python -m pip install -r requirements.txt

Place the provided files in `data/` (not committed): `train_test.csv`, `validation.csv`,
`validation_predictions_template.csv`, `december_chart_inputs.csv`. Place `score.py` in the root.

## Run
    python src/explore.py        # data-quality findings
    python src/validate.py       # validation results
    python src/predict.py        # writes validation_predictions.csv and fills the December file
    python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
    python src/build_report.py   # writes report.docx with the chart from score.py

Optional model comparison:

    python -m pip install -r requirements-compare.txt
    python src/compare_models.py

## Files
| File | Purpose |
|---|---|
| `src/pipeline.py` | Cleaning, features and model |
| `src/validate.py` | Time-ordered and unseen-city validation |
| `src/predict.py` | Final training and predictions |
| `src/explore.py` | Data checks |
| `src/compare_models.py` | Other model families |
| `src/build_report.py` | Report |
| `validation_predictions.csv` | Final predictions |
