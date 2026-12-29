"""Writes report.docx, using the December chart created by score.py."""
from pathlib import Path
from docx import Document
from docx.shared import Inches

chart = Path("scorer_results/candidate_december.png")
if not chart.is_file():
    raise SystemExit("Run score.py first: scorer_results/candidate_december.png is missing.")

d = Document()
H = lambda text: d.add_heading(text, 1)
P = d.add_paragraph


def B(*items):
    for item in items:
        d.add_paragraph(item, style="List Bullet")


def table(rows):
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Light Grid Accent 1"
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            t.cell(i, j).text = value


d.add_heading("Freight Rate Prediction: Validation Approach and Results", 0)

H("1. The data")
P("I had 48,000 labelled loads from January to October 2025, and 12,000 loads from November and December 2025 to predict. Because the loads I need to predict come after all the labelled ones, I treated this as a forecasting problem.")

H("2. How I split and validated")
P("I did not use a random split. It would let the model train on loads from the same days it is tested on, which would make the scores look better than real performance. Instead I used three expanding-window folds, always training on the past and testing on the two months that follow.")
table([["Fold", "Train", "Test"],
       ["1", "January to April", "May and June"],
       ["2", "January to June", "July and August"],
       ["3", "January to August", "September and October"]])
P("About 12% of the loads to be predicted involve a city that is not in the training data. To test this, I also held out eight cities: I trained on January to August without any load touching them, then tested on September and October loads that did.")
P("The test folds keep every row, including prices that look wrong. I only removed suspect prices from the rows used for fitting. After choosing the approach, I refitted on all ten months before predicting.")

H("3. Data-quality issues")
B("Negative weights (292 training rows, 145 validation rows): I assumed a sign error and made them positive.",
  "Missing weight: LightGBM handles it directly. Missing market_index: I used the median for the same day.",
  "Implausible rates per mile: I removed 677 training rows that were far from the typical rate for their distance band and equipment.",
  "quote_signal: its rank correlation with rate per mile is about +0.97 in some months, -0.96 in others and near zero in August. November and December look like August in how it relates to distance, so I excluded it.")

H("4. Model and results")
P("I predict the log of rate per mile with LightGBM, using an absolute-error loss, then multiply by distance. The final prediction is the average of one model with market_index and one without, because neither was better in every period.")
table([["Model (average of the 3 folds)", "MAE ($)", "Median error (%)", "RMSE ($)"],
       ["Baseline: distance × equipment rate", "219.35", "6.85", "662.59"],
       ["LightGBM with market_index", "132.84", "3.07", "638.70"],
       ["LightGBM without market_index", "133.98", "3.07", "638.85"],
       ["LightGBM blend (final)", "124.16", "2.71", "636.14"]])
P("On the held-out cities the final blend had an MAE of $136.")
P("I also tried ridge regression, random forest, XGBoost, CatBoost, HistGradientBoosting and a neural network with light or no tuning. The results were close. A blend of two ordinary linear regressions performed about the same as my LightGBM blend ($124). I kept LightGBM because it handles missing values directly and can learn curves and interactions without my having to specify them, but I do not claim it is clearly better.")

H("5. Limitations")
B("I chose the blend using the same folds that report its score, so $124 may be slightly optimistic.",
  "RMSE is much higher than MAE because of a few very large errors on prices that look wrong.",
  "There is no November or December history, so I cannot model season. The December chart mainly reflects day-of-week and the daily market value, not a seasonal forecast.")

H("6. December prediction chart")
P("Produced by the provided score.py for Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb.")
d.add_picture(str(chart), width=Inches(6))
d.save("report.docx")
print("Wrote report.docx")
