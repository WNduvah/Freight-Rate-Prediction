"""Train on all labelled data, then write both prediction files."""
import pandas as pd
from pipeline import BASE, NO_MARKET, load, clean, fit, predict

train = clean(load("data/train_test.csv"))
val_raw = load("data/validation.csv")
val = clean(val_raw)
models = [(fit(train, f), f) for f in (BASE, NO_MARKET)]


def blend(df):
    return sum(predict(m, df, f) for m, f in models) / len(models)


template = pd.read_csv("data/validation_predictions_template.csv")
preds = pd.Series(blend(val), index=val.load_id)
template["predicted_rate"] = template.load_id.map(preds).round(2)
template.to_csv("validation_predictions.csv", index=False)

# The December file lacks coordinates and market_index: look them up from the other inputs.
dec = load("data/december_chart_inputs.csv")
x = dec.drop(columns="predicted_rate")
both = pd.concat([train, val])
for side in ("pickup", "delivery"):
    coords = both.groupby(side)[[f"{side}_lat", f"{side}_lon"]].first()
    x = x.join(coords, on=side)
x["market_index"] = x.date.map(val_raw.groupby("date").market_index.median())
x = clean(x)
dec["predicted_rate"] = blend(x).round(2)
dec["date"] = dec.date.dt.strftime("%Y-%m-%d")
dec.to_csv("data/december_chart_inputs.csv", index=False)
print(template.predicted_rate.describe().round(2))
print(dec.predicted_rate.describe().round(2))
