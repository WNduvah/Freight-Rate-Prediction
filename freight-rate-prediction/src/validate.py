"""Time-ordered validation and an unseen-city test."""
import numpy as np
import pandas as pd
from pipeline import BASE, NO_MARKET, load, clean, drop_bad_labels, fit, predict

data = clean(load("data/train_test.csv"))
folds = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]


def scores(y, p):
    e = np.abs(y - p)
    return {"MAE": e.mean(), "MedAE": e.median(), "MedAPE%": (e / y).median() * 100,
            "RMSE": np.sqrt((e ** 2).mean())}


def baseline(tr, te):
    tr = drop_bad_labels(tr)
    rpm = (tr.posted_rate / tr.distance).groupby(tr.equipment, observed=True).median()
    return te.distance * te.equipment.astype(str).map(rpm.to_dict()).astype(float)


candidates = {
    "baseline: distance x equipment rate": baseline,
    "lightgbm": lambda tr, te: predict(fit(tr), te),
    "lightgbm + quote_signal": lambda tr, te: predict(
        fit(tr, BASE + ["quote_signal"]), te, BASE + ["quote_signal"]),
    "lightgbm without market_index": lambda tr, te: predict(
        fit(tr, NO_MARKET), te, NO_MARKET),
    "blend (with + without market_index)": lambda tr, te: (
        predict(fit(tr), te) + predict(fit(tr, NO_MARKET), te, NO_MARKET)) / 2,
    "lightgbm, daily market_index only": lambda tr, te: predict(
        fit(tr, [f for f in BASE if f != "market_index"]), te,
        [f for f in BASE if f != "market_index"]),
}

rows = []
for start, end in folds:
    tr = data[data.date < start]
    te = data[(data.date >= start) & (data.date < end)]
    for name, fn in candidates.items():
        rows.append({"model": name, "fold": start[:7], **scores(te.posted_rate, fn(tr, te))})
res = pd.DataFrame(rows)
print(res.round(2).to_string(index=False))
print(res.drop(columns="fold").groupby("model").mean().round(2).to_string())

# Unseen cities: validation.csv contains cities that the training data lacks.
cities = np.random.default_rng(42).choice(sorted(data.pickup.unique()), 8, replace=False)
touch = data.pickup.isin(cities) | data.delivery.isin(cities)
tr = data[(data.date < "2025-09-01") & ~touch]
te = data[(data.date >= "2025-09-01") & touch]
print("\nunseen cities:", {k: round(float(v), 2) for k, v in scores(te.posted_rate, (predict(fit(tr), te) + predict(fit(tr, NO_MARKET), te, NO_MARKET)) / 2).items()})
