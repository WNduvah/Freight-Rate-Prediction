"""Reproduces the data-quality findings quoted in the report."""
import numpy as np
from pipeline import load, drop_bad_labels

train, val = load("data/train_test.csv"), load("data/validation.csv")
print("train", train.date.min().date(), "to", train.date.max().date(), len(train))
print("validation", val.date.min().date(), "to", val.date.max().date(), len(val))
for name, d in (("train", train), ("validation", val)):
    print(name, "negative weights:", (d.weight < 0).sum(), "missing weight:", d.weight.isna().sum(),
          "missing market_index:", d.market_index.isna().sum())
print("suspect rates removed from training:", len(train) - len(drop_bad_labels(train)))
unseen = ~val.pickup.isin(train.pickup) | ~val.delivery.isin(train.delivery)
print("validation loads with a city not in training: %.1f%%" % (unseen.mean() * 100))
for name, d in (("train", train), ("validation", val)):
    for m, g in d.groupby(d.date.dt.month):
        extra = ""
        if "posted_rate" in g:
            extra = " corr with rate/mile %.2f" % g.quote_signal.corr(g.posted_rate / g.distance, method="spearman")
        print(name, "month", m, "quote_signal corr with distance %.2f" % g.quote_signal.corr(g.distance, method="spearman") + extra)
