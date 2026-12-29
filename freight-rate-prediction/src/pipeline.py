"""Shared cleaning, features and model."""
import numpy as np
import pandas as pd
import lightgbm as lgb

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
BASE = ["distance", "weight", "equipment", "market_index", "market_day", "dow",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]

NO_MARKET = [f for f in BASE if not f.startswith("market")]


def load(path):
    return pd.read_csv(path, parse_dates=["date"])


def clean(df):
    """Fix inputs without ever using the target."""
    df = df.copy()
    df["weight"] = df["weight"].abs()  # negative weights look like sign errors
    # market_index is a noisy daily value: use the same day's median, also to fill gaps
    df["market_day"] = df.groupby("date")["market_index"].transform("median")
    df["market_index"] = df["market_index"].fillna(df["market_day"])
    df["dow"] = df["date"].dt.dayofweek
    df["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT)
    return df


def drop_bad_labels(df, limit=0.4):
    """Remove training rows far from the typical rate for their distance and equipment."""
    log_rpm = np.log(df["posted_rate"] / df["distance"])
    bins = pd.qcut(df["distance"], 20, labels=False, duplicates="drop")
    typical = log_rpm.groupby([bins, df["equipment"]], observed=True).transform("median")
    return df[(log_rpm - typical).abs() <= limit]


def fit(train, features=BASE):
    """Predict log rate per mile with an outlier-resistant (L1) loss."""
    train = drop_bad_labels(train)
    model = lgb.LGBMRegressor(objective="mae", n_estimators=2000, learning_rate=0.02,
                              num_leaves=31, min_child_samples=50, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                              random_state=42, verbose=-1)
    model.fit(train[features], np.log(train["posted_rate"] / train["distance"]))
    return model


def predict(model, df, features=BASE):
    return np.exp(model.predict(df[features])) * df["distance"].to_numpy()
