"""Other model families on the same folds, features, cleaning and target (log rate per mile)."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from pipeline import BASE, load, clean, drop_bad_labels, fit, predict

data = clean(load("data/train_test.csv"))
folds = [("2025-05-01", "2025-07-01"), ("2025-07-01", "2025-09-01"), ("2025-09-01", "2025-11-01")]


def matrix(df):
    x = df[[f for f in BASE if f != "equipment"]].copy()
    for name in ("Dry Van", "Flatbed", "Reefer"):
        x[name] = (df["equipment"] == name).astype(int)
    x["log_distance"] = np.log(df["distance"])
    return x


def run(model, tr, te):
    tr = drop_bad_labels(tr)
    model.fit(matrix(tr), np.log(tr.posted_rate / tr.distance))
    return np.exp(model.predict(matrix(te))) * te.distance.to_numpy()


models = {
    "Ridge linear regression": lambda: make_pipeline(SimpleImputer(), StandardScaler(), Ridge()),
    "Random forest": lambda: make_pipeline(SimpleImputer(), RandomForestRegressor(
        n_estimators=300, min_samples_leaf=5, max_features=0.7, n_jobs=-1, random_state=42)),
    "Neural network (MLP)": lambda: make_pipeline(SimpleImputer(), StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(64, 64), early_stopping=True, max_iter=300, random_state=42)),
    "HistGradientBoosting": lambda: HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=2000, learning_rate=0.02, min_samples_leaf=50,
        early_stopping=False, random_state=42),
    "XGBoost": lambda: XGBRegressor(objective="reg:absoluteerror", n_estimators=2000,
        learning_rate=0.02, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42),
    "CatBoost": lambda: CatBoostRegressor(loss_function="MAE", iterations=3000,
        learning_rate=0.03, depth=6, random_seed=42, verbose=0),
}

rows = []
for start, end in folds:
    tr = data[data.date < start]
    te = data[(data.date >= start) & (data.date < end)]
    preds = {name: run(make(), tr, te) for name, make in models.items()}
    preds["LightGBM (single)"] = predict(fit(tr), te)
    for name, p in preds.items():
        e = np.abs(te.posted_rate - p)
        ok = te.index.isin(drop_bad_labels(te).index)
        rows.append({"model": name, "fold": start[:7], "MAE": e.mean(),
                     "MedAPE%": (e / te.posted_rate).median() * 100,
                     "RMSE": np.sqrt((e ** 2).mean()), "MAE without suspect rows": e[ok].mean()})
res = pd.DataFrame(rows)
print(res.round(2).to_string(index=False))
print(res.drop(columns="fold").groupby("model").mean().sort_values("MAE").round(2).to_string())
