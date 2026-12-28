import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


# ---------- PATHS AND PARAMETERS ---------- #
ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "cf-problems.csv"
DATA_PATH = ROOT / "data" / "processed" / "problems_processed.csv"
MODEL_PATH = ROOT / "model" / "model.bin"

BEST_LR = 0.1
BEST_DEPTH_X = 5
BEST_CHILD_W = 1
N_ESTIMATORS = 310
# ------------------------------------------ #


def evaluate(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
        "within_200": np.mean(np.abs(y_true - y_pred) <= 200),
    }


def to_dicts(d):
    return d.drop(columns="rating").to_dict(orient="records")


# ---------- load ---------- #
df = pd.read_csv(DATA_PATH)

# max contest id (processed csv has no contestId, so read it from raw, same cleaning)
raw = pd.read_csv(RAW_PATH)
raw = raw.drop_duplicates(subset="problemId").dropna(subset=["rating"])
MAX_CONTEST = int(raw["contestId"].max())
print("MAX_CONTEST:", MAX_CONTEST)

# ---------- split ---------- #
df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
df_full_train = df_full_train.copy()
df_test = df_test.copy()

counts = df_full_train["index"].value_counts()
common_index = counts[counts >= 10].index
for d in (df_full_train, df_test):
    d["index"] = d["index"].where(d["index"].isin(common_index), "other")

y_full_train = df_full_train["rating"].values
y_test = df_test["rating"].values

dv = DictVectorizer(sparse=False)
X_full_train = dv.fit_transform(to_dicts(df_full_train))
X_test = dv.transform(to_dicts(df_test))

# ---------- train ---------- #
model_final = xgb.XGBRegressor(
    objective="reg:squarederror",
    n_estimators=N_ESTIMATORS,
    learning_rate=BEST_LR,
    max_depth=BEST_DEPTH_X,
    min_child_weight=BEST_CHILD_W,
    random_state=42,
)
model_final.fit(X_full_train, y_full_train)

preds = model_final.predict(X_test)
print("Final Model Score:", evaluate(y_test, preds))

# ---------- save ---------- #
tags = [c[len("tag_"):] for c in df.columns if c.startswith("tag_")]

SETTINGS = {
    "dv": dv,
    "model": model_final,
    "max_contest": MAX_CONTEST,
    "tags": tags,
    "common_index": [str(i) for i in common_index],
}

MODEL_PATH.parent.mkdir(exist_ok=True)
with open(MODEL_PATH, "wb") as f:
    pickle.dump(SETTINGS, f)
print("Saved to:", MODEL_PATH)