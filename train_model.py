"""
Train and save the Team 9 grade model (run this ONCE on your laptop).

It repeats our Week 2-3 setup exactly:
  - drop G1 and G2, target = G3
  - 80/20 split with random_state=42
  - StandardScaler on the 13 numeric columns, one-hot (drop first) on the text columns
  - Linear Regression (our best model)

Everything is saved as ONE scikit-learn Pipeline, so the app can give it raw inputs.

Usage:
    python train_model.py            (student-por.csv must be in the same folder)

Output:
    model.joblib  - the trained Pipeline (the app loads this, it never retrains)
    meta.json     - numbers the app shows (test RMSE, typical values, ...)
"""
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core import CAT_COLS, NUM_COLS, FEATURES

df = pd.read_csv("student-por.csv", sep=";")
df = df.drop(columns=["G1", "G2"])

X = df[FEATURES]
y = df["G3"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocess = ColumnTransformer([
    ("num", StandardScaler(), NUM_COLS),
    ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_COLS),
])
model = Pipeline([("preprocess", preprocess), ("model", LinearRegression())])
model.fit(X_train, y_train)          # learns ONLY from the 519 training students

pred = model.predict(X_test)
rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
mae = float(mean_absolute_error(y_test, pred))
r2 = float(r2_score(y_test, pred))
mean_guess = float(np.sqrt(mean_squared_error(y_test, np.full(len(y_test), y_train.mean()))))

# average transformed training row: used to explain a prediction as
# "average student + effect of each answer" (exact for a linear model)
Xt_train = model.named_steps["preprocess"].transform(X_train)
Xt_train = Xt_train.toarray() if hasattr(Xt_train, "toarray") else Xt_train

typical = {}
for c in NUM_COLS:
    typical[c] = int(round(X_train[c].median()))
for c in CAT_COLS:
    typical[c] = str(X_train[c].mode()[0])

meta = {
    "sklearn_version": sklearn.__version__,
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "test_rmse": round(rmse, 3),
    "test_mae": round(mae, 3),
    "test_r2": round(r2, 3),
    "mean_guess_rmse": round(mean_guess, 3),
    "train_mean_g3": round(float(y_train.mean()), 3),
    "feature_names": [str(n) for n in model.named_steps["preprocess"].get_feature_names_out()],
    "feature_means": [float(v) for v in Xt_train.mean(axis=0)],
    "typical": typical,
}

joblib.dump(model, "model.joblib")
with open("meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print(f"scikit-learn {sklearn.__version__}  ->  put this version in requirements.txt")
print(f"Train rows: {len(X_train)}, test rows: {len(X_test)}")
print(f"Test RMSE {rmse:.3f} | MAE {mae:.3f} | R2 {r2:.3f}   (slides: 2.862 | 2.156 | 0.160)")
print(f"Mean-guess RMSE {mean_guess:.3f}")
print("Saved model.joblib and meta.json")
