"""
Build the data files for the static (GitHub Pages) dashboard.

GitHub Pages can only serve static files, so it cannot run scikit-learn. This script fits
every target x model x feature-space combination ahead of time - using the project model
definitions below and the pipelines from helper_functions.py - and
writes the results to static_site/data/ as JSON. The static site computes R^2 / RMSE and
draws the plots from these predictions in the browser.

Re-run it whenever the data, helper_functions.py or the model settings change:
    python dashboard/build_static_data.py
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)
from helper_functions import pipeline_eia, pipeline_eia_interactions

df = pd.read_csv(os.path.join(REPO_ROOT, "tp_clean_with_pollution_indices.csv"))
df = df.drop(columns=["Pollution_Index_Standardized_2", "Unnamed: 0"])

TARGET_VARS = [
    "Fuel Consumption for Electric Generation (MMBtu)",
    "Tons of CO2 Emissions",
    "EIA Model Estimates of SO2 Emissions (Tons)",
    "EIA Model Estimates of NOx Emissions (Tons)",
    "Pollution_Index_Standardized",
]
TARGET_LABELS = {
    "Fuel Consumption for Electric Generation (MMBtu)": "Fuel consumption (MMBtu)",
    "Tons of CO2 Emissions": "CO2 emissions (tons)",
    "EIA Model Estimates of SO2 Emissions (Tons)": "SO2 emissions (tons)",
    "EIA Model Estimates of NOx Emissions (Tons)": "NOx emissions (tons)",
    "Pollution_Index_Standardized": "Pollution index (standardized)",
}
CATS = ["State", "Sector Group", "Sector Code", "Prime Mover Name", "Fuel Code",
        "Aggregated Fuel Group", "NERC Region", "Balancing Authority Code",
        "EIA Balancing Authority Region"]
NUMS = ["Generation (kWh)"] + TARGET_VARS

MODELS = {
    "ols": ("Linear regression (OLS)", lambda: LinearRegression()),
    "ridge": ("Ridge (RidgeCV)", lambda: RidgeCV(alphas=np.logspace(-3, 3, 13))),
    "lasso": ("Lasso (LassoCV, 5-fold)", lambda: LassoCV(cv=5, random_state=1, max_iter=10000, n_jobs=-1)),
}
FEATURE_SPACES = {
    "normal": ("Normal variables", pipeline_eia),
    "interactions": ("Interaction variables", pipeline_eia_interactions),
}

OUT = os.path.join(HERE, "static_site", "data")
os.makedirs(OUT, exist_ok=True)



def sig(x, digits=6):
    """Round to significant digits to keep the JSON small (well below the precision shown)."""
    return float(f"{x:.{digits}g}")


# ---------- EDA data: columnar JSON of the columns the dashboard uses ----------
eda_cols = ["Plant Name", "Plant Code"] + CATS + NUMS
eda = {}
for c in eda_cols:
    col = df[c]
    if col.dtype.kind in "if" and c not in ("Plant Code", "Sector Code"):
        eda[c] = [sig(v) for v in col]
    else:
        eda[c] = col.astype(str).tolist()
with open(os.path.join(OUT, "eda.json"), "w", encoding="utf-8") as f:
    json.dump({"columns": eda_cols, "data": eda, "n": len(df)}, f, separators=(",", ":"))
print(f"eda.json: {len(df)} rows, {len(eda_cols)} columns")

# ---------- Model results ----------
results, train_idx, test_idx = {}, None, None
for target in TARGET_VARS:
    for m_key, (m_label, make_model) in MODELS.items():
        for fs_key, (fs_label, pipeline_fn) in FEATURE_SPACES.items():
            t0 = time.time()
            X_train, X_test, y_train, y_test, pipe = pipeline_fn(df, target, make_model())
            if train_idx is None:
                train_idx, test_idx = y_train.index.to_numpy(), y_test.index.to_numpy()
            # every pipeline uses train_test_split(random_state=6021), so the split must match
            assert np.array_equal(train_idx, y_train.index.to_numpy())
            assert np.array_equal(test_idx, y_test.index.to_numpy())

            pred = np.empty(len(df))
            pred[train_idx] = pipe.predict(X_train)
            pred[test_idx] = pipe.predict(X_test)

            model = pipe[-1]
            names = [n.replace("encoder__", "").replace("numeric__", "")
                     for n in pipe[:-1].get_feature_names_out()]
            coef = np.asarray(model.coef_)
            nz = np.flatnonzero(coef)
            top = nz[np.argsort(-np.abs(coef[nz]))][:15]
            alpha = getattr(model, "alpha_", None)

            results[f"{target}|{m_key}|{fs_key}"] = {
                "pred": [sig(v) for v in pred],
                "alpha": None if alpha is None else float(alpha),
                "nonzero": int(len(nz)),
                "n_features": len(names),
                "coef_names": [names[i] for i in top],
                "coef_values": [sig(coef[i]) for i in top],
            }
            print(f"{target[:30]:30s} {m_key:6s} {fs_key:12s} {time.time() - t0:5.1f}s", flush=True)

with open(os.path.join(OUT, "models.json"), "w", encoding="utf-8") as f:
    json.dump({
        "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist(),
        "targets": TARGET_VARS, "target_labels": TARGET_LABELS,
        "models": {k: v[0] for k, v in MODELS.items()},
        "feature_spaces": {k: v[0] for k, v in FEATURE_SPACES.items()},
        "results": results,
    }, f, separators=(",", ":"))
print(f"models.json: {len(results)} model fits")
