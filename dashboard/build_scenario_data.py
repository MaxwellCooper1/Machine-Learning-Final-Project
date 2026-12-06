"""Export three-input scenarios for the 2024 emissions dashboard."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.metrics import r2_score, mean_squared_error

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from helper_functions import pipeline_eia, pipeline_eia_interactions

DATA = HERE / "static_site" / "data"
GEN = "Generation (kWh)"
PAIR = ["Fuel Code", "Prime Mover Name"]
INDEX = "Pollution_Index_Standardized"
GASES = [
    "Tons of CO2 Emissions",
    "EIA Model Estimates of SO2 Emissions (Tons)",
    "EIA Model Estimates of NOx Emissions (Tons)",
]


def main():
    df = pd.read_csv(ROOT / "tp_clean_with_pollution_indices.csv")
    df = df.drop(columns=["Unnamed: 0", INDEX + "_2"])
    saved = json.loads((DATA / "models.json").read_text(encoding="utf-8"))
    train_ids, test_ids = saved["train_idx"], saved["test_idx"]
    train = df.loc[train_ids]
    test = df.loc[test_ids]

    # Reproduce the group's standardized pollution index.
    means = df[GASES].mean()
    scales = df[GASES].std(ddof=0)
    np.testing.assert_allclose(
        ((df[GASES] - means) / scales).mean(axis=1),
        df[INDEX],
    )

    # Within a fixed categorical profile, these models are linear in generation.
    # Two predictions determine the line for that profile.
    base = pd.DataFrame(index=train.index)
    change = pd.DataFrame(index=train.index)
    full_r2 = []

    for target in GASES + [INDEX]:
        space = "normal" if target == INDEX else "interactions"
        fit = pipeline_eia if target == INDEX else pipeline_eia_interactions
        reference = saved["results"][f"{target}|lasso|{space}"]

        model = Lasso(alpha=reference["alpha"], max_iter=10000)
        x_train, x_test, _, y_test, pipe = fit(df, target, model)

        np.testing.assert_array_equal(x_train.index, train_ids)
        np.testing.assert_array_equal(x_test.index, test_ids)

        # The group's JSON stores predictions to six significant digits.
        prediction = pipe.predict(x_test)
        np.testing.assert_allclose(
            prediction,
            np.array(reference["pred"])[test_ids],
            rtol=6e-6,
            atol=1e-5,
        )
        full_r2.append(r2_score(y_test, prediction))

        base[target] = pipe.predict(x_train.assign(**{GEN: 0.0}))
        change[target] = (
            pipe.predict(x_train.assign(**{GEN: 1e9})) - base[target]
        )

        # Check the browser's calculation against the fitted Python model.
        np.testing.assert_allclose(
            base[target] + change[target] * train[GEN] / 1e9,
            pipe.predict(x_train),
            atol=1e-6,
        )

    pairs = {}
    for (fuel, mover), rows in train.groupby(PAIR):
        generation = rows[GEN]
        if generation.max() < 0:
            continue

        pairs.setdefault(fuel, {})[mover] = dict(
            n=len(rows),
            low=max(0.0, generation.min()),
            high=generation.max(),
            typical=max(0.0, generation.median()),
            base=base.loc[rows.index].mean().tolist(),
            change=change.loc[rows.index].mean().tolist(),
        )

    # Evaluate the three-input calculation on supported held-out records.
    ids = []
    predictions = []

    for i, row in test.iterrows():
        pair = pairs.get(row[PAIR[0]], {}).get(row[PAIR[1]])
        if pair and pair["low"] <= row[GEN] <= pair["high"]:
            ids.append(i)
            predictions.append(
                np.array(pair["base"])
                + np.array(pair["change"]) * row[GEN] / 1e9
            )

    pred = pd.DataFrame(predictions, index=ids, columns=GASES + [INDEX])
    pred["Combined"] = ((pred[GASES] - means) / scales).mean(axis=1)

    metrics = []
    for col in pred:
        truth = df.loc[ids, INDEX if col == "Combined" else col]
        metrics.append([
            r2_score(truth, pred[col]),
            mean_squared_error(truth, pred[col]) ** 0.5,
        ])

    payload = dict(
        pairs=pairs,
        means=means.tolist(),
        scales=scales.tolist(),
        scores=sorted(df[INDEX]),
        full=full_r2,
        metrics=metrics,
        supported=len(ids),
        test=len(test),
    )

    destination = DATA / "scenarios.json"
    destination.write_text(
        json.dumps(payload, allow_nan=False),
        encoding="utf-8",
    )
    print(
        f"Built {destination.name}. "
        f"Supported test rows: {len(ids)} of {len(test)}."
    )


if __name__ == "__main__":
    main()