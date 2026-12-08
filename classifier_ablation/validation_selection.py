"""Fit classifier candidates and calibrate their thresholds on a shared development split."""

from itertools import product

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


SPLIT_SEED = 42


def select_on_validation(features, labels, build_model, grid, seeds, *, standardize=False):
    x_fit, x_val, y_fit, y_val = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=SPLIT_SEED
    )
    scaler = None
    if standardize:
        scaler = StandardScaler().fit(x_fit)
        x_fit = scaler.transform(x_fit)
        x_val = scaler.transform(x_val)

    # Within a candidate, prefer the threshold nearest 0.50 when accuracies tie.
    threshold_grid = [t / 100 for t in sorted(range(40, 61), key=lambda t: (abs(t - 50), t))]
    best_model = best_row = None
    validation_rows = []
    for config_id, values in enumerate(product(*grid.values()), start=1):
        settings = dict(zip(grid, values))
        for seed in seeds:
            model = build_model(settings, seed)
            model.fit(x_fit, y_fit)
            scores = model.predict_proba(x_val)[:, 1]
            if not np.isfinite(scores).all():
                raise ValueError("Classifier produced nonfinite validation scores")
            accuracies = [np.mean((scores > threshold) == y_val) for threshold in threshold_grid]
            winner = int(np.argmax(accuracies))
            row = {
                **settings,
                "config_id": config_id,
                "seed": seed,
                "split_seed": SPLIT_SEED,
                "Threshold": threshold_grid[winner],
                "val_acc": float(accuracies[winner]),
            }
            validation_rows.append(row)
            if best_row is None or row["val_acc"] > best_row["val_acc"]:
                best_model, best_row = model, row
    if best_row is None:
        raise ValueError("The classifier configuration and seed lists must be nonempty")
    return best_model, scaler, best_row, validation_rows
