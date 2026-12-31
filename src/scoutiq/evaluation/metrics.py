"""Metrics on a locked holdout, with position and earlier exposure slices."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as m

LABELS = ["DF", "MF", "FW"]


def classification(frame: pd.DataFrame, folder: Path) -> dict:
    y, p = frame.actual, frame.predicted
    matrix = m.confusion_matrix(y, p, labels=LABELS)
    for tag, data in [
        ("counts", matrix),
        ("normalized", matrix / matrix.sum(axis=1, keepdims=True)),
    ]:
        pd.DataFrame(data, index=LABELS, columns=LABELS).to_csv(folder / f"{tag}.csv")
    report = m.classification_report(y, p, labels=LABELS, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(folder / "by_class.csv")
    groups = frame.positions.str.contains(",").map({True: "multi", False: "single"})
    frame.assign(error=y != p).groupby(groups).error.agg(["size", "mean"]).to_csv(
        folder / "by_role.csv"
    )
    return {
        "accuracy": m.accuracy_score(y, p),
        "balanced_accuracy": m.balanced_accuracy_score(y, p),
        "precision_macro": report["macro avg"]["precision"],
        "recall_macro": report["macro avg"]["recall"],
        "f1_macro": report["macro avg"]["f1-score"],
        "f1_weighted": report["weighted avg"]["f1-score"],
    }


def regression(frame: pd.DataFrame, folder: Path) -> dict:
    y, p = frame.actual, frame.predicted
    frame["residual"] = y - p
    frame["absolute_error"] = frame.residual.abs()
    for group in [
        frame.primary_position,
        pd.cut(frame.minutes, [899, 1499, 2399, np.inf], labels=["900–1499", "1500–2399", "2400+"]),
    ]:
        frame.groupby(group, observed=True).absolute_error.agg(["size", "mean", "median"]).to_csv(
            folder / f"by_{group.name}.csv"
        )
    return {
        "mae": m.mean_absolute_error(y, p),
        "rmse": m.root_mean_squared_error(y, p),
        "r2": m.r2_score(y, p),
        "median_ae": m.median_absolute_error(y, p),
    }
