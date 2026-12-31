"""Artifact-only inference. Load joblib files from trusted local runs only."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from scoutiq.features.selection import predictors
from scoutiq.settings import ARTIFACTS, METRICS


def load_model(name: str, directory: Path = ARTIFACTS) -> Pipeline:
    return joblib.load(directory / f"{name}.joblib")


def summary(task: str) -> dict:
    return json.loads((METRICS / task / "summary.json").read_text(encoding="utf8"))


def inputs(frame: pd.DataFrame, task: str) -> pd.DataFrame:
    x = frame[predictors(task)].copy()
    if "primary_position" in x and not x.primary_position.isin(["DF", "MF", "FW"]).all():
        raise ValueError("Unknown outfield position")
    numbers = x.drop(columns="primary_position", errors="ignore").to_numpy(dtype=float)
    if not np.isfinite(numbers).all() or (numbers < 0).any() or x.pass_accuracy_pct.gt(100).any():
        raise ValueError("Check rates and passing accuracy")
    return x


def effects(
    model: Pipeline, x: pd.DataFrame, reference: pd.DataFrame, label: str | None = None
) -> pd.Series:
    """Change in score when one input is replaced with a development reference."""
    if len(x) != 1:
        raise ValueError("Select one observation")
    variants = pd.concat([x] * (len(x.columns) + 1), ignore_index=True)
    for i, column in enumerate(x.columns):
        variants.loc[i + 1, column] = reference[column].iloc[0]
    pred = (
        model.predict(variants)
        if label is None
        else model.predict_proba(variants)[:, list(model.classes_).index(label)]
    )
    return pd.Series(pred[0] - pred[1:], index=x.columns).sort_values(key=abs, ascending=False)
