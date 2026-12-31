"""All learned transformations are fitted inside the validation fold."""

from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def pipeline(features: list[str], estimator: BaseEstimator, scale: bool) -> Pipeline:
    numeric = [c for c in features if c != "primary_position"]
    steps = [("numeric", StandardScaler() if scale else "passthrough", numeric)]
    if "primary_position" in features:
        steps.append(
            (
                "position",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                ["primary_position"],
            )
        )
    return Pipeline([("prepare", ColumnTransformer(steps)), ("model", estimator)])
