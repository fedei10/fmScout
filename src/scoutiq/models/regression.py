import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline

from scoutiq.features.preprocessing import pipeline
from scoutiq.features.selection import predictors
from scoutiq.settings import TRAIN


class Persistence(RegressorMixin, BaseEstimator):
    """Assume the earlier scoring and assisting rates persist unchanged."""

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (X.goals_p90 + X.assists_p90).to_numpy()


def candidates() -> dict:
    cols = predictors("regression")
    return {
        "persistence": Pipeline([("model", Persistence())]),
        "linear": pipeline(cols, LinearRegression(), True),
        "ridge": pipeline(cols, Ridge(), True),
        "forest_regressor": pipeline(cols, RandomForestRegressor(random_state=TRAIN.seed), False),
        "boosting": pipeline(cols, GradientBoostingRegressor(random_state=TRAIN.seed), False),
    }
