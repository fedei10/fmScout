"""Weighted style distances. No fitting during dashboard requests."""

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler


def fit_scaler(frame: pd.DataFrame, features: list[str], kind: str) -> Pipeline:
    scaler = {"standard": StandardScaler, "robust": RobustScaler}[kind]()
    return Pipeline([("scale", scaler)]).fit(frame[features])


def vectors(pipe: Pipeline, frame: pd.DataFrame, weights: dict) -> np.ndarray:
    cols = list(pipe.feature_names_in_)
    if set(weights) - set(cols):
        raise ValueError("Unknown weight")
    w = np.array([weights.get(c, 1) for c in cols], dtype=float)
    if (w < 0).any() or not np.isfinite(w).all() or not w.any():
        raise ValueError("Use finite nonnegative weights and keep at least one positive")
    return pipe.transform(frame[cols]) * np.sqrt(w)


def rank_identity(
    pipe: Pipeline, queries: pd.DataFrame, gallery: pd.DataFrame, weights: dict
) -> np.ndarray:
    """Return candidate IDs in ascending cosine distance, with self retained."""
    x = vectors(pipe, queries, weights)
    y = vectors(pipe, gallery, weights)
    nn = NearestNeighbors(metric="cosine", algorithm="brute").fit(y)
    ranks = nn.kneighbors(x, n_neighbors=len(y), return_distance=False)
    return gallery.player_id.to_numpy()[ranks]


def recommend(
    pipe: Pipeline,
    reference: pd.DataFrame,
    candidates: pd.DataFrame,
    weights: dict,
    k: int = 10,
    metric: str = "cosine",
) -> pd.DataFrame:
    """Rank a prefiltered gallery and explain the closest standardized dimensions."""
    if len(reference) != 1 or k < 1 or metric not in ("cosine", "euclidean"):
        raise ValueError("Invalid query")
    pool = candidates.loc[~candidates.player_id.isin(reference.player_id)].copy()
    if pool.empty:
        return pool
    x = vectors(pipe, reference, weights)
    y = vectors(pipe, pool, weights)
    pool["distance"] = pairwise_distances(x, y, metric=metric)[0]
    if metric == "cosine":
        pool["similarity"] = 1 - pool.distance
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        y = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
    names = np.asarray(pipe.feature_names_in_)
    active = np.array([weights.get(c, 1) > 0 for c in names])
    order = np.argsort(abs(y - x)[:, active], axis=1)[:, :3]
    pool["closest_dimensions"] = [
        ", ".join(c.replace("_p90", "").replace("_", " ") for c in row)
        for row in names[active][order]
    ]
    return pool.sort_values(["distance", "player_id"]).head(k)
