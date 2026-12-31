"""Cross-season identity retrieval with player-disjoint development folds."""

from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from scoutiq.features.selection import predictors
from scoutiq.models.scouting import fit_scaler, rank_identity
from scoutiq.pipelines.preparation import population
from scoutiq.pipelines.training import save_summary
from scoutiq.settings import ARTIFACTS, FEATURES, LATE, METRICS, PROCESSED, TRAIN


def retrieval(pipe, query: pd.DataFrame, gallery: pd.DataFrame, weights: dict) -> tuple:
    order = rank_identity(pipe, query, gallery, weights)
    match = order == query.player_id.to_numpy()[:, None]
    if not (match.sum(axis=1) == 1).all():
        raise ValueError("Each query needs exactly one identity match")
    rank = match.argmax(axis=1) + 1
    k = TRAIN.top_k
    results = query[["player_id", "primary_position"]].copy()
    results["rank"] = rank
    results["mrr"] = 1 / rank
    for cutoff in sorted({1, 5, k}):
        results[f"recall_at_{cutoff}"] = (rank <= cutoff).astype(float)
    others = order[~match].reshape(len(query), -1)[:, :k]
    return results, others


def compare(queries: pd.DataFrame, lists: dict) -> pd.DataFrame:
    """One row per candidate in the union. Missing ranks mean outside top K."""
    records = []
    for pid, a, b in zip(queries.player_id, lists["baseline"], lists["advanced"]):
        ar = {v: i for i, v in enumerate(a, 1)}
        br = {v: i for i, v in enumerate(b, 1)}
        for candidate in sorted(ar.keys() | br.keys()):
            records.append([pid, candidate, ar.get(candidate), br.get(candidate)])
    out = pd.DataFrame(records, columns=["player_id", "candidate_id", "baseline", "advanced"])
    out["change"] = out.baseline - out.advanced
    return out


def build() -> None:
    base = METRICS / "scouting"
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    paired = population("scouting").drop(columns=["next_season_ga_per90"])
    dev = paired[paired.split == "development"]
    season = pd.read_csv(PROCESSED / "players_features.csv")
    later = season[season.season == LATE].set_index("player_id", drop=False)
    cv = StratifiedKFold(TRAIN.folds, shuffle=True, random_state=TRAIN.seed)
    rows = {}
    models = {}
    for name in ["baseline", "advanced"]:
        start = perf_counter()
        folder = base / name
        folder.mkdir(parents=True, exist_ok=True)
        cols = predictors(name)
        choices = FEATURES["weights"] if name == "advanced" else {"equal": {}}
        trials = []
        for scale in ["standard", "robust"]:
            for label, w in choices.items():
                scores = []
                for train, valid in cv.split(dev, dev.primary_position):
                    pipe = fit_scaler(dev.iloc[train], cols, scale)
                    queries = dev.iloc[valid]
                    result, _ = retrieval(pipe, queries, later.loc[queries.player_id], w)
                    scores.append(result.mrr.mean())
                trials.append(
                    dict(
                        scaler=scale,
                        weights=label,
                        cv_mean=np.mean(scores),
                        cv_std=np.std(scores),
                        **{f"fold_{i + 1}": s for i, s in enumerate(scores)},
                    )
                )
        pd.DataFrame(trials).to_csv(folder / "search.csv", index=False)
        best = max(trials, key=lambda row: row["cv_mean"])
        models[name] = fit_scaler(dev, cols, best["scaler"])
        joblib.dump(models[name], ARTIFACTS / f"{name}.joblib")
        rows[name] = {
            "features": cols,
            "params": {"metric": "cosine", "scaler": best["scaler"], "k": TRAIN.top_k},
            "best_params": {"weights": choices[best["weights"]], "preset": best["weights"]},
            "metrics": {
                "cv_mean": best["cv_mean"],
                "cv_std": best["cv_std"],
                "training_seconds": perf_counter() - start,
            },
        }
    selected = max(rows, key=lambda n: rows[n]["metrics"]["cv_mean"])
    test = paired[paired.split == "test"]
    if TRAIN.top_k >= len(test):
        raise ValueError("Top K must be smaller than the held-out gallery")
    gallery = later.loc[test.player_id]
    lists = {}
    for name, model in models.items():
        folder = base / name
        score, lists[name] = retrieval(model, test, gallery, rows[name]["best_params"]["weights"])
        score.to_csv(folder / "predictions.csv", index=False)
        score.groupby("primary_position").agg(
            {"rank": "size", "mrr": "mean", f"recall_at_{TRAIN.top_k}": "mean"}
        ).rename(columns={"rank": "queries"}).to_csv(folder / "by_position.csv")
        rows[name]["metrics"].update(
            score.drop(columns=["player_id", "primary_position", "rank"]).mean().to_dict()
        )
    changes = compare(test, lists)
    changes.to_csv(base / "rank_changes.csv", index=False)
    shared = changes.groupby("player_id").change.count()
    overlaps = pd.DataFrame(
        {
            "shared": shared,
            "overlap": shared / TRAIN.top_k,
            "jaccard": shared / (2 * TRAIN.top_k - shared),
        }
    )
    overlaps.to_csv(base / "overlap.csv")
    for row in rows.values():
        row["metrics"].update(overlaps.mean().to_dict())
    save_summary("scouting", selected, rows)
