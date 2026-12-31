"""Select only from development folds, then report all prespecified comparisons."""

import json
import logging
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold

from scoutiq.data.ingestion import fingerprint
from scoutiq.evaluation import metrics
from scoutiq.models import classification, regression
from scoutiq.pipelines.inference import inputs
from scoutiq.pipelines.preparation import population
from scoutiq.settings import ARTIFACTS, FIGURES, JOBS, METRICS, TARGET, TRAIN, config


def save_summary(task: str, selected: str, rows: dict) -> None:
    folder = METRICS / task
    info = {
        "task": task,
        "selected": selected,
        "sha256": fingerprint(),
        "seed": TRAIN.seed,
        "models": rows,
    }
    (folder / "summary.json").write_text(json.dumps(info, indent=2, allow_nan=False, default=str))
    comparison = pd.DataFrame({n: r["metrics"] for n, r in rows.items()}).T
    comparison.to_csv(folder / "comparison.csv", index_label="model")
    logging.getLogger(__name__).info(
        "event=evaluated task=%s selected=%s\n%s", task, selected, comparison.round(4).to_string()
    )


def train(task: str) -> None:
    classification_task = task == "classification"
    candidates = (classification if classification_task else regression).candidates()
    target = "primary_position" if classification_task else TARGET
    scorer = "f1_macro" if classification_task else "neg_mean_absolute_error"
    folds = (StratifiedKFold if classification_task else KFold)(
        TRAIN.folds, shuffle=True, random_state=TRAIN.seed
    )
    data = population(task)
    dev = data[data.split == "development"]
    x, y = inputs(dev, task), dev[target]
    rows = {}
    models = {}
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for name, model in candidates.items():
        folder = METRICS / task / name
        folder.mkdir(parents=True, exist_ok=True)
        grid = {"model__" + k: v for k, v in config("models").get(name, {}).items()}
        start = perf_counter()
        search = GridSearchCV(
            model, grid, scoring=scorer, cv=folds, n_jobs=JOBS, error_score="raise"
        ).fit(x, y)
        duration = perf_counter() - start
        pd.DataFrame(search.cv_results_).to_csv(folder / "search.csv", index=False)
        fitted = search.best_estimator_
        models[name] = fitted
        joblib.dump(fitted, ARTIFACTS / f"{name}.joblib", compress=3)
        rows[name] = {
            "features": list(x),
            "params": fitted[-1].get_params(),
            "best_params": search.best_params_,
            "metrics": {
                "cv_mean": float(search.best_score_) * (1 if classification_task else -1),
                "cv_std": float(search.cv_results_["std_test_score"][search.best_index_]),
                "training_seconds": duration,
            },
        }
    selected = (max if classification_task else min)(
        rows, key=lambda n: rows[n]["metrics"]["cv_mean"]
    )
    logging.getLogger(__name__).info("event=selection_locked task=%s selected=%s", task, selected)
    test = data[data.split == "test"]
    xt, yt = inputs(test, task), test[target]
    for name, model in models.items():
        folder = METRICS / task / name
        frame = test[["player_id", "primary_position", "positions", "minutes"]].copy()
        frame["actual"] = yt
        frame["predicted"] = model.predict(xt)
        evaluate = metrics.classification if classification_task else metrics.regression
        rows[name]["metrics"].update(evaluate(frame, folder))
        frame.to_csv(folder / "predictions.csv", index=False)
        if name not in {"dummy", "persistence"}:
            result = permutation_importance(
                model, xt, yt, scoring=scorer, n_repeats=10, random_state=TRAIN.seed, n_jobs=JOBS
            )
            pd.DataFrame(
                {
                    "feature": list(xt),
                    "importance": result.importances_mean,
                    "std": result.importances_std,
                }
            ).sort_values("importance", ascending=False).to_csv(
                folder / "importance.csv", index=False
            )
            if hasattr(model[-1], "coef_"):
                labels = model.classes_ if classification_task else [target]
                pd.DataFrame(
                    np.atleast_2d(model[-1].coef_),
                    index=labels,
                    columns=model[0].get_feature_names_out(),
                ).to_csv(folder / "coefficients.csv")
        from scoutiq.visualization.reports import plot_results

        plot_results(task, folder, FIGURES / task / name, frame)
    save_summary(task, selected, rows)
