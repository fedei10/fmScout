"""Local SQLite runs. Only selected supervised pipelines enter the registry."""

import os

from scoutiq.data.ingestion import fingerprint
from scoutiq.pipelines.inference import load_model, summary
from scoutiq.pipelines.preparation import population
from scoutiq.settings import ARTIFACTS, FIGURES, METRICS, PROCESSED, ROOT, config


def track(task: str) -> None:
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow

    settings = config("mlflow")
    uri = "sqlite:///" + (ROOT / settings["database"]).as_posix()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    experiment = settings["experiments"][task]
    info = summary(task)
    if info["sha256"] != fingerprint():
        raise ValueError("Source changed. Prepare and train again.")
    if mlflow.get_experiment_by_name(experiment) is None:
        location = ROOT / settings["artifacts"] / task
        location.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(experiment, artifact_location=location.as_uri())
    mlflow.set_experiment(experiment)
    folder = METRICS / task
    for name, row in info["models"].items():
        selected = info["selected"] == name
        with mlflow.start_run(run_name=name, tags={"selected_by_cv": str(selected), "task": task}):
            mlflow.log_params(
                {
                    "model": name,
                    "seed": info["seed"],
                    "sha256": info["sha256"],
                    "features": ",".join(row["features"]),
                    **row["params"],
                }
            )
            mlflow.log_metrics(row["metrics"])
            mlflow.log_dict(row["best_params"], "best_params.json")
            mlflow.log_artifacts(str(ROOT / "configs"), "configs")
            mlflow.log_artifact(str(ROOT / "requirements.txt"))
            mlflow.log_artifact(
                str(
                    PROCESSED
                    / "splits"
                    / ("classification.csv" if task == "classification" else "regression.csv")
                ),
                "data",
            )
            mlflow.log_artifact(str(METRICS / "dataset_profile.json"), "data")
            mlflow.log_artifact(str(folder / "comparison.csv"))
            mlflow.log_artifact(str(folder / "summary.json"))
            mlflow.log_artifacts(str(folder / name), "evaluation")
            mlflow.log_artifact(str(ARTIFACTS / f"{name}.joblib"), "pipeline")
            if task == "scouting":
                for filename in ["rank_changes.csv", "overlap.csv"]:
                    mlflow.log_artifact(str(folder / filename), "evaluation")
                mlflow.log_artifact(str(ROOT / "src/scoutiq/models/scouting.py"), "pipeline")
            else:
                mlflow.log_artifacts(str(FIGURES / task / name), "figures")
                if selected:
                    model = load_model(name)
                    sample = (
                        population(task).query("split == 'development'")[row["features"]].head(3)
                    )
                    signature = mlflow.models.infer_signature(sample, model.predict(sample))
                    mlflow.sklearn.log_model(
                        model,
                        name="pipeline",
                        registered_model_name=experiment,
                        signature=signature,
                        serialization_format="cloudpickle",
                        pip_requirements=str(ROOT / "requirements.txt"),
                        code_paths=[str(ROOT / "src/scoutiq")],
                    )
