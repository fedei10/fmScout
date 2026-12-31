"""Rebuild all reports and record each candidate in local MLflow."""

from scoutiq.pipelines.preparation import prepare
from scoutiq.pipelines.scouting import build
from scoutiq.pipelines.training import train
from scoutiq.settings import configure_logging
from scoutiq.tracking.mlflow_tracking import track

if __name__ == "__main__":
    configure_logging()
    prepare()
    train("classification")
    build()
    train("regression")
    for task in ("classification", "scouting", "regression"):
        track(task)
