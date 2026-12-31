from scoutiq.tracking.mlflow_tracking import track

if __name__ == "__main__":
    for task in ("classification", "scouting", "regression"):
        track(task)
