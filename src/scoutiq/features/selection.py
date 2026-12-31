"""Fail closed if a configured predictor could leak labels or identity."""

from scoutiq.settings import FEATURES, PERFORMANCE

EXPECTED = {
    "shots_p90",
    "passes_p90",
    "tackles_p90",
    "pass_accuracy_pct",
    "key_passes_p90",
    "successful_dribbles_p90",
    "interceptions_p90",
    "aerials_won_p90",
    "ball_recoveries_p90",
    "completed_crosses_p90",
    "clearances_p90",
    "completed_final_third_passes_p90",
}


def predictors(task: str) -> list[str]:
    if len(PERFORMANCE) != 12 or set(PERFORMANCE) != EXPECTED:
        raise ValueError("Invalid performance columns")
    if task == "baseline":
        cols = FEATURES["baseline"]
        if cols != ["shots_p90", "passes_p90", "tackles_p90"]:
            raise ValueError("Invalid baseline")
        return cols.copy()
    if task == "regression":
        extra = FEATURES["regression_extra"]
        if (
            set(extra) != {"age", "minutes", "primary_position", "goals_p90", "assists_p90"}
            or len(extra) != 5
        ):
            raise ValueError("Unexpected regression features")
        return PERFORMANCE + extra
    if task not in ("advanced", "classification"):
        raise ValueError(task)
    return PERFORMANCE.copy()
