"""Validate the observation grain before any join or transformation."""

import numpy as np
import pandas as pd

from scoutiq.features.selection import predictors
from scoutiq.settings import DATA

COUNTS = ["player_id", "age", "minutes", "goals", "assists"]
TEXT = ["player", "team", "nation", "league", "season", "positions", "primary_position"]


def validate(df: pd.DataFrame) -> None:
    numbers = COUNTS + predictors("classification")
    if set(df.columns) != set(numbers + TEXT) or not df.columns.is_unique:
        raise ValueError("Unexpected CSV schema")
    if df.empty or df.isna().any().any():
        raise ValueError("Empty dataset or missing values")
    for name in TEXT:
        if not pd.api.types.is_string_dtype(df[name]) or df[name].str.strip().eq("").any():
            raise ValueError(f"Invalid text in {name}")
    if not all(pd.api.types.is_integer_dtype(df[n]) for n in COUNTS) or not all(
        pd.api.types.is_numeric_dtype(df[n]) for n in numbers
    ):
        raise ValueError("Invalid numeric types")
    values = df[numbers].to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or (df[["minutes", "age", "player_id"]] <= 0).any().any()
        or df.pass_accuracy_pct.gt(100).any()
    ):
        raise ValueError("Invalid numerical domain")
    if set(df.season) != set(DATA.seasons):
        raise ValueError("Expected both configured seasons")
    if df.duplicated(["player_id", "season"]).any():
        raise ValueError("Duplicate player-season. Review club and aggregate records upstream.")
    if (
        not df.positions.str.fullmatch(r"(DF|MF|FW)(,(DF|MF|FW))*").all()
        or not df.primary_position.eq(df.positions.str.split(",").str[0]).all()
    ):
        raise ValueError("Invalid primary position")
