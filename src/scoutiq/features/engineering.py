import numpy as np
import pandas as pd


def per90(stat: pd.Series, minutes: pd.Series) -> pd.Series:
    """Return NaN for an invalid count or exposure, including zero minutes."""
    count = pd.to_numeric(stat, errors="coerce").astype(float)
    time = pd.to_numeric(minutes, errors="coerce").astype(float)
    return (90 * count.where(count.ge(0)) / time.where(time.gt(0) & np.isfinite(time))).replace(
        [np.inf, -np.inf], np.nan
    )


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Only goals and assists are cumulative events in this export."""
    out = df.copy()
    for event in ("goals", "assists"):
        out[event + "_p90"] = per90(df[event], df.minutes)
    out["ga_p90"] = out.goals_p90 + out.assists_p90
    return out
