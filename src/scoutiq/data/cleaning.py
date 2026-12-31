"""Build the conditional next-season cohort with a one-to-one ID join."""

import pandas as pd

from scoutiq.features.engineering import per90
from scoutiq.settings import DATA, EARLY, LATE, TARGET


def returning(df: pd.DataFrame) -> pd.DataFrame:
    eligible = df[df.minutes >= DATA.minimum_minutes]
    earlier = eligible[eligible.season == EARLY]
    later = eligible.loc[
        eligible.season == LATE, ["player_id", "minutes", "goals", "assists"]
    ].copy()
    later[TARGET] = per90(later.goals + later.assists, later.minutes)
    return earlier.merge(later[["player_id", TARGET]], on="player_id", validate="one_to_one")
