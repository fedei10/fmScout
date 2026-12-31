import pandas as pd
import pytest

from scoutiq.data.ingestion import read_raw
from scoutiq.settings import EARLY, LATE


@pytest.fixture
def players() -> pd.DataFrame:
    """Small real sample including both exact-900-minute boundary cases."""
    raw = read_raw()
    common = set(raw.loc[raw.season == LATE, "player_id"])
    earlier = raw[(raw.season == EARLY) & raw.player_id.isin(common)]
    sample = earlier.sort_values("minutes").groupby("primary_position").head(12)
    return raw[raw.player_id.isin(sample.player_id)].reset_index(drop=True)
