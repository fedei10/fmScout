import numpy as np
import pandas as pd
import pytest

from scoutiq.data.cleaning import returning
from scoutiq.data.validation import validate
from scoutiq.features.engineering import engineer, per90
from scoutiq.features.selection import predictors
from scoutiq.pipelines.inference import inputs
from scoutiq.pipelines.preparation import assignment
from scoutiq.settings import EARLY, LATE, PERFORMANCE, TARGET


def test_rates():
    count = pd.Series([2, 0, 2, 1, None, -1, 1, np.inf, "bad"])
    minutes = pd.Series([180, 90, 0, -1, 90, 90, np.inf, 90, 90])
    result = per90(count, minutes)
    np.testing.assert_allclose(result.iloc[:2], [1, 0])
    assert result.iloc[2:].isna().all()


def test_preserve_existing_rates(players):
    frame = engineer(players)
    pd.testing.assert_frame_equal(frame[PERFORMANCE + ["age"]], players[PERFORMANCE + ["age"]])
    np.testing.assert_allclose(
        frame.ga_p90, (players.goals + players.assists) * 90 / players.minutes
    )
    assert "ga_p90" not in players


def test_schema(players):
    validate(players)
    with pytest.raises(ValueError, match="schema"):
        validate(players.drop(columns="age"))
    with pytest.raises(ValueError, match="missing"):
        validate(players.assign(team=None))
    with pytest.raises(ValueError, match="numerical"):
        validate(players.assign(pass_accuracy_pct=101))
    with pytest.raises(ValueError, match="position"):
        validate(players.assign(primary_position="GK"))


def test_duplicate_grain(players):
    dup = pd.concat([players, players.head(1).assign(team="aggregate")])
    with pytest.raises(ValueError, match="Duplicate"):
        validate(dup)
    with pytest.raises(pd.errors.MergeError):
        returning(dup)
    with pytest.raises(ValueError):
        assignment(players)


def test_join_transfer_and_boundary(players):
    df = engineer(players)
    row = df.loc[(df.season == EARLY) & (df.minutes == 900)].iloc[0]
    idx = (df.season == LATE) & (df.player_id == row.player_id)
    df.loc[idx, "team"] = "changed club"
    df.loc[idx, "minutes"] = 900
    joined = returning(df.sample(frac=1, random_state=2)).set_index("player_id")
    assert joined.loc[row.player_id, "team"] == row.team
    assert joined.loc[row.player_id, TARGET] == pytest.approx(
        (df.loc[idx, "goals"] + df.loc[idx, "assists"]).iloc[0] / 10
    )
    df.loc[idx, "minutes"] = 899
    assert row.player_id not in returning(df).player_id.values


def test_future_invariance(players):
    x = returning(engineer(players))
    later = players.season == LATE
    players.loc[later, ["goals", "shots_p90", "age"]] += 1
    y = returning(engineer(players))
    pd.testing.assert_frame_equal(inputs(x, "regression"), inputs(y, "regression"))
    assert (y[TARGET] > x[TARGET]).all()
    assert not {"positions", "primary_position", "player_id", "player", "league", "team"} & set(
        predictors("classification")
    )
    assert TARGET not in predictors("regression")


def test_disjoint_split(players):
    df = players[players.season == EARLY]
    splits = assignment(df)
    pd.testing.assert_frame_equal(splits, assignment(df.sample(frac=1, random_state=1)))
    train = set(splits.loc[splits.split == "development", "player_id"])
    test = set(splits.loc[splits.split == "test", "player_id"])
    assert train and test and train.isdisjoint(test)
    assert train | test == set(df.player_id)
