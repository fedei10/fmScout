"""Create inspectable populations, profiles and reproducible player assignments."""

import json
import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from scoutiq.data.cleaning import returning
from scoutiq.data.ingestion import fingerprint, read_raw
from scoutiq.features.engineering import engineer
from scoutiq.settings import EARLY, LATE, METRICS, PERFORMANCE, PROCESSED, TRAIN


def assignment(frame: pd.DataFrame) -> pd.DataFrame:
    if not frame.player_id.is_unique:
        raise ValueError("Split requires one row per player")
    ordered = frame.sort_values("player_id")
    _, test = train_test_split(
        ordered.player_id,
        test_size=TRAIN.test_fraction,
        random_state=TRAIN.seed,
        stratify=ordered.primary_position,
    )
    result = ordered[["player_id"]].copy()
    result["split"] = "development"
    result.loc[result.player_id.isin(test), "split"] = "test"
    return result


def population(task: str) -> pd.DataFrame:
    """Require an exact match with the saved player assignments."""
    name = {
        "classification": "classification",
        "regression": "regression",
        "scouting": "regression",
    }[task]
    metadata = json.loads((METRICS / "dataset_profile.json").read_text())
    if metadata["sha256"] != fingerprint():
        raise ValueError("Raw data changed. Run prepare_data.py before training.")
    frame = pd.read_csv(PROCESSED / f"{name}_population.csv")
    splits = pd.read_csv(PROCESSED / "splits" / f"{name}.csv")
    if not assignment(frame).reset_index(drop=True).equals(splits):
        raise ValueError("Unexpected player assignments. Run prepare_data.py")
    return frame.merge(splits, on="player_id", validate="one_to_one")


def prepare() -> None:
    (PROCESSED / "splits").mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    raw = read_raw()
    df = engineer(raw)
    earlier = df[df.season == EARLY]
    later = df[df.season == LATE]
    paired = returning(df)
    df.to_csv(PROCESSED / "players_features.csv", index=False)
    for name, data in [("classification", earlier), ("regression", paired)]:
        data.to_csv(PROCESSED / f"{name}_population.csv", index=False)
        assignment(data).to_csv(PROCESSED / "splits" / f"{name}.csv", index=False)
    joined = earlier.merge(later, on="player_id", validate="one_to_one")
    profile = {
        "sha256": fingerprint(),
        "rows": len(raw),
        "unique": raw.player_id.nunique(),
        "missing": raw.isna().sum().to_dict(),
        "duplicates": int(raw.duplicated().sum()),
        "duplicate_keys": int(raw.duplicated(["season", "player_id"]).sum()),
        "types": raw.dtypes.astype(str).to_dict(),
        "returning": len(joined),
        "eligible": len(paired),
        "earlier_only": len(earlier) - len(joined),
        "later_only": len(later) - len(joined),
        "changes": {
            c: int((joined[c + "_x"] != joined[c + "_y"]).sum())
            for c in ["team", "league", "primary_position", "player"]
        },
        "classes": pd.crosstab(raw.primary_position, raw.season).to_dict(),
        "leagues": pd.crosstab(raw.league, raw.season).to_dict(),
        "median_minutes_by_return": earlier.groupby(earlier.player_id.isin(later.player_id))
        .minutes.median()
        .to_dict(),
    }
    (METRICS / "dataset_profile.json").write_text(json.dumps(profile, indent=2, default=int))
    for season, group in raw.groupby("season"):
        nums = group.select_dtypes("number").drop(columns="player_id")
        lo, hi = nums.quantile(0.25), nums.quantile(0.75)
        spread = 1.5 * (hi - lo)
        summary = nums.describe().T
        summary["skew"] = nums.skew()
        summary["iqr_flags"] = ((nums < lo - spread) | (nums > hi + spread)).sum()
        suffix = season.replace("/", "-") + ".csv"
        summary.to_csv(METRICS / ("distribution_" + suffix))
        group[PERFORMANCE].corr().to_csv(METRICS / ("correlation_" + suffix))
    logging.getLogger(__name__).info(
        "event=prepared rows=%s eligible=%s sha256=%s", len(raw), len(paired), fingerprint()
    )
