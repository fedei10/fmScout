"""Shared project paths and typed experiment settings."""

import logging
import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
PROCESSED = ROOT / "data/processed"
METRICS = ROOT / "reports/metrics"
FIGURES = ROOT / "reports/figures"
ARTIFACTS = ROOT / "artifacts/models"
JOBS = max(1, int(os.getenv("SCOUTIQ_JOBS", "2")))


def config(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf8"))


class Training(BaseModel, extra="forbid"):
    seed: int = Field(ge=0)
    test_fraction: float = Field(gt=0, lt=0.5)
    folds: int = Field(ge=2)
    top_k: int = Field(ge=1)


class Dataset(BaseModel, extra="forbid"):
    source: str
    seasons: tuple[Literal["2024/25"], Literal["2025/26"]]
    minimum_minutes: Literal[900]


TRAIN = Training(**config("training"))
DATA = Dataset(**config("data"))
EARLY, LATE = DATA.seasons
FEATURES = config("features")
PERFORMANCE = FEATURES["performance"]
TARGET = "next_season_ga_per90"


def configure_logging() -> None:
    logging.basicConfig(
        level=os.getenv("SCOUTIQ_LOG_LEVEL", "INFO"),
        format="%(asctime)s level=%(levelname)s module=%(name)s %(message)s",
    )
