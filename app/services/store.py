"""Cache by modification time so a new training run refreshes the dashboard."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from scoutiq.pipelines.inference import load_model
from scoutiq.settings import ARTIFACTS, METRICS, PROCESSED


@st.cache_resource
def _model(name: str, stamp: int):
    return load_model(name)


def model(name: str):
    return _model(name, (ARTIFACTS / f"{name}.joblib").stat().st_mtime_ns)


@st.cache_data
def _read(path: Path, stamp: int):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf8"))
    return pd.read_csv(path)


def read(path: Path):
    return _read(path, path.stat().st_mtime_ns)


def table(name: str) -> pd.DataFrame:
    return read(PROCESSED / f"{name}.csv")


def report(name: str):
    return read(METRICS / name)
