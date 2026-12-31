from hashlib import sha256

import pandas as pd

from scoutiq.data.validation import validate
from scoutiq.settings import DATA, ROOT


def fingerprint() -> str:
    return sha256((ROOT / DATA.source).read_bytes()).hexdigest()


def read_raw() -> pd.DataFrame:
    """Read the local UTF-8 snapshot without modifying the source."""
    df = pd.read_csv(ROOT / DATA.source)
    validate(df)
    return df
