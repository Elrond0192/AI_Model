"""Season parsing helpers shared by every model."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def season_year(value: Any) -> int:
    """Return the numeric season start year used by the production contract."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise ValueError("season is null")
    return int(str(value).split("-")[0])


def _numeric_seasons(frame: pd.DataFrame) -> pd.Series:
    """Vectorised season-to-year conversion used by every hot training path.

    Optional relation/context frames can legitimately be empty and omit all
    columns. Preserve their index and return a nullable numeric series instead
    of raising a KeyError in historical snapshot construction.
    """
    if "season" not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    raw = frame["season"]
    numeric = pd.to_numeric(raw, errors="coerce")
    missing = numeric.isna() & raw.notna()
    if missing.any():
        numeric = numeric.copy()
        numeric.loc[missing] = pd.to_numeric(
            raw.loc[missing].astype(str).str.split("-", n=1).str[0],
            errors="coerce",
        )
    return numeric
