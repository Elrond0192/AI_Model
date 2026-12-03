from __future__ import annotations

import pandas as pd

from basketball_ai.utils.competitions import normalize_competition
from basketball_ai.utils.seasons import _numeric_seasons
from basketball_ai.utils.xgb_support import _canonical_source_value


def test_numeric_seasons_vectorized_mixed_values():
    frame = pd.DataFrame({"season": [2022, "2023-24", "2024", None]})
    values = _numeric_seasons(frame)
    assert values.iloc[0] == 2022
    assert values.iloc[1] == 2023
    assert values.iloc[2] == 2024
    assert pd.isna(values.iloc[3])


def test_source_rate_normalization_handles_mixed_units_and_per40_outliers():
    assert _canonical_source_value("usg_pct", 0.18) == 0.18
    assert _canonical_source_value("usg_pct", 18.0) == 0.18
    assert _canonical_source_value("ts_pct", 1.5) == 0.015
    assert _canonical_source_value("orb_pct", 6.0) == 0.06
    assert _canonical_source_value("pts_per_40", 24.0) == 24.0
    assert _canonical_source_value("pts_per_40", 240.0) == 60.0


def test_normalize_competition_aliases():
    assert normalize_competition("regular season") == "RS"
    assert normalize_competition("Playoffs") == "PO"
    assert normalize_competition("total") == "TOT"
    assert normalize_competition(None) == "RS"
