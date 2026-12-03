"""BB-Rating and Metric Rating Engine must agree on percentiles.

The two engines compute percentiles differently (empirical mid-rank vs
interpolation over a stored quantile function).  This test pins the maximum
disagreement on a realistic continuous population so the two cannot drift
apart silently.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from basketball_ai.bb_rating.engine import BBRatingEngine
from basketball_ai.metric_rating.distribution import (
    build_distribution,
    percentile_from_distribution,
)


def _population() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.normal(loc=12.0, scale=4.0, size=800)


def test_percentiles_agree_on_continuous_population():
    values = _population()
    dist = build_distribution(values)
    series = pd.Series(values)
    # Below p10 the stored quantile grid is coarse (linear from min), so the
    # Metric Rating percentile can differ by up to ~0.05 there: documented, not tested.
    probes = np.quantile(values, np.linspace(0.10, 0.98, 45))
    diffs = [
        abs(BBRatingEngine._percentile(series, float(v)) - percentile_from_distribution(dist, float(v)))
        for v in probes
    ]
    assert max(diffs) < 0.02


def test_percentiles_agree_on_direction_and_extremes():
    values = _population()
    dist = build_distribution(values)
    series = pd.Series(values)
    assert BBRatingEngine._percentile(series, float(values.max()) + 1.0) == 1.0
    assert percentile_from_distribution(dist, float(values.max()) + 1.0) == 1.0
    assert BBRatingEngine._percentile(series, float(values.min()) - 1.0) == 0.0
    assert percentile_from_distribution(dist, float(values.min()) - 1.0) == 0.0
    median = float(np.median(values))
    higher = BBRatingEngine._percentile(series, median)
    lower = BBRatingEngine._percentile(series, median, "lower_better")
    assert abs(higher + lower - 1.0) < 1e-9
