"""Shared constants and pure helpers for the chat scenario engine and its mixins."""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd


from basketball_ai.data.loader import _to_int
from basketball_ai.utils.seasons import season_year

_PLAYER_METRICS = (
    "rating", "games_played", "minutes_per_game", "points", "rebounds", "assists",
    "steals", "blocks", "ts_pct", "usg_pct", "bpm", "obpm", "dbpm", "net_rtg",
    "ortg", "drtg", "three_point_pct", "three_par", "ast_pct", "tov_pct",
    "raptor_total", "lebron_total", "vorp",
)
_TEAM_METRICS = (
    "pace", "offensive_rating", "defensive_rating", "net_rtg",
    "three_point_attempt_rate", "assists_per_game", "star_player_usage",
)
_STYLE_BOUNDS = {
    "pace": (50.0, 130.0),
    "three_point_attempt_rate": (0.0, 1.0),
    "assists_per_game": (0.0, 50.0),
    "star_player_usage": (0.0, 1.0),
    "offensive_rating": (50.0, 160.0),
    "defensive_rating": (50.0, 160.0),
}


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _ratio(value: Any, default: float = 0.0) -> float:
    number = _finite(value, default)
    return number / 100.0 if abs(number) > 1.5 else number


def _year(value: Any) -> int:
    return season_year(value)


def _nullable_int(value: Any) -> int | None:
    """Convert optional numeric identity values without calling int(pd.NA)."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return _to_int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _nullable_year(value: Any) -> int | None:
    """Normalize a season only when present and parseable."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return _year(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _serialise(row: pd.Series | dict[str, Any], metrics: Iterable[str]) -> dict[str, Any]:
    source = row if isinstance(row, dict) else row.to_dict()
    out: dict[str, Any] = {}
    for metric in metrics:
        value = source.get(metric)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            continue
        if isinstance(value, (np.integer, np.floating)):
            value = value.item()
        out[metric] = value
    return out


def _confidence(samples: int) -> str:
    if samples >= 40:
        return "high"
    if samples >= 15:
        return "medium"
    if samples >= 5:
        return "low-medium"
    return "low"


def _bb_rating_contribution_decomposition(
    previous_detail: dict[str, Any] | None,
    current_detail: dict[str, Any] | None,
    previous_season: int,
    current_season: int,
) -> dict[str, Any] | None:
    """Compare score-formula components without presenting them as causal effects."""
    if not isinstance(previous_detail, dict) or not isinstance(current_detail, dict):
        return None
    before_comp = previous_detail.get("rating_composition")
    after_comp = current_detail.get("rating_composition")
    if not isinstance(before_comp, dict) or not isinstance(after_comp, dict):
        return None

    def by_metric(composition: dict[str, Any]) -> dict[str, dict[str, Any]]:
        rows = composition.get("metrics")
        if not isinstance(rows, list):
            return {}
        return {
            str(row.get("metric")): row
            for row in rows
            if isinstance(row, dict) and str(row.get("metric", "")).strip()
        }

    before_rows = by_metric(before_comp)
    after_rows = by_metric(after_comp)
    if not before_rows or not after_rows:
        return None

    components: list[dict[str, Any]] = []
    dimension_deltas: dict[str, float] = {}
    for key in sorted(set(before_rows) | set(after_rows)):
        before = before_rows.get(key, {})
        after = after_rows.get(key, {})
        before_points = _finite(before.get("score_deviation_from_midpoint_points"))
        after_points = _finite(after.get("score_deviation_from_midpoint_points"))
        delta = after_points - before_points
        dimension = str(after.get("dimension") or before.get("dimension") or "other")
        dimension_deltas[dimension] = dimension_deltas.get(dimension, 0.0) + delta
        components.append({
            "metric": key,
            "display_name": str(after.get("display_name") or before.get("display_name") or key),
            "dimension": dimension,
            "previous_percentile_pct": before.get("contextual_percentile_pct"),
            "current_percentile_pct": after.get("contextual_percentile_pct"),
            "previous_effective_weight": round(_finite(before.get("effective_weight")), 8),
            "current_effective_weight": round(_finite(after.get("effective_weight")), 8),
            "previous_contribution_points": round(before_points, 6),
            "current_contribution_points": round(after_points, 6),
            "contribution_delta_points": round(delta, 6),
        })
    components.sort(
        key=lambda row: (abs(float(row["contribution_delta_points"])), row["metric"]),
        reverse=True,
    )
    dimensions = [
        {"dimension": key, "contribution_delta_points": round(value, 6)}
        for key, value in dimension_deltas.items()
    ]
    dimensions.sort(key=lambda row: abs(float(row["contribution_delta_points"])), reverse=True)

    before_score = int(round(_finite(previous_detail.get("score"))))
    after_score = int(round(_finite(current_detail.get("score"))))
    before_unrounded = _finite(before_comp.get("unrounded_bb_rating"), float(before_score))
    after_unrounded = _finite(after_comp.get("unrounded_bb_rating"), float(after_score))
    unrounded_delta = after_unrounded - before_unrounded
    rounded_delta = after_score - before_score
    component_total = sum(float(row["contribution_delta_points"]) for row in components)

    return {
        "available": True,
        "method": "mathematical_score_formula_decomposition",
        "attribution_type": "mathematical_not_causal",
        "previous_season": int(previous_season),
        "current_season": int(current_season),
        "previous_bb_rating": before_score,
        "current_bb_rating": after_score,
        "bb_rating_delta": rounded_delta,
        "reference_score": 50.5,
        "unrounded_bb_rating_delta_points": round(unrounded_delta, 6),
        "sum_component_delta_points": round(component_total, 6),
        "rounding_residual_points": round(rounded_delta - unrounded_delta, 6),
        "dimensions": dimensions,
        "components": components,
        "interpretation": "Scomposizione aritmetica della variazione del punteggio, non attribuzione causale.",
        "limitations": [
            "I percentili sono relativi al gruppo di confronto della rispettiva stagione.",
            "Differenze nella popolazione di confronto o nei pesi effettivi dovute a dati mancanti possono modificare i contributi.",
            "La scomposizione descrive la formula del punteggio e non dimostra perché sia cambiato il rendimento reale.",
        ],
    }
