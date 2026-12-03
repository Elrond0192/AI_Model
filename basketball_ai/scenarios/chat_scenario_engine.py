"""Composable, data-backed basketball scenario engine used by Chat V3.

The engine deliberately separates supervised model outputs from empirical or
analytical scenario estimates. Every response carries method/support metadata so
Chat V3 can explain uncertainty instead of presenting heuristics as trained ML.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sqlalchemy import text

from basketball_ai.scenarios.scouting_archetypes import ARCHETYPE_METRICS
from basketball_ai.scenarios.advanced_role_archetypes import map_advanced_roles
from basketball_ai.data.nationality_codes import nationality_matches, normalize_nationality
from basketball_ai.scenarios.acquisition_impact import (
    fit_acquisition_impact_model,
    predict_acquisition_impact,
)

from basketball_ai.bb_rating.competition_tiers import (
    competition_tier,
    competition_tier_label,
)
from basketball_ai.data.loader import _to_int
from basketball_ai.models.competition_training import (
    normalize_competition,
    scope_prediction_context,
)
from basketball_ai.models.production_training import season_year
from basketball_ai.models.strict_production import (
    StrictProductionEnsembleModel,
    StrictWhatIfEngine,
    build_historical_snapshot,
)
from basketball_ai.scenarios.advanced_simulation_engine import AdvancedSimulationEngine
from basketball_ai.scenarios.provenance import build_scenario_provenance
from basketball_ai.causal_model.complementarity import estimate_lineup_complementarity
from basketball_ai.causal_model.architecture import compose_causal_attribution_report
from basketball_ai.scenarios.causal_attribution import (
    discover_focal_new_teammates,
    estimate_team_switch_att,
    estimate_teammate_exposure_att,
    estimate_teammate_exit_att,
    estimate_roster_context_upgrade_att,
    estimate_roster_context_decline_att,
    persist_causal_panel,
)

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


class ChatScenarioEngine:
    """Evaluate structured basketball questions for the conversational layer."""

    def __init__(
        self,
        ensemble: StrictProductionEnsembleModel,
        data: dict[str, Any],
        bb_rating_engine: Any | None = None,
        bb_rating_uncertainty: Any | None = None,
        future_performance_model: Any | None = None,
        bb_rating_prediction_model: Any | None = None,
    ) -> None:
        self.ensemble = ensemble
        self.data = data
        self.advanced = AdvancedSimulationEngine(data)
        self.bb_rating_engine = bb_rating_engine
        self.bb_rating_uncertainty = bb_rating_uncertainty
        self.bb_rating_prediction_model = bb_rating_prediction_model
        self.future_performance_model = future_performance_model

    def evaluate(
        self,
        spec: dict[str, Any],
        player_ids: list[int],
        team_ids: list[int],
        source_league_id: int | None,
        target_league_id: int | None,
    ) -> dict[str, Any]:
        scenario = str(spec["scenario"])
        dispatch = {
            "player_competition": self._player_competition,
            "player_intelligence": self._player_intelligence,
            "team_competition": self._team_competition,
            "player_trend": self._player_trend,
            "performance_decomposition": self._performance_decomposition,
            "metric_explanation": self._metric_explanation,
            "role_analysis": self._role_analysis,
            "performance_stability": self._performance_stability,
            "team_usage_analysis": self._team_usage_analysis,
            "regression_risk": self._regression_risk,
            "potential_synthesis": self._potential_synthesis,
            "shooting_decomposition": self._shooting_decomposition,
            "defensive_decomposition": self._defensive_decomposition,
            "team_trend": self._team_trend,
            "player_compare": self._player_compare,
            "team_compare": self._team_compare,
            "player_team": self._player_team,
            "playoff_role": self._playoff_role,
            "league_transfer": self._league_transfer,
            "player_pair": self._player_pair,
            "lineup_fit": self._lineup_fit,
            "style_change": self._style_change,
            "player_role_change": self._player_role_change,
            "role_minutes_projection": self._player_role_change,
            "clutch_analysis": self._clutch_analysis,
            "team_add_player": self._team_add_player,
            "team_replace_player": self._team_replace_player,
            "best_team_fit": self._best_team_fit,
            "best_player_fit": self._best_player_fit,
            "player_scouting": self._player_scouting,
            "player_similarity": self._player_similarity,
            "age_trajectory": self._age_trajectory,
            "probabilistic_boxscore": self.advanced.probabilistic_boxscore,
            "opponent_matchup": self.advanced.opponent_matchup,
            "defensive_matchup": self.advanced.defensive_matchup,
            "play_type_matchup": self.advanced.play_type_matchup,
            "shot_profile_counterfactual": self.advanced.shot_counterfactual,
            "lineup_synergy": self.advanced.lineup_synergy,
            "lineup_optimizer": self.advanced.lineup_optimizer,
            "roster_optimizer": self.advanced.roster_optimizer,
            "composite_scenario": self.advanced.composite,
            "causal_effect": self.advanced.causal_effect,
            "causal_team_effect": self._causal_team_effect,
            "performance_attribution": self._causal_team_effect,
            "model_evidence": self._model_evidence,
        }
        if scenario not in dispatch:
            raise ValueError(f"Unsupported scenario {scenario!r}")
        payload = dispatch[scenario](
            spec, player_ids, team_ids, source_league_id, target_league_id
        )
        if not isinstance(payload, dict):
            payload = {"result": {"value": payload}, "evidence": [], "support": {}, "limitations": []}
        payload.setdefault("result", {})
        payload.setdefault("evidence", [])
        payload.setdefault("support", {})
        payload.setdefault("limitations", [])
        payload["provenance"] = build_scenario_provenance(scenario, spec, payload)
        return payload

    # ------------------------------------------------------------------
    # Identity/context helpers
    # ------------------------------------------------------------------
    def _player_name(self, player_id: int) -> str:
        row = self.data.get("player_dict", {}).get(_to_int(player_id), {})
        return str(row.get("name", f"Player {player_id}"))

    def _team_name(self, team_id: int) -> str:
        row = self.data.get("team_dict", {}).get(_to_int(team_id), {})
        return str(row.get("name", f"Team {team_id}"))

    def _league_name(self, league_id: int | None) -> str:
        if league_id is None:
            return ""
        row = self.data.get("league_dict", {}).get(_to_int(league_id), {})
        return str(row.get("name", row.get("league_key", league_id)))

    def _league_key(self, league_id: int | None) -> str:
        if league_id is None:
            return ""
        row = self.data.get("league_dict", {}).get(_to_int(league_id), {})
        value = row.get("league_key", row.get("code", row.get("name", league_id)))
        return str(value).strip().upper()

    def _player_identity_ids(self, player_id: int) -> set[int]:
        """Return every internal player ID belonging to the same canonical global identity."""
        pid = _to_int(player_id)
        if pid is None:
            return set()

        ids = {pid}
        players_dict = self.data.get("player_dict", {}) or {}
        global_id = ""

        player_row = players_dict.get(pid, {})
        if isinstance(player_row, dict):
            global_id = str(player_row.get("global_id", "")).strip()

        # The lookup dictionary is normally authoritative, but keep a DataFrame
        # fallback because some runtime/test loaders populate `players` without
        # rebuilding `player_dict` after canonical identity enrichment.
        players_frame = self.data.get("players", pd.DataFrame())
        if not global_id and isinstance(players_frame, pd.DataFrame) and not players_frame.empty:
            if "id" in players_frame.columns and "global_id" in players_frame.columns:
                matches = players_frame[players_frame["id"].map(_to_int) == pid]
                if not matches.empty:
                    global_id = str(matches.iloc[0].get("global_id", "")).strip()

        if not global_id:
            return ids

        for raw_id, row in players_dict.items():
            if not isinstance(row, dict):
                continue
            if str(row.get("global_id", "")).strip() != global_id:
                continue
            other_id = _to_int(raw_id)
            if other_id is not None:
                ids.add(other_id)

        if isinstance(players_frame, pd.DataFrame) and not players_frame.empty:
            if {"id", "global_id"}.issubset(players_frame.columns):
                matches = players_frame.loc[
                    players_frame["global_id"].astype(str).str.strip() == global_id
                ]
                for row in matches.to_dict("records"):
                    other_id = _to_int(row.get("id"))
                    if other_id is not None:
                        ids.add(other_id)

        return ids

    def _same_player_identity(self, first_player_id: int, second_player_id: int) -> bool:
        """Compare canonical player identities, not league-specific internal IDs."""
        first_ids = self._player_identity_ids(first_player_id)
        second_ids = self._player_identity_ids(second_player_id)
        return bool(first_ids and second_ids and first_ids.intersection(second_ids))

    def _player_rows(
        self,
        player_id: int,
        league_id: int | None,
        competition: str,
        through_season: int,
    ) -> pd.DataFrame:
        frame = self.data.get("player_stats", pd.DataFrame()).copy()
        if frame.empty:
            return frame
        frame["_year"] = frame["season"].map(_year)
        identity_ids = self._player_identity_ids(player_id)
        global_id = ""
        players_dict = self.data.get("player_dict", {}) or {}
        player_meta = players_dict.get(_to_int(player_id), {})
        if isinstance(player_meta, dict):
            global_id = str(player_meta.get("global_id", "")).strip()

        # Resolve the canonical identity from Players itself as the final
        # authority. This also handles runtimes where player_dict was built from
        # only one representative row of a multi-ID player.
        players_frame = self.data.get("players", pd.DataFrame())
        if not global_id and isinstance(players_frame, pd.DataFrame) and not players_frame.empty:
            if {"id", "global_id"}.issubset(players_frame.columns):
                matches = players_frame[players_frame["id"].map(_to_int) == _to_int(player_id)]
                if not matches.empty:
                    global_id = str(matches.iloc[0].get("global_id", "")).strip()

        if global_id and isinstance(players_frame, pd.DataFrame) and not players_frame.empty:
            if {"id", "global_id"}.issubset(players_frame.columns):
                canonical_map = players_frame[["id", "global_id"]].copy()
                canonical_map["id"] = canonical_map["id"].map(_to_int)
                canonical_map["global_id"] = canonical_map["global_id"].astype(str).str.strip()
                canonical_map = canonical_map[canonical_map["global_id"] != ""].drop_duplicates("id", keep="last")
                canonical_by_id = canonical_map.set_index("id")["global_id"]
                row_identity = frame["player_id"].map(_to_int).map(canonical_by_id)
                identity_mask = row_identity == global_id
            else:
                identity_mask = frame["player_id"].map(_to_int).isin(identity_ids)
        elif global_id and "global_id" in frame.columns:
            identity_mask = frame["global_id"].fillna("").astype(str).str.strip() == global_id
        else:
            identity_mask = frame["player_id"].map(_to_int).isin(identity_ids)

        mask = (
            identity_mask
            & (frame["competition"].map(normalize_competition) == normalize_competition(competition))
            & (frame["_year"] <= int(through_season))
        )
        if league_id is not None:
            mask &= frame["league_id"].map(_to_int) == _to_int(league_id)
        selected = frame[mask].sort_values("_year", kind="stable").copy()
        # A canonical identity can resolve to duplicate source rows for the same
        # season/context (e.g. a legacy internal ID plus the canonical record).
        # History/decomposition needs one point per league-season-phase; preserve
        # the last source row rather than inventing a blended native rating.
        dedupe_keys = ["_year", "competition"]
        if "league_id" in selected.columns:
            dedupe_keys.insert(1, "league_id")
        selected = selected.drop_duplicates(subset=dedupe_keys, keep="last")
        return selected.reset_index(drop=True)

    def _team_rows(
        self,
        team_id: int,
        league_id: int | None,
        competition: str,
        through_season: int,
    ) -> pd.DataFrame:
        frame = self.data.get("team_season_stats", pd.DataFrame()).copy()
        if frame.empty:
            return frame
        frame["_year"] = frame["season"].map(_year)
        mask = (
            (frame["team_id"].map(_to_int) == _to_int(team_id))
            & (frame["competition"].map(normalize_competition) == normalize_competition(competition))
            & (frame["_year"] <= int(through_season))
        )
        if league_id is not None:
            mask &= frame["league_id"].map(_to_int) == _to_int(league_id)
        return frame[mask].sort_values("_year").reset_index(drop=True)

    @staticmethod
    def _latest(rows: pd.DataFrame) -> pd.Series:
        if rows.empty:
            raise ValueError("No data is available for the requested context")
        return rows.iloc[-1]

    def _target_context_score(
        self,
        player_id: int,
        team_id: int,
        target_league: int,
        competition: str,
        through_season: int,
        *,
        source_league: int | None = None,
        player_overrides: dict[str, Any] | None = None,
    ) -> tuple[float, dict[str, Any]]:
        """Report team context conservatively without inventing roster-fit calibration.

        The legacy cross-league transition estimator has no validated conditional
        coefficients for role/minutes/usage or roster complementarity. Return its
        neutral anchor and expose that gap instead of manufacturing a Team Fit.
        """
        team_rows = self._team_rows(team_id, target_league, competition, through_season)
        player_rows = self._player_rows(player_id, source_league, competition, through_season)
        overrides = player_overrides if isinstance(player_overrides, dict) else {}
        return 0.65, {
            "available": False,
            "status": "unvalidated_roster_complementarity",
            "team_context_available": not team_rows.empty,
            "player_source_context_available": not player_rows.empty,
            "team_context_season": int(through_season),
            "roster_complementarity_scored": False,
            "player_context_assumptions_provided": bool(overrides),
            "player_context_assumptions_quantified": False,
            "reason": (
                "Historical team-season aggregates do not constitute a validated "
                "roster-aware conditional fit model for this cross-league scenario."
            ),
        }

    def _direct_prediction(
        self,
        player_id: int,
        team_id: int,
        league_id: int,
        season: int,
        competition: str,
        *,
        snapshot: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        snapshot = snapshot or build_historical_snapshot(self.data, season)
        scoped = scope_prediction_context(
            snapshot,
            player_id,
            team_id,
            league_id,
            competition,
            season,
        )
        engine = StrictWhatIfEngine(self.ensemble, scoped)
        result = engine.predict_in_team(
            player_id, team_id, season, competition=competition
        )
        return result, scoped

    # ------------------------------------------------------------------
    # Descriptive analysis
    # ------------------------------------------------------------------
    def _player_competition(self, spec, players, teams, source_league, target_league):
        """Return the player's observed season and competition comparison only."""
        del teams, target_league
        if not players:
            raise ValueError("player is required")
        competition = normalize_competition(spec.get("competition"))
        comparison = normalize_competition(spec.get("comparison_competition") or "RS")
        season = int(spec["season"])
        rows = self._player_rows(players[0], source_league, competition, season)
        latest = self._latest(rows)
        compare_rows = self._player_rows(players[0], source_league, comparison, season)
        compare = compare_rows.iloc[-1] if not compare_rows.empty else None
        deltas: dict[str, float] = {}
        if compare is not None and competition != comparison:
            for metric in (
                "rating", "minutes_per_game", "points", "assists",
                "ts_pct", "usg_pct", "bpm", "net_rtg",
            ):
                if (
                    metric in latest and metric in compare
                    and pd.notna(latest.get(metric)) and pd.notna(compare.get(metric))
                ):
                    deltas[metric] = round(
                        _finite(latest[metric]) - _finite(compare[metric]), 4
                    )
        games = int(
            pd.to_numeric(rows.get("games_played", 0), errors="coerce")
            .fillna(0).sum()
        )
        return {
            "result": {
                "player": self._player_name(players[0]),
                "league": self._league_name(source_league),
                "competition": competition,
                "latest_season": int(latest["_year"]),
                "latest": _serialise(latest, _PLAYER_METRICS),
                "comparison_competition": comparison if compare is not None else None,
                "comparison": _serialise(compare, _PLAYER_METRICS) if compare is not None else None,
                "deltas": deltas,
            },
            "evidence": [
                {"type": "historical_seasons", "count": int(len(rows)), "games": games}
            ],
            "support": {
                "method": "observed_data",
                "samples": games,
                "confidence": _confidence(games),
            },
            "limitations": [],
        }

    def _team_competition(self, spec, players, teams, source_league, target_league):
        del players, target_league
        if not teams:
            raise ValueError("team is required")
        competition = normalize_competition(spec.get("competition"))
        comparison = normalize_competition(spec.get("comparison_competition") or "RS")
        season = int(spec["season"])
        rows = self._team_rows(teams[0], source_league, competition, season)
        latest = self._latest(rows)
        compare_rows = self._team_rows(teams[0], source_league, comparison, season)
        compare = compare_rows.iloc[-1] if not compare_rows.empty else None
        deltas: dict[str, float] = {}
        if compare is not None and competition != comparison:
            for metric in _TEAM_METRICS:
                if pd.notna(latest.get(metric)) and pd.notna(compare.get(metric)):
                    deltas[metric] = round(_finite(latest[metric]) - _finite(compare[metric]), 4)
        return {
            "result": {
                "team": self._team_name(teams[0]),
                "league": self._league_name(source_league),
                "competition": competition,
                "latest_season": int(latest["_year"]),
                "latest": _serialise(latest, _TEAM_METRICS),
                "comparison_competition": comparison if compare is not None else None,
                "comparison": _serialise(compare, _TEAM_METRICS) if compare is not None else None,
                "deltas": deltas,
            },
            "evidence": [{"type": "historical_seasons", "count": int(len(rows))}],
            "support": {"method": "observed_data", "samples": int(len(rows)), "confidence": _confidence(len(rows) * 5)},
            "limitations": [],
        }

    def _performance_decomposition(self, spec, players, teams, source_league, target_league):
        """Decompose season-over-season player change into volume, efficiency, role and impact."""
        del teams, target_league
        if not players:
            raise ValueError("player is required")
        season = int(spec["season"])
        competition = normalize_competition(spec["competition"])
        rows = self._player_rows(players[0], source_league, competition, season)
        if len(rows) < 2:
            raise ValueError("At least two consecutive observed seasons are required")

        current = rows.iloc[-1]
        previous = rows.iloc[-2]
        current_year = int(current["_year"])
        previous_year = int(previous["_year"])
        if current_year != previous_year + 1:
            raise ValueError("Performance decomposition requires consecutive seasons")

        metric_groups = {
            "volume": ("minutes_per_game", "points", "assists", "rebounds"),
            "efficiency": ("ts_pct", "three_point_pct", "ft_pct", "tov_pct"),
            "role": ("usg_pct", "ast_pct", "three_par"),
            # The native source-statistics rating is deliberately excluded.
            # Observed rating comparisons must use the canonical BB-Rating below.
            "impact": ("bpm", "obpm", "dbpm", "net_rtg"),
        }
        deltas: dict[str, dict[str, float]] = {}
        for group, metrics in metric_groups.items():
            group_delta: dict[str, float] = {}
            for metric in metrics:
                a = current.get(metric)
                b = previous.get(metric)
                if pd.notna(a) and pd.notna(b):
                    group_delta[metric] = round(_finite(a) - _finite(b), 4)
            deltas[group] = group_delta

        minutes_delta = deltas["volume"].get("minutes_per_game", 0.0)
        points_delta = deltas["volume"].get("points", 0.0)
        ts_delta = deltas["efficiency"].get("ts_pct", 0.0)

        # Rate-normalized production helps distinguish a larger role/more minutes
        # from a change in per-minute production. It is descriptive, not causal.
        rate_metrics = ("points", "assists", "rebounds", "steals", "blocks")

        def per36_profile(row: pd.Series) -> dict[str, float]:
            minutes = _finite(row.get("minutes_per_game"))
            if minutes <= 0:
                return {}
            profile: dict[str, float] = {}
            for metric in rate_metrics:
                value = row.get(metric)
                if pd.notna(value):
                    profile[f"{metric}_per36"] = round(_finite(value) * 36.0 / minutes, 3)
            return profile

        previous_per36 = per36_profile(previous)
        current_per36 = per36_profile(current)
        per36_deltas = {
            metric: round(current_per36[metric] - previous_per36[metric], 3)
            for metric in current_per36.keys() & previous_per36.keys()
        }

        player_meta = self.data.get("player_dict", {}).get(_to_int(players[0]), {})
        global_id = str(player_meta.get("global_id", "")) if isinstance(player_meta, dict) else ""
        previous_bb_rating_detail = self._bb_rating_detail_for_season(
            global_id, source_league, previous_year, competition
        )
        current_bb_rating_detail = self._bb_rating_detail_for_season(
            global_id, source_league, current_year, competition
        )
        previous_bb_rating = (
            int(previous_bb_rating_detail["score"])
            if isinstance(previous_bb_rating_detail, dict) else None
        )
        current_bb_rating = (
            int(current_bb_rating_detail["score"])
            if isinstance(current_bb_rating_detail, dict) else None
        )
        bb_rating_delta = (
            current_bb_rating - previous_bb_rating
            if previous_bb_rating is not None and current_bb_rating is not None
            else None
        )
        bb_rating_contribution_decomposition = _bb_rating_contribution_decomposition(
            previous_bb_rating_detail,
            current_bb_rating_detail,
            previous_year,
            current_year,
        )

        if abs(minutes_delta) > 1.5 and abs(points_delta) > 0:
            volume_interpretation = (
                "minutes and per-game production changed together; compare the "
                "rate_adjusted_production values before interpreting the difference; "
                "minutes alone do not explain the BB-Rating change"
            )
        else:
            volume_interpretation = (
                "the observed minute and per-game production changes do not, by "
                "themselves, identify what explains the BB-Rating change"
            )

        if abs(ts_delta) >= 0.02:
            efficiency_interpretation = "shooting efficiency changed materially"
        else:
            efficiency_interpretation = "shooting efficiency was relatively stable"

        impact_interpretation = None
        if bb_rating_delta is not None:
            if abs(bb_rating_delta) >= 5:
                impact_interpretation = (
                    "BB-Rating changed materially; this is an observed outcome, "
                    "not a causal decomposition"
                )
            else:
                impact_interpretation = "BB-Rating was relatively stable"

        current_calendar_year = int(pd.Timestamp.now().year)
        if current_year == current_calendar_year:
            current_season_status = "in_progress"
        elif current_year < current_calendar_year:
            current_season_status = "complete"
        else:
            current_season_status = "unknown"

        public_metrics = tuple(metric for metric in _PLAYER_METRICS if metric != "rating")
        return {
            "result": {
                "player": self._player_name(players[0]),
                "league": self._league_name(source_league),
                "league_key": self._league_key(source_league),
                "competition": competition,
                "previous_season": previous_year,
                "current_season": current_year,
                "current_season_status": current_season_status,
                "is_provisional": current_season_status == "in_progress",
                "previous": _serialise(previous, public_metrics),
                "current": _serialise(current, public_metrics),
                "deltas": deltas,
                "rate_adjusted_production": {
                    "unit": "per_36_minutes",
                    "previous_per36": previous_per36,
                    "current_per36": current_per36,
                    "deltas": per36_deltas,
                },
                "previous_bb_rating": previous_bb_rating,
                "current_bb_rating": current_bb_rating,
                "bb_rating_delta": bb_rating_delta,
                "bb_rating_contribution_decomposition": (
                    bb_rating_contribution_decomposition
                    if bb_rating_contribution_decomposition is not None
                    else {"available": False}
                ),
                "interpretation": {
                    "volume": volume_interpretation,
                    "efficiency": efficiency_interpretation,
                    "impact": impact_interpretation,
                    "causal_attribution": "not_identified",
                },
            },
            "evidence": [
                {"type": "consecutive_seasons", "count": 2},
                {"type": "metric_groups", "groups": list(metric_groups)},
                {"type": "rate_adjusted_production", "unit": "per_36_minutes"},
            ],
            "support": {
                "method": "observed_season_over_season_decomposition",
                "samples": int(current.get("games_played", 0) or 0),
                "confidence": _confidence(int(current.get("games_played", 0) or 0)),
            },
            "limitations": [
                "This decomposition describes season-over-season changes; it does not establish causal effects.",
                "A season marked in_progress is provisional and must not be described as a completed-season result.",
            ],
        }

    def _player_trend(self, spec, players, teams, source_league, target_league):
        del teams, target_league
        if not players:
            raise ValueError("player is required")
        rows = self._player_rows(players[0], source_league, spec["competition"], int(spec["season"]))
        if rows.empty:
            raise ValueError("No player history is available")
        series = [
            {"season": int(row["_year"]), **_serialise(row, _PLAYER_METRICS)}
            for row in rows.to_dict("records")
        ]
        first, last = rows.iloc[0], rows.iloc[-1]
        return {
            "result": {
                "player": self._player_name(players[0]),
                "competition": normalize_competition(spec["competition"]),
                "series": series,
                "rating_change": round(_finite(last.get("rating")) - _finite(first.get("rating")), 3),
                "peak_rating": round(float(pd.to_numeric(rows["rating"], errors="coerce").max()), 3) if "rating" in rows else None,
            },
            "evidence": [{"type": "seasons", "count": len(series)}],
            "support": {"method": "observed_data", "samples": len(series), "confidence": _confidence(len(series) * 6)},
            "limitations": [],
        }

    def _team_trend(self, spec, players, teams, source_league, target_league):
        del players, target_league
        if not teams:
            raise ValueError("team is required")
        rows = self._team_rows(teams[0], source_league, spec["competition"], int(spec["season"]))
        if rows.empty:
            raise ValueError("No team history is available")
        series = [
            {"season": int(row["_year"]), **_serialise(row, _TEAM_METRICS)}
            for row in rows.to_dict("records")
        ]
        return {
            "result": {"team": self._team_name(teams[0]), "competition": normalize_competition(spec["competition"]), "series": series},
            "evidence": [{"type": "seasons", "count": len(series)}],
            "support": {"method": "observed_data", "samples": len(series), "confidence": _confidence(len(series) * 6)},
            "limitations": [],
        }

    def _player_compare(self, spec, players, teams, source_league, target_league):
        del teams, target_league
        if len(players) < 2:
            raise ValueError("at least two players are required")
        season, competition = int(spec["season"]), normalize_competition(spec["competition"])
        compared = []
        for player_id in players[:8]:
            latest = self._latest(self._player_rows(player_id, source_league, competition, season))
            compared.append({"player": self._player_name(player_id), "season": int(latest["_year"]), "metrics": _serialise(latest, _PLAYER_METRICS)})
        return {"result": {"competition": competition, "players": compared}, "evidence": [], "support": {"method": "observed_data", "samples": len(compared), "confidence": "high"}, "limitations": []}

    def _team_compare(self, spec, players, teams, source_league, target_league):
        del players, target_league
        if len(teams) < 2:
            raise ValueError("at least two teams are required")
        season, competition = int(spec["season"]), normalize_competition(spec["competition"])
        compared = []
        for team_id in teams[:8]:
            latest = self._latest(self._team_rows(team_id, source_league, competition, season))
            compared.append({"team": self._team_name(team_id), "season": int(latest["_year"]), "metrics": _serialise(latest, _TEAM_METRICS)})
        return {"result": {"competition": competition, "teams": compared}, "evidence": [], "support": {"method": "observed_data", "samples": len(compared), "confidence": "high"}, "limitations": []}

    # ------------------------------------------------------------------
    # Supervised/direct prediction and cross-league transfer
    # ------------------------------------------------------------------
    def _clutch_analysis(self, spec, players, teams, source_league, target_league):
        del teams, target_league
        if not players:
            raise ValueError("player is required")
        season = int(spec["season"])
        competition = normalize_competition(spec["competition"])
        rows = self._player_rows(players[0], source_league, competition, season)
        if rows.empty:
            raise ValueError("No player history is available for the requested clutch context")

        metrics = (
            "clutch_games", "clutch_pts", "clutch_fg2m", "clutch_fg2a",
            "clutch_fg3m", "clutch_fg3a", "clutch_ftm", "clutch_fta",
            "clutch_ast", "clutch_orb", "clutch_drb", "clutch_stl",
            "clutch_blk", "clutch_tov", "clutch_fg_pct", "clutch_fg2_pct",
            "clutch_fg3_pct", "clutch_ft_pct", "clutch_efg_pct",
            "clutch_ts_pct", "clutch_ftr", "clutch_three_par",
            "clutch_ast_to_tov", "clutch_ortg", "clutch_drtg",
            "clutch_net_rtg", "clutch_team_id", "clutch_clutchness_rating",
        )
        # The detailed fields are the source-row marker. Do not mistake the
        # legacy COALESCE(..., 0) defaults in PlayerCompetitionStats for a real
        # clutch row; the native source row may not exist for a season/context.
        detail_markers = (
            "clutch_fg2a", "clutch_fg3a", "clutch_fta", "clutch_ast",
            "clutch_orb", "clutch_drb", "clutch_stl", "clutch_blk",
            "clutch_tov", "clutch_clutchness_rating",
        )
        detailed_schema_available = any(column in rows.columns for column in detail_markers)

        def has_clutch_row(row: dict[str, Any]) -> bool:
            if detailed_schema_available:
                return any(
                    column in row and pd.notna(row.get(column))
                    for column in detail_markers
                )
            # Backward-compatible partial mode until ai_source_full.sql is rerun
            # to materialize the expanded clutch projection.
            games = _finite(row.get("clutch_games"), 0.0)
            return math.isfinite(games) and games > 0

        def snapshot(row: dict[str, Any]) -> dict[str, Any]:
            available = has_clutch_row(row)
            result = _serialise(row, metrics)
            result["data_available"] = bool(available)
            if not available:
                for metric in metrics:
                    result.pop(metric, None)
                return result
            games = _finite(row.get("clutch_games"), float("nan"))
            points = _finite(row.get("clutch_pts"), float("nan"))
            if math.isfinite(games) and games > 0 and math.isfinite(points):
                result["clutch_pts_per_game"] = round(points / games, 3)
            return result

        all_rows = rows.tail(8).to_dict("records")
        history_snapshots = [
            {"season": int(row["_year"]), **snapshot(row)}
            for row in all_rows
        ]
        history_with_data = [
            item for item in history_snapshots if item.get("data_available")
        ]
        latest = snapshot(self._latest(rows).to_dict())
        samples = int(sum(
            max(0, int(_finite(row.get("clutch_games"), 0.0)))
            for row in all_rows if has_clutch_row(row)
        ))
        source_rows = len(history_with_data)
        available = bool(latest.get("data_available"))
        status = "available" if available else "unavailable"
        reason = None if available else (
            "No matching AdvanceStats_Clutch row is available in the canonical player context. "
            "The Scenario* simulation tables are not a source for these clutch aggregates."
        )
        return {
            "result": {
                "player": self._player_name(players[0]),
                "competition": competition,
                "through_season": season,
                "status": status,
                "reason": reason,
                "latest_clutch": latest,
                "clutch_history": history_with_data,
                "seasons_with_clutch_data": source_rows,
                "seasons_without_clutch_data_in_window": len(history_snapshots) - source_rows,
            },
            "evidence": [{
                "type": "observed_advance_stats_clutch",
                "seasons_considered": len(history_snapshots),
                "seasons_with_data": source_rows,
                "clutch_games": samples,
            }],
            "support": {
                "method": "observed_advance_stats_clutch",
                "samples": samples,
                "confidence": _confidence(samples),
            },
            "limitations": [
                "Questi sono aggregati osservati dei finali punto a punto negli ultimi cinque minuti; non sono una simulazione possesso per possesso.",
                "Il ClutchnessRating sorgente è descrittivo e non equivale al BB-Rating canonico 1–100.",
                "Con meno di cinque partite clutch il campione è piccolo; percentuali e ORtg/DRtg possono essere instabili.",
                "Per attribuire un effetto individuale servono controlli per avversari, compagni, quintetti e stato della partita.",
            ],
        }

    def _team_lineup_context_association(
        self,
        player_id: int,
        player_rows: pd.DataFrame,
        season: int,
        competition: str,
        source_league: int,
    ) -> dict[str, Any]:
        """Compare observed team Net Rating in lineups with/without a player.

        This is a descriptive on-court association, not an estimate of the
        player's causal contribution. Comparisons are scoped to the same team,
        league context, season and competition to reduce obvious context mixing.
        """
        stints = self.data.get("lineup_stints")
        game_stints_source = self.data.get("lineup_game_stints")
        has_game_stints_source = (
            isinstance(game_stints_source, pd.DataFrame) and not game_stints_source.empty
        )
        if not isinstance(stints, pd.DataFrame) or stints.empty:
            if has_game_stints_source:
                stints = game_stints_source
        empty_result = {
            "status": "unavailable",
            "method": "within_team_season_lineup_presence_association",
            "outcome": "observed_team_net_rating",
            "is_causal": False,
            "seasons_compared": 0,
            "player_lineup_possessions": 0.0,
            "other_lineup_possessions": 0.0,
            "net_rating_with_player": None,
            "net_rating_without_player": None,
            "difference": None,
            "by_season": [],
            "teammate_associations": [],
            "pair_complementarity_model": [],
        }
        if not isinstance(stints, pd.DataFrame) or stints.empty:
            return {**empty_result, "reason": "Lineup stint data is unavailable for this context."}

        required = {"player_ids", "team_id", "season", "competition", "possessions", "net_rtg"}
        missing = sorted(required - set(stints.columns))
        if missing:
            return {
                **empty_result,
                "reason": "Lineup feed is missing required fields: " + ", ".join(missing),
            }
        if player_rows.empty or "team_id" not in player_rows.columns:
            return {**empty_result, "reason": "Player team-season history is unavailable."}

        scoped_player_rows = player_rows.copy()
        if "_year" not in scoped_player_rows.columns:
            scoped_player_rows["_year"] = scoped_player_rows["season"].map(_year)
        scoped_player_rows["_team_id"] = scoped_player_rows["team_id"].map(_to_int)
        scoped_player_rows = scoped_player_rows[
            (scoped_player_rows["_year"] >= max(2000, int(season) - 3))
            & (scoped_player_rows["_year"] <= int(season))
            & scoped_player_rows["_team_id"].notna()
        ].copy()
        if "league_id" in scoped_player_rows.columns:
            scoped_player_rows = scoped_player_rows[
                scoped_player_rows["league_id"].map(_to_int) == _to_int(source_league)
            ]
        if "competition" in scoped_player_rows.columns:
            scoped_player_rows = scoped_player_rows[
                scoped_player_rows["competition"].map(normalize_competition) == competition
            ]
        contexts = {
            (int(row["_year"]), int(row["_team_id"]))
            for row in scoped_player_rows.to_dict("records")
            if row.get("_year") is not None and row.get("_team_id") is not None
        }
        if not contexts:
            return {**empty_result, "reason": "No matching player team-season contexts were found."}

        frame = stints.copy()
        frame["_year"] = frame["season"].map(_year)
        frame["_team_id"] = frame["team_id"].map(_to_int)
        frame["_competition"] = frame["competition"].map(normalize_competition)
        frame = frame[
            (frame["_year"] >= max(2000, int(season) - 3))
            & (frame["_year"] <= int(season))
            & (frame["_competition"] == competition)
        ].copy()
        if "league_key" in frame.columns and "league_key" in scoped_player_rows.columns:
            keys = {
                str(value).strip()
                for value in scoped_player_rows["league_key"].dropna().tolist()
                if str(value).strip()
            }
            if keys:
                frame = frame[frame["league_key"].astype(str).str.strip().isin(keys)].copy()
        frame = frame[
            [
                (int(year), int(team_id)) in contexts
                if year is not None and team_id is not None else False
                for year, team_id in zip(frame["_year"], frame["_team_id"])
            ]
        ].copy()
        if frame.empty:
            return {**empty_result, "reason": "No lineup stints match the player's observed team-season contexts."}

        def lineup_ids(value: Any) -> set[int]:
            if isinstance(value, (list, tuple, set)):
                raw_values = value
            elif value is None or (isinstance(value, float) and math.isnan(value)):
                return set()
            else:
                raw_values = str(value).strip().strip("[](){}").replace(" ", "").split(",")
            found = set()
            for raw in raw_values:
                parsed = _to_int(raw)
                if parsed is not None:
                    found.add(int(parsed))
            return found

        frame["_lineup_player_ids"] = frame["player_ids"].map(lineup_ids)
        frame["_has_player"] = frame["_lineup_player_ids"].map(
            lambda values: int(player_id) in values
        )
        frame["_possessions"] = pd.to_numeric(frame["possessions"], errors="coerce")
        frame["_net_rtg"] = pd.to_numeric(frame["net_rtg"], errors="coerce")
        frame = frame[
            frame["_possessions"].gt(0)
            & frame["_net_rtg"].map(lambda value: math.isfinite(_finite(value, np.nan)))
        ].copy()
        if frame.empty:
            return {**empty_result, "reason": "Matching lineup stints have no valid possessions and Net Rating."}

        def summarize(group: pd.DataFrame) -> tuple[float | None, float]:
            possessions = float(group["_possessions"].sum()) if not group.empty else 0.0
            if possessions <= 0:
                return None, 0.0
            weighted = float((group["_net_rtg"] * group["_possessions"]).sum() / possessions)
            return weighted, possessions

        by_season = []
        matched_groups = []
        for (year, team_id), context in frame.groupby(["_year", "_team_id"], dropna=True):
            with_player = context[context["_has_player"]]
            without_player = context[~context["_has_player"]]
            with_net, with_possessions = summarize(with_player)
            without_net, without_possessions = summarize(without_player)
            if with_net is None or without_net is None:
                continue
            matched_groups.append(context)
            by_season.append({
                "season": int(year),
                "team": self._team_name(int(team_id)),
                "net_rating_with_player": round(with_net, 3),
                "net_rating_without_player": round(without_net, 3),
                "difference": round(with_net - without_net, 3),
                "player_lineup_possessions": round(with_possessions, 2),
                "other_lineup_possessions": round(without_possessions, 2),
                "lineups_with_player": int(len(with_player)),
                "lineups_without_player": int(len(without_player)),
            })
        if not by_season:
            return {
                **empty_result,
                "status": "insufficient_evidence",
                "reason": "The same-team-season data does not contain valid lineup samples both with and without the player.",
            }

        # Pool only team-season groups that have both lineup conditions. Otherwise
        # the aggregate would mix unmatched seasons into a comparison whose
        # per-season evidence had correctly excluded them.
        matched_frame = pd.concat(matched_groups, ignore_index=True)
        with_possessions = sum(row["player_lineup_possessions"] for row in by_season)
        without_possessions = sum(row["other_lineup_possessions"] for row in by_season)
        with_net, _ = summarize(matched_frame[matched_frame["_has_player"]])
        without_net, _ = summarize(matched_frame[~matched_frame["_has_player"]])

        # Teammate presence is evaluated only among stints where the subject
        # player is on court, and only within the same team-season. These are
        # descriptive lineup associations and cannot separate teammate skill
        # from role assignment, opponent selection or game-state effects.
        teammate_associations = []
        for (year, team_id), context in frame[frame["_has_player"]].groupby(
            ["_year", "_team_id"], dropna=True
        ):
            candidate_ids = set()
            for lineup in context["_lineup_player_ids"]:
                candidate_ids.update(int(value) for value in lineup if int(value) != int(player_id))
            for teammate_id in sorted(candidate_ids):
                teammate_present = context["_lineup_player_ids"].map(
                    lambda values: int(teammate_id) in values
                )
                with_teammate = context[teammate_present]
                without_teammate = context[~teammate_present]
                teammate_net, teammate_possessions = summarize(with_teammate)
                without_net_in_player_lineups, without_possessions_in_player_lineups = summarize(without_teammate)
                enough = teammate_possessions >= 100 and without_possessions_in_player_lineups >= 100
                teammate_associations.append({
                    "teammate": self._player_name(int(teammate_id)),
                    "season": int(year),
                    "team": self._team_name(int(team_id)),
                    "status": (
                        "exploratory_observational_association"
                        if enough else "insufficient_evidence"
                    ),
                    "team_net_rating_with_both": (
                        round(teammate_net, 3) if enough and teammate_net is not None else None
                    ),
                    "team_net_rating_with_player_without_teammate": (
                        round(without_net_in_player_lineups, 3)
                        if enough and without_net_in_player_lineups is not None else None
                    ),
                    "difference": (
                        round(teammate_net - without_net_in_player_lineups, 3)
                        if enough and teammate_net is not None and without_net_in_player_lineups is not None
                        else None
                    ),
                    "possessions_with_both": round(teammate_possessions, 2),
                    "possessions_with_player_without_teammate": round(
                        without_possessions_in_player_lineups, 2
                    ),
                })
        teammate_associations = sorted(
            teammate_associations,
            key=lambda row: (
                row["status"] == "exploratory_observational_association",
                row["possessions_with_both"] + row["possessions_with_player_without_teammate"],
            ),
            reverse=True,
        )[:12]

        # Prefer game-level PBP-derived lineups for pair interaction analysis;
        # keep the season-aggregated feed for legacy descriptive summaries.
        complementarity_frame = frame
        if has_game_stints_source:
            game_frame = game_stints_source.copy()
            if {"player_ids", "team_id", "season", "competition", "possessions", "net_rtg"}.issubset(game_frame.columns):
                game_frame["_year"] = game_frame["season"].map(_year)
                game_frame["_team_id"] = game_frame["team_id"].map(_to_int)
                game_frame["_competition"] = game_frame["competition"].map(normalize_competition)
                game_frame = game_frame[
                    (game_frame["_year"] >= max(2000, int(season) - 3))
                    & (game_frame["_year"] <= int(season))
                    & (game_frame["_competition"] == competition)
                    & game_frame["_team_id"].notna()
                ].copy()
                game_frame = game_frame[
                    [
                        (int(year), int(team_id)) in contexts
                        if year is not None and team_id is not None else False
                        for year, team_id in zip(game_frame["_year"], game_frame["_team_id"])
                    ]
                ].copy()
                if (
                    "league_key" in game_frame.columns
                    and "league_key" in scoped_player_rows.columns
                ):
                    keys = {
                        str(value).strip()
                        for value in scoped_player_rows["league_key"].dropna().tolist()
                        if str(value).strip()
                    }
                    if keys:
                        game_frame = game_frame[
                            game_frame["league_key"].astype(str).str.strip().isin(keys)
                        ].copy()
                if not game_frame.empty:
                    game_frame["_lineup_player_ids"] = game_frame["player_ids"].map(lineup_ids)
                    complementarity_frame = game_frame

        # Estimate the pair interaction beyond additive player and team/game
        # context. Rank candidates by observed shared possessions before fitting:
        # the game-cluster bootstrap is expensive, so avoid fitting every short
        # exposure found across several seasons.
        candidate_shared_possessions: dict[int, float] = {}
        for _, lineup_row in complementarity_frame.iterrows():
            lineup = lineup_row.get("_lineup_player_ids", frozenset())
            if int(player_id) not in lineup:
                continue
            possessions = _finite(
                lineup_row.get("possessions", lineup_row.get("_possessions", 0.0)), 0.0
            )
            for value in lineup:
                teammate_id = int(value)
                if teammate_id == int(player_id):
                    continue
                candidate_shared_possessions[teammate_id] = (
                    candidate_shared_possessions.get(teammate_id, 0.0)
                    + max(0.0, possessions)
                )
        # Keep a deterministic, evidence-ranked shortlist for interactive latency.
        candidate_teammate_ids = [
            teammate_id for teammate_id, _ in sorted(
                candidate_shared_possessions.items(),
                key=lambda item: (-item[1], item[0]),
            )[:12]
        ]
        pair_support = []
        for teammate_id in candidate_teammate_ids:
            estimate = estimate_lineup_complementarity(
                complementarity_frame,
                focal_player_id=int(player_id),
                teammate_player_id=int(teammate_id),
            )
            estimate["teammate"] = self._player_name(int(teammate_id))
            estimate["focal_player"] = self._player_name(int(player_id))
            estimate["data_cutoff_season"] = int(season)
            estimate["is_provisional"] = int(season) == int(pd.Timestamp.utcnow().year)
            pair_support.append(estimate)
        pair_complementarity_model = pair_support
        pair_complementarity_model = sorted(
            pair_complementarity_model,
            key=lambda row: (
                row.get("status") == "exploratory_adjusted_interaction",
                row.get("diagnostics", {}).get("teammate_cell_possessions", 0.0),
                row.get("teammate_player_id", 0),
            ),
            reverse=True,
        )[:12]

        adequately_supported = (
            len(by_season) >= 2
            and with_possessions >= 100
            and without_possessions >= 100
        )
        return {
            **empty_result,
            "status": "exploratory_observational_association" if adequately_supported else "insufficient_evidence",
            "reason": None if adequately_supported else (
                "Reliable summary requires at least two matched seasons and at least 100 possessions "
                "in both lineup groups; the per-season observations are shown without a pooled conclusion."
            ),
            "seasons_compared": len(by_season),
            "player_lineup_possessions": round(with_possessions, 2),
            "other_lineup_possessions": round(without_possessions, 2),
            "net_rating_with_player": round(with_net, 3) if adequately_supported and with_net is not None else None,
            "net_rating_without_player": round(without_net, 3) if adequately_supported and without_net is not None else None,
            "difference": round(with_net - without_net, 3) if adequately_supported and with_net is not None and without_net is not None else None,
            "by_season": sorted(by_season, key=lambda row: row["season"]),
            "teammate_associations": teammate_associations,
            "pair_complementarity_model": pair_complementarity_model,
            "complementarity_interpretation": (
                "Interaction additive-aggiustata sul Net Rating dei quintetti; evidenza osservazionale, "
                "non effetto causale sul BB-Rating individuale e non sommabile agli ATT."
            ),
        }

    def _build_team_switch_causal_panel(
        self, source_league, competition, through_season, *,
        include_in_progress_outcome: bool = False,
        expanded_support: bool = True,
    ):
        """Build one latest valid transition per canonical player identity.

        By default (``expanded_support``, shared by serving, persisted refreshes
        and candidate validation) every eligible transition is kept, one row per
        player and transition season, and only the two pre-outcome seasons t-2
        and t-1 must be at the same team; the t-3 season, when present, only
        feeds the pre-trend covariate. ``expanded_support=False`` restores the
        strict one-row-per-player, three-stable-season panel.

        The default is completed-season-only and is used for persisted refreshes.
        An explicit chat-time request may separately evaluate the current season
        as a provisional cohort with two stable pre-outcome seasons; its older
        pretrend covariate is missing when no earlier season exists. That panel
        must not be persisted or mixed with completed-season outcomes. Treatment
        is an observed team switch, not a player-specific causal effect.
        """
        frame = self.data.get("player_stats", pd.DataFrame()).copy()
        empty = pd.DataFrame()
        required = {"player_id", "season", "league_id", "competition", "team_id"}
        if frame.empty or not required.issubset(frame.columns):
            return empty
        frame["_year"] = frame["season"].map(_nullable_year)
        frame["_league_int"] = frame["league_id"].map(_nullable_int)
        frame["_comp"] = frame["competition"].map(normalize_competition)
        frame = frame[frame["_year"].notna() & frame["_league_int"].notna()].copy()
        if frame.empty:
            return empty
        current_calendar_year = int(pd.Timestamp.utcnow().year)
        outcome_cutoff = min(
            int(through_season),
            current_calendar_year if include_in_progress_outcome else current_calendar_year - 1,
        )
        frame = frame[
            (frame["_league_int"] == _nullable_int(source_league))
            & (frame["_comp"] == normalize_competition(competition))
            & (frame["_year"] <= outcome_cutoff)
        ].copy()
        if frame.empty:
            return empty

        players_frame = self.data.get("players", pd.DataFrame())
        if isinstance(players_frame, pd.DataFrame) and {"id", "global_id"}.issubset(players_frame.columns):
            canonical_columns = ["id", "global_id"] + [column for column in ("birth_date", "age", "position") if column in players_frame.columns]
            canonical = players_frame[canonical_columns].copy()
            canonical["id"] = canonical["id"].map(_nullable_int)
            canonical["global_id"] = canonical["global_id"].fillna("").astype(str).str.strip()
            canonical = canonical[(canonical["id"].notna()) & (canonical["global_id"] != "")].drop_duplicates("id", keep="last")
            identity_map = canonical.set_index("id")["global_id"]
            frame["_global_id"] = frame["player_id"].map(_nullable_int).map(identity_map)
            if "global_id" in frame.columns:
                frame["_global_id"] = frame["_global_id"].fillna(frame["global_id"].fillna("").astype(str).str.strip())
            meta_by_id = canonical.set_index("id").to_dict("index")
        elif "global_id" in frame.columns:
            frame["_global_id"] = frame["global_id"].fillna("").astype(str).str.strip()
            meta_by_id = {}
        else:
            return empty
        frame = frame[frame["_global_id"].fillna("").astype(str).str.strip() != ""].copy()
        frame["_team_int"] = frame["team_id"].map(_nullable_int)
        if frame.empty:
            return empty

        def normalize_team_global(value):
            if value is None or pd.isna(value):
                return ""
            normalized = str(value).strip().casefold()
            return "" if normalized in {"", "nan", "none", "null", "<na>"} else normalized

        team_registry = self.data.get("teams", pd.DataFrame())
        team_global_by_local = {}
        if isinstance(team_registry, pd.DataFrame) and {"id", "global_id"}.issubset(team_registry.columns):
            for team_row in team_registry[["id", "global_id"]].to_dict("records"):
                local_id = _nullable_int(team_row.get("id"))
                global_id_value = normalize_team_global(team_row.get("global_id"))
                if local_id is not None and global_id_value:
                    team_global_by_local[local_id] = global_id_value

        direct_team_global = (
            frame["team_global_id"].map(normalize_team_global)
            if "team_global_id" in frame.columns
            else pd.Series("", index=frame.index, dtype=object)
        )
        frame["_team_global_id"] = direct_team_global.where(
            direct_team_global.ne(""),
            frame["_team_int"].map(team_global_by_local).fillna(""),
        )
        frame["_team_key"] = "local:" + frame["_team_int"].astype("Int64").astype(str)
        has_global_team = frame["_team_global_id"].ne("")
        frame.loc[has_global_team, "_team_key"] = (
            "global:" + frame.loc[has_global_team, "_team_global_id"].astype(str)
        )
        frame.loc[frame["_team_int"].isna() & ~has_global_team, "_team_key"] = ""
        frame = frame[frame["_team_key"].astype(str).str.strip().ne("")].copy()
        if frame.empty:
            return empty

        # Collapse legacy/canonical duplicate IDs and multi-row duplicates to one
        # observed player-season, preferring the row with the greatest minutes.
        if "minutes_per_game" in frame.columns:
            frame["_minutes_sort"] = pd.to_numeric(frame["minutes_per_game"], errors="coerce").fillna(-1)
            frame = frame.sort_values(["_global_id", "_year", "_minutes_sort"], kind="stable")
        else:
            frame = frame.sort_values(["_global_id", "_year"], kind="stable")
        frame = frame.drop_duplicates(["_global_id", "_year"], keep="last")

        team_stats = self.data.get("team_season_stats", pd.DataFrame()).copy()
        if team_stats.empty or not {"team_id", "season", "league_id", "competition"}.issubset(team_stats.columns):
            return empty
        team_stats["_year"] = team_stats["season"].map(_nullable_year)
        team_stats["_team_int"] = team_stats["team_id"].map(_nullable_int)
        team_stats["_league_int"] = team_stats["league_id"].map(_nullable_int)
        team_stats["_comp"] = team_stats["competition"].map(normalize_competition)
        team_identity = pd.Series("", index=team_stats.index, dtype=object)
        for identity_column in ("global_id", "team_global_id"):
            if identity_column in team_stats.columns:
                candidate_identity = team_stats[identity_column].map(normalize_team_global)
                team_identity = team_identity.where(team_identity.ne(""), candidate_identity)
        team_stats["_team_global_id"] = team_identity.where(
            team_identity.ne(""),
            team_stats["_team_int"].map(team_global_by_local).fillna(""),
        )
        team_stats["_team_key"] = "local:" + team_stats["_team_int"].astype("Int64").astype(str)
        has_global_team_stats = team_stats["_team_global_id"].ne("")
        team_stats.loc[has_global_team_stats, "_team_key"] = (
            "global:" + team_stats.loc[has_global_team_stats, "_team_global_id"].astype(str)
        )
        team_stats.loc[
            team_stats["_team_int"].isna() & ~has_global_team_stats, "_team_key"
        ] = ""
        team_stats = team_stats[
            team_stats["_year"].notna()
            & team_stats["_league_int"].notna()
            & team_stats["_team_key"].astype(str).str.strip().ne("")
        ].copy()
        if team_stats.empty:
            return empty
        team_stats = team_stats[
            (team_stats["_league_int"] == _nullable_int(source_league))
            & (team_stats["_comp"] == normalize_competition(competition))
            & (team_stats["_year"] <= outcome_cutoff)
        ].copy()

        def team_strength(team_key, year):
            candidates = team_stats[
                (team_stats["_team_key"].astype(str) == str(team_key))
                & (team_stats["_year"] == year)
            ]
            if candidates.empty:
                return np.nan
            team = candidates.iloc[-1]
            net = _finite(team.get("net_rtg"), np.nan)
            if math.isfinite(net):
                return net
            off = _finite(team.get("offensive_rating"), np.nan)
            defense = _finite(team.get("defensive_rating"), np.nan)
            return off - defense if math.isfinite(off) and math.isfinite(defense) else np.nan

        # Reuse the same in-league/team-season context index as the single-player
        # attribution path. The index is relative to peers in each season, not a
        # BB-Rating value and not an independently causal team-strength measure.
        context_metrics = (
            "offensive_rating", "defensive_rating", "assists_per_game",
            "three_point_attempt_rate", "pace",
        )
        context_by_team_year = {}
        for context_year, peers in team_stats.groupby("_year", sort=True):
            for _, team_row in peers.iterrows():
                values = {metric: _finite(team_row.get(metric), np.nan) for metric in context_metrics}
                if all(not math.isfinite(value) for value in values.values()):
                    continue

                def peer_percentile(metric, value):
                    peer_values = pd.to_numeric(peers.get(metric), errors="coerce").dropna()
                    if peer_values.empty or not math.isfinite(value):
                        return 0.5
                    return float((peer_values <= value).mean())

                offense = peer_percentile("offensive_rating", values["offensive_rating"])
                defense = 1.0 - peer_percentile("defensive_rating", values["defensive_rating"])
                creation = peer_percentile("assists_per_game", values["assists_per_game"])
                spacing = peer_percentile("three_point_attempt_rate", values["three_point_attempt_rate"])
                pace_values = pd.to_numeric(peers.get("pace"), errors="coerce").dropna()
                pace_fit = 0.5
                if not pace_values.empty and math.isfinite(values["pace"]):
                    scale = float(pace_values.std(ddof=0)) or 1.0
                    pace_fit = float(np.clip(
                        1.0 - abs(values["pace"] - float(pace_values.median())) / (2.0 * scale),
                        0.0, 1.0,
                    ))
                context_by_team_year[(
                    str(team_row.get("_team_key", "")), int(context_year)
                )] = float(np.clip(
                    offense * 0.30 + defense * 0.30 + creation * 0.15
                    + spacing * 0.15 + pace_fit * 0.10,
                    0.0, 1.0,
                ))

        def team_context(team_key, year):
            return context_by_team_year.get((str(team_key), int(year)), np.nan)

        def player_age(row, player_id, year):
            direct = _finite(row.get("age"), np.nan)
            if math.isfinite(direct) and 15 <= direct <= 60:
                return direct
            meta = meta_by_id.get(_nullable_int(player_id), {}) if isinstance(meta_by_id, dict) else {}
            direct = _finite(meta.get("age"), np.nan) if isinstance(meta, dict) else np.nan
            if math.isfinite(direct) and 15 <= direct <= 60:
                return direct
            birth = meta.get("birth_date") if isinstance(meta, dict) else None
            try:
                birth_year = pd.to_datetime(birth, errors="raise").year
                age = float(year - birth_year)
                return age if 15 <= age <= 60 else np.nan
            except (TypeError, ValueError, OverflowError):
                return np.nan

        records = []
        rating_cache: dict[tuple[str, int], Any] = {}

        def rated(global_id_value, year_value):
            key = (str(global_id_value), int(year_value))
            if key not in rating_cache:
                rating_cache[key] = self._bb_rating_outcome_for_season(
                    str(global_id_value), source_league, int(year_value), competition
                )
            return rating_cache[key]

        for global_id, group in frame.groupby("_global_id", sort=False):
            group = group.sort_values("_year", kind="stable").reset_index(drop=True)
            candidate_pairs = []
            # Strict panel: four consecutive completed seasons t-3,t-2,t-1,t
            # with the team stable through t-1. Expanded validation panel: only
            # t-2,t-1,t must be consecutive with t-2 and t-1 at the same team;
            # t-3 is used for the pre-trend covariate when it exists and is
            # otherwise left missing (the estimator adds a missingness flag).
            # The t-3 -> t-2 BB-Rating delta is the pre-treatment adjustment
            # covariate; the distinct t-2 -> t-1 delta is reserved for the
            # placebo falsification test.
            for idx in range(2 if expanded_support else 3, len(group)):
                pre_before = group.iloc[idx - 2]
                before = group.iloc[idx - 1]
                after = group.iloc[idx]
                earlier = group.iloc[idx - 3] if idx >= 3 else None
                year_pre, year_before, year_after = (
                    int(pre_before["_year"]), int(before["_year"]), int(after["_year"])
                )
                if not (
                    year_before == year_pre + 1 and year_after == year_before + 1
                ):
                    continue
                year_earlier = int(earlier["_year"]) if earlier is not None else None
                if earlier is not None and year_pre != year_earlier + 1:
                    if not expanded_support:
                        continue
                    earlier, year_earlier = None, None
                if earlier is None and not expanded_support:
                    continue
                team_pre = str(pre_before.get("_team_key", "")).strip()
                team_before = str(before.get("_team_key", "")).strip()
                team_after = str(after.get("_team_key", "")).strip()
                team_earlier = (
                    str(earlier.get("_team_key", "")).strip() if earlier is not None else team_pre
                )
                if not all((team_earlier, team_pre, team_before, team_after)):
                    continue
                # Local numeric IDs can change across source tables or seasons.
                # Canonical team identity takes precedence so ID drift is not
                # misclassified as a transfer or a break in the stable-team period.
                if not (team_pre == team_before):
                    continue
                if not expanded_support and not (team_earlier == team_pre == team_before):
                    continue
                candidate_pairs.append((
                    before, after, year_before, year_after, team_before, team_after,
                    year_earlier, year_pre, earlier, pre_before,
                ))

            # Current-season players may have only t-2, t-1 and the current t
            # row in this league. Permit that explicitly requested provisional
            # transition when the team was stable in both pre-outcome seasons.
            # The t-2->t-1 placebo remains observed; t-3->t-2 adjustment is
            # marked missing and uses the estimator's explicit missingness flag.
            # All cohort-support, overlap, balance, cluster and placebo gates
            # remain enforced by estimate_team_switch_att.
            has_current_transition = any(
                int(pair[3]) == current_calendar_year for pair in candidate_pairs
            )
            if include_in_progress_outcome and not has_current_transition and len(group) >= 3:
                pre_before = group.iloc[-3]
                before = group.iloc[-2]
                after = group.iloc[-1]
                year_pre, year_before, year_after = (
                    int(pre_before["_year"]), int(before["_year"]), int(after["_year"])
                )
                team_pre = str(pre_before.get("_team_key", "")).strip()
                team_before = str(before.get("_team_key", "")).strip()
                team_after = str(after.get("_team_key", "")).strip()
                if (
                    year_pre + 1 == year_before
                    and year_before + 1 == year_after == current_calendar_year
                    and team_pre
                    and team_before
                    and team_after
                    and team_pre == team_before
                ):
                    candidate_pairs.append((
                        before, after, year_before, year_after, team_before, team_after,
                        None, year_pre, None, pre_before,
                    ))
            if not candidate_pairs:
                continue
            # Score the latest transition that has canonical BB-Ratings for both
            # baseline and outcome seasons. If the newest transition is unrated
            # (e.g. too few minutes in the outcome season), fall back to the
            # previous eligible one instead of discarding the player. The
            # expanded validation panel keeps every rated transition.
            selected_pairs = []
            for pair in reversed(candidate_pairs):
                pair_before = rated(global_id, pair[2])
                if pair_before is None:
                    continue
                pair_after = rated(global_id, pair[3])
                if pair_after is None:
                    continue
                selected_pairs.append((pair, pair_before, pair_after))
                if not expanded_support:
                    break
            for selected_pair, bb_before, bb_after in selected_pairs:
                (
                    before, after, year_before, year_after, team_before, team_after,
                    year_earlier, year_pre, earlier, pre_before,
                ) = selected_pair
                prior_older_bb = (
                    rated(global_id, year_earlier) if year_earlier is not None else None
                )
                prior_pre_bb = rated(global_id, year_pre)
                pretrend_delta = (
                    float(prior_pre_bb) - float(prior_older_bb)
                    if prior_pre_bb is not None and prior_older_bb is not None else np.nan
                )
                pretrend_placebo_delta = (
                    float(bb_before) - float(prior_pre_bb)
                    if prior_pre_bb is not None else np.nan
                )
                minutes = _finite(before.get("minutes_per_game"), np.nan)
                usage = _ratio(before.get("usg_pct"), np.nan)
                meta = meta_by_id.get(_nullable_int(before.get("player_id")), {}) if isinstance(meta_by_id, dict) else {}
                role_value = next((
                    str(value).strip()
                    for value in (
                        before.get("ruolo_combinato"),
                        before.get("role"),
                        before.get("position"),
                        meta.get("position") if isinstance(meta, dict) else None,
                    )
                    if value is not None and not pd.isna(value) and str(value).strip()
                ), "unknown")
                records.append({
                    "global_id": str(global_id),
                    "league_key": str(self._league_key(source_league) or "").upper(),
                    "competition": normalize_competition(competition),
                    "transition_season": year_after,
                    "treatment": int(team_before != team_after),
                    "outcome": float(bb_after),
                    "baseline_bb_rating": float(bb_before),
                    "games_played_pre": _finite(before.get("games_played"), np.nan),
                    "games_played_outcome": _finite(after.get("games_played"), np.nan),
                    "pretrend_delta_bb_rating": pretrend_delta,
                    "pretrend_placebo_delta_bb_rating": pretrend_placebo_delta,
                    "team_pre_id": team_before,
                    "team_post_id": team_after,
                    "minutes_pre": minutes,
                    "usage_pre": usage,
                    "age_pre": player_age(before, _nullable_int(before.get("player_id")), year_before),
                    "team_strength_pre": team_strength(team_before, year_before),
                    "team_context_pre": team_context(team_before, year_before),
                    "team_context_post": team_context(team_after, year_after),
                    "team_context_delta": (
                        team_context(team_after, year_after) - team_context(team_before, year_before)
                        if math.isfinite(_finite(team_context(team_before, year_before), np.nan))
                        and math.isfinite(_finite(team_context(team_after, year_after), np.nan))
                        else np.nan
                    ),
                    # Context-treatment exposure is measured before the outcome
                    # window: the relative team-context change from t-2 to t-1.
                    "team_context_change_before_outcome": (
                        team_context(team_before, year_before) - team_context(team_pre, year_pre)
                        if math.isfinite(_finite(team_context(team_pre, year_pre), np.nan))
                        and math.isfinite(_finite(team_context(team_before, year_before), np.nan))
                        else np.nan
                    ),
                    "team_changed": bool(team_before != team_after),
                    "context_baseline_season": int(year_pre),
                    "context_outcome_season": int(year_after),
                    "context_baseline_bb_rating": (
                        float(prior_pre_bb) if prior_pre_bb is not None else np.nan
                    ),
                    "context_outcome": float(bb_after),
                    "context_minutes_pre": _finite(pre_before.get("minutes_per_game"), np.nan),
                    "context_usage_pre": _ratio(pre_before.get("usg_pct"), np.nan),
                    "context_age_pre": player_age(pre_before, _nullable_int(pre_before.get("player_id")), year_pre),
                    "context_team_strength_pre": team_strength(team_pre, year_pre),
                    "context_pretrend_placebo_delta_bb_rating": (
                        float(prior_pre_bb) - float(prior_older_bb)
                        if prior_pre_bb is not None and prior_older_bb is not None else np.nan
                    ),
                    "context_team_pre_id": team_pre,
                    "context_team_post_id": team_before,
                    "context_role_pre": next((
                        str(value).strip()
                        for value in (
                            pre_before.get("ruolo_combinato"), pre_before.get("role"),
                            pre_before.get("position"),
                            meta_by_id.get(_nullable_int(pre_before.get("player_id")), {}).get("position"),
                        )
                        if value is not None and not pd.isna(value) and str(value).strip()
                    ), "unknown"),
                    "role_pre": role_value,
                })
        if not records:
            return empty
        panel = pd.DataFrame(records).sort_values(["global_id", "transition_season"], kind="stable")
        panel = panel.drop_duplicates(
            ["global_id", "transition_season"] if expanded_support else "global_id",
            keep="last",
        ).reset_index(drop=True)
        return panel

    def refresh_team_switch_causal_panel(
        self, database_engine, *, source_league, competition: str, through_season: int
    ) -> dict[str, Any]:
        """Refresh persisted team-switch evidence for one league/competition.

        This is an explicit maintenance operation, not a chat side effect. It
        persists only completed transitions with canonical BB-Rating outcomes.
        """
        if self.bb_rating_engine is None:
            return {"status": "not_written", "rows": 0, "reason": "canonical_bb_rating_engine_unavailable"}
        league_key = str(self._league_key(source_league) or "").strip().upper()
        if not league_key:
            return {"status": "not_written", "rows": 0, "reason": "league_context_required"}
        competition_key = normalize_competition(competition)
        panel = self._build_team_switch_causal_panel(
            source_league, competition_key, int(through_season)
        )
        if panel.empty:
            return {"status": "not_written", "rows": 0, "reason": "no_supported_completed_transitions"}
        return persist_causal_panel(
            panel,
            database_engine,
            source_type="team_switch",
            league_key=league_key,
            competition=competition_key,
        )

    def _build_teammate_exposure_causal_panel(
        self, source_league, competition, through_season, teammate_global_id: str | None,
        *, include_in_progress_outcome: bool = False,
    ) -> pd.DataFrame:
        """Build named-teammate cohorts, or all teammates for one context.

        Passing None builds the complete league/competition slice in one pass.
        The batch path reuses each focal player's canonical BB-Rating outcomes
        once instead of rebuilding the same cohort once per teammate.
        """
        frame = self.data.get("player_stats", pd.DataFrame()).copy()
        players_frame = self.data.get("players", pd.DataFrame()).copy()
        team_stats = self.data.get("team_season_stats", pd.DataFrame()).copy()
        if frame.empty or players_frame.empty or team_stats.empty:
            return pd.DataFrame()
        if not {"id", "global_id"}.issubset(players_frame.columns):
            return pd.DataFrame()

        canonical = players_frame[["id", "global_id"] + [
            column for column in ("birth_date", "age", "position") if column in players_frame.columns
        ]].copy()
        canonical["id"] = canonical["id"].map(_nullable_int)
        canonical["global_id"] = canonical["global_id"].fillna("").astype(str).str.strip()
        canonical = canonical[(canonical["id"].notna()) & canonical["global_id"].ne("")].drop_duplicates("id")
        id_to_global = canonical.set_index("id")["global_id"]
        meta_by_id = canonical.set_index("id").to_dict("index")

        frame["_year"] = frame["season"].map(_nullable_year)
        frame["_league_int"] = frame["league_id"].map(_nullable_int)
        frame["_comp"] = frame["competition"].map(normalize_competition)
        frame = frame[frame["_year"].notna() & frame["_league_int"].notna()].copy()
        if frame.empty:
            return pd.DataFrame()
        current_calendar_year = int(pd.Timestamp.utcnow().year)
        latest_eligible_year = (
            current_calendar_year if include_in_progress_outcome else current_calendar_year - 1
        )
        cutoff = min(int(through_season), latest_eligible_year)
        frame = frame[
            (frame["_league_int"] == _nullable_int(source_league))
            & (frame["_comp"] == normalize_competition(competition))
            & (frame["_year"] <= cutoff)
        ].copy()
        frame["_global_id"] = frame["player_id"].map(_nullable_int).map(id_to_global)
        frame["_team_int"] = frame["team_id"].map(_nullable_int)
        frame = frame[frame["_global_id"].fillna("").astype(str).ne("") & frame["_team_int"].notna()]
        frame = frame.sort_values(["_global_id", "_year"], kind="stable").drop_duplicates(
            ["_global_id", "_year"], keep="last"
        )
        if frame.empty:
            return pd.DataFrame()

        requested_teammate_id = None
        if teammate_global_id is not None:
            requested_teammate_id = str(teammate_global_id).strip().casefold()
            if not requested_teammate_id:
                return pd.DataFrame()

        # Resolve the source team's canonical global identity once. In some
        # populated deployments the player-stat and team-stat team_id values
        # are not aligned even though both source rows carry the same global ID.
        teams_frame = self.data.get("teams", pd.DataFrame()).copy()
        team_global_by_id: dict[int, str] = {}
        if not teams_frame.empty and {"id", "global_id"}.issubset(teams_frame.columns):
            team_lookup = teams_frame[["id", "global_id"]].copy()
            team_lookup["id"] = team_lookup["id"].map(_nullable_int)
            team_lookup["global_id"] = team_lookup["global_id"].fillna("").astype(str).str.strip()
            team_lookup = team_lookup[
                team_lookup["id"].notna() & team_lookup["global_id"].ne("")
            ].drop_duplicates("id", keep="last")
            team_global_by_id = {
                int(row["id"]): str(row["global_id"]).casefold()
                for row in team_lookup.to_dict("records")
            }
        frame["_team_global_id"] = frame["_team_int"].map(team_global_by_id)
        if "team_global_id" in frame.columns:
            direct_team_global = frame["team_global_id"].fillna("").astype(str).str.strip()
            frame["_team_global_id"] = direct_team_global.where(
                direct_team_global.ne(""), frame["_team_global_id"]
            ).str.casefold()

        # Use canonical identity when available so aliases/local numeric IDs do
        # not make a continuing relationship look like a newly added teammate.
        frame["_team_key"] = "local:" + frame["_team_int"].astype("Int64").astype(str)
        has_global = frame["_team_global_id"].fillna("").astype(str).str.strip().ne("")
        frame.loc[has_global, "_team_key"] = (
            "global:" + frame.loc[has_global, "_team_global_id"].astype(str).str.strip().str.casefold()
        )
        team_by_global_year = {
            (str(row["_global_id"]), int(row["_year"])): str(row["_team_key"])
            for row in frame.to_dict("records")
            if pd.notna(row.get("_year")) and str(row.get("_team_key", "")).strip()
        }

        team_stats["_year"] = team_stats["season"].map(_nullable_year)
        team_stats["_team_int"] = team_stats["team_id"].map(_nullable_int)
        team_stats["_league_int"] = team_stats["league_id"].map(_nullable_int)
        team_stats["_comp"] = team_stats["competition"].map(normalize_competition)
        if "global_id" in team_stats.columns:
            team_stats["_team_global_id"] = (
                team_stats["global_id"].fillna("").astype(str).str.strip().str.casefold()
            )
        elif "team_global_id" in team_stats.columns:
            team_stats["_team_global_id"] = (
                team_stats["team_global_id"].fillna("").astype(str).str.strip().str.casefold()
            )
        else:
            team_stats["_team_global_id"] = team_stats["_team_int"].map(team_global_by_id)
        team_stats = team_stats[
            team_stats["_year"].notna()
            & team_stats["_league_int"].notna()
            & (team_stats["_team_int"].notna() | team_stats["_team_global_id"].fillna("").ne(""))
        ].copy()
        if team_stats.empty:
            return pd.DataFrame()
        team_stats = team_stats[
            (team_stats["_league_int"] == _nullable_int(source_league))
            & (team_stats["_year"] <= cutoff)
        ]

        def team_strength(team_id, year, team_global_id=None):
            """Return pre-treatment team strength plus an auditable missingness reason."""
            normalized_global = str(team_global_id or "").strip().casefold()
            rows = pd.DataFrame()
            match_method = "none"

            if normalized_global and "_team_global_id" in team_stats.columns:
                rows = team_stats[
                    team_stats["_team_global_id"].fillna("").astype(str).str.casefold()
                    == normalized_global
                ]
                if not rows.empty:
                    match_method = "global_id"

            # Local numeric IDs are only a fallback when canonical lookup finds no rows.
            # This preserves the existing identity preference without silently switching
            # to a potentially unrelated local ID when canonical rows exist elsewhere.
            if rows.empty and team_id is not None:
                rows = team_stats[team_stats["_team_int"] == team_id]
                if not rows.empty:
                    match_method = "team_id"

            def unavailable(reason, **extra):
                diagnostic = {
                    "status": "missing",
                    "reason": reason,
                    "match_method": match_method,
                    "team_global_id_available": bool(normalized_global),
                    "source_rows_matched": int(len(rows)),
                }
                diagnostic.update(extra)
                return np.nan, diagnostic

            if rows.empty:
                return unavailable(
                    "no_team_stats_identity_match" if normalized_global or team_id is not None
                    else "team_identity_unavailable"
                )

            # Preserve identity matches before applying temporal eligibility. A
            # no-pre-treatment-season result can mean this ID exists only in
            # later seasons, which differs from an outright identity mismatch.
            identity_rows = rows.copy()
            matched_source_seasons = sorted({
                int(value) for value in identity_rows["_year"].dropna().tolist()
            })
            baseline_rows = identity_rows[
                identity_rows["_year"].notna() & (identity_rows["_year"] <= year)
            ].copy()
            if baseline_rows.empty:
                source_rows_after_baseline = int(
                    (identity_rows["_year"].notna() & (identity_rows["_year"] > year)).sum()
                )
                return unavailable(
                    "no_pre_treatment_team_season",
                    baseline_year=int(year),
                    source_team_id=team_id,
                    source_team_global_id=normalized_global or None,
                    identity_matched_source_rows=int(len(identity_rows)),
                    matched_source_seasons=matched_source_seasons,
                    matched_source_min_year=min(matched_source_seasons) if matched_source_seasons else None,
                    matched_source_max_year=max(matched_source_seasons) if matched_source_seasons else None,
                    source_rows_after_baseline=source_rows_after_baseline,
                    source_rows_without_valid_year=int(identity_rows["_year"].isna().sum()),
                )
            rows = baseline_rows

            competition_key = normalize_competition(competition)
            preference = list(dict.fromkeys([competition_key, "TOT", "RS"]))
            preferred = rows[rows["_comp"].isin(preference)].copy()
            if preferred.empty:
                return unavailable(
                    "no_compatible_competition_row",
                    available_competitions=sorted(
                        {str(value) for value in rows["_comp"].dropna().tolist()}
                    ),
                )

            source_year = int(preferred["_year"].max())
            if source_year < year - 1:
                return unavailable(
                    "team_context_older_than_one_season",
                    source_year=source_year,
                )

            preferred = preferred[preferred["_year"] == source_year].copy()
            preferred["_comp_priority"] = preferred["_comp"].map(
                {key: index for index, key in enumerate(preference)}
            ).fillna(len(preference))
            row = preferred.sort_values(["_comp_priority"], kind="stable").iloc[0]
            source_competition = str(row.get("_comp", "") or "")
            net = _finite(row.get("net_rtg"), np.nan)
            if math.isfinite(net):
                return net, {
                    "status": "available",
                    "reason": "net_rtg",
                    "match_method": match_method,
                    "source_year": source_year,
                    "source_competition": source_competition,
                }

            off = _finite(row.get("offensive_rating"), np.nan)
            defense = _finite(row.get("defensive_rating"), np.nan)
            if math.isfinite(off) and math.isfinite(defense):
                return off - defense, {
                    "status": "available",
                    "reason": "offensive_minus_defensive_rating",
                    "match_method": match_method,
                    "source_year": source_year,
                    "source_competition": source_competition,
                }

            return unavailable(
                "team_strength_metrics_missing",
                source_year=source_year,
                source_competition=source_competition,
                has_net_rtg=math.isfinite(net),
                has_offensive_rating=math.isfinite(off),
                has_defensive_rating=math.isfinite(defense),
            )

        records = []
        for focal_global_id, group in frame.groupby("_global_id", sort=False):
            focal_global_id = str(focal_global_id)
            group = group.sort_values("_year", kind="stable").reset_index(drop=True)
            pairs = [
                (group.iloc[idx - 1], group.iloc[idx])
                for idx in range(1, len(group))
                if int(group.iloc[idx]["_year"]) == int(group.iloc[idx - 1]["_year"]) + 1
            ]
            if not pairs:
                continue
            # Use the latest adjacent-season pair with a team on the outcome row
            # and canonical BB-Ratings at both ends; an unrated latest season
            # falls back to the previous pair instead of dropping the player.
            selected_pair = None
            for candidate_before, candidate_after in reversed(pairs):
                candidate_team = _nullable_int(candidate_after.get("_team_int"))
                candidate_key = str(candidate_after.get("_team_key", "")).strip()
                if candidate_team is None or not candidate_key:
                    continue
                candidate_baseline = self._bb_rating_outcome_for_season(
                    focal_global_id, source_league, int(candidate_before["_year"]), competition
                )
                if candidate_baseline is None:
                    continue
                candidate_outcome = self._bb_rating_outcome_for_season(
                    focal_global_id, source_league, int(candidate_after["_year"]), competition
                )
                if candidate_outcome is None:
                    continue
                selected_pair = (
                    candidate_before, candidate_after, candidate_team, candidate_key,
                    candidate_baseline, candidate_outcome,
                )
                break
            if selected_pair is None:
                continue
            before, after, team_after, team_after_key, baseline, outcome = selected_pair
            before_year, after_year = int(before["_year"]), int(after["_year"])

            focal_id = _nullable_int(before.get("player_id"))
            meta = meta_by_id.get(focal_id, {})
            age = _finite(before.get("age"), np.nan)
            if not math.isfinite(age):
                age = _finite(meta.get("age"), np.nan)
            if not math.isfinite(age):
                try:
                    age = float(before_year - pd.to_datetime(meta.get("birth_date"), errors="raise").year)
                except (TypeError, ValueError, OverflowError):
                    age = np.nan
            role = next((str(value).strip() for value in (
                before.get("ruolo_combinato"), before.get("role"), before.get("position"), meta.get("position")
            ) if value is not None and not pd.isna(value) and str(value).strip()), "unknown")
            team_strength_pre, team_strength_diagnostic = team_strength(
                _nullable_int(before.get("_team_int")),
                before_year,
                before.get("_team_global_id"),
            )
            prior_bb_rating = self._bb_rating_outcome_for_season(
                focal_global_id, source_league, before_year - 1, competition
            ) if before_year - 1 >= 1900 else None
            older_bb_rating = self._bb_rating_outcome_for_season(
                focal_global_id, source_league, before_year - 2, competition
            ) if before_year - 2 >= 1900 else None
            # Keep the adjustment trend and placebo falsification window distinct:
            # earlier t-3->t-2 trend is covariate; t-2->t-1 is placebo.
            pretrend_delta = (
                float(prior_bb_rating) - float(older_bb_rating)
                if prior_bb_rating is not None and older_bb_rating is not None else np.nan
            )
            pretrend_placebo_delta = (
                float(baseline) - float(prior_bb_rating)
                if prior_bb_rating is not None else np.nan
            )
            common = {
                "global_id": focal_global_id,
                "league_key": str(self._league_key(source_league) or "").upper(),
                "competition": normalize_competition(competition),
                "transition_season": after_year,
                "outcome": float(outcome),
                "games_played_outcome": _finite(after.get("games_played"), np.nan),
                "baseline_bb_rating": float(baseline),
                "pretrend_delta_bb_rating": pretrend_delta,
                "pretrend_placebo_delta_bb_rating": pretrend_placebo_delta,
                "team_pre_id": _nullable_int(before.get("_team_int")),
                "team_post_id": team_after,
                "focal_team_changed": bool(str(before.get("_team_key", "")).strip() != team_after_key),
                "minutes_pre": _finite(before.get("minutes_per_game"), np.nan),
                "usage_pre": _ratio(before.get("usg_pct"), np.nan),
                "age_pre": age,
                "team_strength_pre": team_strength_pre,
                "_team_strength_diagnostic": team_strength_diagnostic,
                "role_pre": role,
            }
            # Controls must be drawn only from players with observations in
            # this transition's outcome season. Including every identity seen in
            # any historical season creates artificial controls for inactive players.
            active_teammate_ids = sorted(
                str(value).strip()
                for value in frame.loc[
                    frame["_year"] == after_year, "_global_id"
                ].dropna().unique().tolist()
                if str(value).strip()
            )
            if requested_teammate_id is not None:
                active_teammate_ids = [
                    value for value in active_teammate_ids
                    if value.casefold() == requested_teammate_id
                ]
            team_before_key = str(before.get("_team_key", "")).strip()
            for named_teammate_id in active_teammate_ids:
                if named_teammate_id.casefold() == focal_global_id.casefold():
                    continue
                teammate_team_before = team_by_global_year.get((named_teammate_id, before_year))
                teammate_team_after = team_by_global_year.get((named_teammate_id, after_year))
                # Exposure status must be observable before the outcome window.
                # If the named player has no team row in the baseline season,
                # this pair cannot establish whether the relationship is new.
                if teammate_team_before is None or teammate_team_after is None:
                    continue
                was_teammate_before = bool(team_before_key) and team_before_key == teammate_team_before
                # Continuing teammate relationships are already exposed at
                # baseline and must not be mislabeled as treatment initiations
                # or mixed into the no-new-exposure control group.
                if was_teammate_before:
                    continue
                records.append({
                    **common,
                    "teammate_global_id": named_teammate_id,
                    "teammate_team_changed": bool(teammate_team_before != teammate_team_after),
                    "treatment": int(team_after_key == teammate_team_after),
                })
        if not records:
            return pd.DataFrame()
        return pd.DataFrame(records).drop_duplicates(
            ["global_id", "transition_season", "teammate_global_id"], keep="last"
        ).reset_index(drop=True)

    def refresh_teammate_exposure_causal_panel(
        self, database_engine, *, source_league, competition: str,
        through_season: int, teammate_global_id: str | None = None,
    ) -> dict[str, Any]:
        """Refresh named-teammate exposure, or all teammate identities for a context."""
        if self.bb_rating_engine is None:
            return {"status": "not_written", "rows": 0, "reason": "canonical_bb_rating_engine_unavailable"}
        league_key = str(self._league_key(source_league) or "").strip().upper()
        if not league_key:
            return {"status": "not_written", "rows": 0, "reason": "league_context_required"}
        competition_key = normalize_competition(competition)
        panel = self._build_teammate_exposure_causal_panel(
            source_league, competition_key, int(through_season), teammate_global_id
        )
        if panel.empty:
            # This refresh is authoritative for the context. Clear previously
            # persisted rows when the corrected treatment definition produces no
            # eligible cohort; leaving old rows would silently mix stale
            # same-team status labels into the new exposure design.
            teammate_filter = (
                " AND teammate_global_id = CAST(:teammate_global_id AS text)"
                if teammate_global_id is not None else ""
            )
            params = {
                "source_type": "teammate_exposure",
                "league_key": league_key,
                "competition": competition_key,
            }
            if teammate_global_id is not None:
                params["teammate_global_id"] = str(teammate_global_id).strip()
            try:
                with database_engine.begin() as connection:
                    deleted = connection.execute(
                        text(
                            'DELETE FROM "AI_Source"."SimulationCausalPanel" '
                            "WHERE source_type = :source_type "
                            "AND league_key = :league_key "
                            "AND competition = :competition"
                            + teammate_filter
                        ),
                        params,
                    )
                return {
                    "status": "refreshed",
                    "rows": 0,
                    "deleted_rows": max(0, int(getattr(deleted, "rowcount", 0) or 0)),
                    "reason": "no_supported_completed_teammate_transitions",
                }
            except Exception as exc:
                return {
                    "status": "failed", "rows": 0,
                    "reason": "empty_teammate_panel_cleanup_failed:" + str(exc)[:200],
                }
        return persist_causal_panel(
            panel, database_engine, source_type="teammate_exposure",
            league_key=league_key, competition=competition_key,
        )




    def _build_teammate_exit_causal_panel(
        self, source_league, competition, through_season, *,
        expanded_support: bool = True,
    ) -> pd.DataFrame:
        """Build isolated teammate-exit cohorts on the four-season causal panel.

        Exit exposure is the roster difference from t-1 to t for a focal player
        who stays with the same canonical team. The focal outcome is BB-Rating
        in t versus the pre-treatment baseline at t-2. This deliberately does
        not reuse the experimental roster-context builder, which requires five
        stable focal-team seasons and measures a different t-1 -> t -> t+1 design.
        """
        empty = pd.DataFrame()

        def _early_empty(stage):
            early = pd.DataFrame()
            early.attrs["diagnostics"] = {"early_exit_stage": stage}
            return early

        base_panel = self._build_team_switch_causal_panel(
            source_league, competition, through_season,
            expanded_support=expanded_support,
        )
        if not isinstance(base_panel, pd.DataFrame) or base_panel.empty:
            return _early_empty("team_switch_base_panel_empty")

        frame = self.data.get("player_stats", pd.DataFrame()).copy()
        players_frame = self.data.get("players", pd.DataFrame()).copy()
        if frame.empty or players_frame.empty:
            return _early_empty("player_stats_or_players_frame_empty")
        required_stats = {"player_id", "season", "league_id", "competition", "team_id"}
        if not required_stats.issubset(frame.columns) or not {"id", "global_id"}.issubset(players_frame.columns):
            return _early_empty("required_player_or_stat_columns_missing")

        league_id = _nullable_int(source_league)
        competition_key = normalize_competition(competition)
        # HOME/AWAY are descriptive splits of Regular Season performance, not
        # independent roster competitions. Keep the focal outcome in the
        # requested split (built above), but reconstruct team membership and
        # baseline teammate quality from the full RS player-season records.
        roster_competition = (
            "RS" if competition_key in {"HOME", "AWAY"} else competition_key
        )
        cutoff = min(int(through_season), int(pd.Timestamp.utcnow().year) - 1)
        frame["_year"] = frame["season"].map(_nullable_year)
        frame["_league_int"] = frame["league_id"].map(_nullable_int)
        frame["_competition"] = frame["competition"].map(normalize_competition)
        frame = frame[
            frame["_year"].notna()
            & (frame["_league_int"] == league_id)
            & (frame["_competition"] == roster_competition)
            & (frame["_year"] <= cutoff)
        ].copy()
        if frame.empty:
            return _early_empty("no_player_stats_in_roster_window")

        canonical = players_frame[["id", "global_id"] + [
            column for column in ("birth_date", "age", "position")
            if column in players_frame.columns
        ]].copy()
        canonical["id"] = canonical["id"].map(_nullable_int)
        canonical["global_id"] = canonical["global_id"].fillna("").astype(str).str.strip()
        canonical = canonical[
            canonical["id"].notna() & canonical["global_id"].ne("")
        ].drop_duplicates("id", keep="last")
        id_to_global = canonical.set_index("id")["global_id"]
        meta_by_global = {
            str(row["global_id"]).strip().casefold(): row
            for row in canonical.to_dict("records")
        }
        frame["_player_local_id"] = frame["player_id"].map(_nullable_int)
        frame["_global_id"] = frame["_player_local_id"].map(id_to_global)
        if "global_id" in frame.columns:
            frame["_global_id"] = frame["_global_id"].fillna(
                frame["global_id"].fillna("").astype(str).str.strip()
            )
        frame["_global_id"] = frame["_global_id"].fillna("").astype(str).str.strip()
        frame["_team_int"] = frame["team_id"].map(_nullable_int)
        frame = frame[frame["_global_id"].ne("") & frame["_team_int"].notna()].copy()
        if frame.empty:
            return _early_empty("no_canonical_player_identity")

        def normalize_team_global(value):
            if value is None or pd.isna(value):
                return ""
            normalized = str(value).strip().casefold()
            return "" if normalized in {"", "nan", "none", "null", "<na>"} else normalized

        teams_frame = self.data.get("teams", pd.DataFrame()).copy()
        team_global_by_local: dict[int, str] = {}
        if not teams_frame.empty and {"id", "global_id"}.issubset(teams_frame.columns):
            for row in teams_frame[["id", "global_id"]].to_dict("records"):
                local_id = _nullable_int(row.get("id"))
                global_id_value = normalize_team_global(row.get("global_id"))
                if local_id is not None and global_id_value:
                    team_global_by_local[local_id] = global_id_value

        direct_team_global = (
            frame["team_global_id"].map(normalize_team_global)
            if "team_global_id" in frame.columns
            else pd.Series("", index=frame.index, dtype=object)
        )
        frame["_team_global_id"] = direct_team_global.where(
            direct_team_global.ne(""),
            frame["_team_int"].map(team_global_by_local).fillna(""),
        )
        frame["_team_key"] = "local:" + frame["_team_int"].astype("Int64").astype(str)
        has_global = frame["_team_global_id"].ne("")
        frame.loc[has_global, "_team_key"] = (
            "global:" + frame.loc[has_global, "_team_global_id"].astype(str)
        )

        if "minutes_per_game" in frame.columns:
            frame["_minutes_sort"] = pd.to_numeric(
                frame["minutes_per_game"], errors="coerce"
            ).fillna(-1.0)
            frame = frame.sort_values(
                ["_global_id", "_year", "_minutes_sort"], kind="stable"
            )
        else:
            frame = frame.sort_values(["_global_id", "_year"], kind="stable")
        frame = frame.drop_duplicates(["_global_id", "_year"], keep="last").copy()
        if frame.empty:
            return _early_empty("no_rows_with_team_identity")

        player_rows_by_global_year = {
            (str(row["_global_id"]), int(row["_year"])): row
            for row in frame.to_dict("records")
        }
        roster_by_team_year: dict[tuple[str, int], set[str]] = {}
        for row in frame[["_global_id", "_year", "_team_key"]].to_dict("records"):
            key = (str(row["_team_key"]), int(row["_year"]))
            roster_by_team_year.setdefault(key, set()).add(str(row["_global_id"]))

        rating_cache: dict[tuple[str, int], int | None] = {}

        def role_bucket(value):
            if value is None or pd.isna(value):
                return None
            raw = str(value).strip().upper()
            if not raw or raw in {"NAN", "NONE", "UNKNOWN", "N/A"}:
                return None
            compact = raw.replace(" ", "").replace("_", "")
            tokens = {
                token for token in compact.replace("-", "/").split("/")
                if token
            }
            if (
                compact in {"C", "5", "CENTER", "CENTRE", "PIVOT"}
                or "CENTER" in compact or "CENTRE" in compact or "PIVOT" in compact
                or tokens.intersection({"C", "5"})
            ):
                return "C"
            if (
                compact in {"PG", "SG", "G", "1", "2", "GUARD", "PLAYMAKER"}
                or "GUARD" in compact or "PLAYMAKER" in compact
                or tokens.intersection({"PG", "SG", "G", "1", "2"})
            ):
                return "G"
            if (
                compact in {"F", "SF", "PF", "3", "4", "FORWARD", "ALA"}
                or "FORWARD" in compact or "ALA" in compact
                or tokens.intersection({"F", "SF", "PF", "3", "4"})
            ):
                return "F"
            return None

        def baseline_roster_metrics(team_key: str, baseline_year: int, focal_id: str):
            member_ids = sorted(
                roster_by_team_year.get((str(team_key), int(baseline_year)), set())
                - {str(focal_id)}
            )
            if not member_ids:
                return None
            scored = []
            for member_id in member_ids:
                cache_key = (str(member_id), int(baseline_year))
                if cache_key not in rating_cache:
                    try:
                        rating_cache[cache_key] = self._bb_rating_outcome_for_season(
                            str(member_id), source_league, int(baseline_year), roster_competition
                        )
                    except (ValueError, KeyError, TypeError, RuntimeError):
                        rating_cache[cache_key] = None
                rating = rating_cache[cache_key]
                if rating is None:
                    continue
                prior_row = player_rows_by_global_year.get(
                    (str(member_id), int(baseline_year)), {}
                )
                meta = meta_by_global.get(str(member_id).casefold(), {})
                role_value = next((
                    value for value in (
                        prior_row.get("ruolo_combinato"),
                        prior_row.get("role"),
                        prior_row.get("position"),
                        meta.get("position"),
                    )
                    if value is not None and not pd.isna(value) and str(value).strip()
                ), None)
                minutes = _finite(prior_row.get("minutes_per_game"), 0.0)
                scored.append({
                    "rating": float(rating),
                    "minutes": max(float(minutes), 0.0) if math.isfinite(float(minutes)) else 0.0,
                    "role": role_bucket(role_value),
                })
            rotation_size = min(len(member_ids), 8)
            minimum_rated = max(5, int(math.ceil(rotation_size * 0.70)))
            if len(scored) < minimum_rated:
                return None
            scored.sort(key=lambda item: (item["minutes"], item["rating"]), reverse=True)
            rotation = scored[:8]
            if len(rotation) < 5:
                return None
            role_counts = {
                bucket: sum(item["role"] == bucket for item in rotation)
                for bucket in ("G", "F", "C")
            }
            known_roles = sum(role_counts.values())
            if known_roles < max(5, int(math.ceil(len(rotation) * 0.70))):
                return None
            probabilities = [
                count / known_roles for count in role_counts.values() if count > 0
            ]
            entropy = -sum(value * math.log(value) for value in probabilities)
            return {
                "quality": float(np.mean([item["rating"] for item in rotation])),
                "role_coverage": float(np.clip(entropy / math.log(3.0), 0.0, 1.0)),
            }

        diagnostics = {
            "base_panel_rows": int(len(base_panel)),
            "focal_team_changed_rows": 0,
            "team_stability_unknown_rows": 0,
            "missing_roster_membership_rows": 0,
            "mixed_join_exit_rows": 0,
            "arrival_only_rows": 0,
            "missing_baseline_roster_metrics_rows": 0,
            "eligible_treated_rows": 0,
            "eligible_control_rows": 0,
        }
        records = []
        for source_row in base_panel.to_dict("records"):
            focal_id = str(source_row.get("global_id") or "").strip()
            transition_year = _nullable_int(source_row.get("transition_season"))
            changed = source_row.get("team_changed")
            if changed is None or pd.isna(changed):
                diagnostics["team_stability_unknown_rows"] += 1
                continue
            if bool(changed):
                diagnostics["focal_team_changed_rows"] += 1
                continue
            team_before = str(source_row.get("team_pre_id") or "").strip()
            team_after = str(source_row.get("team_post_id") or "").strip()
            if not focal_id or transition_year is None or not team_before or team_before != team_after:
                diagnostics["team_stability_unknown_rows"] += 1
                continue

            baseline_year = int(transition_year) - 2
            exposure_year = int(transition_year) - 1
            baseline_team = str(
                source_row.get("context_team_pre_id") or team_before
            ).strip()
            if not baseline_team:
                diagnostics["team_stability_unknown_rows"] += 1
                continue
            members_before = roster_by_team_year.get((team_before, exposure_year))
            members_after = roster_by_team_year.get((team_after, int(transition_year)))
            if members_before is None or members_after is None:
                diagnostics["missing_roster_membership_rows"] += 1
                continue
            before_members = set(members_before) - {focal_id}
            after_members = set(members_after) - {focal_id}
            departed = before_members - after_members
            arrived = after_members - before_members
            if departed and arrived:
                diagnostics["mixed_join_exit_rows"] += 1
                continue
            if not departed and arrived:
                diagnostics["arrival_only_rows"] += 1
                continue
            if not departed and not arrived:
                treatment = 0
            else:
                treatment = 1

            baseline_metrics = baseline_roster_metrics(
                baseline_team, baseline_year, focal_id
            )
            if baseline_metrics is None:
                diagnostics["missing_baseline_roster_metrics_rows"] += 1
                continue

            baseline_rating = _finite(
                source_row.get("context_baseline_bb_rating"), np.nan
            )
            outcome = _finite(source_row.get("outcome"), np.nan)
            if not math.isfinite(baseline_rating) or not math.isfinite(outcome):
                diagnostics["missing_baseline_roster_metrics_rows"] += 1
                continue

            row = {
                "global_id": focal_id,
                "league_key": str(source_row.get("league_key") or self._league_key(source_league) or "").strip().upper(),
                "competition": competition_key,
                "transition_season": int(transition_year),
                "treatment": int(treatment),
                "outcome": float(outcome),
                "baseline_bb_rating": float(baseline_rating),
                "pretrend_delta_bb_rating": _finite(
                    source_row.get("pretrend_delta_bb_rating"), np.nan
                ),
                "pretrend_placebo_delta_bb_rating": _finite(
                    source_row.get("pretrend_placebo_delta_bb_rating"), np.nan
                ),
                "team_pre_id": source_row.get("team_pre_id"),
                "team_post_id": source_row.get("team_post_id"),
                "focal_team_changed": False,
                "minutes_pre": _finite(source_row.get("context_minutes_pre"), np.nan),
                "usage_pre": _finite(source_row.get("context_usage_pre"), np.nan),
                "age_pre": _finite(source_row.get("context_age_pre"), np.nan),
                "team_strength_pre": _finite(source_row.get("context_team_strength_pre"), np.nan),
                "role_pre": str(source_row.get("context_role_pre") or source_row.get("role_pre") or "unknown"),
                "roster_quality_pre": float(baseline_metrics["quality"]),
                "roster_complementarity_pre": float(baseline_metrics["role_coverage"]),
                "roster_departed_teammates": int(len(departed)),
                "roster_new_teammates": int(len(arrived)),
                "roster_baseline_season": int(baseline_year),
                "roster_exposure_season": int(exposure_year),
                "roster_outcome_season": int(transition_year),
            }
            records.append(row)
            if treatment == 1:
                diagnostics["eligible_treated_rows"] += 1
            else:
                diagnostics["eligible_control_rows"] += 1

        if not records:
            result = empty
        else:
            result = pd.DataFrame(records).sort_values(
                ["global_id", "transition_season"], kind="stable"
            ).drop_duplicates(
                ["global_id", "transition_season"] if expanded_support else "global_id",
                keep="last",
            ).reset_index(drop=True)
        result.attrs["diagnostics"] = diagnostics
        return result

    def _build_roster_context_causal_panel(
        self, source_league, competition, through_season
    ) -> pd.DataFrame:
        """Build stable-team roster-upgrade cohorts with strictly pre-season values.

        Roster exposure is measured from the baseline roster (t-1) to the
        treatment-season roster (t). Every teammate is valued with canonical
        BB-Rating from t-1, before the treatment season. The focal player must
        remain with the same canonical team from t-3 through outcome season
        t+1. The outcome is the focal player's canonical BB-Rating in t+1,
        compared with baseline t-1.
        """
        empty = pd.DataFrame()
        if self.bb_rating_engine is None:
            return empty
        frame = self.data.get("player_stats", pd.DataFrame()).copy()
        players_frame = self.data.get("players", pd.DataFrame()).copy()
        team_stats = self.data.get("team_season_stats", pd.DataFrame()).copy()
        if frame.empty or players_frame.empty or team_stats.empty:
            return empty
        required_stats = {"player_id", "season", "league_id", "competition", "team_id"}
        if not required_stats.issubset(frame.columns):
            return empty
        if not {"id", "global_id"}.issubset(players_frame.columns):
            return empty
        if not {"team_id", "season", "league_id", "competition"}.issubset(team_stats.columns):
            return empty

        league_id = _nullable_int(source_league)
        competition_key = normalize_competition(competition)
        cutoff = min(
            int(through_season),
            int(pd.Timestamp.utcnow().year) - 1,
        )
        frame["_year"] = frame["season"].map(_nullable_year)
        frame["_league_int"] = frame["league_id"].map(_nullable_int)
        frame["_competition"] = frame["competition"].map(normalize_competition)
        frame = frame[
            frame["_year"].notna()
            & (frame["_league_int"] == league_id)
            & (frame["_competition"] == competition_key)
            & (frame["_year"] <= cutoff)
        ].copy()
        if frame.empty:
            return empty

        canonical = players_frame[
            ["id", "global_id"] + [
                column for column in ("birth_date", "age", "position")
                if column in players_frame.columns
            ]
        ].copy()
        canonical["id"] = canonical["id"].map(_nullable_int)
        canonical["global_id"] = canonical["global_id"].fillna("").astype(str).str.strip()
        canonical = canonical[
            canonical["id"].notna() & canonical["global_id"].ne("")
        ].drop_duplicates("id", keep="last")
        id_to_global = canonical.set_index("id")["global_id"]
        meta_by_global = {
            str(row["global_id"]).strip(): row
            for row in canonical.to_dict("records")
        }
        frame["_player_local_id"] = frame["player_id"].map(_nullable_int)
        frame["_global_id"] = frame["_player_local_id"].map(id_to_global)
        if "global_id" in frame.columns:
            frame["_global_id"] = frame["_global_id"].fillna(
                frame["global_id"].fillna("").astype(str).str.strip()
            )
        frame["_global_id"] = frame["_global_id"].fillna("").astype(str).str.strip()
        frame["_team_int"] = frame["team_id"].map(_nullable_int)
        frame = frame[
            frame["_global_id"].ne("") & frame["_team_int"].notna()
        ].copy()
        if frame.empty:
            return empty

        def normalize_team_global(value):
            if value is None or pd.isna(value):
                return ""
            normalized = str(value).strip().casefold()
            return "" if normalized in {"", "nan", "none", "null", "<na>"} else normalized

        teams_frame = self.data.get("teams", pd.DataFrame()).copy()
        team_global_by_local: dict[int, str] = {}
        global_team_local_ids: dict[str, set[int]] = {}
        if not teams_frame.empty and {"id", "global_id"}.issubset(teams_frame.columns):
            for row in teams_frame[["id", "global_id"]].to_dict("records"):
                local_id = _nullable_int(row.get("id"))
                global_id_value = normalize_team_global(row.get("global_id"))
                if local_id is not None and global_id_value:
                    team_global_by_local[local_id] = global_id_value
                    global_team_local_ids.setdefault(global_id_value, set()).add(local_id)

        direct_team_global = (
            frame["team_global_id"].map(normalize_team_global)
            if "team_global_id" in frame.columns
            else pd.Series("", index=frame.index, dtype=object)
        )
        frame["_team_global_id"] = direct_team_global.where(
            direct_team_global.ne(""),
            frame["_team_int"].map(team_global_by_local).fillna(""),
        )
        frame["_team_key"] = "local:" + frame["_team_int"].astype("Int64").astype(str)
        has_global = frame["_team_global_id"].ne("")
        frame.loc[has_global, "_team_key"] = (
            "global:" + frame.loc[has_global, "_team_global_id"].astype(str)
        )

        if "minutes_per_game" in frame.columns:
            frame["_minutes_sort"] = pd.to_numeric(
                frame["minutes_per_game"], errors="coerce"
            ).fillna(-1.0)
            frame = frame.sort_values(
                ["_global_id", "_year", "_minutes_sort"], kind="stable"
            )
        else:
            frame = frame.sort_values(["_global_id", "_year"], kind="stable")
        frame = frame.drop_duplicates(["_global_id", "_year"], keep="last").copy()
        if frame.empty:
            return empty

        player_rows_by_global_year = {
            (str(row["_global_id"]), int(row["_year"])): row
            for row in frame.to_dict("records")
        }
        roster_by_team_year: dict[tuple[str, int], set[str]] = {}
        for row in frame[["_global_id", "_year", "_team_key"]].to_dict("records"):
            key = (str(row["_team_key"]), int(row["_year"]))
            roster_by_team_year.setdefault(key, set()).add(str(row["_global_id"]))

        # A single stable numeric cluster identifier is required by the existing
        # two-way cluster sandwich. For canonical teams, use the registry ID (or
        # the lowest observed alias ID); for local-only teams, retain the local ID.
        cluster_id_by_team_key: dict[str, int] = {}
        for team_key, group in frame.groupby("_team_key", sort=False):
            global_values = {
                normalize_team_global(value)
                for value in group.get("_team_global_id", pd.Series(dtype=object)).tolist()
            }
            global_values.discard("")
            if global_values:
                canonical_ids = global_team_local_ids.get(next(iter(global_values)), set())
                observed_ids = {
                    _nullable_int(value) for value in group["_team_int"].tolist()
                    if _nullable_int(value) is not None
                }
                candidates = canonical_ids or observed_ids
                if candidates:
                    cluster_id_by_team_key[str(team_key)] = int(min(candidates))
            else:
                candidates = {
                    _nullable_int(value) for value in group["_team_int"].tolist()
                    if _nullable_int(value) is not None
                }
                if len(candidates) == 1:
                    cluster_id_by_team_key[str(team_key)] = int(next(iter(candidates)))

        team_stats["_year"] = team_stats["season"].map(_nullable_year)
        team_stats["_team_int"] = team_stats["team_id"].map(_nullable_int)
        team_stats["_league_int"] = team_stats["league_id"].map(_nullable_int)
        team_stats["_competition"] = team_stats["competition"].map(normalize_competition)
        team_identity = pd.Series("", index=team_stats.index, dtype=object)
        for column in ("global_id", "team_global_id"):
            if column in team_stats.columns:
                candidate = team_stats[column].map(normalize_team_global)
                team_identity = team_identity.where(team_identity.ne(""), candidate)
        team_stats["_team_global_id"] = team_identity.where(
            team_identity.ne(""),
            team_stats["_team_int"].map(team_global_by_local).fillna(""),
        )
        team_stats["_team_key"] = "local:" + team_stats["_team_int"].astype("Int64").astype(str)
        stats_has_global = team_stats["_team_global_id"].ne("")
        team_stats.loc[stats_has_global, "_team_key"] = (
            "global:" + team_stats.loc[stats_has_global, "_team_global_id"].astype(str)
        )
        team_stats = team_stats[
            team_stats["_year"].notna()
            & (team_stats["_league_int"] == league_id)
            & (team_stats["_competition"] == competition_key)
            & team_stats["_team_key"].astype(str).ne("")
            & (team_stats["_year"] <= cutoff)
        ].copy()

        def team_strength(team_key: str, year: int) -> float:
            candidates = team_stats[
                (team_stats["_team_key"].astype(str) == str(team_key))
                & (team_stats["_year"] == int(year))
            ]
            if candidates.empty:
                return float("nan")
            row = candidates.iloc[-1]
            net = _finite(row.get("net_rtg"), np.nan)
            if math.isfinite(net):
                return float(net)
            offense = _finite(row.get("offensive_rating"), np.nan)
            defense = _finite(row.get("defensive_rating"), np.nan)
            return float(offense - defense) if math.isfinite(offense) and math.isfinite(defense) else float("nan")

        def role_bucket(value):
            if value is None or pd.isna(value):
                return None
            raw = str(value).strip().upper()
            if not raw or raw in {"NAN", "NONE", "UNKNOWN", "N/A"}:
                return None
            compact = raw.replace(" ", "").replace("_", "")
            tokens = {
                token for token in compact.replace("-", "/").split("/")
                if token
            }
            if (
                compact in {"C", "5", "CENTER", "CENTRE", "PIVOT"}
                or "CENTER" in compact or "CENTRE" in compact
                or "PIVOT" in compact
                or tokens.intersection({"C", "5"})
            ):
                return "C"
            if (
                compact in {"PG", "SG", "G", "1", "2", "GUARD", "PLAYMAKER"}
                or "GUARD" in compact or "PLAYMAKER" in compact
                or tokens.intersection({"PG", "SG", "G", "1", "2"})
            ):
                return "G"
            if (
                compact in {"F", "SF", "PF", "3", "4", "FORWARD", "ALA"}
                or "FORWARD" in compact or "ALA" in compact
                or tokens.intersection({"F", "SF", "PF", "3", "4"})
            ):
                return "F"
            return None

        meta_by_global_lower = {
            key.casefold(): value for key, value in meta_by_global.items()
        }
        rating_cache: dict[tuple[str, int], int | None] = {}

        def roster_metrics(team_key: str, roster_year: int, focal_id: str, rating_year: int):
            member_ids = sorted(
                roster_by_team_year.get((str(team_key), int(roster_year)), set())
                - {str(focal_id)}
            )
            if not member_ids:
                return None
            scored = []
            for member_id in member_ids:
                cache_key = (str(member_id), int(rating_year))
                if cache_key not in rating_cache:
                    try:
                        rating_cache[cache_key] = self._bb_rating_outcome_for_season(
                            str(member_id), source_league, int(rating_year), competition_key
                        )
                    except (ValueError, KeyError, TypeError, RuntimeError):
                        rating_cache[cache_key] = None
                rating = rating_cache[cache_key]
                if rating is None:
                    continue
                prior_row = player_rows_by_global_year.get((str(member_id), int(rating_year)), {})
                meta = meta_by_global_lower.get(str(member_id).casefold(), {})
                role_value = next((
                    value for value in (
                        prior_row.get("ruolo_combinato"),
                        prior_row.get("role"),
                        prior_row.get("position"),
                        meta.get("position"),
                    )
                    if value is not None and not pd.isna(value) and str(value).strip()
                ), None)
                minutes = _finite(prior_row.get("minutes_per_game"), 0.0)
                scored.append({
                    "global_id": str(member_id),
                    "rating": float(rating),
                    "minutes": max(float(minutes), 0.0) if math.isfinite(float(minutes)) else 0.0,
                    "role": role_bucket(role_value),
                })
            rotation_size = min(len(member_ids), 8)
            minimum_rated = max(5, int(math.ceil(rotation_size * 0.70)))
            if len(scored) < minimum_rated:
                return None
            scored.sort(key=lambda item: (item["minutes"], item["rating"]), reverse=True)
            rotation = scored[:8]
            if len(rotation) < 5:
                return None
            role_counts = {
                bucket: sum(item["role"] == bucket for item in rotation)
                for bucket in ("G", "F", "C")
            }
            known_roles = sum(role_counts.values())
            if known_roles < max(5, int(math.ceil(len(rotation) * 0.70))):
                return None
            probabilities = [
                count / known_roles for count in role_counts.values() if count > 0
            ]
            entropy = -sum(value * math.log(value) for value in probabilities)
            role_coverage = float(np.clip(entropy / math.log(3.0), 0.0, 1.0))
            return {
                "quality": float(np.mean([item["rating"] for item in rotation])),
                "role_coverage": role_coverage,
                "rated_share": min(1.0, float(len(scored) / max(rotation_size, 1))),
                "role_observed_share": float(known_roles / max(len(rotation), 1)),
                "roster_size": int(len(member_ids)),
                "rated_players": int(len(scored)),
                "rotation_ids": [item["global_id"] for item in rotation],
            }

        def focal_role(row, meta):
            return next((
                str(value).strip() for value in (
                    row.get("ruolo_combinato"), row.get("role"), row.get("position"),
                    meta.get("position"),
                )
                if value is not None and not pd.isna(value) and str(value).strip()
            ), "unknown")

        records = []
        for focal_global_id, group in frame.groupby("_global_id", sort=False):
            group = group.sort_values("_year", kind="stable").reset_index(drop=True)
            valid_transitions = []
            # Five consecutive completed seasons are required:
            # t-3/t-2 adjustment, t-2/t-1 placebo, t exposure, t+1 outcome.
            for idx in range(4, len(group)):
                older, prior, baseline, exposure, after = (
                    group.iloc[idx - 4], group.iloc[idx - 3], group.iloc[idx - 2],
                    group.iloc[idx - 1], group.iloc[idx]
                )
                years = [int(row["_year"]) for row in (older, prior, baseline, exposure, after)]
                if years != list(range(years[0], years[0] + 5)):
                    continue
                team_keys = [str(row.get("_team_key", "")).strip()
                             for row in (older, prior, baseline, exposure, after)]
                if not team_keys[0] or len(set(team_keys)) != 1:
                    continue
                cluster_id = cluster_id_by_team_key.get(team_keys[0])
                if cluster_id is None:
                    continue
                valid_transitions.append((older, prior, baseline, exposure, after, years, team_keys[0], cluster_id))
            if not valid_transitions:
                continue

            older, prior, baseline, exposure, after, years, stable_team_key, cluster_id = valid_transitions[-1]
            older_year, prior_year, baseline_year, exposure_year, outcome_year = years
            focal_id = str(focal_global_id).strip()
            baseline_rating = self._bb_rating_outcome_for_season(
                focal_id, source_league, baseline_year, competition_key
            )
            prior_rating = self._bb_rating_outcome_for_season(
                focal_id, source_league, prior_year, competition_key
            )
            older_rating = self._bb_rating_outcome_for_season(
                focal_id, source_league, older_year, competition_key
            )
            outcome_rating = self._bb_rating_outcome_for_season(
                focal_id, source_league, outcome_year, competition_key
            )
            if any(value is None for value in (
                baseline_rating, prior_rating, older_rating, outcome_rating
            )):
                continue

            baseline_roster = roster_metrics(
                stable_team_key, baseline_year, focal_id, baseline_year
            )
            exposure_roster = roster_metrics(
                stable_team_key, exposure_year, focal_id, baseline_year
            )
            if baseline_roster is None or exposure_roster is None:
                continue
            quality_delta = exposure_roster["quality"] - baseline_roster["quality"]
            complementarity_delta = (
                exposure_roster["role_coverage"] - baseline_roster["role_coverage"]
            )
            # Keep upgrade and deterioration contrasts separate. Stable rosters
            # form the shared control group; mixed-direction changes are excluded.
            stable_roster = (
                -2.0 < quality_delta < 2.0
                and -0.10 < complementarity_delta < 0.10
            )
            material_upgrade = (
                (quality_delta >= 2.0 or complementarity_delta >= 0.10)
                and quality_delta > -2.0
                and complementarity_delta > -0.10
            )
            material_deterioration = (
                (quality_delta <= -2.0 or complementarity_delta <= -0.10)
                and quality_delta < 2.0
                and complementarity_delta < 0.10
            )
            if not (stable_roster or material_upgrade or material_deterioration):
                continue
            treatment_upgrade = 1 if material_upgrade else 0 if stable_roster else np.nan
            treatment_decline = 1 if material_deterioration else 0 if stable_roster else np.nan

            baseline_members = roster_by_team_year.get(
                (stable_team_key, baseline_year), set()
            ) - {focal_id}
            exposure_members = roster_by_team_year.get(
                (stable_team_key, exposure_year), set()
            ) - {focal_id}
            union_members = baseline_members | exposure_members
            turnover_share = (
                len(baseline_members.symmetric_difference(exposure_members))
                / max(len(union_members), 1)
            )
            baseline_row = baseline.to_dict()
            focal_meta = meta_by_global_lower.get(focal_id.casefold(), {})
            age = _finite(baseline_row.get("age"), np.nan)
            if not math.isfinite(age):
                age = _finite(focal_meta.get("age"), np.nan)
            if not math.isfinite(age):
                try:
                    birth_year = pd.to_datetime(
                        focal_meta.get("birth_date"), errors="raise"
                    ).year
                    age = float(baseline_year - birth_year)
                except (TypeError, ValueError, OverflowError):
                    age = np.nan

            records.append({
                "global_id": focal_id,
                "league_key": str(self._league_key(source_league) or "").strip().upper(),
                "competition": competition_key,
                "transition_season": int(outcome_year),
                # Legacy alias maps to the upgrade arm; both directional
                # treatment flags are persisted and estimated separately.
                "treatment": int(treatment_upgrade) if pd.notna(treatment_upgrade) else np.nan,
                "treatment_upgrade": treatment_upgrade,
                "treatment_decline": treatment_decline,
                "outcome": float(outcome_rating),
                "baseline_bb_rating": float(baseline_rating),
                "pretrend_delta_bb_rating": float(prior_rating) - float(older_rating),
                "pretrend_placebo_delta_bb_rating": float(baseline_rating) - float(prior_rating),
                "team_pre_id": int(cluster_id),
                "team_post_id": int(cluster_id),
                "focal_team_changed": False,
                "minutes_pre": _finite(baseline_row.get("minutes_per_game"), np.nan),
                "usage_pre": _ratio(baseline_row.get("usg_pct"), np.nan),
                "age_pre": age,
                "team_strength_pre": team_strength(stable_team_key, baseline_year),
                "roster_quality_pre": float(baseline_roster["quality"]),
                "roster_complementarity_pre": float(baseline_roster["role_coverage"]),
                "roster_quality_delta": float(quality_delta),
                "roster_complementarity_delta": float(complementarity_delta),
                "roster_turnover_share": float(turnover_share),
                "roster_exposure_season": int(exposure_year),
                "roster_baseline_season": int(baseline_year),
                "roster_outcome_season": int(outcome_year),
                "roster_size_pre": int(baseline_roster["roster_size"]),
                "roster_size_exposure": int(exposure_roster["roster_size"]),
                "roster_rated_share_pre": float(baseline_roster["rated_share"]),
                "roster_rated_share_exposure": float(exposure_roster["rated_share"]),
                "roster_role_observed_share_pre": float(baseline_roster["role_observed_share"]),
                "roster_role_observed_share_exposure": float(exposure_roster["role_observed_share"]),
                "roster_quality_exposure": float(exposure_roster["quality"]),
                "roster_complementarity_exposure": float(exposure_roster["role_coverage"]),
                "roster_new_teammates": int(len(exposure_members - baseline_members)),
                "roster_departed_teammates": int(len(baseline_members - exposure_members)),
                "role_pre": focal_role(baseline_row, focal_meta),
            })
        if not records:
            return empty
        return pd.DataFrame(records).sort_values(
            ["global_id", "transition_season"], kind="stable"
        ).drop_duplicates("global_id", keep="last").reset_index(drop=True)

    def refresh_roster_context_causal_panel(
        self, database_engine, *, source_league, competition: str, through_season: int
    ) -> dict[str, Any]:
        """Refresh deterioration and upgrade roster cohorts independently."""
        if self.bb_rating_engine is None:
            return {"status": "not_written", "rows": 0, "reason": "canonical_bb_rating_engine_unavailable"}
        league_key = str(self._league_key(source_league) or "").strip().upper()
        if not league_key:
            return {"status": "not_written", "rows": 0, "reason": "league_context_required"}
        competition_key = normalize_competition(competition)
        panel = self._build_roster_context_causal_panel(
            source_league, competition_key, int(through_season)
        )

        def clear_source(source_type: str) -> int:
            with database_engine.begin() as connection:
                result = connection.execute(
                    text(
                        'DELETE FROM "AI_Source"."SimulationCausalPanel" '
                        "WHERE source_type = :source_type "
                        "AND league_key = :league_key AND competition = :competition"
                    ),
                    {
                        "source_type": source_type,
                        "league_key": league_key,
                        "competition": competition_key,
                    },
                )
            return max(0, int(getattr(result, "rowcount", 0) or 0))

        if panel.empty:
            try:
                deleted = clear_source("roster_context") + clear_source("roster_context_upgrade")
                return {
                    "status": "refreshed", "rows": 0, "deleted_rows": deleted,
                    "decline_rows": 0, "upgrade_rows": 0,
                    "reason": "no_supported_completed_roster_transitions",
                }
            except Exception as exc:
                return {
                    "status": "failed", "rows": 0,
                    "reason": "empty_roster_panel_cleanup_failed:" + str(exc)[:200],
                }

        outcomes: dict[str, dict[str, Any]] = {}
        for source_type, treatment_column, label in (
            ("roster_context", "treatment_decline", "deterioration"),
            ("roster_context_upgrade", "treatment_upgrade", "upgrade"),
        ):
            subset = panel[
                pd.to_numeric(panel[treatment_column], errors="coerce").isin([0, 1])
            ].copy()
            if subset.empty:
                try:
                    deleted = clear_source(source_type)
                    outcomes[label] = {
                        "status": "refreshed", "rows": 0,
                        "deleted_rows": deleted,
                        "reason": "no_supported_directional_roster_cohort",
                    }
                except Exception as exc:
                    outcomes[label] = {
                        "status": "failed", "rows": 0,
                        "reason": "empty_directional_panel_cleanup_failed:" + str(exc)[:200],
                    }
                continue
            subset["treatment"] = pd.to_numeric(
                subset[treatment_column], errors="coerce"
            ).astype(int)
            outcomes[label] = persist_causal_panel(
                subset, database_engine, source_type=source_type,
                league_key=league_key, competition=competition_key,
            )

        failed = [
            label for label, result in outcomes.items()
            if result.get("status") == "failed"
        ]
        return {
            "status": "failed" if failed else "refreshed",
            "rows": sum(int(result.get("rows", 0) or 0) for result in outcomes.values()),
            "decline_rows": int(outcomes["deterioration"].get("rows", 0) or 0),
            "upgrade_rows": int(outcomes["upgrade"].get("rows", 0) or 0),
            "directional_results": outcomes,
            "reason": (
                "directional_roster_persistence_failed:" + ",".join(failed)
                if failed else None
            ),
        }


    def _causal_team_effect(self, spec, players, teams, source_league, target_league):
        """Build the five-component attribution report with fail-closed causal estimates."""
        del teams, target_league
        if not players:
            raise ValueError("player is required")
        if source_league is None:
            raise ValueError("league context is required")
        if self.bb_rating_engine is None:
            raise ValueError("Canonical BB-Rating history is unavailable for this analysis")

        season = int(spec["season"])
        competition = normalize_competition(spec["competition"])
        current_calendar_year = int(pd.Timestamp.utcnow().year)
        provisional_current_season_requested = season == current_calendar_year
        current_cohort_candidate_rows = 0
        current_cohort_eligible_rows = 0
        current_focus_games_played = None
        current_focus_in_cohort = False
        requested_player_transition = None
        player_id = _to_int(players[0])
        player_rows = self._player_rows(player_id, source_league, competition, season)
        if player_rows.empty:
            raise ValueError("No player history is available for the requested team-effect context")
        if "team_id" not in player_rows.columns:
            raise ValueError("Player team history is unavailable for the requested context")

        player_meta = (self.data.get("player_dict", {}) or {}).get(player_id, {})
        global_id = str(player_meta.get("global_id", "")).strip() if isinstance(player_meta, dict) else ""
        players_frame = self.data.get("players", pd.DataFrame())
        if not global_id and isinstance(players_frame, pd.DataFrame) and not players_frame.empty:
            if {"id", "global_id"}.issubset(players_frame.columns):
                identity_row = players_frame[players_frame["id"].map(_to_int) == player_id]
                if not identity_row.empty:
                    global_id = str(identity_row.iloc[0].get("global_id", "")).strip()
        if not global_id and "global_id" in player_rows.columns:
            ids = player_rows["global_id"].dropna().astype(str).str.strip()
            ids = ids[ids != ""]
            if not ids.empty:
                global_id = ids.iloc[0]
        if not global_id:
            raise ValueError("Canonical player identity is unavailable for BB-Rating history")

        team_stats = self.data.get("team_season_stats", pd.DataFrame()).copy()
        if team_stats.empty or "team_id" not in team_stats.columns:
            raise ValueError("Team context is unavailable for the requested context")
        team_stats["_year"] = team_stats["season"].map(_year)
        team_stats["_team_int"] = team_stats["team_id"].map(_to_int)
        team_stats["_league_int"] = team_stats["league_id"].map(_to_int)
        team_stats["_comp"] = team_stats["competition"].map(normalize_competition)

        def normalize_team_global(value):
            if value is None or pd.isna(value):
                return ""
            normalized = str(value).strip().casefold()
            return "" if normalized in {"", "nan", "none", "null", "<na>"} else normalized

        team_registry = self.data.get("teams", pd.DataFrame())
        team_global_by_local = {}
        if isinstance(team_registry, pd.DataFrame) and {"id", "global_id"}.issubset(team_registry.columns):
            for team_row in team_registry[["id", "global_id"]].to_dict("records"):
                local_id = _to_int(team_row.get("id"))
                global_id_value = normalize_team_global(team_row.get("global_id"))
                if local_id is not None and global_id_value:
                    team_global_by_local[local_id] = global_id_value

        team_identity = pd.Series("", index=team_stats.index, dtype=object)
        for identity_column in ("global_id", "team_global_id"):
            if identity_column in team_stats.columns:
                candidate_identity = team_stats[identity_column].map(normalize_team_global)
                team_identity = team_identity.where(team_identity.ne(""), candidate_identity)
        team_stats["_team_global_id"] = team_identity.where(
            team_identity.ne(""),
            team_stats["_team_int"].map(team_global_by_local).fillna(""),
        )
        team_stats = team_stats[
            (team_stats["_league_int"] == _to_int(source_league))
            & (team_stats["_comp"] == competition)
            & (team_stats["_year"] <= season)
        ].copy()

        context_metrics = (
            "offensive_rating",
            "defensive_rating",
            "assists_per_game",
            "three_point_attempt_rate",
            "pace",
        )
        records = []
        unavailable_bb_rating_seasons = []
        season_diagnostics = []
        for row in player_rows.to_dict("records"):
            year = int(row["_year"])
            team_id = _to_int(row.get("team_id"))
            row_team_global_id = normalize_team_global(row.get("team_global_id"))
            season_diag = {
                "season": year,
                "source_row_present": True,
                "team_local_id": team_id,
                "team_global_id": row_team_global_id or None,
            }
            # Rate the canonical player-season independently of whether team
            # aggregate data are joinable, so coverage can distinguish the two.
            bb_rating_detail, bb_rating_diagnostic = self._bb_rating_detail_for_season_with_diagnostic(
                global_id, source_league, year, competition
            )
            if bb_rating_detail is None:
                unavailable_bb_rating_seasons.append(year)
                season_diag.update({
                    "bb_rating_status": bb_rating_diagnostic.get("status"),
                    "bb_rating_reason": bb_rating_diagnostic.get("reason"),
                    "bb_rating_diagnostic": bb_rating_diagnostic,
                })
            else:
                bb_rating = int(bb_rating_detail["score"])
                season_diag.update({
                    "bb_rating_status": "available",
                    "bb_rating": bb_rating,
                })
            if team_id is None and not row_team_global_id:
                season_diag.update({
                    "status": "team_identity_missing",
                    "team_context_status": "unavailable",
                    "reason": "player_season_row_has_no_canonical_or_local_team_identity",
                })
                season_diagnostics.append(season_diag)
                continue
            if row_team_global_id:
                candidates = team_stats[
                    (team_stats["_team_global_id"] == row_team_global_id)
                    & (team_stats["_year"] == year)
                ]
                match_method = "team_global_id"
            else:
                candidates = team_stats[
                    (team_stats["_team_int"] == team_id)
                    & (team_stats["_year"] == year)
                ]
                match_method = "team_id_fallback"
            if candidates.empty:
                season_diag.update({
                    "status": "team_context_missing",
                    "team_context_status": "unavailable",
                    "team_context_match_method": match_method,
                    "reason": "no_team_competition_stats_for_canonical_team_and_season",
                })
                season_diagnostics.append(season_diag)
                continue
            team = candidates.iloc[-1]
            values = {metric: _finite(team.get(metric), np.nan) for metric in context_metrics}
            if all(not math.isfinite(value) for value in values.values()):
                season_diag.update({
                    "status": "team_context_metrics_missing",
                    "team_context_status": "unavailable",
                    "team_context_match_method": match_method,
                    "reason": "matching_team_season_row_has_no_usable_context_metrics",
                    "unavailable_metrics": [
                        metric for metric, value in values.items() if not math.isfinite(value)
                    ],
                })
                season_diagnostics.append(season_diag)
                continue
            season_diag.update({
                "team_context_status": "available",
                "team_context_match_method": match_method,
            })

            # Relative team style/performance index, measured among teams in the
            # same league and season. It is an association feature, not a causal
            # estimate and not an estimate of the effect of acquiring this player.
            peers = team_stats[team_stats["_year"] == year]

            def pct(metric, value):
                vals = pd.to_numeric(peers.get(metric), errors="coerce").dropna()
                if vals.empty or not math.isfinite(value):
                    return 0.5
                return float((vals <= value).mean())

            offense = pct("offensive_rating", values["offensive_rating"])
            defense = 1.0 - pct("defensive_rating", values["defensive_rating"])
            creation = pct("assists_per_game", values["assists_per_game"])
            spacing = pct("three_point_attempt_rate", values["three_point_attempt_rate"])
            pace_values = pd.to_numeric(peers.get("pace"), errors="coerce").dropna()
            pace_fit = 0.5
            if not pace_values.empty and math.isfinite(values["pace"]):
                scale = float(pace_values.std(ddof=0)) or 1.0
                pace_fit = float(np.clip(
                    1.0 - abs(values["pace"] - float(pace_values.median())) / (2.0 * scale),
                    0.0, 1.0,
                ))
            context_score = float(np.clip(
                offense * 0.30 + defense * 0.30 + creation * 0.15 + spacing * 0.15 + pace_fit * 0.10,
                0.0, 1.0,
            ))

            # Never use the native source-statistics "rating" here. The
            # canonical rating has already been diagnosed independently above.
            if bb_rating_detail is None:
                season_diag.update({"status": "bb_rating_unavailable"})
                season_diagnostics.append(season_diag)
                continue

            minutes = _finite(row.get("minutes_per_game"), np.nan)
            usage = _ratio(row.get("usg_pct"), np.nan)
            role_value = None
            for candidate_role in (
                row.get("ruolo_combinato"),
                row.get("role"),
                row.get("position"),
                player_meta.get("position") if isinstance(player_meta, dict) else None,
            ):
                if candidate_role is None or pd.isna(candidate_role):
                    continue
                candidate_text = str(candidate_role).strip()
                if candidate_text and candidate_text.lower() not in {"nan", "none"}:
                    role_value = candidate_text
                    break
            role = str(role_value or "unknown")
            records.append({
                "season": year,
                "team_id": team_id,
                "team_key": (
                    "global:" + row_team_global_id
                    if row_team_global_id else "local:" + str(team_id)
                ),
                "team": self._team_name(team_id) if team_id is not None else row_team_global_id,
                "bb_rating": int(bb_rating),
                "team_context_score": context_score,
                "minutes_per_game": minutes if math.isfinite(minutes) else np.nan,
                "usg_pct": usage if math.isfinite(usage) else np.nan,
                "role": role,
            })

        source_history_seasons = sorted({
            int(value) for value in player_rows["_year"].dropna().tolist()
        })
        season_diagnostics = sorted(
            season_diagnostics,
            key=lambda item: (int(item.get("season", 0)), str(item.get("status", ""))),
        )
        team_context_seasons = sorted({
            int(item["season"]) for item in season_diagnostics
            if item.get("team_context_status") == "available"
        })
        canonical_bb_rating_seasons = sorted({
            int(item["season"]) for item in season_diagnostics
            if item.get("bb_rating_status") == "available"
        })
        historical_coverage = {
            "player_source_seasons": source_history_seasons,
            "team_context_seasons": team_context_seasons,
            "canonical_bb_rating_seasons": canonical_bb_rating_seasons,
            "seasons_missing_canonical_bb_rating": sorted(set(unavailable_bb_rating_seasons)),
            "season_diagnostics": season_diagnostics,
        }

        if not records:
            season_reasons = []
            for item in season_diagnostics:
                reasons_for_season = []
                if item.get("team_context_status") == "unavailable":
                    reasons_for_season.append(
                        "contesto squadra: "
                        + str(item.get("reason") or item.get("status"))
                    )
                if item.get("bb_rating_status") not in {None, "available"}:
                    reasons_for_season.append(
                        "BB-Rating: "
                        + str(item.get("bb_rating_reason") or item.get("bb_rating_status"))
                    )
                if not reasons_for_season and item.get("status") != "available":
                    reasons_for_season.append(str(item.get("status")))
                if reasons_for_season:
                    season_reasons.append(
                        f"{item['season']}: " + "; ".join(reasons_for_season)
                    )
            reason = (
                "Nessuna stagione dispone sia del BB-Rating canonico sia del contesto squadra richiesto."
                if not season_reasons
                else "Storico non valutabile: " + "; ".join(season_reasons[:8])
            )
            causal_completed_cutoff = min(int(season), int(pd.Timestamp.utcnow().year) - 1)
            return {
                "result": {
                    "player": self._player_name(player_id),
                    "league": self._league_name(source_league),
                    "competition": competition,
                    "through_season": season,
                    "causal_temporal_scope": {
                        "requested_season": int(season),
                        "causal_outcome_season_cutoff": int(causal_completed_cutoff),
                        "requested_season_excluded_from_causal_estimation": bool(
                            int(season) > causal_completed_cutoff
                        ),
                    },
                    "causal_identification": "unavailable",
                    "causal_attribution_model": compose_causal_attribution_report(
                        observed_change_bb_rating=None,
                        component_results={
                            "individual_trajectory": {
                                "available": False, "effect": None, "reason": reason
                            },
                            "team_context": {
                                "available": False, "effect": None, "reason": reason
                            },
                            "roster_exposure": {
                                "available": False, "effect": None, "reason": reason
                            },
                            "lineup_complementarity": {
                                "available": False, "effect": None, "reason": reason
                            },
                            "joint_transition": {
                                "available": False, "effect": None, "reason": reason
                            },
                        },
                    ),
                    "causal_effect": None,
                    "player_specific_team_attribution": {
                        "status": "unavailable",
                        "exposure": "undetermined",
                        "reason": reason,
                        "interpretation": (
                            "Non è possibile stimare il controfattuale individuale perché manca "
                            "una storia con BB-Rating canonico e contesto squadra abbinato."
                        ),
                    },
                    "historical_coverage": historical_coverage,
                    "association": {
                        "label": "insufficient_evidence",
                        "bb_rating_vs_team_context_correlation": None,
                        "observations": 0,
                        "adjusted": {
                            "status": "insufficient_history",
                            "label": "insufficient_evidence",
                            "partial_correlation": None,
                            "observations": 0,
                        },
                    },
                    "observations": 0,
                    "excluded_seasons_without_canonical_bb_rating": sorted(
                        set(unavailable_bb_rating_seasons)
                    ),
                },
                "evidence": [
                    {"type": "player_source_history_seasons", "count": len(source_history_seasons)},
                    {"type": "team_context_history_seasons", "count": len(team_context_seasons)},
                    {"type": "canonical_bb_rating_history_seasons", "count": len(canonical_bb_rating_seasons)},
                ],
                "support": {
                    "method": "within_player_observational_bb_rating_team_context",
                    "samples": 0,
                    "confidence": "low",
                },
                "limitations": [
                    reason,
                    "Nessuna stima causale è stata prodotta; non sono stati allentati i gate statistici.",
                ],
            }

        history = pd.DataFrame(records).sort_values(["season", "team_id"]).reset_index(drop=True)
        correlation = None
        if (
            len(history) >= 5
            and history["bb_rating"].nunique() >= 2
            and history["team_context_score"].nunique() >= 2
        ):
            correlation = float(history["bb_rating"].corr(history["team_context_score"]))

        # Exploratory partial association: remove the linear association of
        # season, minutes, usage and observed role from both BB-Rating and team
        # context. Do not return a coefficient when the available history cannot
        # support this adjustment (too few observations or a degenerate residual).
        control_columns = ["season", "minutes_per_game", "usg_pct"]
        adjusted_history = history.dropna(
            subset=["bb_rating", "team_context_score", "minutes_per_game", "usg_pct"]
        ).copy()
        adjusted_association = {
            "status": "insufficient_history",
            "label": "insufficient_evidence",
            "partial_correlation": None,
            "observations": int(len(adjusted_history)),
            "controls": ["season trend", "minutes per game", "usage", "observed role"],
        }
        if len(adjusted_history) >= 6:
            role_dummies = pd.get_dummies(
                adjusted_history["role"].fillna("unknown").astype(str),
                prefix="role",
                drop_first=True,
                dtype=float,
            )
            numeric_controls = adjusted_history[control_columns].astype(float).copy()
            numeric_controls["season"] = (
                numeric_controls["season"] - float(numeric_controls["season"].mean())
            )
            control_frame = pd.concat(
                [numeric_controls.reset_index(drop=True), role_dummies.reset_index(drop=True)],
                axis=1,
            )
            design = np.column_stack([
                np.ones(len(control_frame)),
                control_frame.to_numpy(dtype=float),
            ])
            if len(adjusted_history) >= max(8, design.shape[1] + 3):
                bb_values = adjusted_history["bb_rating"].to_numpy(dtype=float)
                context_values = adjusted_history["team_context_score"].to_numpy(dtype=float)
                bb_residual = bb_values - design @ np.linalg.lstsq(design, bb_values, rcond=None)[0]
                context_residual = context_values - design @ np.linalg.lstsq(design, context_values, rcond=None)[0]
                if np.std(bb_residual) > 1e-9 and np.std(context_residual) > 1e-9:
                    partial_corr = float(np.corrcoef(bb_residual, context_residual)[0, 1])
                    adjusted_label = (
                        "positive_association" if partial_corr >= 0.35
                        else "negative_association" if partial_corr <= -0.35
                        else "weak_or_mixed_association"
                    )
                    adjusted_association.update({
                        "status": "exploratory_adjusted_association",
                        "label": adjusted_label,
                        "partial_correlation": round(partial_corr, 3),
                    })
                else:
                    adjusted_association["status"] = "degenerate_residual"
                    adjusted_association["label"] = "insufficient_evidence"

        switches = []
        previous = None
        for row in history.sort_values("season").to_dict("records"):
            if previous is not None and row["team_key"] != previous["team_key"]:
                minutes_before = previous.get("minutes_per_game")
                minutes_after = row.get("minutes_per_game")
                usage_before = previous.get("usg_pct")
                usage_after = row.get("usg_pct")
                role_before, role_after = previous.get("role"), row.get("role")
                switches.append({
                    "from_season": int(previous["season"]),
                    "to_season": int(row["season"]),
                    "from_team": str(previous["team"]),
                    "to_team": str(row["team"]),
                    "bb_rating_change": int(row["bb_rating"]) - int(previous["bb_rating"]),
                    "team_context_change": round(
                        float(row["team_context_score"]) - float(previous["team_context_score"]), 4
                    ),
                    "minutes_per_game_change": (
                        round(float(minutes_after) - float(minutes_before), 2)
                        if math.isfinite(_finite(minutes_before, np.nan))
                        and math.isfinite(_finite(minutes_after, np.nan))
                        else None
                    ),
                    "usage_change_percentage_points": (
                        round((float(usage_after) - float(usage_before)) * 100.0, 2)
                        if math.isfinite(_finite(usage_before, np.nan))
                        and math.isfinite(_finite(usage_after, np.nan))
                        else None
                    ),
                    "role_before": role_before,
                    "role_after": role_after,
                    "role_changed": role_before != role_after,
                })
            previous = row

        try:
            lineup_context_association = self._team_lineup_context_association(
                player_id, player_rows, season, competition, source_league
            )
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            # Optional lineup evidence must never take down the core BB-Rating
            # and team-context attribution answer when a source league is sparse
            # or the optional feed has an unexpected schema.
            lineup_context_association = {
                "status": "unavailable",
                "method": "within_team_season_lineup_presence_association",
                "outcome": "observed_team_net_rating",
                "is_causal": False,
                "seasons_compared": 0,
                "player_lineup_possessions": 0.0,
                "other_lineup_possessions": 0.0,
                "net_rating_with_player": None,
                "net_rating_without_player": None,
                "difference": None,
                "by_season": [],
                "teammate_associations": [],
                "reason": f"Optional lineup evidence could not be evaluated: {str(exc)[:240]}",
            }

        # Keep the directly requested transition separate from the historical
        # cohort transition. In particular, 2025->2026 must never inherit the
        # player's 2024->2025 exposure classification.
        if provisional_current_season_requested and not history.empty:
            requested_before = history[history["season"] == season - 1]
            requested_after = history[history["season"] == season]
            if not requested_before.empty and not requested_after.empty:
                before_row = requested_before.iloc[-1]
                after_row = requested_after.iloc[-1]
                requested_player_transition = {
                    "from_season": int(before_row["season"]),
                    "to_season": int(after_row["season"]),
                    "from_team": str(before_row["team"]),
                    "to_team": str(after_row["team"]),
                    "team_changed": bool(before_row["team_key"] != after_row["team_key"]),
                    "bb_rating_change_points": int(after_row["bb_rating"]) - int(before_row["bb_rating"]),
                }

        cohort_switch_estimate = {
            "available": False,
            "estimand": "average_treatment_effect_on_treated_team_switchers",
            "effect_bb_rating_points": None,
            "confidence_interval_95": None,
            "identification": "unavailable",
            "reason": "causal_panel_not_built",
        }
        parameters = spec.get("parameters", {}) or {}
        raw_question_keys = parameters.get("question_keys")
        if not isinstance(raw_question_keys, (list, tuple)):
            raw_question_keys = [parameters.get("question_key", "")]
        requested_question_keys = {str(key).strip().lower() for key in raw_question_keys}
        causal_estimate_requested = (
            str(spec.get("scenario", "")).strip().lower() == "causal_team_effect"
            or "causal_team_effect" in requested_question_keys
            or bool(parameters.get("include_cohort_team_switch_att", False))
        )
        teammate_exposure_estimate = {
            "available": False,
            "estimand": "observational_teammate_exposure_ATT",
            "effect_bb_rating_points": None,
            "confidence_interval_95": None,
            "identification": "unavailable",
            "reason": "named_teammate_not_requested",
        }
        teammate_exposure_cohort_ats: list[dict[str, Any]] = []
        pooled_teammate_exposure_estimate = {
            "available": False,
            "estimand": "average_treatment_effect_on_treated_focal_player_roster_exposures",
            "effect_bb_rating_points": None,
            "confidence_interval_95": None,
            "identification": "unavailable",
            "reason": "pooled_teammate_panel_not_evaluated",
        }
        teammate_exit_estimate = {
            "available": False,
            "estimand": "average_treatment_effect_on_treated_focal_player_teammate_exit_exposures",
            "effect_bb_rating_points": None,
            "confidence_interval_95": None,
            "identification": "unavailable",
            "reason": "teammate_exit_panel_not_evaluated",
        }
        roster_context_upgrade_estimate = {
            "available": False,
            "estimand": "average_treatment_effect_on_treated_roster_support_upgrades",
            "effect_bb_rating_points": None,
            "confidence_interval_95": None,
            "identification": "unavailable",
            "reason": "roster_context_not_evaluated",
            "causal_model": {
                "version": "experimental-roster-context-0.2.0",
                "release_status": "partial_not_promoted",
            },
        }
        roster_context_deterioration_estimate = {
            "available": False,
            "estimand": "average_treatment_effect_on_treated_roster_support_declines",
            "effect_bb_rating_points": None,
            "confidence_interval_95": None,
            "identification": "unavailable",
            "reason": "roster_context_not_evaluated",
            "causal_model": {
                "version": "experimental-roster-context-0.2.0",
                "release_status": "partial_not_promoted",
            },
        }
        focal_player_roster_context: dict[str, Any] | None = None
        team_context_decline_estimate = {
            "available": False,
            "estimand": "average_treatment_effect_on_treated_team_context_decliners",
            "effect_bb_rating_points": None,
            "confidence_interval_95": None,
            "identification": "unavailable",
            "reason": "causal_context_decline_not_evaluated",
        }
        player_attribution_estimate = cohort_switch_estimate
        player_attribution_exposure = "team_switch"
        player_context_change_before_outcome = None
        causal_panel = pd.DataFrame()
        if causal_estimate_requested:
            try:
                raw_causal_panel = self._build_team_switch_causal_panel(
                    source_league,
                    competition,
                    season,
                    include_in_progress_outcome=provisional_current_season_requested,
                )
                if provisional_current_season_requested and not raw_causal_panel.empty:
                    # Compare only players observed in the same partial current
                    # season. Do not mix 2026-to-date outcomes with completed
                    # season outcomes; require at least three games to avoid
                    # treating one-game noise as a comparable current rating.
                    raw_current_panel = raw_causal_panel[
                        pd.to_numeric(raw_causal_panel["transition_season"], errors="coerce")
                        == season
                    ].copy()
                    current_cohort_candidate_rows = int(len(raw_current_panel))
                    if "games_played_outcome" in raw_current_panel.columns:
                        current_games = pd.to_numeric(
                            raw_current_panel["games_played_outcome"], errors="coerce"
                        )
                        causal_panel = raw_current_panel.loc[current_games >= 3].copy()
                    else:
                        causal_panel = raw_current_panel.iloc[0:0].copy()
                    current_cohort_eligible_rows = int(len(causal_panel))
                    focus_candidates = raw_current_panel[
                        raw_current_panel["global_id"].astype(str).str.strip().str.casefold()
                        == global_id.casefold()
                    ]
                    if not focus_candidates.empty:
                        focus_candidate = focus_candidates.iloc[-1]
                        # The causal panel may resolve the canonical team move
                        # even when the descriptive team-context history is
                        # incomplete. Use it as the exact current transition,
                        # never as a substitute for another season.
                        if requested_player_transition is None:
                            requested_player_transition = {
                                "from_season": int(season - 1),
                                "to_season": int(season),
                                "from_team": str(focus_candidate.get("team_pre_id") or ""),
                                "to_team": str(focus_candidate.get("team_post_id") or ""),
                                "team_changed": bool(focus_candidate.get("team_changed")),
                                "bb_rating_change_points": round(
                                    float(focus_candidate.get("outcome"))
                                    - float(focus_candidate.get("baseline_bb_rating")),
                                    3,
                                ),
                            }
                        current_focus_games_played = _finite(
                            focus_candidate.get("games_played_outcome"), np.nan
                        )
                        if not math.isfinite(current_focus_games_played):
                            current_focus_games_played = None
                    current_focus_in_cohort = bool(
                        not causal_panel.empty
                        and causal_panel["global_id"].astype(str).str.strip().str.casefold()
                        .eq(global_id.casefold()).any()
                    )
                else:
                    causal_panel = raw_causal_panel

                cohort_switch_estimate = estimate_team_switch_att(
                    causal_panel,
                    require_pretrend_validation=True,
                    focus_global_id=global_id,
                )
                if provisional_current_season_requested:
                    cohort_switch_estimate["provisional_current_season_cohort"] = True
                    cohort_switch_estimate["current_season_rows_before_game_gate"] = current_cohort_candidate_rows
                    cohort_switch_estimate["current_season_rows_after_game_gate"] = current_cohort_eligible_rows
                    cohort_switch_estimate["minimum_current_season_games"] = 3
            except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
                cohort_switch_estimate = {
                    "available": False,
                    "estimand": "average_treatment_effect_on_treated_team_switchers",
                    "effect_bb_rating_points": None,
                    "confidence_interval_95": None,
                    "identification": "unavailable",
                    "reason": "causal_panel_build_failed:" + str(exc)[:180],
                }
            # The default exposure is the switch ATT; a stayer below may
            # replace it with the separately defined same-team context estimand.
            # Assign after the estimate has been computed (not from the initial
            # placeholder dict created before the try block).
            player_attribution_estimate = cohort_switch_estimate
            player_attribution_exposure = "team_switch"

            # If the selected player stayed with the same club, estimate a
            # separate exposure: a material deterioration in the team's relative
            # context score. This does not mix team movers with same-team declines.
            try:
                focus_rows = (
                    causal_panel[
                        causal_panel["global_id"].astype(str).str.strip().str.casefold()
                        == global_id.casefold()
                    ].copy()
                    if not causal_panel.empty and "global_id" in causal_panel.columns
                    else pd.DataFrame()
                )
                focus_transition = focus_rows.iloc[-1] if not focus_rows.empty else None
                focus_changed_team = (
                    bool(focus_transition.get("team_changed"))
                    if focus_transition is not None
                    else None
                )
                if provisional_current_season_requested and requested_player_transition is not None:
                    # Prefer the exact user-requested 2025->2026 transition over
                    # any other historic transition. Never label a current mover
                    # as a stayer because an older cohort row shows no transfer.
                    focus_changed_team = bool(requested_player_transition["team_changed"])
                    player_attribution_exposure = (
                        "team_switch" if focus_changed_team else "team_context_decline"
                    )
                    if not focus_changed_team and focus_transition is None:
                        team_context_decline_estimate["reason"] = (
                            "focus_player_not_in_current_season_causal_cohort"
                        )
                        player_attribution_estimate = team_context_decline_estimate
                if focus_transition is not None and focus_changed_team is False:
                    context_delta = _finite(
                        focus_transition.get("team_context_change_before_outcome"), np.nan
                    )
                    player_context_change_before_outcome = (
                        context_delta if math.isfinite(context_delta) else None
                    )
                    if not math.isfinite(context_delta):
                        team_context_decline_estimate["reason"] = "team_context_history_unavailable"
                        player_attribution_estimate = team_context_decline_estimate
                        player_attribution_exposure = "team_context_decline"
                    elif context_delta <= -0.10:
                        context_panel = causal_panel.copy()
                        context_delta_values = pd.to_numeric(
                            context_panel["team_context_change_before_outcome"], errors="coerce"
                        )
                        stayers = context_panel["team_changed"].map(
                            lambda value: value is False
                            or str(value).strip().casefold() in {"false", "0", "no"}
                        )
                        same_context_team = (
                            context_panel["context_team_pre_id"].notna()
                            & context_panel["context_team_post_id"].notna()
                            & (
                                context_panel["context_team_pre_id"].astype(str).str.strip().str.casefold()
                                == context_panel["context_team_post_id"].astype(str).str.strip().str.casefold()
                            )
                        )
                        context_eligible = (
                            stayers & same_context_team & context_delta_values.notna()
                            & ((context_delta_values <= -0.10) | (context_delta_values >= -0.05))
                        )
                        context_panel = context_panel.loc[context_eligible].copy()
                        context_delta_values = pd.to_numeric(
                            context_panel["team_context_change_before_outcome"], errors="coerce"
                        )
                        context_panel["treatment"] = (context_delta_values <= -0.10).astype(int)
                        # Exposure is t-2 -> t-1; covariates are anchored at t-2
                        # and the outcome ends in t, preserving treatment ordering.
                        context_panel["baseline_bb_rating"] = pd.to_numeric(
                            context_panel["context_baseline_bb_rating"], errors="coerce"
                        )
                        context_panel["outcome"] = pd.to_numeric(
                            context_panel["context_outcome"], errors="coerce"
                        )
                        context_panel["minutes_pre"] = pd.to_numeric(
                            context_panel["context_minutes_pre"], errors="coerce"
                        )
                        context_panel["usage_pre"] = pd.to_numeric(
                            context_panel["context_usage_pre"], errors="coerce"
                        )
                        context_panel["age_pre"] = pd.to_numeric(
                            context_panel["context_age_pre"], errors="coerce"
                        )
                        context_panel["team_strength_pre"] = pd.to_numeric(
                            context_panel["context_team_strength_pre"], errors="coerce"
                        )
                        context_panel["role_pre"] = context_panel["context_role_pre"].fillna("unknown")
                        context_panel["team_pre_id"] = context_panel["context_team_pre_id"]
                        context_panel["team_post_id"] = context_panel["context_team_post_id"]
                        context_panel["pretrend_placebo_delta_bb_rating"] = pd.to_numeric(
                            context_panel["context_pretrend_placebo_delta_bb_rating"],
                            errors="coerce",
                        )
                        try:
                            team_context_decline_estimate = estimate_team_switch_att(
                                context_panel,
                                require_pretrend_validation=True,
                                focus_global_id=global_id,
                                treatment_label="team_context_decline",
                            )
                        except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
                            team_context_decline_estimate = {
                                "available": False,
                                "estimand": "average_treatment_effect_on_treated_team_context_decliners",
                                "effect_bb_rating_points": None,
                                "confidence_interval_95": None,
                                "identification": "unavailable",
                                "reason": "team_context_decline_estimator_failed:" + str(exc)[:180],
                            }
                        team_context_decline_estimate["estimand"] = (
                            "average_treatment_effect_on_treated_team_context_decliners"
                        )
                        team_context_decline_estimate["exposure_thresholds"] = {
                            "treated_context_score_change_at_most": -0.10,
                            "control_context_score_change_at_least": -0.05,
                            "interpretation": "relative team-context index change from t-2 to t-1, not BB-Rating points",
                        }
                        player_attribution_estimate = team_context_decline_estimate
                        player_attribution_exposure = "team_context_decline"
                    elif context_delta >= -0.05:
                        team_context_decline_estimate["reason"] = "no_material_team_context_decline_measured"
                        team_context_decline_estimate["player_team_context_change"] = round(context_delta, 4)
                        player_attribution_estimate = team_context_decline_estimate
                        player_attribution_exposure = "team_context_decline"
                    else:
                        team_context_decline_estimate["reason"] = "team_context_change_in_gray_zone"
                        team_context_decline_estimate["player_team_context_change"] = round(context_delta, 4)
                        player_attribution_estimate = team_context_decline_estimate
                        player_attribution_exposure = "team_context_decline"
                elif focus_transition is None:
                    player_attribution_estimate = cohort_switch_estimate
                    player_attribution_exposure = "team_switch"
            except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
                team_context_decline_estimate = {
                    "available": False,
                    "estimand": "average_treatment_effect_on_treated_team_context_decliners",
                    "effect_bb_rating_points": None,
                    "confidence_interval_95": None,
                    "identification": "unavailable",
                    "reason": "team_context_decline_panel_failed:" + str(exc)[:180],
                }

            teammate_global_id = str(parameters.get("teammate_global_id", "")).strip()
            stored_panel = self.data.get("causal_panel", pd.DataFrame())
            discovery = {
                "available": False,
                "teammate_global_ids": [],
                "reason": "persisted_teammate_panel_empty_or_unavailable",
            }
            teammate_panel = pd.DataFrame()
            if isinstance(stored_panel, pd.DataFrame) and not stored_panel.empty:
                teammate_panel = stored_panel.copy()
                if "next_outcome" in teammate_panel.columns and "outcome" not in teammate_panel.columns:
                    teammate_panel = teammate_panel.rename(columns={"next_outcome": "outcome"})
                if "treatment" in teammate_panel.columns:
                    teammate_panel["treatment"] = pd.to_numeric(teammate_panel["treatment"], errors="coerce")
                teammate_panel = teammate_panel[
                    teammate_panel.get("source_type", pd.Series(index=teammate_panel.index, dtype=object))
                    .astype(str).eq("teammate_exposure")
                ] if "source_type" in teammate_panel.columns else teammate_panel.iloc[0:0]
                teammate_panel = teammate_panel[
                    teammate_panel.get("league_key", pd.Series(index=teammate_panel.index, dtype=object))
                    .astype(str).str.upper().eq(str(self._league_key(source_league)).upper())
                ] if "league_key" in teammate_panel.columns else teammate_panel.iloc[0:0]
                teammate_panel = teammate_panel[
                    teammate_panel.get("competition", pd.Series(index=teammate_panel.index, dtype=object))
                    .astype(str).str.upper().eq(normalize_competition(competition))
                ] if "competition" in teammate_panel.columns else teammate_panel.iloc[0:0]
                if (
                    "focal_team_changed" not in teammate_panel.columns
                    and "details" in teammate_panel.columns
                ):
                    def _read_focal_team_changed(value):
                        if isinstance(value, dict):
                            return value.get("focal_team_changed")
                        if isinstance(value, str):
                            try:
                                parsed = json.loads(value)
                                return parsed.get("focal_team_changed") if isinstance(parsed, dict) else None
                            except (TypeError, ValueError, json.JSONDecodeError):
                                return None
                        return None
                    flags = teammate_panel["details"].map(_read_focal_team_changed)
                    if flags.notna().any():
                        teammate_panel["focal_team_changed"] = flags

            provisional_teammate_rows_before_game_gate = 0
            provisional_teammate_rows_after_game_gate = 0
            provisional_teammate_panel_error = None
            if provisional_current_season_requested:
                # Build a separate in-memory partial-season panel. Never mix
                # its incomplete 2026 outcomes with persisted completed seasons.
                try:
                    raw_current_teammate_panel = self._build_teammate_exposure_causal_panel(
                        source_league,
                        competition,
                        season,
                        None,
                        include_in_progress_outcome=True,
                    )
                    if (
                        isinstance(raw_current_teammate_panel, pd.DataFrame)
                        and not raw_current_teammate_panel.empty
                        and "transition_season" in raw_current_teammate_panel.columns
                    ):
                        raw_current_teammate_panel = raw_current_teammate_panel[
                            pd.to_numeric(
                                raw_current_teammate_panel["transition_season"], errors="coerce"
                            ).eq(int(season))
                        ].copy()
                    else:
                        raw_current_teammate_panel = pd.DataFrame()
                    provisional_teammate_rows_before_game_gate = int(
                        len(raw_current_teammate_panel)
                    )
                    if (
                        not raw_current_teammate_panel.empty
                        and "games_played_outcome" in raw_current_teammate_panel.columns
                    ):
                        current_teammate_games = pd.to_numeric(
                            raw_current_teammate_panel["games_played_outcome"], errors="coerce"
                        )
                        teammate_panel = raw_current_teammate_panel[
                            current_teammate_games >= 3
                        ].copy()
                    else:
                        teammate_panel = pd.DataFrame()
                    provisional_teammate_rows_after_game_gate = int(len(teammate_panel))
                    if provisional_teammate_rows_before_game_gate and teammate_panel.empty:
                        provisional_teammate_panel_error = (
                            "current_teammate_panel_failed_minimum_three_games_or_game_count_missing"
                        )
                    elif teammate_panel.empty:
                        provisional_teammate_panel_error = (
                            "current_teammate_panel_unavailable_for_requested_transition"
                        )
                except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
                    teammate_panel = pd.DataFrame()
                    provisional_teammate_panel_error = (
                        "current_teammate_panel_build_failed:" + str(exc)[:180]
                    )

            if not teammate_panel.empty:
                try:
                    pooled_teammate_exposure_estimate = estimate_teammate_exposure_att(
                        teammate_panel,
                        teammate_global_id=None,
                        require_pretrend_validation=True,
                        focus_global_id=global_id,
                    )
                    pooled_teammate_exposure_estimate["method"] = (
                        "pooled_any_new_teammate_exposure_one_row_per_focal_player_transition"
                    )
                    pooled_teammate_exposure_estimate["named_teammate_estimates_are_secondary"] = True
                except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
                    pooled_teammate_exposure_estimate = {
                        "available": False,
                        "estimand": "average_treatment_effect_on_treated_focal_player_roster_exposures",
                        "effect_bb_rating_points": None,
                        "confidence_interval_95": None,
                        "identification": "unavailable",
                        "reason": "pooled_teammate_estimator_failed:" + str(exc)[:180],
                    }

            discovery = discover_focal_new_teammates(
                teammate_panel,
                focal_global_id=global_id,
                transition_season=season,
                league_key=str(self._league_key(source_league)).upper(),
                competition=normalize_competition(competition),
            )

            # By default, evaluate every newly exposed canonical teammate for this
            # exact transition. A supplied ID remains available for focused cohort
            # analysis, but is not silently substituted for another season.
            teammate_ids = (
                [teammate_global_id]
                if teammate_global_id
                else list(discovery.get("teammate_global_ids", []))
            )
            seen_teammate_ids: set[str] = set()
            for candidate_teammate_id in teammate_ids:
                canonical_teammate_id = str(candidate_teammate_id).strip()
                if (
                    not canonical_teammate_id
                    or canonical_teammate_id.casefold() in seen_teammate_ids
                ):
                    continue
                seen_teammate_ids.add(canonical_teammate_id.casefold())
                estimate = estimate_teammate_exposure_att(
                    teammate_panel,
                    teammate_global_id=canonical_teammate_id,
                    require_pretrend_validation=True,
                    focus_global_id=global_id,
                ) if not teammate_panel.empty else {
                    "available": False,
                    "estimand": "observational_teammate_exposure_ATT",
                    "effect_bb_rating_points": None,
                    "confidence_interval_95": None,
                    "identification": "unavailable",
                    "reason": "persisted_teammate_panel_empty_or_unavailable",
                }
                estimate["teammate_global_id"] = canonical_teammate_id
                estimate["focus_player_new_teammate_exposure"] = (
                    canonical_teammate_id.casefold()
                    in {
                        str(value).strip().casefold()
                        for value in discovery.get("teammate_global_ids", [])
                    }
                )
                estimate["requested_transition_season"] = int(season)
                teammate_exposure_cohort_ats.append(estimate)

            if teammate_global_id:
                teammate_exposure_estimate = (
                    teammate_exposure_cohort_ats[0]
                    if teammate_exposure_cohort_ats
                    else {
                        "available": False,
                        "estimand": "observational_teammate_exposure_ATT",
                        "effect_bb_rating_points": None,
                        "confidence_interval_95": None,
                        "identification": "unavailable",
                        "reason": discovery.get("reason", "requested_teammate_not_evaluable"),
                        "teammate_global_id": teammate_global_id,
                    }
                )
            else:
                supported_teammate_estimates = [
                    item for item in teammate_exposure_cohort_ats
                    if item.get("available") is True
                ]
                teammate_exposure_estimate = {
                    "available": bool(supported_teammate_estimates),
                    "estimand": "named_teammate_exposure_ATT_list",
                    "method": "automatic_new_teammate_discovery_for_exact_focal_transition",
                    "identification": (
                        "observational_cohort_att" if supported_teammate_estimates else "unavailable"
                    ),
                    "requested_transition_season": int(season),
                    "teammates_detected": list(discovery.get("teammate_global_ids", [])),
                    "teammates_evaluated": int(len(teammate_exposure_cohort_ats)),
                    "supported_teammates": int(len(supported_teammate_estimates)),
                    "effects_are_additive": False,
                    "reason": (
                        None if supported_teammate_estimates
                        else provisional_teammate_panel_error
                        if provisional_current_season_requested and provisional_teammate_panel_error
                        else discovery.get("reason")
                        if not discovery.get("teammate_global_ids")
                        else "all_named_teammate_cohorts_failed_support_or_identification_gates"
                    ),
                }
                if provisional_current_season_requested:
                    teammate_exposure_estimate.update({
                        "is_provisional": True,
                        "minimum_current_season_games": 3,
                        "current_season_rows_before_game_gate": provisional_teammate_rows_before_game_gate,
                        "current_season_rows_after_game_gate": provisional_teammate_rows_after_game_gate,
                    })
                    for teammate_estimate in teammate_exposure_cohort_ats:
                        teammate_estimate.update({
                            "is_provisional": True,
                            "minimum_current_season_games": 3,
                            "current_season_rows_before_game_gate": provisional_teammate_rows_before_game_gate,
                            "current_season_rows_after_game_gate": provisional_teammate_rows_after_game_gate,
                        })
        if causal_estimate_requested and provisional_current_season_requested:
            unavailable_roster_reason = "roster_context_requires_completed_outcome_season"
            roster_context_upgrade_estimate["reason"] = unavailable_roster_reason
            roster_context_deterioration_estimate["reason"] = unavailable_roster_reason
            teammate_exit_estimate["reason"] = unavailable_roster_reason
        elif causal_estimate_requested:
            try:
                roster_context_panel = self._build_roster_context_causal_panel(
                    source_league, competition, season
                )
                if not roster_context_panel.empty:
                    transition_seasons = sorted({
                        int(value)
                        for value in pd.to_numeric(
                            roster_context_panel["transition_season"], errors="coerce"
                        ).dropna().tolist()
                    })
                    upgrade_panel = roster_context_panel[
                        pd.to_numeric(
                            roster_context_panel["treatment_upgrade"], errors="coerce"
                        ).isin([0, 1])
                    ].copy()
                    decline_panel = roster_context_panel[
                        pd.to_numeric(
                            roster_context_panel["treatment_decline"], errors="coerce"
                        ).isin([0, 1])
                    ].copy()
                    upgrade_panel["treatment"] = pd.to_numeric(
                        upgrade_panel["treatment_upgrade"], errors="coerce"
                    ).astype(int)
                    decline_panel["treatment"] = pd.to_numeric(
                        decline_panel["treatment_decline"], errors="coerce"
                    ).astype(int)
                else:
                    transition_seasons = []
                    upgrade_panel = pd.DataFrame()
                    decline_panel = pd.DataFrame()

                focus_roster_rows = (
                    roster_context_panel[
                        roster_context_panel["global_id"].astype(str).str.strip().str.casefold()
                        == global_id.casefold()
                    ].copy()
                    if not roster_context_panel.empty else pd.DataFrame()
                )
                focus_roster_row = (
                    focus_roster_rows.iloc[-1].to_dict()
                    if not focus_roster_rows.empty else None
                )
                focus_is_current_transition = (
                    focus_roster_row is not None
                    and int(focus_roster_row.get("roster_outcome_season", 0) or 0) == int(season)
                )
                upgrade_flag = pd.to_numeric(
                    pd.Series([focus_roster_row.get("treatment_upgrade")])
                    if focus_roster_row is not None else pd.Series([np.nan]),
                    errors="coerce",
                ).iloc[0]
                decline_flag = pd.to_numeric(
                    pd.Series([focus_roster_row.get("treatment_decline")])
                    if focus_roster_row is not None else pd.Series([np.nan]),
                    errors="coerce",
                ).iloc[0]
                focus_upgrade = (
                    global_id if focus_is_current_transition
                    and pd.notna(upgrade_flag) and int(upgrade_flag) == 1
                    else None
                )
                focus_decline = (
                    global_id if focus_is_current_transition
                    and pd.notna(decline_flag) and int(decline_flag) == 1
                    else None
                )
                roster_context_upgrade_estimate = estimate_roster_context_upgrade_att(
                    upgrade_panel, focus_global_id=focus_upgrade
                )
                roster_context_deterioration_estimate = estimate_roster_context_decline_att(
                    decline_panel, focus_global_id=focus_decline
                )

                # Teammate exits use their own four-season panel and estimand.
                # Do not reuse the experimental roster-quality panel: it requires
                # five stable focal-team seasons and has a different outcome clock.
                exit_panel = self._build_teammate_exit_causal_panel(
                    source_league, competition, season
                )
                exit_diagnostics = dict(
                    getattr(exit_panel, "attrs", {}).get("diagnostics", {})
                )
                exit_transition_seasons = sorted({
                    int(value)
                    for value in pd.to_numeric(
                        exit_panel.get(
                            "transition_season",
                            pd.Series(dtype=float),
                        ),
                        errors="coerce",
                    ).dropna().tolist()
                }) if not exit_panel.empty else []
                focus_exit_row = (
                    exit_panel[
                        exit_panel["global_id"].astype(str).str.strip().str.casefold()
                        == global_id.casefold()
                    ].tail(1)
                    if not exit_panel.empty else pd.DataFrame()
                )
                focus_is_exit_transition = (
                    not focus_exit_row.empty
                    and int(focus_exit_row.iloc[-1].get("transition_season", 0) or 0) == int(season)
                    and int(pd.to_numeric(
                        pd.Series([focus_exit_row.iloc[-1].get("treatment")]),
                        errors="coerce",
                    ).fillna(0).iloc[0]) == 1
                )
                try:
                    teammate_exit_estimate = estimate_teammate_exit_att(
                        exit_panel,
                        focus_global_id=global_id if focus_is_exit_transition else None,
                    )
                    teammate_exit_estimate["transition_seasons"] = exit_transition_seasons
                    teammate_exit_estimate["panel_diagnostics"] = exit_diagnostics
                    teammate_exit_estimate["mixed_join_exit_transitions_excluded"] = int(
                        exit_diagnostics.get("mixed_join_exit_rows", 0)
                    )
                except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
                    teammate_exit_estimate = {
                        "available": False,
                        "estimand": "average_treatment_effect_on_treated_focal_player_teammate_exit_exposures",
                        "effect_bb_rating_points": None,
                        "confidence_interval_95": None,
                        "identification": "unavailable",
                        "reason": "teammate_exit_estimator_failed:" + str(exc)[:180],
                        "panel_diagnostics": exit_diagnostics,
                    }
                roster_context_upgrade_estimate["transition_seasons"] = transition_seasons
                roster_context_deterioration_estimate["transition_seasons"] = transition_seasons

                if focus_roster_row is not None:
                    roster_status = (
                        "material_upgrade" if pd.notna(upgrade_flag) and int(upgrade_flag) == 1
                        else "material_deterioration" if pd.notna(decline_flag) and int(decline_flag) == 1
                        else "stable_control" if (
                            pd.notna(upgrade_flag) and int(upgrade_flag) == 0
                            and pd.notna(decline_flag) and int(decline_flag) == 0
                        )
                        else "mixed_change_excluded"
                    )
                    focal_player_roster_context = {
                        "status": "observed_roster_context",
                        "roster_change_classification": roster_status,
                        "baseline_season": int(focus_roster_row["roster_baseline_season"]),
                        "roster_exposure_season": int(focus_roster_row["roster_exposure_season"]),
                        "outcome_season": int(focus_roster_row["roster_outcome_season"]),
                        "roster_quality_pre_bb_rating": round(
                            float(focus_roster_row["roster_quality_pre"]), 2
                        ),
                        "roster_quality_change_bb_rating_points": round(
                            float(focus_roster_row["roster_quality_delta"]), 2
                        ),
                        "role_complementarity_pre": round(
                            float(focus_roster_row["roster_complementarity_pre"]), 3
                        ),
                        "role_complementarity_change": round(
                            float(focus_roster_row["roster_complementarity_delta"]), 3
                        ),
                        "roster_turnover_share": round(
                            float(focus_roster_row["roster_turnover_share"]), 3
                        ),
                        "new_teammates": int(focus_roster_row["roster_new_teammates"]),
                        "departed_teammates": int(focus_roster_row["roster_departed_teammates"]),
                        "interpretation": (
                            "Descrizione della qualità pregressa dei compagni e della copertura "
                            "dei ruoli; l'effetto sul BB-Rating è stimato separatamente a livello "
                            "di coorte per deterioramenti e miglioramenti."
                        ),
                    }
            except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
                error_reason = "roster_context_model_failed:" + str(exc)[:180]
                roster_context_upgrade_estimate["reason"] = error_reason
                roster_context_deterioration_estimate["reason"] = error_reason


        latest = history.iloc[-1]
        previous = history.iloc[-2] if len(history) >= 2 else None
        observed_change_decomposition = {
            "status": "available_descriptive" if previous is not None else "insufficient_history",
            "method": "adjacent_observed_season_change_decomposition",
            "is_causal": False,
            "bb_rating_change_points": (
                int(latest["bb_rating"]) - int(previous["bb_rating"])
                if previous is not None else None
            ),
            "team_context_score_change": (
                round(float(latest["team_context_score"]) - float(previous["team_context_score"]), 4)
                if previous is not None else None
            ),
            "minutes_per_game_change": (
                round(float(latest["minutes_per_game"]) - float(previous["minutes_per_game"]), 2)
                if previous is not None
                and math.isfinite(_finite(latest.get("minutes_per_game"), np.nan))
                and math.isfinite(_finite(previous.get("minutes_per_game"), np.nan))
                else None
            ),
            "usage_change_percentage_points": (
                round((float(latest["usg_pct"]) - float(previous["usg_pct"])) * 100.0, 2)
                if previous is not None
                and math.isfinite(_finite(latest.get("usg_pct"), np.nan))
                and math.isfinite(_finite(previous.get("usg_pct"), np.nan))
                else None
            ),
            "team_changed": bool(latest["team_key"] != previous["team_key"]) if previous is not None else None,
            "role_changed": bool(str(latest["role"]) != str(previous["role"])) if previous is not None else None,
            "from_season": int(previous["season"]) if previous is not None else None,
            "to_season": int(latest["season"]) if previous is not None else None,
            "interpretation": (
                "Descrive fattori osservati che cambiano insieme al BB-Rating; non assegna quote causali né percentuali di responsabilità."
            ),
        }
        player_specific_team_attribution = {
            "status": "inconclusive",
            "exposure": player_attribution_exposure,
            "observed_bb_rating_change_points": (
                observed_change_decomposition["bb_rating_change_points"]
            ),
            "team_context_score_change": observed_change_decomposition["team_context_score_change"],
            "team_context_change_before_outcome": (
                round(player_context_change_before_outcome, 4)
                if player_context_change_before_outcome is not None else None
            ),
            "interpretation": (
                "Non è ancora possibile separare in modo difendibile il contributo della squadra "
                "dal cambiamento individuale con il supporto disponibile."
            ),
            "reason": player_attribution_estimate.get("reason", "counterfactual_not_available"),
        }
        if causal_estimate_requested:
            supported_teammate_estimates = [
                item for item in teammate_exposure_cohort_ats if item.get("available") is True
            ]
            player_specific_team_attribution["teammate_exposure_evidence"] = {
                "status": (
                    "cohort_evidence_available" if supported_teammate_estimates
                    else "insufficient_evidence"
                ),
                "teammate_estimates": [
                    {
                        "teammate_global_id": item.get("teammate_global_id"),
                        "available": bool(item.get("available")),
                        "effect_bb_rating_points": item.get("effect_bb_rating_points"),
                        "confidence_interval_95": item.get("confidence_interval_95"),
                        "focus_player_counterfactual": item.get("focus_player_counterfactual"),
                        "reason": item.get("reason"),
                        "is_new_teammate_for_focus_transition": bool(
                            item.get("focus_player_new_teammate_exposure")
                        ),
                    }
                    for item in teammate_exposure_cohort_ats
                ],
                "effects_are_individual_causal_effects": False,
                "effects_must_not_be_summed": True,
                "interpretation": (
                    "Le stime sono ATT osservazionali di coorte per ciascun compagno; non dimostrano "
                    "l'effetto individuale sul giocatore e non vanno sommate tra compagni o al cambio squadra."
                ),
                "reason": teammate_exposure_estimate.get("reason"),
            }
        if provisional_current_season_requested:
            player_specific_team_attribution["is_provisional"] = True
            player_specific_team_attribution["minimum_current_season_games"] = 3
            player_specific_team_attribution["current_season_cohort_rows_before_game_gate"] = (
                current_cohort_candidate_rows
            )
            player_specific_team_attribution["current_season_cohort_rows_after_game_gate"] = (
                current_cohort_eligible_rows
            )
            player_specific_team_attribution["focus_player_in_current_season_cohort"] = (
                current_focus_in_cohort
            )
            player_specific_team_attribution["focus_player_current_season_games"] = (
                round(current_focus_games_played, 1)
                if current_focus_games_played is not None
                and math.isfinite(_finite(current_focus_games_played, np.nan))
                else None
            )
            if requested_player_transition is not None:
                player_specific_team_attribution["requested_transition"] = requested_player_transition
                player_specific_team_attribution["exposure"] = player_attribution_exposure
                player_specific_team_attribution["observed_bb_rating_change_points"] = (
                    requested_player_transition["bb_rating_change_points"]
                )
            if requested_player_transition is None:
                player_specific_team_attribution.update({
                    "status": "inconclusive",
                    "exposure": "undetermined",
                    "reason": "requested_current_season_transition_not_available",
                    "interpretation": (
                        f"Non è disponibile una transizione canonica consecutiva {season - 1}->{season} "
                        "con BB-Rating e contesto squadra abbinati; non viene sostituita con una transizione più vecchia."
                    ),
                })
            elif not current_focus_in_cohort:
                if (
                    current_focus_games_played is not None
                    and math.isfinite(_finite(current_focus_games_played, np.nan))
                    and current_focus_games_played < 3
                ):
                    current_focus_reason = "fewer_than_3_current_season_games"
                    current_focus_interpretation = (
                        "Il confronto corrente è provvisorio, ma il giocatore ha meno di tre partite "
                        "nella stagione corrente; non viene stimato un controfattuale individuale."
                    )
                else:
                    current_focus_reason = "focus_player_missing_from_current_season_causal_cohort"
                    current_focus_interpretation = (
                        "La variazione corrente è osservabile, ma il giocatore non è entrato nella coorte "
                        "causale corrente con dati e storia pre-trattamento sufficienti. Non viene usata "
                        "una transizione storica diversa come sostituto."
                    )
                player_specific_team_attribution.update({
                    "status": "inconclusive",
                    "reason": current_focus_reason,
                    "interpretation": current_focus_interpretation,
                })

        focus_counterfactual = player_attribution_estimate.get("focus_player_counterfactual")
        if player_attribution_exposure == "team_context_decline":
            no_effect_reason = team_context_decline_estimate.get("reason")
            player_specific_team_attribution["team_context_decline_thresholds"] = {
                "treated": "calo del contesto relativo >= 0,10",
                "control": "calo non superiore a 0,05",
            }
            if no_effect_reason == "no_material_team_context_decline_measured":
                player_specific_team_attribution.update({
                    "status": "no_material_team_context_decline_measured",
                    "interpretation": (
                        "Non si osserva un deterioramento rilevante dell'indice di contesto della squadra. "
                        "Questo rende meno plausibile che un calo della qualità complessiva misurata spieghi "
                        "il peggioramento, ma non esclude effetti di compagni, ruolo, allenatore o altri fattori."
                    ),
                })
            elif no_effect_reason == "team_context_change_in_gray_zone":
                player_specific_team_attribution.update({
                    "status": "inconclusive",
                    "interpretation": (
                        "La variazione del contesto è nella fascia intermedia prestabilita e non viene "
                        "forzata né nel gruppo trattato né nel controllo."
                    ),
                })
            elif no_effect_reason == "team_context_history_unavailable":
                player_specific_team_attribution.update({
                    "status": "inconclusive",
                    "interpretation": (
                        "Mancano dati comparabili per stabilire se il contesto della squadra sia peggiorato."
                    ),
                })
        if player_attribution_estimate.get("available") and isinstance(focus_counterfactual, dict):
            if focus_counterfactual.get("status") == "modelled_counterfactual":
                excess = float(
                    focus_counterfactual.get(
                        "observed_minus_counterfactual_points",
                        focus_counterfactual.get("observed_minus_no_switch_counterfactual_points", 0.0),
                    )
                )
                ci = player_attribution_estimate.get("confidence_interval_95") or [None, None]
                individual_ci = focus_counterfactual.get(
                    "observed_minus_counterfactual_interval_95",
                    focus_counterfactual.get("observed_minus_no_switch_counterfactual_interval_95"),
                ) or [None, None]
                cohort_ci_excludes_zero = (
                    len(ci) == 2 and ci[0] is not None and ci[1] is not None
                    and (float(ci[1]) < 0.0 or float(ci[0]) > 0.0)
                )
                individual_ci_excludes_negative = (
                    len(individual_ci) == 2 and individual_ci[0] is not None
                    and individual_ci[1] is not None and float(individual_ci[1]) < 0.0
                )
                individual_ci_excludes_positive = (
                    len(individual_ci) == 2 and individual_ci[0] is not None
                    and individual_ci[1] is not None and float(individual_ci[0]) > 0.0
                )
                exposure_label = (
                    "deterioramento misurato del contesto nella stessa squadra"
                    if player_attribution_exposure == "team_context_decline"
                    else "cambio di squadra"
                )
                if individual_ci_excludes_negative and cohort_ci_excludes_zero and float(ci[1]) < 0:
                    assessment = "team_contribution_supported_by_model"
                    interpretation = (
                        f"La variazione osservata è peggiore della previsione senza {exposure_label}; "
                        "anche l'effetto medio stimato nei giocatori comparabili è negativo. "
                        "L'esposizione può aver contribuito al calo, ma l'effetto individuale non è dimostrato."
                    )
                elif individual_ci_excludes_negative:
                    assessment = "possible_team_contribution_not_confirmed"
                    interpretation = (
                        f"Per questo giocatore la variazione è peggiore della previsione senza {exposure_label}, "
                        "ma l'effetto medio della coorte non è abbastanza conclusivo per una conferma."
                    )
                elif individual_ci_excludes_positive:
                    assessment = "no_additional_decline_detected_vs_counterfactual"
                    interpretation = (
                        f"Il calo non risulta peggiore della previsione senza {exposure_label}. "
                        "Questo non prova che la squadra non abbia avuto alcun effetto."
                    )
                else:
                    assessment = "individual_counterfactual_inconclusive"
                    interpretation = (
                        "L'intervallo del controfattuale individuale comprende sia un peggioramento aggiuntivo "
                        "sia l'assenza di un effetto distinguibile."
                    )
                player_specific_team_attribution = {
                    "status": "modelled_counterfactual",
                    "assessment": assessment,
                    "exposure": player_attribution_exposure,
                    "observed_bb_rating_change_points": focus_counterfactual.get(
                        "observed_bb_rating_change_points"
                    ),
                    "counterfactual_baseline_season": focus_counterfactual.get("baseline_season"),
                    "counterfactual_outcome_season": focus_counterfactual.get("transition_season"),
                    "predicted_change_without_exposure_points": focus_counterfactual.get(
                        "predicted_change_without_treatment_points",
                        focus_counterfactual.get("predicted_change_without_team_switch_points"),
                    ),
                    "predicted_change_without_exposure_interval_95": focus_counterfactual.get(
                        "predicted_change_without_treatment_interval_95",
                        focus_counterfactual.get("predicted_change_without_team_switch_interval_95"),
                    ),
                    "estimated_excess_change_associated_with_exposure_points": round(excess, 3),
                    "individual_excess_change_interval_95": individual_ci,
                    "cohort_effect_points": player_attribution_estimate.get("effect_bb_rating_points"),
                    "cohort_effect_interval_95": ci,
                    "cohort_effect_confidence_excludes_zero": cohort_ci_excludes_zero,
                    "interpretation": interpretation,
                    "individual_causal_effect_proven": False,
                    "limitations": [
                        "Il controfattuale individuale è una previsione condizionata al modello, non un esito osservabile.",
                        "L'intervallo individuale è approssimato dal modello di outcome; l'intervallo ATT riguarda la coorte.",
                        "La componente residua comprende fattori individuali e confondenti non misurati; non equivale a colpa individuale.",
                    ],
                }
            else:
                if not (
                    provisional_current_season_requested
                    and not current_focus_in_cohort
                    and requested_player_transition is not None
                ):
                    player_specific_team_attribution["reason"] = focus_counterfactual.get(
                        "reason", focus_counterfactual.get("status", "counterfactual_not_available")
                    )

        player_specific_team_attribution["roster_context_evidence"] = {
            "status": (
                "observed_roster_context"
                if focal_player_roster_context is not None
                else "cohort_evidence_only"
                if roster_context_upgrade_estimate.get("available")
                or roster_context_deterioration_estimate.get("available")
                else "insufficient_evidence"
            ),
            "focal_player": focal_player_roster_context,
            "cohort_atts": {
                "deterioration": {
                    "available": bool(roster_context_deterioration_estimate.get("available")),
                    "effect_bb_rating_points": roster_context_deterioration_estimate.get("effect_bb_rating_points"),
                    "confidence_interval_95": roster_context_deterioration_estimate.get("confidence_interval_95"),
                    "reason": roster_context_deterioration_estimate.get("reason"),
                    "release_status": (
                        roster_context_deterioration_estimate.get("causal_model") or {}
                    ).get("release_status", "partial_not_promoted"),
                    "transition_seasons": roster_context_deterioration_estimate.get("transition_seasons", []),
                },
                "upgrade": {
                    "available": bool(roster_context_upgrade_estimate.get("available")),
                    "effect_bb_rating_points": roster_context_upgrade_estimate.get("effect_bb_rating_points"),
                    "confidence_interval_95": roster_context_upgrade_estimate.get("confidence_interval_95"),
                    "reason": roster_context_upgrade_estimate.get("reason"),
                    "release_status": (
                        roster_context_upgrade_estimate.get("causal_model") or {}
                    ).get("release_status", "partial_not_promoted"),
                    "transition_seasons": roster_context_upgrade_estimate.get("transition_seasons", []),
                },
            },
            "is_additive_to_team_or_named_teammate_effects": False,
            "is_individual_causal_effect": False,
            "interpretation": (
                "Deterioramento e miglioramento del roster sono confronti ATT separati contro roster "
                "stabili, per giocatori rimasti nella stessa squadra. Non vengono sommati tra loro, "
                "al cambio squadra o agli effetti dei singoli compagni, e non dimostrano un effetto "
                "causale individuale."
            ),
        }

        if correlation is None:
            association_label = "insufficient_evidence"
        elif correlation >= 0.35:
            association_label = "positive_association"
        elif correlation <= -0.35:
            association_label = "negative_association"
        else:
            association_label = "weak_or_mixed_association"

        limitations = [
            "L'associazione è calcolata sul BB-Rating canonico 1-100; non misura un effetto causale della squadra.",
            "Il confronto aggiustato è esplorativo e controlla andamento temporale, minuti, utilizzo e ruolo osservato soltanto quando i dati consentono una stima stabile.",
            "Compagni, quintetti, allenatore, infortuni, calendario, cambi di lega e selezione del campione possono ancora confondere l'associazione.",
            "Il confronto tra lineup con e senza il giocatore misura il Net Rating di squadra osservato nei quintetti, non il BB-Rating del giocatore né il suo contributo causale.",
            "Le differenze per compagno sono associazioni del Net Rating di squadra nei possessi condivisi rispetto a quelli senza quel compagno, non stime del valore individuale o di un effetto causale.",
            "Il ramo roster misura un upgrade composito di qualità BB-Rating pregressa dei compagni e copertura dei ruoli; la complementarità di ruolo è un proxy strutturale, non una sinergia di quintetto.",
            "La branca roster è sperimentale e non promossa; richiede validazione temporale, placebo, sensibilità e verifica del confondimento non osservato.",
            "L'effetto causale resta non identificato senza un controfattuale difendibile e un controllo esplicito dei confondenti.",
        ]
        if cohort_switch_estimate.get("available"):
            limitations.append(
                "È disponibile una stima osservazionale media per una coorte di giocatori che cambiano squadra; non è una stima causale specifica per questo giocatore."
            )
        else:
            limitations.append(
                "La stima media di coorte per il cambio squadra non è esposta perché i requisiti di campione, sovrapposizione o bilanciamento non sono soddisfatti: "
                + str(cohort_switch_estimate.get("reason", "evidenza insufficiente"))
                + "."
            )
        if len(switches) < 2:
            limitations.append(
                "Ci sono pochi cambi di squadra osservati per distinguere con affidabilità il contesto dalla variabilità individuale."
            )
        requested_season_included_in_provisional_cohort = bool(
            provisional_current_season_requested and current_cohort_eligible_rows > 0
        )
        causal_completed_cutoff = (
            int(season)
            if requested_season_included_in_provisional_cohort
            else min(int(season), int(pd.Timestamp.utcnow().year) - 1)
        )
        if provisional_current_season_requested:
            if requested_season_included_in_provisional_cohort:
                limitations.append(
                    f"La coorte {int(season)} è provvisoria e contiene solo giocatori con almeno 3 partite "
                    "nella stagione corrente. L'esito parziale è confrontato con il precedente anno e non "
                    "viene mescolato agli esiti delle stagioni complete; overlap, bilanciamento, placebo e "
                    "supporto dei cluster restano obbligatori."
                )
            else:
                limitations.append(
                    f"La stagione {int(season)} è in corso, ma non è disponibile una coorte causale corrente "
                    f"con supporto sufficiente per la soglia minima di 3 partite (righe candidate: "
                    f"{current_cohort_candidate_rows}; righe eleggibili: {current_cohort_eligible_rows}). "
                    "Non viene sostituita con una transizione storica più vecchia."
                )
        elif int(season) > causal_completed_cutoff:
            limitations.append(
                f"La stagione {int(season)} è in corso o non ancora considerata completa e non è inclusa "
                f"nella coorte causale completata, che termina alla stagione {causal_completed_cutoff}."
            )
        if unavailable_bb_rating_seasons:
            limitations.append(
                "BB-Rating canonico non disponibile per alcune stagioni: "
                + ", ".join(str(year) for year in sorted(set(unavailable_bb_rating_seasons)))
                + ". Queste stagioni sono state escluse, senza ripiegare sul rating statistico sorgente."
            )
            diagnostic_reasons = [
                f"{item['season']}: {item.get('bb_rating_reason') or item.get('reason') or item.get('status')}"
                for item in season_diagnostics
                if item.get("bb_rating_status") not in {None, "available"}
            ]
            if diagnostic_reasons:
                limitations.append(
                    "Motivi di esclusione dal BB-Rating canonico: "
                    + "; ".join(diagnostic_reasons[:8])
                    + "."
                )
        missing_team_context = [
            f"{item['season']}: {item.get('reason') or item.get('status')}"
            for item in season_diagnostics
            if item.get("team_context_status") == "unavailable"
        ]
        if missing_team_context:
            limitations.append(
                "Stagioni escluse per contesto squadra non abbinato: "
                + "; ".join(missing_team_context[:8])
                + "."
            )

        observed_bb_rating_change = observed_change_decomposition.get(
            "bb_rating_change_points"
        )
        raw_focal_team_changed = observed_change_decomposition.get("team_changed")
        if isinstance(raw_focal_team_changed, bool):
            focal_team_changed = raw_focal_team_changed
        elif str(raw_focal_team_changed).strip().casefold() in {"true", "1", "yes"}:
            focal_team_changed = True
        elif str(raw_focal_team_changed).strip().casefold() in {"false", "0", "no"}:
            focal_team_changed = False
        else:
            focal_team_changed = None
        raw_pair_complementarity = lineup_context_association.get(
            "pair_complementarity_model"
        )
        if isinstance(raw_pair_complementarity, list):
            pair_rows = [
                dict(item) for item in raw_pair_complementarity
                if isinstance(item, dict)
            ]
        elif isinstance(raw_pair_complementarity, dict):
            pair_rows = [dict(raw_pair_complementarity)]
        else:
            pair_rows = []
        supported_pair_rows = [
            item for item in pair_rows if bool(item.get("available"))
        ]
        pair_complementarity = {
            "available": bool(supported_pair_rows),
            "status": (
                "observational_pair_interactions_available"
                if supported_pair_rows else "insufficient_evidence"
            ),
            "supported_pair_count": len(supported_pair_rows),
            "pairs": pair_rows[:12],
            "reason": (
                None if supported_pair_rows
                else lineup_context_association.get(
                    "reason", "no_pair_lineup_interaction_passed_its_request_time_gates"
                )
            ),
            "is_causal": False,
            "outcome": "team_lineup_net_rating_points_per_100_possessions",
            "aggregate_effect": None,
            "aggregate_effect_reason": (
                "Le coppie hanno esposizioni e supporti differenti: i risultati sono "
                "riportati separatamente e non vengono mediati né sommati."
            ),
        }
        causal_attribution_report = compose_causal_attribution_report(
            observed_change_bb_rating=(
                float(observed_bb_rating_change)
                if observed_bb_rating_change is not None
                else None
            ),
            component_results={
                "individual_trajectory": {
                    "available": observed_bb_rating_change is not None,
                    "effect": None,
                    "observed_change_bb_rating_points": observed_bb_rating_change,
                    "modelled_counterfactual": (
                        player_specific_team_attribution
                        if player_specific_team_attribution.get("status")
                        == "modelled_counterfactual"
                        else None
                    ),
                    "modelled_counterfactuals_by_exposure": {
                        "joint_team_roster_transition": cohort_switch_estimate.get(
                            "focus_player_counterfactual"
                        ),
                        "same_team_context_decline": team_context_decline_estimate.get(
                            "focus_player_counterfactual"
                        ),
                        "new_teammate_arrivals": pooled_teammate_exposure_estimate.get(
                            "focus_player_counterfactual"
                        ),
                        "teammate_exits": teammate_exit_estimate.get(
                            "focus_player_counterfactual"
                        ),
                    },
                    "causal_claim": False,
                    "interpretation": (
                        "Variazione osservata del BB-Rating canonico. Il residuo non viene "
                        "attribuito causalmente al giocatore."
                    ),
                },
                "team_context": {
                    "available": bool(team_context_decline_estimate.get("available")),
                    "effect": (
                        team_context_decline_estimate.get("effect_bb_rating_points")
                        if team_context_decline_estimate.get("available") else None
                    ),
                    "confidence_interval_95": team_context_decline_estimate.get(
                        "confidence_interval_95"
                    ),
                    "cohort_estimate": team_context_decline_estimate,
                    "causal_claim": bool(team_context_decline_estimate.get("available")),
                },
                "roster_exposure": {
                    "available": any(
                        bool(item.get("available"))
                        for item in (
                            pooled_teammate_exposure_estimate,
                            teammate_exit_estimate,
                        )
                    ),
                    "effect": None,
                    "arrivals": pooled_teammate_exposure_estimate,
                    "departures": teammate_exit_estimate,
                    "secondary_roster_quality_analysis": {
                        "status": "observational_supporting_evidence_not_a_promoted_causal_estimand",
                        "causal_claim_allowed": False,
                        "upgrade": roster_context_upgrade_estimate,
                        "deterioration": roster_context_deterioration_estimate,
                    },
                    "named_teammate_secondary_estimates": teammate_exposure_cohort_ats,
                    "effects_are_additive": False,
                },
                "lineup_complementarity": {
                    **pair_complementarity,
                    "effect": None,
                    "causal_claim": False,
                },
                "joint_transition": {
                    "available": bool(
                        focal_team_changed is True
                        and cohort_switch_estimate.get("available")
                    ),
                    "status": (
                        "available"
                        if focal_team_changed is True and cohort_switch_estimate.get("available")
                        else "not_applicable"
                        if focal_team_changed is False
                        else "insufficient_evidence"
                    ),
                    "effect": (
                        cohort_switch_estimate.get("effect_bb_rating_points")
                        if focal_team_changed is True
                        and cohort_switch_estimate.get("available")
                        else None
                    ),
                    "confidence_interval_95": (
                        cohort_switch_estimate.get("confidence_interval_95")
                        if focal_team_changed is True else None
                    ),
                    "cohort_estimate": cohort_switch_estimate,
                    "interpretation": (
                        "ATT del pacchetto complessivo del trasferimento, inclusi i cambiamenti "
                        "concomitanti di roster e contesto. Non è un effetto puro della sola "
                        "squadra e non viene sommato agli altri componenti."
                    ),
                },
            },
        )
        return {
            "result": {
                "player": self._player_name(players[0]),
                "league": self._league_name(source_league),
                "competition": competition,
                "through_season": season,
                "causal_temporal_scope": {
                    "requested_season": int(season),
                    "causal_outcome_season_cutoff": int(causal_completed_cutoff),
                    "requested_season_excluded_from_causal_estimation": bool(
                        int(season) > causal_completed_cutoff
                    ),
                    "requested_season_included_in_provisional_cohort": (
                        requested_season_included_in_provisional_cohort
                    ),
                    "current_season_cohort_rows_before_game_gate": current_cohort_candidate_rows,
                    "current_season_cohort_rows_after_game_gate": current_cohort_eligible_rows,
                    "minimum_current_season_games": 3 if provisional_current_season_requested else None,
                    "interpretation": (
                        "The current calendar season is evaluated in a separate provisional cohort using "
                        "only players with at least three current-season games. It is never mixed with "
                        "completed-season outcomes, and all causal support, overlap, balance and placebo "
                        "gates remain mandatory."
                        if provisional_current_season_requested
                        else "The causal cohort uses completed-season transitions only."
                    ),
                },
                "causal_identification": (
                    "component_level_evidence"
                    if any(
                        causal_attribution_report["components"][name]["result"].get("available")
                        and causal_attribution_report["components"][name]["contract"].get("causal_claim")
                        for name in ("team_context", "roster_exposure", "joint_transition")
                    )
                    else "unavailable"
                ),
                "causal_effect": None,
                "causal_attribution_model": causal_attribution_report,
                "team_switch_cohort_att": cohort_switch_estimate,
                "team_context_decline_cohort_att": team_context_decline_estimate,
                "player_specific_team_attribution": player_specific_team_attribution,
                "teammate_exposure_cohort_att": teammate_exposure_estimate,
                "teammate_pooled_exposure_cohort_att": pooled_teammate_exposure_estimate,
                "teammate_exit_cohort_att": teammate_exit_estimate,
                "teammate_exposure_cohort_ats": teammate_exposure_cohort_ats,
                "roster_context_deterioration_cohort_att": roster_context_deterioration_estimate,
                "roster_context_upgrade_cohort_att": roster_context_upgrade_estimate,
                "focal_player_roster_context": focal_player_roster_context,
                "association": {
                    "label": association_label,
                    "bb_rating_vs_team_context_correlation": round(correlation, 3) if correlation is not None else None,
                    "observations": int(len(history)),
                    "adjusted": adjusted_association,
                },
                "current_context": {
                    "team": str(latest["team"]),
                    "season": int(latest["season"]),
                    "bb_rating": int(latest["bb_rating"]),
                    "team_context_score": round(float(latest["team_context_score"]), 4),
                    "minutes_per_game": (
                        round(float(latest["minutes_per_game"]), 2)
                        if math.isfinite(_finite(latest.get("minutes_per_game"), np.nan)) else None
                    ),
                    "usg_pct": (
                        round(float(latest["usg_pct"]) * 100.0, 2)
                        if math.isfinite(_finite(latest.get("usg_pct"), np.nan)) else None
                    ),
                    "role": str(latest["role"]),
                },
                "team_switches": switches[-8:],
                "observed_change_decomposition": observed_change_decomposition,
                "lineup_context_association": lineup_context_association,
                "observations": int(len(history)),
                "excluded_seasons_without_canonical_bb_rating": sorted(set(unavailable_bb_rating_seasons)),
                "historical_coverage": historical_coverage,
            },
            "evidence": [
                {"type": "within_player_team_seasons", "count": int(len(history))},
                {"type": "observed_team_switches", "count": int(len(switches))},
                {
                    "type": "team_lineup_possessions_with_player",
                    "count": lineup_context_association.get("player_lineup_possessions", 0.0),
                },
                {
                    "type": "team_lineup_possessions_without_player",
                    "count": lineup_context_association.get("other_lineup_possessions", 0.0),
                },
            ],
            "support": {
                "method": "within_player_observational_bb_rating_team_context",
                "samples": int(len(history)),
                "confidence": _confidence(len(history)),
            },
            "limitations": limitations,
        }

    def _player_team(self, spec, players, teams, source_league, target_league):
        """Player-team counterfactual with an optional historical source cutoff."""
        if not players or not teams:
            raise ValueError("player and team are required")
        source_league = source_league or target_league
        target_league = target_league or source_league
        if source_league is None or target_league is None:
            raise ValueError("league context is required")
        parameters = spec.get("parameters", {}) or {}
        player_season = int(parameters.get("player_season", spec["season"]))
        team_context_season = int(parameters.get("team_context_season", player_season))
        target_season = int(parameters.get("target_season", player_season + 1))
        if not player_season <= team_context_season < target_season:
            raise ValueError(
                "Require player_season <= team_context_season < target_season "
                "to keep source profile and team context temporally valid."
            )
        target_competition = normalize_competition(spec.get("target_competition") or spec["competition"])
        source_competition = normalize_competition(spec["competition"])

        if source_league != target_league:
            return self._league_transfer(
                {**spec, "season": player_season,
                 "parameters": {
                     **parameters,
                     "player_season": player_season,
                     "team_context_season": team_context_season,
                     "target_season": target_season,
                 }},
                players, teams, source_league, target_league
            )

        # Player performance stays capped at the requested profile season, while
        # target-team context can use later information only if it was available
        # before the requested target season.
        snapshot = build_historical_snapshot(self.data, team_context_season)
        player_rows = self._player_rows(players[0], source_league, source_competition, player_season)
        if player_rows.empty:
            raise ValueError("Player has no source-season history for the requested cutoff")
        team_rows = self._team_rows(teams[0], target_league, target_competition, team_context_season)
        if team_rows.empty:
            raise ValueError("Target team has no historical context available before the target season")

        scoped = dict(snapshot)
        effective_player_rows = player_rows.copy()
        applied_player_context: dict[str, Any] = {}
        player_overrides = spec.get("player_overrides", {})
        if isinstance(player_overrides, dict) and not effective_player_rows.empty:
            # Apply only explicit scenario assumptions to the latest source-season
            # row. Historical observations remain untouched and source/target
            # seasons remain separate.
            override_index = effective_player_rows.index[-1]
            for key, value in player_overrides.items():
                if key == "role":
                    effective_player_rows.at[override_index, "ruolo_combinato"] = str(value)
                    applied_player_context[key] = str(value)
                elif key in {"minutes_per_game", "usg_pct"}:
                    try:
                        numeric = float(value)
                    except (TypeError, ValueError):
                        continue
                    if key == "minutes_per_game":
                        numeric = float(np.clip(numeric, 0.0, 48.0))
                    else:
                        numeric = float(np.clip(numeric, 0.0, 100.0 if numeric > 1.5 else 1.0))
                    effective_player_rows.at[override_index, key] = numeric
                    applied_player_context[key] = numeric
        scoped["player_stats"] = effective_player_rows
        scoped["team_season_stats"] = team_rows.copy()
        scoped["_as_of_season"] = team_context_season
        scoped["_prediction_league_id"] = _to_int(target_league)
        scoped["_prediction_competition"] = target_competition
        scoped["_prediction_team_id"] = _to_int(teams[0])
        scoped["_competition_support"] = {
            "mode": "historical_counterfactual",
            "competition": target_competition,
            "source_season": player_season,
            "team_context_season": team_context_season,
            "target_season": target_season,
            "source_player_seasons": int(len(player_rows)),
        }

        player_dict = dict(scoped.get("player_dict", {}))
        player_meta = dict(player_dict.get(_to_int(players[0]), {}))
        birth_date = player_meta.get("birth_date", player_meta.get("date_of_birth"))
        try:
            age = target_season - int(str(birth_date)[:4])
        except (TypeError, ValueError):
            try:
                age = int(player_meta.get("age")) + (target_season - player_season)
            except (TypeError, ValueError):
                age = int(player_meta.get("age", 25))
        player_meta["age"] = int(age)
        player_meta["current_team_id"] = _to_int(teams[0])
        player_meta["current_league_id"] = _to_int(target_league)
        player_dict[_to_int(players[0])] = player_meta
        scoped["player_dict"] = player_dict

        team_dict = dict(scoped.get("team_dict", {}))
        target_team_meta = dict(team_dict.get(_to_int(teams[0]), self.data.get("team_dict", {}).get(_to_int(teams[0]), {})))
        target_team_meta["league_id"] = _to_int(target_league)
        team_dict[_to_int(teams[0])] = target_team_meta
        scoped["team_dict"] = team_dict

        result = StrictWhatIfEngine(self.ensemble, scoped).predict_in_team(
            players[0], teams[0], target_season, competition=target_competition
        )
        player_latest = self._latest(player_rows)
        observed_rating = _finite(player_latest.get("rating"), result.base_rating)
        rating_delta = float(result.predicted_rating) - observed_rating
        team_latest = self._latest(team_rows)

        current_team_id = _to_int(player_latest.get("team_id"))
        current_team_rows = self._team_rows(current_team_id, source_league, source_competition, player_season) if current_team_id is not None else pd.DataFrame()
        current_team = self._latest(current_team_rows) if not current_team_rows.empty else None
        environment_delta = {}
        for metric in _TEAM_METRICS:
            target_value = _finite(team_latest.get(metric), math.nan)
            current_value = _finite(current_team.get(metric), math.nan) if current_team is not None else math.nan
            if math.isfinite(target_value) and math.isfinite(current_value):
                environment_delta[metric] = round(target_value - current_value, 4)

        drivers = dict(getattr(result, "shap_values", {}) or {})
        ranked_drivers = [{"feature": key, "impact": round(float(value), 4)} for key, value in sorted(drivers.items(), key=lambda item: abs(_finite(item[1])), reverse=True) if math.isfinite(_finite(value))][:8]
        compatibility = float(result.compatibility_factor)
        fit_label = "strong_fit" if compatibility >= 1.0 else "good_fit" if compatibility >= 0.9 else "mixed_fit" if compatibility >= 0.8 else "weak_fit"
        outcome_label = "meaningful_positive_change" if rating_delta >= 0.5 else "meaningful_negative_change" if rating_delta <= -0.5 else "limited_change"

        what_if = {
            "baseline": {"profile_season": player_season, "current_team": self._team_name(current_team_id) if current_team_id is not None else None, "current_rating": round(observed_rating, 3), "current_minutes_per_game": round(_finite(player_latest.get("minutes_per_game")), 3), "current_usage_pct": round(_ratio(player_latest.get("usg_pct")), 4), "competition_tier": competition_tier(self._league_key(source_league)), "competition_tier_label": competition_tier_label(self._league_key(source_league))},
            "target": {"team": self._team_name(teams[0]), "scenario_season": target_season, "context_as_of_season": team_context_season, "competition_tier": competition_tier(self._league_key(target_league)), "competition_tier_label": competition_tier_label(self._league_key(target_league))},
            "assumptions": {"applied_player_context": applied_player_context, "minutes_and_role_are_user_supplied_scenario_inputs": bool(applied_player_context)},
            "changes": {"predicted_rating_delta": round(rating_delta, 3), "team_environment_delta": environment_delta, "compatibility": round(compatibility, 4), "compatibility_label": fit_label, "league_factor": round(float(result.league_factor), 4), "context_adjustment": round(float(result.context_adjustment), 4)},
            "outcome": {"label": outcome_label, "predicted_rating": round(float(result.predicted_rating), 3), "confidence_low": round(float(result.confidence_low), 3), "confidence_high": round(float(result.confidence_high), 3)},
            "drivers": ranked_drivers,
            "interpretation": f"Scenario costruito dal profilo osservato del giocatore fino al {player_season}, con contesto della squadra aggiornato fino al {team_context_season}, e proiettato alla stagione {target_season}. Nessun dato osservato della stagione target entra nella stima."
        }
        return {
            "result": {"player": self._player_name(players[0]), "team": self._team_name(teams[0]), "league": self._league_name(target_league), "competition": result.competition, "competition_tier": competition_tier(self._league_key(target_league)), "competition_tier_label": competition_tier_label(self._league_key(target_league)), "source_season": player_season, "team_context_season": team_context_season, "target_season": target_season, "predicted_rating": result.predicted_rating, "confidence_low": result.confidence_low, "confidence_high": result.confidence_high, "base_rating": result.base_rating, "compatibility": result.compatibility_factor, "league_factor": result.league_factor, "context_adjustment": result.context_adjustment, "drivers": result.shap_values, "applied_player_context": applied_player_context, "what_if": what_if},
            "evidence": [{"type": "historical_counterfactual", "player_profile_through": player_season, "scenario_season": target_season}, {"type": "target_team_context", "team": self._team_name(teams[0]), "context_through": team_context_season}],
            "support": {"method": "strict_supervised_historical_counterfactual", **dict(scoped.get("_competition_support", {}))},
            "limitations": ["Il contesto della squadra target è valutato con le informazioni disponibili al cutoff del profilo, non con i risultati reali della stagione target.", "Minutaggio, usage e ruolo modificati sono ipotesi esplicite dello scenario, non dati osservati né promesse di rotazione.", "Infortuni, disponibilità futura e condizioni contrattuali non vengono inferiti: devono essere forniti come assunzioni separate e non sono inclusi automaticamente nella stima."]
        }

    def _transfer_samples(
        self,
        source_league_id: int,
        target_league_id: int,
        source_competition: str,
        target_competition: str,
        through_season: int,
    ) -> list[float]:
        """Return observed same-player source-to-next-season target rating deltas.

        through_season is the last allowed source season; the target row may
        therefore be one season later. Rows are filtered by league and phase
        before matching, and never matched across competitions by accident.
        """
        frame = self.data.get("player_stats", pd.DataFrame())
        required = {"player_id", "league_id", "season", "competition", "rating"}
        if not isinstance(frame, pd.DataFrame) or frame.empty or not required.issubset(frame.columns):
            return []

        rows = frame.copy()
        rows["_year"] = rows["season"].map(_year)
        rows["_league_id"] = rows["league_id"].map(_to_int)
        rows["_rating"] = pd.to_numeric(rows["rating"], errors="coerce")
        rows["_player_key"] = rows["player_id"].map(
            lambda value: f"player:{_to_int(value)}" if _to_int(value) is not None else ""
        )
        # Prefer canonical identity when populated: internal IDs can differ
        # between a domestic league and continental competition.
        if "global_id" in rows.columns:
            canonical = rows["global_id"].fillna("").astype(str).str.strip()
            valid_canonical = canonical.ne("") & ~canonical.str.lower().isin({"nan", "none", "null"})
            rows.loc[valid_canonical, "_player_key"] = "global:" + canonical[valid_canonical]
        players = self.data.get("players", pd.DataFrame())
        if isinstance(players, pd.DataFrame) and {"id", "global_id"}.issubset(players.columns):
            identity_map = {}
            for record in players[["id", "global_id"]].to_dict("records"):
                pid = _to_int(record.get("id"))
                gid = str(record.get("global_id") or "").strip()
                if pid is not None and gid and gid.lower() not in {"nan", "none", "null"}:
                    identity_map[pid] = "global:" + gid
            mapped = rows["player_id"].map(_to_int).map(identity_map)
            rows.loc[mapped.notna(), "_player_key"] = mapped[mapped.notna()]

        allowed_leagues = {_to_int(source_league_id), _to_int(target_league_id)}
        rows = rows[
            rows["_year"].notna()
            & (rows["_year"] <= int(through_season) + 1)
            & rows["_rating"].notna()
            & rows["_player_key"].ne("")
            & rows["_league_id"].isin(allowed_leagues)
        ].copy()
        rows["_competition"] = rows["competition"].map(normalize_competition)
        source = rows[
            (rows["_league_id"] == _to_int(source_league_id))
            & (rows["_competition"] == normalize_competition(source_competition))
            & (rows["_year"] <= int(through_season))
        ]
        target = rows[
            (rows["_league_id"] == _to_int(target_league_id))
            & (rows["_competition"] == normalize_competition(target_competition))
        ]
        if source.empty or target.empty:
            return []

        target_lookup = {}
        target = target.sort_values(["_player_key", "_year"])
        for record in target.to_dict("records"):
            target_lookup[(record["_player_key"], int(record["_year"]))] = float(record["_rating"])

        samples = []
        for record in source.sort_values(["_player_key", "_year"]).to_dict("records"):
            source_year = int(record["_year"])
            target_rating = target_lookup.get((record["_player_key"], source_year + 1))
            if target_rating is None:
                continue
            delta = float(target_rating) - float(record["_rating"])
            if math.isfinite(delta):
                samples.append(delta)
        return samples

    def _league_quality_fallback(self, source_league_id: int, target_league_id: int) -> float:
        """Conservative native-rating prior for a league transition.

        Lower competition-tier numbers represent stronger leagues. If either
        tier is unknown, return a neutral prior rather than guess league quality.
        """
        source_tier = competition_tier(self._league_key(source_league_id))
        target_tier = competition_tier(self._league_key(target_league_id))
        try:
            source_rank = int(float(source_tier))
            target_rank = int(float(target_tier))
        except (TypeError, ValueError):
            return 0.0
        return float(np.clip((target_rank - source_rank) * 0.35, -1.5, 1.5))

    @staticmethod
    def _normalise_player_overrides(value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            return {}
        applied: dict[str, Any] = {}
        role = str(value.get("role", "") or "").strip()
        if role:
            applied["role"] = role[:80]
        try:
            if value.get("minutes_per_game") is not None:
                applied["minutes_per_game"] = float(np.clip(float(value["minutes_per_game"]), 0.0, 48.0))
        except (TypeError, ValueError):
            pass
        try:
            if value.get("usg_pct") is not None:
                raw_usage = float(value["usg_pct"])
                applied["usg_pct"] = float(np.clip(raw_usage, 0.0, 100.0 if raw_usage > 1.5 else 1.0))
        except (TypeError, ValueError):
            pass
        return applied

    def _league_transfer(self, spec, players, teams, source_league, target_league):
        if not players:
            raise ValueError("player is required")
        if source_league is None or target_league is None:
            raise ValueError("source_league and target_league are required")
        parameters = spec.get("parameters", {}) or {}
        player_season = int(parameters.get("player_season", spec["season"]))
        team_context_season = int(parameters.get("team_context_season", player_season))
        target_season = int(parameters.get("target_season", player_season + 1))
        if not player_season <= team_context_season < target_season:
            raise ValueError(
                "Require player_season <= team_context_season < target_season "
                "to keep source profile and team context temporally valid."
            )
        source_comp = normalize_competition(spec["competition"])
        target_comp = normalize_competition(spec.get("target_competition") or source_comp)
        source_rows = self._player_rows(players[0], source_league, source_comp, player_season)
        source = self._latest(source_rows)
        source_rating = _finite(source.get("rating"), 6.5)
        samples = self._transfer_samples(source_league, target_league, source_comp, target_comp, player_season)
        fallback_delta = self._league_quality_fallback(source_league, target_league)
        if samples:
            empirical = float(np.median(np.asarray(samples, dtype=float)))
            weight = len(samples) / (len(samples) + 8.0)
            transfer_delta = empirical * weight + fallback_delta * (1.0 - weight)
            method = "empirical_cross_league_transition"
        else:
            empirical = None
            transfer_delta = fallback_delta
            method = "league_quality_fallback"
        player_overrides = self._normalise_player_overrides(spec.get("player_overrides", {}))
        context_score, context = (0.65, {"available": False, "status": "target_team_not_provided"})
        if teams:
            context_score, context = self._target_context_score(
                players[0], teams[0], target_league, target_comp, team_context_season,
                source_league=source_league, player_overrides=player_overrides,
            )
        # Do not apply a fabricated numeric fit correction without a validated
        # roster-aware model. Historical transition deltas remain separate.
        fit_delta = float(np.clip((context_score - 0.65) * 0.70, -0.30, 0.25)) if teams and context.get("available") else 0.0
        projected = float(np.clip(source_rating + transfer_delta + fit_delta, 0.0, 10.0))
        residual_scale = float(np.std(samples, ddof=1)) if len(samples) >= 2 else 0.75
        half_width = max(0.45, residual_scale * (1.35 if len(samples) < 10 else 1.0))
        limitations = []
        if len(samples) < 5:
            limitations.append("Cross-league support is sparse; the estimate relies materially on league-quality priors.")
        limitations.append(
            f"Il contesto della squadra target è limitato alle informazioni disponibili fino al {team_context_season}; "
            f"i dati reali del {target_season} non entrano nella previsione."
        )
        limitations.append(
            "La stima di transizione tra leghe non è calibrata per quantificare effetti condizionali di ruolo, minuti o usage; "
            "le assunzioni esplicite sono conservate, ma non si attribuisce loro un effetto numerico non validato."
        )
        limitations.append(
            "Il fit rispetto al roster target è non disponibile finché non esiste una validazione specifica della complementarità e della rotazione; "
            "gli aggregati di squadra non vengono presentati come Team Fit completo."
        )
        what_if = {
            "assumptions": {
                "user_supplied_player_context": player_overrides,
                "quantification_status": "not_calibrated_for_cross_league_role_minutes_usage_effects",
            },
            "baseline": {
                "profile_season": player_season,
                "current_rating": round(source_rating, 3),
                "competition_tier": competition_tier(self._league_key(source_league)),
                "competition_tier_label": competition_tier_label(self._league_key(source_league)),
            },
            "target": {
                "team": self._team_name(teams[0]) if teams else None,
                "scenario_season": target_season,
                "context_as_of_season": team_context_season,
                "competition_tier": competition_tier(self._league_key(target_league)),
                "competition_tier_label": competition_tier_label(self._league_key(target_league)),
            },
            "changes": {
                "predicted_rating_delta": round(projected - source_rating, 3),
                "league_transfer_delta": round(transfer_delta, 3),
                "league_prior_delta": round(fallback_delta, 3),
                "team_fit_delta": round(fit_delta, 3),
                "target_context": context,
            },
            "outcome": {
                "predicted_rating": round(projected, 3),
                "confidence_low": round(max(0.0, projected - half_width), 3),
                "confidence_high": round(min(10.0, projected + half_width), 3),
            },
            "interpretation": (
                f"Scenario costruito dal profilo di {player_season} e proiettato al {target_season}, "
                "senza usare i dati osservati della stagione target."
            ),
        }
        return {
            "result": {
                "player": self._player_name(players[0]),
                "source_league": self._league_name(source_league),
                "target_league": self._league_name(target_league),
                "source_competition": source_comp,
                "target_competition": target_comp,
                "source_competition_tier": competition_tier(self._league_key(source_league)),
                "source_competition_tier_label": competition_tier_label(self._league_key(source_league)),
                "target_competition_tier": competition_tier(self._league_key(target_league)),
                "target_competition_tier_label": competition_tier_label(self._league_key(target_league)),
                "source_season": int(source["_year"]),
                "team_context_season": team_context_season,
                "target_season": target_season,
                "source_rating": round(source_rating, 3),
                "projected_rating": round(projected, 3),
                "confidence_low": round(max(0.0, projected - half_width), 3),
                "confidence_high": round(min(10.0, projected + half_width), 3),
                "empirical_transfer_delta": round(empirical, 3) if empirical is not None else None,
                "league_prior_delta": round(fallback_delta, 3),
                "team_fit_delta": round(fit_delta, 3),
                "team": self._team_name(teams[0]) if teams else None,
                "context": context,
                "what_if": what_if,
            },
            "evidence": [
                {"type": "historical_cross_league_transitions", "count": len(samples), "source_season": player_season, "target_season": target_season},
                {"type": "target_team_context", "context_through": team_context_season, "team": self._team_name(teams[0]) if teams else None}
            ],
            "support": {"method": method, "samples": len(samples), "confidence": _confidence(len(samples))},
            "limitations": limitations,
        }

    def _playoff_role(self, spec, players, teams, source_league, target_league):
        del target_league
        if not players:
            raise ValueError("player is required")
        season = int(spec["season"])
        po = self._player_rows(players[0], source_league, "PO", season)
        rs = self._player_rows(players[0], source_league, "RS", season)
        po_latest = self._latest(po)
        rs_latest = rs.iloc[-1] if not rs.empty else None
        rating_delta = _finite(po_latest.get("rating")) - (_finite(rs_latest.get("rating")) if rs_latest is not None else _finite(po_latest.get("rating")))
        ts_delta = _ratio(po_latest.get("ts_pct")) - (_ratio(rs_latest.get("ts_pct")) if rs_latest is not None else _ratio(po_latest.get("ts_pct")))
        usage = _ratio(po_latest.get("usg_pct"), 0.18)
        resilience = float(np.clip(0.50 + rating_delta * 0.16 + ts_delta * 1.4, 0.0, 1.0))
        role_label = str(po_latest.get("ruolo_combinato", "") or "")
        if teams:
            team_po = self._player_team(
                {**spec, "competition": "PO", "target_competition": "PO"},
                players,
                teams,
                source_league,
                source_league,
            )
            projected = team_po["result"].get("predicted_rating")
        else:
            projected = None
        if usage >= 0.27 and resilience >= 0.58:
            role_signal = "PRIMARY_OPTION"
        elif usage >= 0.22 and resilience >= 0.48:
            role_signal = "SECONDARY_OPTION"
        elif usage >= 0.16:
            role_signal = "ROTATION_ROLE"
        else:
            role_signal = "LOW_USAGE_ROLE"
        games = int(pd.to_numeric(po.get("games_played", 0), errors="coerce").fillna(0).sum())
        return {
            "result": {
                "player": self._player_name(players[0]),
                "competition": "PO",
                "historical_role": role_label or None,
                "role_signal": role_signal,
                "resilience_score": round(resilience, 3),
                "playoff_rating": round(_finite(po_latest.get("rating")), 3),
                "rs_to_po_rating_delta": round(rating_delta, 3),
                "rs_to_po_ts_delta": round(ts_delta, 4),
                "playoff_usage": round(usage, 4),
                "projected_team_rating": projected,
                "team": self._team_name(teams[0]) if teams else None,
            },
            "evidence": [{"type": "playoff_games", "count": games}, {"type": "playoff_seasons", "count": len(po)}],
            "support": {"method": "observed_playoff_resilience_plus_role_rules", "samples": games, "confidence": _confidence(games)},
            "limitations": ["Role signal is an evidence-based classification, not a calibrated probability."] if games < 25 else [],
        }

    def _player_vector(self, player_id: int, league_id: int | None, competition: str, season: int) -> tuple[np.ndarray, dict[str, Any]]:
        row = self._latest(self._player_rows(player_id, league_id, competition, season))
        vector = np.asarray([
            _ratio(row.get("usg_pct"), 0.18),
            _ratio(row.get("ts_pct"), 0.52),
            _finite(row.get("assists"), 3.0) / 10.0,
            _ratio(row.get("three_point_pct"), 0.33),
            _finite(row.get("dbpm"), 0.0) / 6.0,
            _finite(row.get("bpm"), 0.0) / 10.0,
        ], dtype=float)
        return vector, row.to_dict()

    def _pair_score(self, first_id: int, second_id: int, league_id: int | None, competition: str, season: int) -> dict[str, Any]:
        a, ar = self._player_vector(first_id, league_id, competition, season)
        b, br = self._player_vector(second_id, league_id, competition, season)
        usage_overlap = max(0.0, a[0] + b[0] - 0.50)
        spacing = float(np.clip((a[3] + b[3]) / 0.80, 0.0, 1.0))
        creation = float(np.clip((a[2] + b[2]) / 1.2, 0.0, 1.0))
        defense = float(np.clip(0.5 + (a[4] + b[4]) / 2.0, 0.0, 1.0))
        positions = [
            str(self.data.get("player_dict", {}).get(_to_int(pid), {}).get("position", ""))
            for pid in (first_id, second_id)
        ]
        overlap = 1.0 if positions[0] and positions[0].split("/")[0] == positions[1].split("/")[0] else 0.0
        score = float(np.clip(0.50 + spacing * 0.18 + creation * 0.14 + defense * 0.12 - usage_overlap * 0.42 - overlap * 0.10, 0.0, 1.0))
        return {
            "score": round(score, 3),
            "usage_overlap": round(usage_overlap, 3),
            "spacing": round(spacing, 3),
            "creation": round(creation, 3),
            "defensive_complementarity": round(defense, 3),
            "positional_overlap": bool(overlap),
            "first_usage": round(a[0], 3),
            "second_usage": round(b[0], 3),
            "first_rating": round(_finite(ar.get("rating")), 3),
            "second_rating": round(_finite(br.get("rating")), 3),
        }

    def _player_pair(self, spec, players, teams, source_league, target_league):
        del target_league
        if len(players) < 2:
            raise ValueError("two players are required")
        competition, season = normalize_competition(spec["competition"]), int(spec["season"])
        pair = self._pair_score(players[0], players[1], source_league, competition, season)
        baseline = None
        adjusted = None
        if teams:
            direct = self._player_team(spec, [players[0]], teams, source_league, source_league)
            baseline = direct["result"].get("predicted_rating")
            if baseline is not None:
                adjusted = round(float(np.clip(float(baseline) + (pair["score"] - 0.5) * 0.45, 0.0, 10.0)), 3)
        return {
            "result": {
                "players": [self._player_name(players[0]), self._player_name(players[1])],
                "team": self._team_name(teams[0]) if teams else None,
                "pair_fit": pair,
                "baseline_rating": baseline,
                "rating_with_pair_context": adjusted,
            },
            "evidence": [],
            "support": {"method": "analytical_pair_complementarity", "samples": 2, "confidence": "medium"},
            "limitations": ["Pair fit is analytical unless lineup/on-off evidence for the exact pair exists in the source data."],
        }

    def _lineup_fit(self, spec, players, teams, source_league, target_league):
        del target_league
        if len(players) < 2:
            raise ValueError("at least two players are required")
        competition, season = normalize_competition(spec["competition"]), int(spec["season"])
        pairs = []
        for index, first in enumerate(players[:5]):
            for second in players[index + 1 : 5]:
                score = self._pair_score(first, second, source_league, competition, season)
                pairs.append({"players": [self._player_name(first), self._player_name(second)], **score})
        overall = float(np.mean([row["score"] for row in pairs])) if pairs else 0.5
        return {
            "result": {
                "players": [self._player_name(pid) for pid in players[:5]],
                "team": self._team_name(teams[0]) if teams else None,
                "overall_fit": round(overall, 3),
                "pairwise": pairs,
            },
            "evidence": [{"type": "pairwise_combinations", "count": len(pairs)}],
            "support": {"method": "analytical_lineup_complementarity", "samples": len(pairs), "confidence": "medium"},
            "limitations": ["This is a fit estimate, not a possession-level lineup Net Rating forecast."],
        }

    def _distribution_step(self, column: str, league_id: int, competition: str, season: int) -> float:
        frame = self.data.get("team_season_stats", pd.DataFrame()).copy()
        if frame.empty or column not in frame.columns:
            return 1.0
        frame["_year"] = frame["season"].map(_year)
        rows = frame[
            (frame["league_id"].map(_to_int) == _to_int(league_id))
            & (frame["competition"].map(normalize_competition) == competition)
            & (frame["_year"] == season)
        ]
        values = pd.to_numeric(rows[column], errors="coerce").dropna()
        step = float(values.std(ddof=0)) if len(values) >= 2 else 0.0
        if step > 0:
            return step
        defaults = {"pace": 4.0, "three_point_attempt_rate": 0.05, "assists_per_game": 3.0, "star_player_usage": 0.04, "offensive_rating": 4.0, "defensive_rating": 4.0}
        return defaults.get(column, 1.0)

    def _apply_style_overrides(self, scoped: dict[str, Any], team_id: int, league_id: int, competition: str, season: int, overrides: dict[str, Any]) -> dict[str, Any]:
        modified = dict(scoped)
        history = scoped["team_season_stats"].copy()
        team_dict = dict(scoped["team_dict"])
        applied: dict[str, float] = {}
        team_mask = history["team_id"].map(_to_int) == _to_int(team_id)
        if not team_mask.any():
            raise ValueError("Target team context is unavailable")
        index = history[team_mask].index[-1]
        team = dict(team_dict[_to_int(team_id)])
        for key, raw in overrides.items():
            current = _finite(history.at[index, key] if key in history.columns else team.get(key))
            if isinstance(raw, str):
                direction = raw.lower()
                step = self._distribution_step(key, league_id, competition, season)
                target = current + step if direction == "higher" else current - step if direction == "lower" else current
            else:
                target = float(raw)
            low, high = _STYLE_BOUNDS[key]
            target = float(np.clip(target, low, high))
            if key not in history.columns:
                history[key] = np.nan
            history.at[index, key] = target
            team[key] = target
            applied[key] = round(target, 4)
        modified["team_season_stats"] = history
        team_dict[_to_int(team_id)] = team
        modified["team_dict"] = team_dict
        modified["_historical_style_map"] = None
        return {"data": modified, "applied": applied}

    def _style_change(self, spec, players, teams, source_league, target_league):
        if not players or not teams:
            raise ValueError("player and team are required")
        target_league = target_league or source_league
        if target_league is None:
            raise ValueError("target league is required")
        if source_league is not None and source_league != target_league:
            transfer = self._league_transfer(spec, players, teams, source_league, target_league)
            transfer["limitations"].append("Cross-league style changes are reported through contextual fit; exact synthetic-team XGBoost inference requires target-league player history.")
            return transfer
        competition = normalize_competition(spec.get("target_competition") or spec["competition"])
        season = int(spec["season"])
        baseline, scoped = self._direct_prediction(players[0], teams[0], target_league, season, competition)
        patched = self._apply_style_overrides(scoped, teams[0], target_league, competition, season, spec.get("style_overrides", {}))
        self.ensemble.clear_cache()
        engine = StrictWhatIfEngine(self.ensemble, patched["data"])
        changed = engine.predict_in_team(players[0], teams[0], season, competition=competition)
        self.ensemble.clear_cache()
        return {
            "result": {
                "player": self._player_name(players[0]),
                "team": self._team_name(teams[0]),
                "competition": competition,
                "applied_style": patched["applied"],
                "baseline_rating": baseline.predicted_rating,
                "scenario_rating": changed.predicted_rating,
                "rating_delta": round(changed.predicted_rating - baseline.predicted_rating, 3),
                "confidence_low": changed.confidence_low,
                "confidence_high": changed.confidence_high,
            },
            "evidence": [],
            "support": {"method": "strict_ensemble_counterfactual_team_context", "samples": 1, "confidence": "medium"},
            "limitations": ["Directional style changes use one within-context standard-deviation step and report the applied numeric value."],
        }

    def _player_role_change(self, spec, players, teams, source_league, target_league):
        del target_league
        if not players or not teams or source_league is None:
            raise ValueError("player, team and league are required")
        competition, season = normalize_competition(spec["competition"]), int(spec["season"])
        baseline, scoped = self._direct_prediction(players[0], teams[0], source_league, season, competition)
        stats = scoped["player_stats"].copy()
        mask = stats["player_id"].map(_to_int) == _to_int(players[0])
        if not mask.any():
            raise ValueError("Player context is unavailable")
        index = stats[mask].index[-1]
        applied: dict[str, Any] = {}
        for key, value in spec.get("player_overrides", {}).items():
            if key == "role":
                stats.at[index, "ruolo_combinato"] = str(value)
                applied[key] = str(value)
                continue
            numeric = float(value)
            if key == "minutes_per_game":
                numeric = float(np.clip(numeric, 0.0, 48.0))
            elif key == "usg_pct":
                numeric = float(np.clip(numeric, 0.0, 100.0 if numeric > 1.5 else 1.0))
            stats.at[index, key] = numeric
            applied[key] = numeric
        modified = dict(scoped)
        modified["player_stats"] = stats
        self.ensemble.clear_cache()
        changed = StrictWhatIfEngine(self.ensemble, modified).predict_in_team(players[0], teams[0], season, competition=competition)
        self.ensemble.clear_cache()
        return {
            "result": {"player": self._player_name(players[0]), "team": self._team_name(teams[0]), "applied_player_context": applied, "baseline_rating": baseline.predicted_rating, "scenario_rating": changed.predicted_rating, "rating_delta": round(changed.predicted_rating - baseline.predicted_rating, 3)},
            "evidence": [],
            "support": {"method": "strict_ensemble_counterfactual_player_context", "samples": 1, "confidence": "medium"},
            "limitations": ["Role labels unseen during training are encoded as out-of-vocabulary rather than treated as known roles."],
        }


    def _context_percentile(self, frame, metric, value, *, lower_better=False):
        if frame.empty or metric not in frame.columns or pd.isna(value):
            return None
        values = pd.to_numeric(frame[metric], errors="coerce").dropna()
        if len(values) < 5:
            return None
        percentile = float((values <= float(value)).mean())
        return round(1.0 - percentile if lower_better else percentile, 4)

    def _player_rows_frame_context(self, league_id, competition, season):
        frame = self.data.get("player_stats", pd.DataFrame()).copy()
        if frame.empty:
            return frame
        frame["_year"] = frame["season"].map(_year)
        mask = ((frame["competition"].map(normalize_competition) == normalize_competition(competition)) & (frame["_year"] == int(season)))
        if league_id is not None:
            mask &= frame["league_id"].map(_to_int) == _to_int(league_id)
        return frame[mask].copy()

    @staticmethod
    def _percentile_label(percentile):
        if percentile is None:
            return "insufficient context"
        if percentile >= .90:
            return "elite relative to context"
        if percentile >= .75:
            return "very strong relative to context"
        if percentile >= .60:
            return "above average relative to context"
        if percentile >= .40:
            return "around average relative to context"
        if percentile >= .25:
            return "below average relative to context"
        return "low relative to context"

    def _metric_explanation(self, spec, players, teams, source_league, target_league):
        del teams, target_league
        if not players:
            raise ValueError("player is required")
        season = int(spec["season"])
        competition = normalize_competition(spec["competition"])
        rows = self._player_rows(players[0], source_league, competition, season)
        current = self._latest(rows)
        requested = spec.get("parameters", {}).get("metrics")
        metrics = requested if isinstance(requested, list) else ["rating", "ts_pct", "usg_pct", "ast_pct", "tov_pct", "three_point_pct", "bpm", "dbpm"]
        meanings = {
            "rating": ("Overall player rating", False),
            "ts_pct": ("True shooting efficiency", False),
            "usg_pct": ("Share of team possessions used", False),
            "ast_pct": ("Share of teammate field goals assisted", False),
            "tov_pct": ("Turnover rate on possessions used", True),
            "three_point_pct": ("Three-point shooting accuracy", False),
            "bpm": ("Box-score impact estimate", False),
            "dbpm": ("Box-score defensive impact estimate", False),
        }
        context = self._player_rows_frame_context(source_league, competition, season)
        explanations = []
        player_meta = self.data.get("player_dict", {}).get(_to_int(players[0]), {})
        global_id = str(player_meta.get("global_id", "")).strip() if isinstance(player_meta, dict) else ""
        for metric in metrics[:12]:
            if metric == "rating":
                # The source-statistic rating is not a user-facing evaluation.
                # Resolve the contextual BB-Rating instead, and omit the row if
                # the official engine cannot produce it for this league-season.
                bb_score = self._bb_rating_for_season(
                    global_id, source_league, season, competition
                )
                if bb_score is not None:
                    explanations.append({
                        "metric": "bb_rating",
                        "meaning": "BB-Rating contestualizzato su scala 1–100",
                        "value": bb_score,
                        "scale": "1-100",
                        "context_percentile": None,
                        "interpretation": "Valutazione complessiva già normalizzata rispetto al contesto.",
                    })
                continue
            if metric not in meanings or metric not in current.index or pd.isna(current.get(metric)):
                continue
            meaning, lower_better = meanings[metric]
            value = _finite(current.get(metric))
            pct = self._context_percentile(context, metric, value, lower_better=lower_better)
            explanations.append({"metric": metric, "meaning": meaning, "value": round(value, 4), "context_percentile": pct, "interpretation": self._percentile_label(pct)})
        return {"result": {"player": self._player_name(players[0]), "league": self._league_name(source_league), "season": season, "competition": competition, "metrics": explanations},
                "evidence": [{"type": "same_league_season_competition_pool", "count": len(context)}],
                "support": {"method": "contextual_metric_explanation", "samples": len(context), "confidence": _confidence(len(context))},
                "limitations": ["Percentiles describe the observed context; they are not causal effects."]}

    def _role_analysis(self, spec, players, teams, source_league, target_league):
        del teams, target_league
        if not players:
            raise ValueError("player is required")
        rows = self._player_rows(players[0], source_league, spec["competition"], int(spec["season"]))
        if rows.empty:
            raise ValueError("No player history is available")
        history = []
        for _, row in rows.iterrows():
            usage, ast, minutes = _ratio(row.get("usg_pct")), _ratio(row.get("ast_pct")), _finite(row.get("minutes_per_game"))
            if usage >= .27:
                role = "primary_creator"
            elif usage >= .22 and ast >= .18:
                role = "secondary_creator"
            elif usage >= .20:
                role = "scoring_role"
            elif ast >= .18:
                role = "connector"
            elif minutes >= 20:
                role = "rotation"
            else:
                role = "depth"
            history.append({"season": int(row["_year"]), "role": role, "usage": round(usage,4), "ast_pct": round(ast,4), "minutes_per_game": round(minutes,2), "three_par": round(_ratio(row.get("three_par")),4)})
        changes = [{"from_season": a["season"], "to_season": b["season"], "from": a["role"], "to": b["role"]} for a,b in zip(history,history[1:]) if a["role"] != b["role"]]
        return {"result": {"player": self._player_name(players[0]), "season": int(spec["season"]), "competition": normalize_competition(spec["competition"]), "current_role": history[-1]["role"], "current_profile": history[-1], "history": history, "role_changes": changes},
                "evidence": [{"type": "historical_role_profile", "count": len(history)}],
                "support": {"method": "usage_creation_minutes_role_classification", "samples": len(history)*6, "confidence": _confidence(len(history)*6)},
                "limitations": ["Role labels are analytical classifications, not causal assignments."]}

    def _performance_stability(self, spec, players, teams, source_league, target_league):
        del teams, target_league
        if not players:
            raise ValueError("player is required")
        rows = self._player_rows(
            players[0], source_league, spec["competition"], int(spec["season"])
        )
        if len(rows) < 2:
            raise ValueError("At least two observed seasons are required")
        player_meta = self.data.get("player_dict", {}).get(_to_int(players[0]), {})
        global_id = str(player_meta.get("global_id", "")).strip() if isinstance(player_meta, dict) else ""
        years, scores = [], []
        for raw_year in rows["_year"].tolist():
            try:
                year = int(raw_year)
            except (TypeError, ValueError):
                continue
            score = self._bb_rating_for_season(
                global_id, source_league, year, normalize_competition(spec["competition"])
            )
            if score is not None:
                years.append(year)
                scores.append(float(score))
        if len(scores) < 2:
            raise ValueError("Historical BB-Rating is unavailable for at least two seasons")
        ratings = np.asarray(scores, dtype=float)
        years_array = np.asarray(years, dtype=float)
        slope = (
            float(np.polyfit(years_array, ratings, 1)[0])
            if len(ratings) > 1 and len(set(years)) > 1 else 0.0
        )
        std = float(np.std(ratings))
        median = float(np.median(ratings))
        peak = float(np.max(ratings))
        recent = float(ratings[-1])
        stability = float(np.clip(np.exp(-std / 25.0) * min(1.0, len(ratings) / 4.0), 0.0, 1.0))
        return {
            "result": {
                "player": self._player_name(players[0]),
                "seasons": len(ratings),
                "bb_rating_mean": round(float(np.mean(ratings)), 1),
                "bb_rating_median": round(median, 1),
                "bb_rating_std": round(std, 2),
                "peak_bb_rating": round(peak, 1),
                "recent_bb_rating": round(recent, 1),
                "bb_rating_trend_slope_per_season": round(slope, 2),
                "peak_premium_bb_rating": round(peak - median, 1),
                "stability_score": round(stability, 3),
            },
            "evidence": [{"type": "bb_rating_history", "count": len(ratings)}],
            "support": {
                "method": "historical_bb_rating_dispersion_and_trend",
                "samples": len(ratings),
                "confidence": _confidence(len(ratings) * 6),
            },
            "limitations": [
                "La stabilità è un indice descrittivo della traiettoria BB-Rating, non una probabilità di rendimento futuro."
            ],
        }

    def _team_usage_analysis(self, spec, players, teams, source_league, target_league):
        del target_league
        if not players or not teams:
            raise ValueError("player and team are required")
        season, competition = int(spec["season"]), normalize_competition(spec["competition"])
        player, team = self._latest(self._player_rows(players[0], source_league, competition, season)), self._latest(self._team_rows(teams[0], source_league, competition, season))
        usage, star = _ratio(player.get("usg_pct")), _ratio(team.get("star_player_usage"))
        three, team_three = _ratio(player.get("three_par")), _ratio(team.get("three_point_attempt_rate"))
        ast, team_ast = _ratio(player.get("ast_pct")), _finite(team.get("assists_per_game"))
        signals=[]
        if usage - star > .04:
            signals.append("player carries more usage than the team star-usage reference")
        elif usage - star < -.04:
            signals.append("player carries materially less usage than the team star-usage reference")
        if three > team_three + .08:
            signals.append("player is more perimeter-oriented than the team baseline")
        if ast >= .18 and team_ast >= 22:
            signals.append("creation profile aligns with a high-assist team environment")
        if not signals:
            signals.append("observed role is broadly aligned with the team context")
        return {"result":{"player":self._player_name(players[0]),"team":self._team_name(teams[0]),"season":season,"competition":competition,"player_usage":round(usage,4),"team_star_usage":round(star,4),"usage_gap_vs_team_reference":round(usage-star,4),"player_three_point_rate":round(three,4),"team_three_point_rate":round(team_three,4),"player_ast_pct":round(ast,4),"team_assists_per_game":round(team_ast,2),"team_pace":round(_finite(team.get("pace")),2),"signals":signals},
                "evidence":[{"type":"player_team_context","count":1}],"support":{"method":"observed_role_vs_team_style","samples":1,"confidence":"medium"},
                "limitations":["This evaluates contextual alignment; it does not establish that team usage caused performance."]}

    def _regression_risk(self, spec, players, teams, source_league, target_league):
        stability = self._performance_stability(spec, players, teams, source_league, target_league)
        r = stability["result"]
        deviation = r["recent_bb_rating"] - r["bb_rating_median"]
        peak_gap = r["recent_bb_rating"] - r["peak_bb_rating"]
        risk = float(np.clip(
            .40 * max(0.0, deviation) / 20.0
            + .35 * (1.0 - r["stability_score"])
            + .25 * max(0.0, -peak_gap) / 25.0,
            0.0,
            1.0,
        ))
        level = "high" if risk >= .65 else "moderate" if risk >= .35 else "low"
        drivers = [
            item for item in [
                "BB-Rating recente sopra la mediana storica" if deviation > 5 else None,
                "dispersione storica del BB-Rating" if r["bb_rating_std"] > 10 else None,
                "BB-Rating recente sotto il massimo storico" if peak_gap < -5 else None,
            ] if item
        ]
        return {
            "result": {
                "player": r["player"],
                "risk_level": level,
                "risk_index": round(risk, 3),
                "recent_vs_median_bb_rating": round(deviation, 1),
                "recent_vs_peak_bb_rating": round(peak_gap, 1),
                "stability_score": r["stability_score"],
                "drivers": drivers,
            },
            "evidence": stability["evidence"],
            "support": {
                "method": "descriptive_bb_rating_regression_risk_index",
                "samples": stability["support"]["samples"],
                "confidence": stability["support"]["confidence"],
            },
            "limitations": [
                "È un indice descrittivo basato sulla traiettoria BB-Rating, non una probabilità calibrata di regressione; non sostituisce il Prediction Model."
            ],
        }

    def _potential_synthesis(self, spec, players, teams, source_league, target_league):
        del teams, target_league
        if not players:
            raise ValueError("player is required")
        season = int(spec["season"])
        competition = normalize_competition(spec["competition"])
        rows = self._player_rows(players[0], source_league, competition, season)
        if rows.empty:
            raise ValueError("No player history is available")
        player_meta = self.data.get("player_dict", {}).get(_to_int(players[0]), {})
        global_id = str(player_meta.get("global_id", "")).strip() if isinstance(player_meta, dict) else ""
        bb_scores = []
        for raw_year in rows["_year"].tolist():
            try:
                year = int(raw_year)
            except (TypeError, ValueError):
                continue
            score = self._bb_rating_for_season(global_id, source_league, year, competition)
            if score is not None:
                bb_scores.append((year, float(score)))
        slope = (
            float(np.polyfit(
                np.asarray([item[0] for item in bb_scores], dtype=float),
                np.asarray([item[1] for item in bb_scores], dtype=float),
                1,
            )[0])
            if len(bb_scores) >= 2 and len({item[0] for item in bb_scores}) >= 2
            else None
        )
        p = player_meta if isinstance(player_meta, dict) else {}
        birth = p.get("birth_date", p.get("date_of_birth"))
        try:
            age = season - int(str(birth)[:4])
        except (TypeError, ValueError):
            candidate_age = _finite(p.get("age"), float("nan"))
            age = int(candidate_age) if np.isfinite(candidate_age) else None
        peak_age = 26 if str(p.get("position", "")).upper() in {"PG", "SG"} else 28
        age_signal = (
            "unknown" if age is None
            else "development_window" if age < peak_age - 2
            else "near_peak" if age <= peak_age + 2
            else "post_peak"
        )
        signal = (
            "unknown" if slope is None
            else "upside" if age_signal == "development_window" and slope >= 0
            else "established" if age_signal != "development_window" and abs(slope) < 1.5
            else "mixed"
        )
        return {
            "result": {
                "player": self._player_name(players[0]),
                "season": season,
                "current_bb_rating": bb_scores[-1][1] if bb_scores else None,
                "historical_peak_bb_rating": max((item[1] for item in bb_scores), default=None),
                "bb_rating_trend_per_season": round(slope, 2) if slope is not None else None,
                "age": age,
                "age_signal": age_signal,
                "potential_signal": signal,
            },
            "evidence": [
                {"type": "bb_rating_history", "count": len(bb_scores)},
                {"type": "age_context", "available": age is not None},
            ],
            "support": {
                "method": "bb_rating_trend_plus_age_synthesis",
                "samples": len(bb_scores),
                "confidence": _confidence(len(bb_scores) * 6),
            },
            "limitations": [
                "Questa sintesi usa la traiettoria BB-Rating osservata e l'età; non sostituisce la previsione per la stagione successiva."
            ],
        }

    def _shooting_decomposition(self, spec, players, teams, source_league, target_league):
        del teams, target_league
        if not players:
            raise ValueError("player is required")
        rows = self._player_rows(
            players[0], source_league, spec["competition"], int(spec["season"])
        )
        if len(rows) < 2:
            raise ValueError("At least two observed seasons are required")
        current, previous = rows.iloc[-1], rows.iloc[-2]
        metrics = (
            "ts_pct", "three_point_pct", "ft_pct", "three_par",
            "three_point_attempts", "free_throw_attempts",
        )
        deltas = {
            metric: round(_finite(current.get(metric)) - _finite(previous.get(metric)), 4)
            for metric in metrics
            if pd.notna(current.get(metric)) and pd.notna(previous.get(metric))
        }
        return {
            "result": {
                "player": self._player_name(players[0]),
                "previous_season": int(previous["_year"]),
                "current_season": int(current["_year"]),
                "deltas": deltas,
            },
            "evidence": [{"type": "consecutive_seasons", "count": 2}],
            "support": {
                "method": "observed_shooting_profile_decomposition",
                "samples": int(current.get("games_played", 0) or 0),
                "confidence": _confidence(int(current.get("games_played", 0) or 0)),
            },
            "limitations": [
                "Without shot-level data this cannot separate shot quality, location and defensive pressure."
            ],
        }

    def _defensive_decomposition(self, spec, players, teams, source_league, target_league):
        del teams, target_league
        if not players:
            raise ValueError("player is required")
        rows = self._player_rows(
            players[0], source_league, spec["competition"], int(spec["season"])
        )
        if len(rows) < 2:
            raise ValueError("At least two observed seasons are required")
        current, previous = rows.iloc[-1], rows.iloc[-2]
        metrics = (
            "dbpm", "raptor_def", "lebron_def", "drtg",
            "stl_pct", "blk_pct", "def_rebounds",
        )
        deltas = {
            metric: round(_finite(current.get(metric)) - _finite(previous.get(metric)), 4)
            for metric in metrics
            if pd.notna(current.get(metric)) and pd.notna(previous.get(metric))
        }
        return {
            "result": {
                "player": self._player_name(players[0]),
                "previous_season": int(previous["_year"]),
                "current_season": int(current["_year"]),
                "deltas": deltas,
            },
            "evidence": [{"type": "consecutive_seasons", "count": 2}],
            "support": {
                "method": "observed_defensive_profile_decomposition",
                "samples": int(current.get("games_played", 0) or 0),
                "confidence": _confidence(int(current.get("games_played", 0) or 0)),
            },
            "limitations": [
                "Box-score defensive metrics do not isolate individual causal defensive impact."
            ],
        }


    def _bb_rating_detail_for_season_with_diagnostic(
        self, global_id: str, league_id: int | None, season: int, competition: str
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Rate one historical context and preserve the concrete failure reason."""
        phase = normalize_competition(competition)
        diagnostic = {
            "season": int(season),
            "league": self._league_key(league_id) if league_id is not None else "",
            "competition": phase,
        }
        if self.bb_rating_engine is None:
            return None, {
                **diagnostic,
                "status": "engine_unavailable",
                "reason": "canonical_bb_rating_engine_unavailable",
            }
        if not global_id:
            return None, {
                **diagnostic,
                "status": "player_identity_unavailable",
                "reason": "canonical_player_global_id_missing",
            }
        if league_id is None or not diagnostic["league"]:
            return None, {
                **diagnostic,
                "status": "league_context_unavailable",
                "reason": "canonical_league_context_missing",
            }

        # Inspect the engine's canonical frame before calling it. The old helper
        # swallowed ValueError and made a missing historical context look like
        # a generic absence of player history.
        engine_frame = getattr(self.bb_rating_engine, "frame", None)
        if isinstance(engine_frame, pd.DataFrame) and not engine_frame.empty:
            required_context = {"league_key", "season", "competition"}
            if required_context.issubset(engine_frame.columns):
                context_mask = (
                    engine_frame["league_key"].astype(str).str.strip().str.upper().eq(diagnostic["league"])
                    & pd.to_numeric(engine_frame["season"], errors="coerce").eq(int(season))
                    & engine_frame["competition"].map(normalize_competition).eq(phase)
                )
                context = engine_frame.loc[context_mask]
                diagnostic["canonical_context_rows"] = int(len(context))
                if context.empty:
                    return None, {
                        **diagnostic,
                        "status": "rating_context_missing",
                        "reason": (
                            f"no_canonical_bb_rating_rows_for_{diagnostic['league']}_"
                            f"{int(season)}_{phase}"
                        ),
                    }
                if "player_global_id" in context.columns:
                    player_matches = context["player_global_id"].astype(str).str.strip().eq(str(global_id).strip())
                    diagnostic["canonical_player_context_rows"] = int(player_matches.sum())
                    if not player_matches.any():
                        return None, {
                            **diagnostic,
                            "status": "player_missing_from_rating_context",
                            "reason": (
                                f"canonical_player_global_id_not_in_{diagnostic['league']}_"
                                f"{int(season)}_{phase}_context"
                            ),
                        }

        try:
            rated = self.bb_rating_engine.rate_player(
                global_id,
                league=diagnostic["league"],
                season=int(season),
                phase=phase,
            )
            payload = rated if isinstance(rated, dict) else {}
            if isinstance(rated, dict):
                score = payload.get("bb_rating", payload.get("score"))
            else:
                score = getattr(rated, "score", None)
                serializer = getattr(rated, "to_dict", None)
                if callable(serializer):
                    serialized = serializer()
                    if isinstance(serialized, dict):
                        payload = serialized
            if score is None or not math.isfinite(float(score)):
                return None, {
                    **diagnostic,
                    "status": "invalid_rating_result",
                    "reason": "canonical_bb_rating_result_missing_or_non_finite",
                }
            unrounded = payload.get("bb_rating_unrounded")
            try:
                unrounded = float(unrounded) if unrounded is not None else None
            except (TypeError, ValueError):
                unrounded = None
            if unrounded is not None and not math.isfinite(unrounded):
                unrounded = None
            result = {
                "score": int(round(float(score))),
                "score_unrounded": unrounded,
                "metric_coverage": payload.get("metric_coverage"),
                "rating_composition": payload.get("rating_composition"),
                "dimensions": payload.get("dimensions", {}),
                "peer_group": payload.get("peer_group", {}),
                "quality": payload.get("quality"),
            }
            return result, {
                **diagnostic,
                "status": "available",
                "score": result["score"],
            }
        except Exception as exc:
            # Return a bounded, user-safe diagnostic rather than silently
            # converting all historical failures to None.
            message = " ".join(str(exc).split())[:220]
            return None, {
                **diagnostic,
                "status": "rating_failed",
                "reason": f"{type(exc).__name__}: {message or 'no error detail'}",
            }

    def _bb_rating_detail_for_season(
        self, global_id: str, league_id: int | None, season: int, competition: str
    ) -> dict[str, Any] | None:
        detail, _diagnostic = self._bb_rating_detail_for_season_with_diagnostic(
            global_id, league_id, season, competition
        )
        return detail

    def _bb_rating_for_season(
        self, global_id: str, league_id: int | None, season: int, competition: str
    ) -> int | None:
        detail = self._bb_rating_detail_for_season(global_id, league_id, season, competition)
        return int(detail["score"]) if isinstance(detail, dict) else None

    def _bb_rating_outcome_for_season(
        self, global_id: str, league_id: int | None, season: int, competition: str
    ) -> float | None:
        """Canonical BB-Rating for statistical (causal) use.

        Returns the unrounded 1-100 score when the engine provides it (the
        integer otherwise) and None when the rating is of ``insufficient``
        quality (metric coverage below 40% or fewer than 10 peers): such a
        score would be computed from too little evidence to serve as an
        outcome, baseline or covariate in a causal cohort.
        """
        detail = self._bb_rating_detail_for_season(global_id, league_id, season, competition)
        if not isinstance(detail, dict):
            return None
        if str(detail.get("quality") or "").strip().casefold() == "insufficient":
            return None
        unrounded = detail.get("score_unrounded")
        if unrounded is not None:
            return float(unrounded)
        return float(detail["score"])

    def _model_evidence(self, spec, players, teams, source_league, target_league):
        """Compose model evidence and make the prediction context explicit.

        Future Performance is a player/league/competition season-ahead model.
        It uses player role, minutes, usage, age, position and recent history,
        but it does not use a target-team counterfactual. The intelligence layer
        therefore exposes that scope instead of presenting a per-36 prediction
        as an unconditional per-game expectation.
        """
        if not players:
            raise ValueError("player is required")
        player = players[0]
        player_row = self.data.get("player_dict", {}).get(_to_int(player), {})
        global_id = str(player_row.get("global_id", ""))
        player_id = _to_int(player)
        league = self._league_key(source_league)
        season = _year(spec.get("season"))
        competition = normalize_competition(spec.get("competition", "RS"))
        if not global_id or not league:
            raise ValueError("player model context is incomplete")

        result = {
            "bb_rating": {"available": False},
            "bb_rating_uncertainty": {"available": False},
            "future_performance": {"available": False},
            "bb_rating_prediction": {"available": False},
        }

        # A generic/current Player Intelligence request is descriptive only.
        # Future Performance and Prediction must never leak into the semantic
        # evidence unless the user explicitly asks for a forward-looking view.
        parameters = spec.get("parameters", {}) or {}
        raw_requested_keys = parameters.get("question_keys")
        if not isinstance(raw_requested_keys, (list, tuple)):
            raw_requested_keys = [parameters.get("question_key", "current_level")]
        requested_keys = [
            str(value).strip().lower()
            for value in raw_requested_keys
            if str(value).strip()
        ]
        forward_requested = bool(
            {
                "potential",
                "regression_risk",
                "prediction",
                "bb_rating_prediction",
                "future_performance",
            } & set(requested_keys)
        ) or ("team_counterfactual" in requested_keys and bool(teams))

        if self.bb_rating_engine is not None:
            try:
                rated = self.bb_rating_engine.rate_player(
                    global_id, league=league, season=season, phase=competition
                )
                result["bb_rating"] = {
                    "available": True,
                    "score": int(rated.score),
                    "quality": getattr(rated, "quality", None),
                    "bb_rating_version": getattr(rated, "bb_rating_version", None),
                    "dimensions": {
                        str(key): int(value)
                        for key, value in (getattr(rated, "dimensions", {}) or {}).items()
                        if value is not None
                    },
                    "strengths": list(getattr(rated, "strengths", ()) or ()),
                    "limitations": list(getattr(rated, "limitations", ()) or ()),
                    "explanation": getattr(rated, "explanation", None),
                }
                if self.bb_rating_uncertainty is not None:
                    result["bb_rating_uncertainty"] = self.bb_rating_uncertainty.for_player(
                        self.bb_rating_engine.frame,
                        player_global_id=global_id,
                        league=league,
                        season=season,
                        phase=competition,
                        score=rated.score,
                    )
            except (ValueError, RuntimeError, KeyError) as exc:
                result["bb_rating"]["reason"] = str(exc)
                result["bb_rating_uncertainty"]["reason"] = "bb_rating_unavailable"

        if self.future_performance_model is not None and forward_requested:
            try:
                future = self.future_performance_model.predict_player(
                    self.data,
                    player_id=player_id,
                    league_key=league,
                    season=season,
                    competition=competition,
                )
                future = dict(future)
                future["available"] = True

                # Explicitly expose the context in which the trained model made
                # the prediction. These are model inputs/derived interpretation,
                # not a new prediction model and not a team counterfactual.
                rows = self._player_rows(
                    player_id, source_league, competition, season
                )
                latest = self._latest(rows)
                current_minutes = _finite(latest.get("minutes_per_game"), 0.0)
                current_usage = _ratio(latest.get("usg_pct"), 0.0)
                current_observed_year = int(latest.get("_year", season))
                prior_observed_year = (
                    int(rows.iloc[-2].get("_year"))
                    if len(rows) >= 2 else None
                )
                current_bb_rating = self._bb_rating_for_season(
                    global_id, source_league, current_observed_year, competition
                )
                prior_bb_rating = (
                    self._bb_rating_for_season(
                        global_id, source_league, prior_observed_year, competition
                    )
                    if prior_observed_year is not None else None
                )
                bb_rating_change = (
                    current_bb_rating - prior_bb_rating
                    if current_bb_rating is not None and prior_bb_rating is not None
                    else None
                )
                position = str(
                    self.data.get("player_dict", {})
                    .get(player_id, {})
                    .get("position", "")
                    or ""
                )

                targets = future.get("targets", {})
                projected_minutes = targets.get("minutes_per_game", {}).get("value")
                per_game_projection = {}
                for key, label in (
                    ("pts_per_36", "points"),
                    ("ast_per_36", "assists"),
                    ("reb_per_36", "rebounds"),
                    ("stl_per_36", "steals"),
                    ("blk_per_36", "blocks"),
                ):
                    item = targets.get(key)
                    if isinstance(item, dict) and item.get("value") is not None:
                        per_game = item.get("derived_per_game")
                        if per_game is not None:
                            per_game_projection[label] = round(float(per_game), 2)

                current_team_id = _to_int(latest.get("team_id"))
                future["prediction_context"] = {
                    "source_league": league,
                    "source_competition": competition,
                    "source_season": season,
                    "target_season": int(future.get("target_season", season + 1)),
                    "competition_tier": competition_tier(league),
                    "competition_tier_label": competition_tier_label(league),
                    "position": position or None,
                    "current_minutes_per_game": round(current_minutes, 2),
                    "predicted_minutes_per_game": (
                        round(float(projected_minutes), 2)
                        if projected_minutes is not None else None
                    ),
                    "current_usage_pct": round(current_usage * 100.0, 2),
                    "current_bb_rating": current_bb_rating,
                    "bb_rating_change_vs_previous_season": bb_rating_change,
                    "current_team": (
                        self._team_name(current_team_id)
                        if current_team_id is not None else None
                    ),
                    "team_used_as_prediction_input": False,
                    "interpretation": (
                        "Le previsioni per-36 sono produzione normalizzata. "
                        "La stima per partita deriva dai minuti previsti; "
                        "non rappresenta un valore garantito ogni gara."
                    ),
                }
                future["projected_per_game"] = per_game_projection
                future["prediction_scope"] = (
                    "player_role_league_competition_history"
                )
                future["team_counterfactual"] = {
                    "available": False,
                    "reason": (
                        "Future Performance non modifica la previsione in base "
                        "a una squadra target. Per un cambio squadra va usato "
                        "uno scenario player_team/league_transfer."
                    ),
                }
                result["future_performance"] = future
            except (ValueError, RuntimeError, KeyError) as exc:
                result["future_performance"]["reason"] = str(exc)

        # Future-looking evidence is opt-in; the retired native 0–10 predictor
        # is never used or converted into a user-facing rating.
        if not forward_requested:
            return result

        if self.bb_rating_prediction_model is None:
            result["bb_rating_prediction"] = {
                "available": False,
                "reason": "bb_rating_prediction_model_unavailable",
                "target_season": season + 1,
            }
            return result

        try:
            target_league_key = self._league_key(target_league) or league
            target_competition = normalize_competition(
                (spec.get("parameters", {}) or {}).get("target_competition", competition)
            )
            rows = self._player_rows(player_id, source_league, competition, season)
            latest = self._latest(rows)
            source_team_id = _to_int(latest.get("team_id"))
            target_team_id = _to_int(teams[0]) if teams else (
                source_team_id if target_league_key == league else None
            )
            team_row = self.data.get("team_dict", {}).get(target_team_id, {}) if target_team_id is not None else {}
            target_team_global_id = str(
                team_row.get("global_id", team_row.get("IdGlobal", "")) or ""
            ) or None
            prediction = self.bb_rating_prediction_model.predict_from_data(
                self.data,
                player_global_id=global_id,
                source_season=season,
                source_league=league,
                source_competition=competition,
                target_league=target_league_key,
                target_competition=target_competition,
                target_team_global_id=target_team_global_id,
            )
            result["bb_rating_prediction"] = {
                "available": True,
                **prediction,
                "interpretation": (
                    f"Previsione diretta del BB-Rating contestuale per la stagione "
                    f"{prediction.get('target_season', season + 1)} sulla scala ufficiale 1–100. "
                    "Non è il rating osservato e non dimostra l'effetto causale di un trasferimento."
                ),
            }
        except (ValueError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
            result["bb_rating_prediction"] = {
                "available": False,
                "reason": str(exc),
                "target_season": season + 1,
            }

        return result

    def _intelligence_context(self, spec, players, source_league):
        """Build descriptive context used by the Player Intelligence synthesis layer."""
        if not players:
            raise ValueError("player is required")
        raw_player = players[0]
        player_id = int(raw_player["id"]) if isinstance(raw_player, dict) else int(raw_player)
        season = int(spec["season"])
        competition = normalize_competition(spec.get("competition", "RS"))
        rows = self._player_rows(player_id, source_league, competition, season)
        latest = self._latest(rows)
        games = int(_finite(latest.get("games_played"), 0.0))
        minutes = _finite(latest.get("minutes_per_game"), 0.0)
        usage = _ratio(latest.get("usg_pct"), 0.0)
        ast_pct = _ratio(latest.get("ast_pct"), 0.0)
        ts_pct = _ratio(latest.get("ts_pct"), 0.0)
        player_meta = self.data.get("player_dict", {}).get(player_id, {})
        global_id = str(player_meta.get("global_id", "")).strip() if isinstance(player_meta, dict) else ""
        bb_series = []
        for raw_year in rows["_year"].tolist():
            try:
                year = int(raw_year)
            except (TypeError, ValueError):
                continue
            score = self._bb_rating_for_season(
                global_id, source_league, year, competition
            )
            if score is not None:
                bb_series.append((year, float(score)))
        bb_scores = np.asarray([item[1] for item in bb_series], dtype=float)
        bb_years = np.asarray([item[0] for item in bb_series], dtype=float)
        current_bb_rating = float(bb_scores[-1]) if len(bb_scores) else None
        previous_bb_rating = float(bb_scores[-2]) if len(bb_scores) >= 2 else None
        bb_rating_delta = (
            current_bb_rating - previous_bb_rating
            if current_bb_rating is not None and previous_bb_rating is not None
            else None
        )
        trend = (
            float(np.polyfit(bb_years, bb_scores, 1)[0])
            if len(bb_scores) >= 2 and len(set(bb_years.tolist())) >= 2
            else None
        )
        bb_rating_std = float(np.std(bb_scores)) if len(bb_scores) else None
        stability_score = (
            float(np.clip(np.exp(-bb_rating_std / 25.0) * min(1.0, len(bb_scores) / 4.0), 0.0, 1.0))
            if bb_rating_std is not None else None
        )
        team_context = {}
        team_id = _to_int(latest.get("team_id"))
        if team_id is not None:
            team_rows = self._team_rows(team_id, source_league, competition, season)
            if not team_rows.empty:
                team = self._latest(team_rows)
                team_frame = self.data.get("team_season_stats", pd.DataFrame()).copy()
                percentiles = {}
                if not team_frame.empty:
                    team_frame["_year"] = team_frame["season"].map(_year)
                    team_frame = team_frame[(team_frame["league_id"].map(_to_int) == _to_int(source_league)) & (team_frame["competition"].map(normalize_competition) == competition) & (team_frame["_year"] == season)]
                    for metric, lower_better in (("net_rtg", False), ("offensive_rating", False), ("defensive_rating", True), ("pace", False)):
                        if metric in team_frame.columns and pd.notna(team.get(metric)):
                            percentiles[metric] = self._context_percentile(team_frame, metric, team.get(metric), lower_better=lower_better)
                team_context = {"team": self._team_name(team_id), "net_rtg": round(_finite(team.get("net_rtg")), 2), "offensive_rating": round(_finite(team.get("offensive_rating")), 2), "defensive_rating": round(_finite(team.get("defensive_rating")), 2), "pace": round(_finite(team.get("pace")), 2), "team_star_usage": round(_ratio(team.get("star_player_usage")), 4), "three_point_attempt_rate": round(_ratio(team.get("three_point_attempt_rate")), 4), "assists_per_game": round(_finite(team.get("assists_per_game")), 2), "league_percentiles": percentiles}
        player_dict = self.data.get("player_dict", {}).get(player_id, {})
        role_label = latest.get("ruolo_combinato") or latest.get("role") or latest.get("role_label")
        position = str(player_dict.get("position") or latest.get("position") or "")
        return {
            "league": self._league_key(source_league), "competition": competition, "season": season,
            "competition_tier": competition_tier(self._league_key(source_league)),
            "competition_tier_label": competition_tier_label(self._league_key(source_league)),
            "role": {"position": position or None, "role_label": str(role_label) if role_label else None, "minutes_per_game": round(minutes, 2), "usage_pct": round(usage * 100.0, 2), "assist_pct": round(ast_pct * 100.0, 2), "offensive_responsibility": "high" if usage >= 0.24 or (usage >= 0.21 and ast_pct >= 0.18) else "medium" if usage >= 0.17 or ast_pct >= 0.14 else "low", "creation_signal": "primary_or_secondary_creator" if ast_pct >= 0.18 else "secondary_creator" if ast_pct >= 0.14 else "finisher_or_off_ball"},
            "opportunity": {"minutes_per_game": round(minutes, 2), "usage_pct": round(usage * 100.0, 2), "team_pace": team_context.get("pace"), "estimated_player_possession_share": round(usage, 4), "interpretation": "USG% è un proxy della quota di possessi offensivi, non un conteggio PBP dei possessi individuali."},
            "efficiency_vs_volume": {"ts_pct": round(ts_pct * 100.0, 2), "usage_pct": round(usage * 100.0, 2), "points_per_game": round(_finite(latest.get("points")), 2), "three_point_pct": round(_ratio(latest.get("three_point_pct")) * 100.0, 2), "profile": "efficiency_favored" if ts_pct >= 0.60 and usage < 0.22 else "volume_favored" if usage >= 0.24 else "balanced"},
            "trend": {
                "current_bb_rating": round(current_bb_rating, 1) if current_bb_rating is not None else None,
                "bb_rating_change_vs_previous_season": round(bb_rating_delta, 1) if bb_rating_delta is not None else None,
                "bb_rating_trend_slope_per_season": round(trend, 2) if trend is not None else None,
            },
            "stability": {
                "observed_seasons": int(len(bb_scores)),
                "games_current_season": games,
                "bb_rating_std": round(bb_rating_std, 2) if bb_rating_std is not None else None,
                "stability_score": round(stability_score, 3) if stability_score is not None else None,
                "confidence": _confidence(games),
                "interpretation": "limited_current_sample" if games < 10 else "stable_profile" if stability_score is not None and stability_score >= 0.65 else "variable_profile",
            },
            "team_environment": team_context,
            "evidence_strength": {"current_games": games, "historical_bb_rating_seasons": int(len(bb_scores)), "confidence": _confidence(max(games, len(bb_scores) * 6))},
        }

    def _player_intelligence_context_leagues(
        self,
        spec,
        player_id: int,
        season: int,
        competition: str,
        source_league: int | None,
        team_ids: list[int] | None = None,
    ) -> list[int]:
        """Return concrete league contexts for one canonical player identity."""
        if source_league is not None:
            return [_to_int(source_league)]
        frame = self.data.get("player_stats", pd.DataFrame()).copy()
        if frame.empty or "player_id" not in frame.columns or "league_id" not in frame.columns:
            return []
        frame["_year"] = frame["season"].map(_year)
        identity_ids = self._player_identity_ids(player_id)
        global_id = ""
        player_meta = (self.data.get("player_dict", {}) or {}).get(_to_int(player_id), {})
        if isinstance(player_meta, dict):
            global_id = str(player_meta.get("global_id", "")).strip()
        global_id_from_statistics = not bool(global_id)
        if not global_id and "global_id" in frame.columns:
            candidate = frame.loc[
                frame["player_id"].map(_to_int) == _to_int(player_id), "global_id"
            ]
            candidate = candidate.dropna().astype(str).str.strip()
            if not candidate.empty:
                global_id = candidate.iloc[0]

        if global_id:
            # Players is the canonical identity authority. Do not let a stale or
            # missing statistic-level global_id hide a valid competition row.
            players_frame = self.data.get("players", pd.DataFrame())
            if isinstance(players_frame, pd.DataFrame) and not players_frame.empty and {"id", "global_id"}.issubset(players_frame.columns):
                canonical_map = players_frame[["id", "global_id"]].copy()
                canonical_map["id"] = canonical_map["id"].map(_to_int)
                canonical_map["global_id"] = canonical_map["global_id"].astype(str).str.strip()
                canonical_map = canonical_map[
                    (canonical_map["id"].notna()) & (canonical_map["global_id"] != "")
                ].drop_duplicates("id", keep="last")
                canonical_by_id = canonical_map.set_index("id")["global_id"]
                row_identity = frame["player_id"].map(_to_int).map(canonical_by_id)
                identity_mask = row_identity == global_id
            elif global_id_from_statistics and "global_id" in frame.columns:
                identity_mask = frame["global_id"].fillna("").astype(str).str.strip() == global_id
            else:
                # A stale statistic-level ID is not a canonical identity source.
                # In older data contracts, use the player's resolved internal-ID
                # set when Players has no global_id mapping.
                identity_mask = frame["player_id"].map(_to_int).isin(identity_ids)
        else:
            identity_mask = frame["player_id"].map(_to_int).isin(identity_ids)
        # A player can move competitions between seasons. For a generic
        # cross-context profile, include this season and the immediately previous
        # season so one league's newly-started season does not hide another
        # league's latest completed context (e.g. EL 2025 alongside ITA1 2026).
        latest_context_start = max(2000, int(season) - 1)
        mask = (
            identity_mask
            & (frame["competition"].map(normalize_competition) == normalize_competition(competition))
            & (frame["_year"] <= int(season))
            & (frame["_year"] >= latest_context_start)
        )
        if team_ids:
            if "team_id" not in frame.columns:
                return []
            allowed_team_ids = {_to_int(value) for value in team_ids}

            # A club can have one canonical global_id but distinct internal team
            # rows per league. Expand the requested team IDs to every team row
            # sharing that global identity before filtering PlayerCompetitionStats.
            teams = self.data.get("teams", pd.DataFrame())
            if not teams.empty and {"id", "global_id"} <= set(teams.columns):
                selected_globals = {
                    str(row.get("global_id")).strip()
                    for row in teams.to_dict("records")
                    if _to_int(row.get("id")) in allowed_team_ids and str(row.get("global_id", "")).strip()
                }
                if selected_globals:
                    allowed_team_ids.update(
                        _to_int(row.get("id"))
                        for row in teams.to_dict("records")
                        if str(row.get("global_id", "")).strip() in selected_globals
                        and row.get("id") is not None
                    )

            mask &= frame["team_id"].map(_to_int).isin(allowed_team_ids)
        values = pd.to_numeric(frame.loc[mask, "league_id"], errors="coerce").dropna().astype(int).drop_duplicates().tolist()
        return sorted({_to_int(value) for value in values})

    def _player_intelligence(self, spec, players, teams, source_league, target_league):
        if not players:
            raise ValueError("player is required")
        player_meta = self.data.get("player_dict", {}).get(_to_int(players[0]), {})
        player_global_id = str(player_meta.get("global_id", "")).strip() if isinstance(player_meta, dict) else ""
        parameters = spec.get("parameters", {}) or {}
        raw_keys = parameters.get("question_keys")
        if isinstance(raw_keys, (list, tuple)):
            keys = [str(item).strip().lower() for item in raw_keys if str(item).strip()]
        else:
            keys = [str(parameters.get("question_key", "current_level")).strip().lower()]
        keys = list(dict.fromkeys(keys))[:8]

        bundles = {
            "current_level": ("player_competition", "model_evidence", "metric_explanation"),
            "why_performing": ("performance_decomposition", "metric_explanation"),
            "performance_attribution": (
                "performance_decomposition",
                "role_analysis",
                "team_usage_analysis",
                "causal_team_effect",
                "metric_explanation",
            ),
            "change_vs_last_season": ("performance_decomposition", "role_analysis", "metric_explanation"),
            "real_improvement": ("performance_decomposition", "metric_explanation"),
            "current_role": ("role_analysis",),
            "role_fit": ("role_analysis", "performance_decomposition"),
            "team_usage": (
                "role_analysis",
                "performance_decomposition",
                "team_usage_analysis",
                "metric_explanation",
            ),
            "stability": ("performance_stability",),
            "potential": ("potential_synthesis", "age_trajectory"),
            "regression_risk": ("regression_risk",),
            "team_counterfactual": ("player_team",),
            "shot_profile": (
                "performance_decomposition",
                "shooting_decomposition",
                "metric_explanation",
            ),
            "defensive_reason": (
                "performance_decomposition",
                "role_analysis",
                "defensive_decomposition",
                "metric_explanation",
            ),
            "clutch_value": ("clutch_analysis",),
            "causal_team_effect": ("causal_team_effect",),
        }
        selected_bundles = []
        for key in keys:
            scenarios = bundles.get(key)
            if scenarios is None:
                raise ValueError(f"unsupported Player Intelligence question_key: {key}")
            selected_bundles.extend(scenarios)

        # Every Player Intelligence answer gets the canonical 1–100 BB-Rating
        # as common context. Never substitute the source-statistics "rating"
        # field for the actual BB-Rating engine output.
        selected_bundles.append("model_evidence")
        scenarios = tuple(dict.fromkeys(selected_bundles))

        # When no league was explicitly requested, a canonical player identity
        # may have multiple current league contexts. Player Intelligence owns
        # that context discovery and evaluates the selected evidence per league.
        # cross_context=true is an explicit Chat V3 contract: ignore any
        # accidentally inherited source league and discover every matching
        # competition context for the selected canonical player.
        cross_context = bool(parameters.get("cross_context", False))
        effective_source_league = None if cross_context else source_league
        context_leagues = self._player_intelligence_context_leagues(
            spec,
            int(players[0]),
            int(spec["season"]),
            normalize_competition(spec.get("competition", "RS")),
            effective_source_league,
            team_ids=teams,
        )
        if cross_context:
            source_league = None
        if source_league is None and len(context_leagues) == 1:
            source_league = context_leagues[0]
        if source_league is None and len(context_leagues) > 1:
            dispatch_multi = {
                "player_competition": self._player_competition,
                "model_evidence": self._model_evidence,
                "performance_decomposition": self._performance_decomposition,
                "metric_explanation": self._metric_explanation,
                "role_analysis": self._role_analysis,
                "performance_stability": self._performance_stability,
                "team_usage_analysis": self._team_usage_analysis,
                "regression_risk": self._regression_risk,
                "potential_synthesis": self._potential_synthesis,
                "shooting_decomposition": self._shooting_decomposition,
                "defensive_decomposition": self._defensive_decomposition,
                "age_trajectory": self._age_trajectory,
                "player_team": self._player_team,
                "clutch_analysis": self._clutch_analysis,
                "causal_team_effect": self._causal_team_effect,
            }
            contexts = []
            for league_id in context_leagues:
                context_analyses = {}
                context_teams = list(teams)
                if not context_teams and "team_usage_analysis" in scenarios:
                    try:
                        player_rows = self._player_rows(
                            players[0], league_id, normalize_competition(spec.get("competition", "RS")),
                            int(spec["season"]),
                        )
                        if not player_rows.empty:
                            inferred_team = _to_int(player_rows.iloc[-1].get("team_id"))
                            if inferred_team is not None:
                                context_teams = [inferred_team]
                    except (ValueError, KeyError, TypeError):
                        pass
                for name in scenarios:
                    if name == "compatibility":
                        continue
                    try:
                        context_analyses[name] = dispatch_multi[name](
                            spec, players, context_teams, league_id, target_league
                        )
                    except (ValueError, KeyError) as exc:
                        context_analyses[name] = {"available": False, "reason": str(exc)}
                season_comparison = {
                    "available": False,
                    "reason": "Season-over-season comparison is unavailable in this league context.",
                }
                decomposition = context_analyses.get("performance_decomposition")
                if isinstance(decomposition, dict):
                    decomposition_result = decomposition.get("result")
                    if isinstance(decomposition_result, dict):
                        previous = decomposition_result.get("previous") or {}
                        current = decomposition_result.get("current") or {}
                        previous_team_id = previous.get("team_id")
                        current_team_id = current.get("team_id")
                        previous_team_id = (
                            _to_int(previous_team_id)
                            if previous_team_id is not None
                            else None
                        )
                        current_team_id = (
                            _to_int(current_team_id)
                            if current_team_id is not None
                            else None
                        )
                        previous_year = decomposition_result.get("previous_season")
                        current_year = decomposition_result.get("current_season")
                        previous_bb_rating = (
                            self._bb_rating_for_season(
                                player_global_id, league_id, int(previous_year),
                                normalize_competition(spec.get("competition", "RS")),
                            )
                            if previous_year is not None else None
                        )
                        current_bb_rating = (
                            self._bb_rating_for_season(
                                player_global_id, league_id, int(current_year),
                                normalize_competition(spec.get("competition", "RS")),
                            )
                            if current_year is not None else None
                        )
                        season_comparison = {
                            "available": previous_year is not None and current_year is not None,
                            "league": self._league_name(league_id),
                            "league_key": self._league_key(league_id),
                            "previous_season": previous_year,
                            "current_season": current_year,
                            # Public-facing comparisons use the same BB-Rating engine
                            # as the current score; source-statistical ratings stay internal.
                            "previous_bb_rating": previous_bb_rating,
                            "current_bb_rating": current_bb_rating,
                            "bb_rating_delta": (
                                current_bb_rating - previous_bb_rating
                                if previous_bb_rating is not None and current_bb_rating is not None
                                else None
                            ),
                            "bb_rating_contribution_decomposition": (
                                decomposition_result.get("bb_rating_contribution_decomposition")
                                if isinstance(decomposition_result.get("bb_rating_contribution_decomposition"), dict)
                                else {"available": False}
                            ),
                            "current_season_status": str(
                                decomposition_result.get("current_season_status", "unknown")
                            ),
                            "is_provisional": bool(decomposition_result.get("is_provisional", False)),
                            "previous_stats": {
                                key: round(_finite(previous.get(key)), 2)
                                for key in ("points", "assists", "rebounds", "minutes_per_game")
                                if previous.get(key) is not None and math.isfinite(_finite(previous.get(key)))
                            },
                            "current_stats": {
                                key: round(_finite(current.get(key)), 2)
                                for key in ("points", "assists", "rebounds", "minutes_per_game")
                                if current.get(key) is not None and math.isfinite(_finite(current.get(key)))
                            },
                            "previous_team": (
                                self._team_name(previous_team_id)
                                if previous_team_id is not None
                                else None
                            ),
                            "current_team": (
                                self._team_name(current_team_id)
                                if current_team_id is not None
                                else None
                            ),
                        }
                context_season = int(spec["season"])
                competition_layer = context_analyses.get("player_competition")
                if isinstance(competition_layer, dict):
                    competition_result = competition_layer.get("result")
                    if isinstance(competition_result, dict):
                        latest_season = competition_result.get("latest_season")
                        if latest_season is not None:
                            try:
                                context_season = int(latest_season)
                            except (TypeError, ValueError):
                                pass

                contexts.append({
                    "league": self._league_name(league_id),
                    "league_key": self._league_key(league_id),
                    "season": context_season,
                    "analyses": context_analyses,
                    "season_comparison": season_comparison,
                })

            season_comparisons = [
                item["season_comparison"]
                for item in contexts
                if item.get("season_comparison", {}).get("available")
            ]
            return {
                "result": {
                    "player": self._player_name(players[0]),
                    "question_key": keys[0] if len(keys) == 1 else None,
                    "question_keys": keys,
                    "context": None,
                    "contexts": contexts,
                    "season_comparisons": season_comparisons,
                    "answer_mode": "multi_context_synthesis",
                },
                "evidence": [
                    {"type": "question_analysis_registry", "question_keys": keys},
                    {"type": "league_contexts", "count": len(contexts)},
                    {
                        "type": "composed_analysis_layers",
                        "count": sum(len(item["analyses"]) for item in contexts),
                    },
                ],
                "support": {
                    "method": "player_intelligence_multi_context_evidence_composition",
                    "samples": len(contexts),
                    "confidence": "medium",
                },
                "limitations": [
                    "Player Intelligence compone le evidenze separatamente per ogni contesto di lega; non fonde automaticamente metriche appartenenti a leghe diverse."
                ],
            }

        dispatch = {
            "player_competition": self._player_competition,
            "model_evidence": self._model_evidence,
            "performance_decomposition": self._performance_decomposition,
            "metric_explanation": self._metric_explanation,
            "role_analysis": self._role_analysis,
            "performance_stability": self._performance_stability,
            "team_usage_analysis": self._team_usage_analysis,
            "regression_risk": self._regression_risk,
            "potential_synthesis": self._potential_synthesis,
            "shooting_decomposition": self._shooting_decomposition,
            "defensive_decomposition": self._defensive_decomposition,
            "age_trajectory": self._age_trajectory,
            "player_team": self._player_team,
            "clutch_analysis": self._clutch_analysis,
            "causal_team_effect": self._causal_team_effect,
        }
        analysis_teams = list(teams)
        if not analysis_teams and "team_usage_analysis" in scenarios and source_league is not None:
            try:
                player_rows = self._player_rows(
                    players[0], source_league, normalize_competition(spec.get("competition", "RS")),
                    int(spec["season"]),
                )
                if not player_rows.empty:
                    inferred_team = _to_int(player_rows.iloc[-1].get("team_id"))
                    if inferred_team is not None:
                        analysis_teams = [inferred_team]
            except (ValueError, KeyError, TypeError):
                pass

        analyses = {}
        limitations = [
            "Player Intelligence compone evidenze descrittive e predittive esistenti; non trasforma una correlazione in causalità."
        ]
        for name in scenarios:
            if name == "compatibility":
                continue
            fn = dispatch[name]
            try:
                payload = fn(spec, players, analysis_teams, source_league, target_league)
            except (ValueError, KeyError) as exc:
                payload = {"available": False, "reason": str(exc)}
            analyses[name] = payload
        return {
            "result": {
                "player": self._player_name(players[0]),
                "question_key": keys[0] if len(keys) == 1 else None,
                "question_keys": keys,
                "context": self._intelligence_context(spec, players, source_league) if "current_level" in keys else None,
                "analyses": analyses,
                "answer_mode": "contextual_synthesis",
            },
            "evidence": [
                {"type": "question_analysis_registry", "question_keys": keys},
                {"type": "composed_analysis_layers", "count": len(analyses)},
            ],
            "support": {
                "method": "player_intelligence_evidence_composition",
                "samples": len(analyses),
                "confidence": "medium",
            },
            "limitations": limitations,
        }

    # ------------------------------------------------------------------
    # Team impact / replacement / fit searches
    # ------------------------------------------------------------------
    def _rotation_ratings(self, team_id: int, league_id: int, competition: str, season: int) -> list[tuple[int, float]]:
        frame = self.data.get("player_stats", pd.DataFrame()).copy()
        if frame.empty:
            return []
        frame["_year"] = frame["season"].map(_year)
        rows = frame[
            (frame["team_id"].map(_to_int) == _to_int(team_id))
            & (frame["league_id"].map(_to_int) == _to_int(league_id))
            & (frame["competition"].map(normalize_competition) == competition)
            & (frame["_year"] == season)
        ]
        valid = rows.loc[rows["rating"].notna(), ["player_id", "rating"]]
        result = [
            (_to_int(player_id), _finite(rating))
            for player_id, rating in valid.itertuples(index=False, name=None)
        ]
        return sorted(result, key=lambda item: item[1], reverse=True)

    def _team_roster_size(
        self, team_id: int, league_id: int, competition: str, season: int
    ) -> int:
        relations = self.data.get("team_player_relations", pd.DataFrame())
        if isinstance(relations, pd.DataFrame) and not relations.empty and {
            "team_id", "player_id", "season"
        }.issubset(relations.columns):
            relation_year = relations["season"].map(_year)
            selected = relations[
                (relations["team_id"].map(_to_int) == _to_int(team_id))
                & (relation_year == int(season))
            ]
            if "league_id" in selected.columns:
                selected = selected[selected["league_id"].map(_to_int) == _to_int(league_id)]
            size = int(selected["player_id"].map(_to_int).dropna().nunique())
            if size > 0:
                return size

        stats = self.data.get("player_stats", pd.DataFrame())
        if not isinstance(stats, pd.DataFrame) or stats.empty or not {
            "team_id", "player_id", "league_id", "season", "competition"
        }.issubset(stats.columns):
            return 0
        stat_year = stats["season"].map(_year)
        rows = stats[
            (stats["team_id"].map(_to_int) == _to_int(team_id))
            & (stats["league_id"].map(_to_int) == _to_int(league_id))
            & (stats["competition"].map(normalize_competition) == normalize_competition(competition))
            & (stat_year == int(season))
        ]
        return int(rows["player_id"].map(_to_int).dropna().nunique())

    def _team_acquisition_forecast(
        self,
        team_id: int,
        league_id: int,
        competition: str,
        season: int,
        rotation_quality_delta: float,
        roster_size: int,
        impact_model: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return a fail-closed, walk-forward-validated acquisition estimate."""
        team_rows = self._team_rows(team_id, league_id, competition, season)
        if team_rows.empty or int(_year(team_rows.iloc[-1]["season"])) != int(season):
            return {
                "status": "team_context_unavailable",
                "reason": "Net Rating e roster della stagione target non sono disponibili.",
                "current_net_rtg": None,
                "impact": {"status": "team_context_unavailable", "available": False},
            }

        current_row = self._latest(team_rows)
        current_net = _finite(current_row.get("net_rtg"), float("nan"))
        if len(team_rows) < 2:
            return {
                "status": "team_history_unavailable",
                "reason": "Servono almeno due stagioni consecutive di Net Rating per impostare il forecast.",
                "current_net_rtg": current_net if math.isfinite(current_net) else None,
                "impact": {"status": "team_history_unavailable", "available": False},
            }
        prior_row = team_rows.iloc[-2]
        if int(_year(prior_row["season"])) != int(season) - 1:
            return {
                "status": "team_history_gap",
                "reason": "Manca la stagione immediatamente precedente per calcolare il trend della squadra.",
                "current_net_rtg": current_net if math.isfinite(current_net) else None,
                "impact": {"status": "team_history_gap", "available": False},
            }
        prior_net = _finite(prior_row.get("net_rtg"), float("nan"))
        if not math.isfinite(current_net) or not math.isfinite(prior_net):
            return {
                "status": "team_net_rating_unavailable",
                "reason": "Net Rating mancante nella serie storica della squadra.",
                "current_net_rtg": None,
                "impact": {"status": "team_net_rating_unavailable", "available": False},
            }

        prior_change = current_net - prior_net
        model = impact_model if isinstance(impact_model, dict) else fit_acquisition_impact_model(
            self.data, league_id, competition, through_season=season
        )
        transaction_turnover = min(1.0, 2.0 / max(1, int(roster_size)))
        impact = predict_acquisition_impact(
            model,
            roster_quality_delta=float(rotation_quality_delta),
            transaction_turnover_delta=transaction_turnover,
            prior_net_rtg=current_net,
            prior_net_rtg_change=prior_change,
        )
        return {
            "status": str(model.get("status", "uncalibrated")),
            "reason": str(model.get("reason", "")),
            "current_net_rtg": current_net,
            "target_season": int(season) + 1,
            "roster_size": int(roster_size),
            "rotation_quality_delta": round(float(rotation_quality_delta), 4),
            "transaction_turnover_delta": round(transaction_turnover, 4),
            "model": {
                "status": str(model.get("status", "uncalibrated")),
                "reason": str(model.get("reason", "")),
                "method": str(model.get("method", "")),
                "training_samples": int(model.get("training_samples", 0)),
                "training_seasons": int(model.get("training_seasons", 0)),
                "validation": model.get("validation", {}),
            },
            "impact": impact,
        }

    def _team_add_player(self, spec, players, teams, source_league, target_league):
        if not players or not teams:
            raise ValueError("player and team are required")
        target_league = target_league or source_league
        source_league = source_league or target_league
        if target_league is None or source_league is None:
            raise ValueError("league context is required")
        competition = normalize_competition(spec.get("target_competition") or spec["competition"])
        season = int(spec["season"])
        raw_parameters = spec.get("parameters", {})
        parameters = raw_parameters if isinstance(raw_parameters, dict) else {}
        player_source_season = int(parameters.get("player_season", season))
        target_season = int(parameters.get("target_season", season + 1))
        if target_season != season + 1:
            raise ValueError(
                "Acquisition impact is a one-season team forecast: target_season must equal "
                "the target team's context season plus one."
            )
        if target_season <= player_source_season:
            raise ValueError("target_season must be later than player_season")
        # Keep the player's source cutoff separate from the team's baseline season.
        # Only an explicit source/target pair is used; no transaction horizon is guessed.
        projection_spec = {
            **spec,
            "parameters": {
                **parameters,
                "player_season": player_source_season,
                "team_context_season": season,
                "target_season": target_season,
            },
        }
        projection = self._project_player_for_team(
            projection_spec, players[0], teams[0], source_league, target_league
        )
        rotation = self._rotation_ratings(teams[0], target_league, competition, season)
        if len(rotation) < 5:
            raise ValueError("Target team needs at least five rotation ratings for an acquisition what-if")
        if any(self._same_player_identity(pid, players[0]) for pid, _ in rotation):
            raise ValueError(
                "The incoming player already belongs to the target team's observed rotation "
                "under the same canonical player identity"
            )
        top = rotation[:8]
        before = float(np.mean([rating for _, rating in top]))
        incoming = projection["rating"]
        replaced = min(top, key=lambda item: item[1])
        after_values = [rating for pid, rating in top if pid != replaced[0]] + [incoming]
        after = float(np.mean(after_values))
        observed_roster_size = self._team_roster_size(teams[0], target_league, competition, season)
        roster_size = observed_roster_size or int(len({pid for pid, _ in rotation}))
        roster_size_source = (
            "team_player_relations"
            if observed_roster_size > 0
            else "observed_rotation_stats_fallback"
        )
        forecast = self._team_acquisition_forecast(
            teams[0], target_league, competition, season,
            rotation_quality_delta=after - before, roster_size=roster_size,
        )
        impact = forecast.get("impact", {}) if isinstance(forecast.get("impact"), dict) else {}
        estimate_available = bool(impact.get("available"))
        current_net = forecast.get("current_net_rtg")
        net_change_with = impact.get("predicted_team_net_rating_change_with_acquisition") if estimate_available else None
        net_change_without = impact.get("predicted_team_net_rating_change_without_acquisition") if estimate_available else None
        estimated_after = (
            float(current_net) + float(net_change_with)
            if estimate_available and current_net is not None and net_change_with is not None else None
        )
        limitations = [
            "L'impatto stimato è un'associazione osservazionale ricavata da transizioni storiche di roster; non identifica l'effetto causale del singolo acquisto.",
            "Il forecast considera la qualità relativa della rotazione, il turnover storico e il Net Rating precedente; non modella direttamente infortuni, minuti promessi, compatibilità nello spogliatoio o decisioni dell'allenatore.",
        ]
        if not estimate_available:
            limitations.append(
                "Nessun valore numerico dell'impatto viene pubblicato perché il modello storico non ha superato i requisiti minimi di validazione: "
                + str(forecast.get("reason") or impact.get("reason") or "validazione non disponibile")
            )
        return {
            "result": {
                "team": self._team_name(teams[0]),
                "player": self._player_name(players[0]),
                "competition": competition,
                "source_season": player_source_season,
                "team_context_season": int(season),
                "target_season": target_season,
                "projected_player_rating": round(incoming, 3),
                "rotation_rating_before": round(before, 3),
                "rotation_rating_after": round(after, 3),
                "rotation_delta": round(after - before, 3),
                "replacement_level_rating": round(replaced[1], 3),
                "team_net_rating_before": round(float(current_net), 3) if current_net is not None else None,
                "acquisition_impact_status": str(impact.get("status", forecast.get("status", "uncalibrated"))),
                "estimated_net_rating_delta": impact.get("estimated_incremental_net_rating") if estimate_available else None,
                "estimated_net_rating_delta_interval_90": impact.get("incremental_net_rating_interval_90") if estimate_available else None,
                "predicted_team_net_rating_change_without_acquisition": net_change_without,
                "predicted_team_net_rating_change_with_acquisition": net_change_with,
                "predicted_team_net_rating_change_interval_80": impact.get("predicted_team_net_rating_change_interval_80") if estimate_available else None,
                "estimated_net_rating_after": round(estimated_after, 3) if estimated_after is not None else None,
                "impact_model": forecast.get("model", {
                    "status": forecast.get("status"),
                    "reason": forecast.get("reason"),
                }),
                "player_projection": projection["analysis"]["result"],
                "applied_player_context": dict(
                    projection["analysis"]["result"].get("applied_player_context", {})
                ),
                "scenario_assumptions": {
                    "player_source_season": player_source_season,
                    "team_context_season": int(season),
                    "target_season": target_season,
                    "user_supplied_player_overrides": dict(
                        projection["analysis"]["result"].get("applied_player_context", {})
                    ),
                    "injuries_contracts_salary_inferred": False,
                },
                "roster_modeling": {
                    "roster_size": int(roster_size),
                    "roster_size_source": roster_size_source,
                    "observed_rotation_players": int(len(rotation)),
                    "modeled_core_rotation_players": int(len(top)),
                    "core_rotation_rule": "top_eight_observed_rotation_players",
                    "injuries_or_availability": "not_modeled",
                    "contracts_and_salary": "not_modeled",
                    "coach_rotation_and_guaranteed_minutes": "not_modeled",
                    "lineup_complementarity": "not_modeled",
                },
            },
            "evidence": [
                {"type": "historical_roster_transitions", "count": int(forecast.get("model", {}).get("training_samples", 0))},
                {"type": "walk_forward_validation_predictions", "count": int(forecast.get("model", {}).get("validation", {}).get("samples", 0))},
                {"type": "rotation_players", "count": len(top)},
            ],
            "support": {
                "method": "walk_forward_validated_acquisition_impact" if estimate_available else "acquisition_impact_not_validated",
                "samples": int(forecast.get("model", {}).get("training_samples", 0)),
                "confidence": _confidence(int(forecast.get("model", {}).get("validation", {}).get("samples", 0))) if estimate_available else "low",
            },
            "limitations": limitations,
        }

    def _team_replace_player(self, spec, players, teams, source_league, target_league):
        if len(players) < 2 or not teams:
            raise ValueError("incoming player, outgoing player and team are required")
        target_league = target_league or source_league
        source_league = source_league or target_league
        if target_league is None or source_league is None:
            raise ValueError("league context is required")
        competition = normalize_competition(spec.get("target_competition") or spec["competition"])
        season = int(spec["season"])
        raw_parameters = spec.get("parameters", {})
        parameters = raw_parameters if isinstance(raw_parameters, dict) else {}
        player_source_season = int(parameters.get("player_season", season))
        target_season = int(parameters.get("target_season", season + 1))
        if target_season != season + 1:
            raise ValueError(
                "Acquisition impact is a one-season team forecast: target_season must equal "
                "the target team's context season plus one."
            )
        if target_season <= player_source_season:
            raise ValueError("target_season must be later than player_season")
        # Keep the player's source cutoff separate from the team's baseline season.
        # Only an explicit source/target pair is used; no transaction horizon is guessed.
        projection_spec = {
            **spec,
            "parameters": {
                **parameters,
                "player_season": player_source_season,
                "team_context_season": season,
                "target_season": target_season,
            },
        }
        projection = self._project_player_for_team(
            projection_spec, players[0], teams[0], source_league, target_league
        )
        rotation = self._rotation_ratings(teams[0], target_league, competition, season)
        if len(rotation) < 5:
            raise ValueError("Target team needs at least five rotation ratings for a replacement what-if")
        outgoing_requested_id = _to_int(players[1])
        incoming_id = _to_int(players[0])
        outgoing_matches = [
            (pid, rating)
            for pid, rating in rotation
            if self._same_player_identity(pid, outgoing_requested_id)
        ]
        if len(outgoing_matches) != 1:
            if not outgoing_matches:
                raise ValueError("Outgoing player is not in the target context rotation")
            raise ValueError(
                "Outgoing player resolves to multiple roster rows; refusing an ambiguous replacement"
            )
        outgoing_id, outgoing = outgoing_matches[0]
        if self._same_player_identity(incoming_id, outgoing_id):
            raise ValueError(
                "Incoming and outgoing players resolve to the same canonical player identity"
            )
        if any(self._same_player_identity(pid, incoming_id) for pid, _ in rotation):
            raise ValueError(
                "The incoming player is already in the target team's observed rotation "
                "under the same canonical player identity"
            )
        top = rotation[:8]
        if not any(self._same_player_identity(pid, outgoing_id) for pid, _ in top):
            raise ValueError("Outgoing player is outside the top-eight modeled rotation")
        before = float(np.mean([rating for _, rating in top]))
        values = [
            rating for pid, rating in top
            if not self._same_player_identity(pid, outgoing_id)
        ]
        values.append(projection["rating"])
        after = float(np.mean(values))
        relations = self.data.get("team_player_relations", pd.DataFrame())
        roster_size = 0
        if isinstance(relations, pd.DataFrame) and not relations.empty and {
            "team_id", "player_id", "season"
        }.issubset(relations.columns):
            relation_year = relations["season"].map(_year)
            selected = relations[
                (relations["team_id"].map(_to_int) == _to_int(teams[0]))
                & (relation_year == season)
            ]
            roster_size = int(selected["player_id"].map(_to_int).dropna().nunique())
        roster_size_source = "team_player_relations" if roster_size > 0 else "observed_rotation_stats_fallback"
        if roster_size == 0:
            roster_size = int(len({pid for pid, _ in rotation}))
        forecast = self._team_acquisition_forecast(
            teams[0], target_league, competition, season,
            rotation_quality_delta=after - before, roster_size=roster_size,
        )
        impact = forecast.get("impact", {}) if isinstance(forecast.get("impact"), dict) else {}
        estimate_available = bool(impact.get("available"))
        current_net = forecast.get("current_net_rtg")
        net_change_with = impact.get("predicted_team_net_rating_change_with_acquisition") if estimate_available else None
        net_change_without = impact.get("predicted_team_net_rating_change_without_acquisition") if estimate_available else None
        estimated_after = (
            float(current_net) + float(net_change_with)
            if estimate_available and current_net is not None and net_change_with is not None else None
        )
        limitations = [
            "L'impatto stimato è un'associazione osservazionale ricavata da transizioni storiche di roster; non identifica l'effetto causale del singolo acquisto.",
            "Il forecast considera la qualità relativa della rotazione, il turnover storico e il Net Rating precedente; non modella direttamente infortuni, minuti promessi, compatibilità nello spogliatoio o decisioni dell'allenatore.",
        ]
        if not estimate_available:
            limitations.append(
                "Nessun valore numerico dell'impatto viene pubblicato perché il modello storico non ha superato i requisiti minimi di validazione: "
                + str(forecast.get("reason") or impact.get("reason") or "validazione non disponibile")
            )
        return {
            "result": {
                "team": self._team_name(teams[0]),
                "incoming_player": self._player_name(players[0]),
                "outgoing_player": self._player_name(players[1]),
                "source_season": player_source_season,
                "team_context_season": int(season),
                "target_season": target_season,
                "incoming_rating": round(projection["rating"], 3),
                "outgoing_rating": round(outgoing, 3),
                "rotation_delta": round(after - before, 3),
                "acquisition_impact_status": str(impact.get("status", forecast.get("status", "uncalibrated"))),
                "estimated_net_rating_delta": impact.get("estimated_incremental_net_rating") if estimate_available else None,
                "estimated_net_rating_delta_interval_90": impact.get("incremental_net_rating_interval_90") if estimate_available else None,
                "predicted_team_net_rating_change_without_acquisition": net_change_without,
                "predicted_team_net_rating_change_with_acquisition": net_change_with,
                "predicted_team_net_rating_change_interval_80": impact.get("predicted_team_net_rating_change_interval_80") if estimate_available else None,
                "estimated_net_rating_after": round(estimated_after, 3) if estimated_after is not None else None,
                "impact_model": forecast.get("model", {
                    "status": forecast.get("status"),
                    "reason": forecast.get("reason"),
                }),
                "applied_player_context": dict(
                    projection["analysis"]["result"].get("applied_player_context", {})
                ),
                "scenario_assumptions": {
                    "player_source_season": player_source_season,
                    "team_context_season": int(season),
                    "target_season": target_season,
                    "user_supplied_player_overrides": dict(
                        projection["analysis"]["result"].get("applied_player_context", {})
                    ),
                    "injuries_contracts_salary_inferred": False,
                },
                "roster_modeling": {
                    "roster_size": int(roster_size),
                    "roster_size_source": roster_size_source,
                    "observed_rotation_players": int(len(rotation)),
                    "modeled_core_rotation_players": int(len(top)),
                    "core_rotation_rule": "top_eight_observed_rotation_players",
                    "injuries_or_availability": "not_modeled",
                    "contracts_and_salary": "not_modeled",
                    "coach_rotation_and_guaranteed_minutes": "not_modeled",
                    "lineup_complementarity": "not_modeled",
                },
            },
            "evidence": [
                {"type": "historical_roster_transitions", "count": int(forecast.get("model", {}).get("training_samples", 0))},
                {"type": "walk_forward_validation_predictions", "count": int(forecast.get("model", {}).get("validation", {}).get("samples", 0))},
                {"type": "rotation_players", "count": len(top)},
            ],
            "support": {
                "method": "walk_forward_validated_acquisition_impact" if estimate_available else "acquisition_impact_not_validated",
                "samples": int(forecast.get("model", {}).get("training_samples", 0)),
                "confidence": _confidence(int(forecast.get("model", {}).get("validation", {}).get("samples", 0))) if estimate_available else "low",
            },
            "limitations": limitations,
        }


    def _project_player_for_team(self, spec, player_id: int, team_id: int, source_league: int, target_league: int) -> dict[str, Any]:
        result = self._player_team(spec, [player_id], [team_id], source_league, target_league)
        payload = result["result"]
        rating = payload.get("predicted_rating", payload.get("projected_rating"))
        return {"rating": float(rating), "analysis": result}

    def _best_team_fit(self, spec, players, teams, source_league, target_league):
        del teams
        if not players:
            raise ValueError("player is required")
        target_league = target_league or source_league
        source_league = source_league or target_league
        if target_league is None or source_league is None:
            raise ValueError("league context is required")
        candidates = self.data.get("teams", pd.DataFrame())
        candidates = candidates[candidates["league_id"].map(_to_int) == _to_int(target_league)]
        results = []
        for row in candidates.head(80).to_dict("records"):
            tid = _to_int(row["id"])
            try:
                analysis = self._player_team(spec, players, [tid], source_league, target_league)
                payload = analysis["result"]
                rating = payload.get("predicted_rating", payload.get("projected_rating"))
                results.append({"team": self._team_name(tid), "rating": float(rating), "method": analysis["support"].get("method")})
            except (ValueError, RuntimeError):
                continue
        results.sort(key=lambda row: row["rating"], reverse=True)
        return {"result": {"player": self._player_name(players[0]), "target_league": self._league_name(target_league), "teams": results[: int(spec.get("top_n", 5))]}, "evidence": [{"type": "teams_evaluated", "count": len(results)}], "support": {"method": "scenario_rank", "samples": len(results), "confidence": _confidence(len(results))}, "limitations": []}

    def _best_player_fit(self, spec, players, teams, source_league, target_league):
        del players
        if not teams:
            raise ValueError("team is required")
        target_league = target_league or source_league
        if target_league is None:
            raise ValueError("target league is required")
        season, competition = int(spec["season"]), normalize_competition(spec.get("target_competition") or spec["competition"])
        stats = self.data.get("player_stats", pd.DataFrame()).copy()
        stats["_year"] = stats["season"].map(_year)
        candidates = stats[(stats["league_id"].map(_to_int) == _to_int(target_league)) & (stats["competition"].map(normalize_competition) == competition) & (stats["_year"] == season)].copy()
        if "rating" in candidates.columns:
            candidates = candidates.sort_values("rating", ascending=False).head(120)
        results = []
        for pid in candidates["player_id"].map(_to_int).drop_duplicates().tolist():
            try:
                analysis = self._player_team(spec, [pid], teams, target_league, target_league)
                rating = analysis["result"]["predicted_rating"]
                results.append({"player": self._player_name(pid), "rating": float(rating)})
            except (ValueError, RuntimeError):
                continue
        results.sort(key=lambda row: row["rating"], reverse=True)
        return {"result": {"team": self._team_name(teams[0]), "competition": competition, "players": results[: int(spec.get("top_n", 5))]}, "evidence": [{"type": "players_evaluated", "count": len(results)}], "support": {"method": "strict_ensemble_rank", "samples": len(results), "confidence": _confidence(len(results))}, "limitations": []}

    def _player_scouting(self, spec, players, teams, source_league, target_league):
        """Rank a league-scoped player pool against explicit scouting filters and archetypes.

        This is a transparent percentile-based fit score, not a trained prediction
        or a replacement for BB-Rating. Filters are strict; unavailable identity
        fields never silently satisfy nationality/age requirements.
        """
        del players
        parameters = spec.get("parameters", {}) or {}
        league_id = target_league if target_league is not None else source_league
        if league_id is None:
            raise ValueError("source_league or target_league is required to keep candidate comparisons in one league")
        season = int(spec["season"])
        competition = normalize_competition(spec.get("target_competition") or spec["competition"])
        archetype = str(parameters.get("archetype", "balanced")).strip().lower()
        archetype_metrics = ARCHETYPE_METRICS
        if archetype not in archetype_metrics:
            raise ValueError(
                f"unsupported scouting archetype {archetype!r}; "
                f"choose from {sorted(archetype_metrics)}"
            )

        stats = self.data.get("player_stats", pd.DataFrame()).copy()
        if stats.empty:
            raise ValueError("Player competition statistics are unavailable")
        required = {"player_id", "league_id", "season", "competition"}
        if not required.issubset(stats.columns):
            raise ValueError("Canonical player statistics are missing required columns")
        stats["_year"] = stats["season"].map(_year)
        pool = stats[
            (stats["league_id"].map(_to_int) == _to_int(league_id))
            & (stats["competition"].map(normalize_competition) == competition)
            & (stats["_year"] == season)
        ].copy()
        if pool.empty:
            raise ValueError("No player scouting pool exists for the requested league, season and competition")

        # Resolve duplicate team rows to one candidate observation per player.
        sort_cols = [column for column in ("games_played", "minutes_per_game", "rating") if column in pool.columns]
        if sort_cols:
            pool = pool.sort_values(sort_cols, ascending=[False] * len(sort_cols))
        pool = pool.drop_duplicates(subset=["player_id"], keep="first").copy()

        requested_position = str(parameters.get("role", "") or "").strip().upper()
        nationality = str(parameters.get("nationality", "") or "").strip()
        age_range = parameters.get("age_range")
        min_age = parameters.get("min_age")
        max_age = parameters.get("max_age")
        if isinstance(age_range, (list, tuple)) and len(age_range) == 2:
            min_age = age_range[0] if min_age is None else min_age
            max_age = age_range[1] if max_age is None else max_age
        min_games = int(parameters.get("min_games", 5))
        min_minutes = float(parameters.get("min_minutes_per_game", 0.0))
        if min_games < 0 or min_games > 82 or min_minutes < 0 or min_minutes > 48:
            raise ValueError("min_games must be 0..82 and min_minutes_per_game must be 0..48")
        if min_age is not None and not 16 <= int(min_age) <= 50:
            raise ValueError("min_age must be between 16 and 50")
        if max_age is not None and not 16 <= int(max_age) <= 50:
            raise ValueError("max_age must be between 16 and 50")
        if min_age is not None and max_age is not None and int(min_age) > int(max_age):
            raise ValueError("min_age cannot exceed max_age")

        metadata = self.data.get("player_dict", {}) or {}
        accepted = []
        excluded_missing_identity = 0
        for row in pool.to_dict("records"):
            pid = _to_int(row.get("player_id"))
            meta = metadata.get(pid, {}) or {}
            position = str(meta.get("position", meta.get("ruolo", row.get("position", ""))) or "").upper()
            if requested_position and requested_position not in {part.strip() for part in position.replace("-", "/").split("/")}:
                continue
            player_nationality_raw = str(meta.get("nationality", meta.get("nationality_code", "")) or "").strip()
            player_nationality = normalize_nationality(player_nationality_raw)
            if nationality:
                if not player_nationality:
                    excluded_missing_identity += 1
                    continue
                if not nationality_matches(nationality, player_nationality_raw):
                    continue
            birth_date = meta.get("birth_date", meta.get("date_of_birth"))
            age = None
            try:
                age = season - int(str(birth_date)[:4])
            except (TypeError, ValueError):
                try:
                    age = int(meta.get("age"))
                except (TypeError, ValueError):
                    pass
            if min_age is not None or max_age is not None:
                if age is None:
                    excluded_missing_identity += 1
                    continue
                if min_age is not None and age < int(min_age):
                    continue
                if max_age is not None and age > int(max_age):
                    continue
            games = _finite(row.get("games_played"), 0)
            minutes = _finite(row.get("minutes_per_game"), 0)
            if games < min_games or minutes < min_minutes:
                continue
            accepted.append({**row, "_pid": pid, "_name": self._player_name(pid), "_position": position or None,
                             "_nationality": player_nationality or None, "_age": age})

        if not accepted:
            raise ValueError("No candidates match the scouting filters; verify role, nationality, age and minimum playing-time requirements")
        candidates = pd.DataFrame(accepted)
        metrics = archetype_metrics[archetype]
        weighted_metrics = [(metric, weight) for metric, weight in metrics.items() if metric in candidates.columns]
        if not weighted_metrics:
            raise ValueError("None of the metrics required by this scouting archetype are available")

        # Keep the individual scouting score and its metric evidence. When a team
        # is supplied, this score becomes one component of a separate roster-aware
        # score rather than being misrepresented as team fit by itself.
        percentile_values: dict[str, pd.Series] = {}
        for metric, weight in weighted_metrics:
            values = pd.to_numeric(candidates[metric], errors="coerce")
            if values.notna().sum() == 0:
                continue
            pct = values.rank(method="average", pct=True)
            if weight < 0:
                pct = 1.0 - pct
            percentile_values[metric] = pct
        if not percentile_values:
            raise ValueError("Scouting metrics are present but contain no usable values")
        scores = pd.Series(0.0, index=candidates.index)
        available_weight = pd.Series(0.0, index=candidates.index)
        metric_percentiles: dict[str, pd.Series] = {}
        for metric, weight in weighted_metrics:
            if metric not in percentile_values:
                continue
            pct = percentile_values[metric]
            magnitude = abs(weight)
            scores = scores.add(pct.fillna(0.0) * magnitude, fill_value=0.0)
            available_weight = available_weight.add(pct.notna().astype(float) * magnitude, fill_value=0.0)
            metric_percentiles[metric] = pct
        candidates["_scouting_fit_score"] = (
            scores / available_weight.replace(0, np.nan) * 100.0
        ).fillna(50.0).clip(0, 100)
        candidates["_fit_score"] = candidates["_scouting_fit_score"]

        target_team = self._team_name(teams[0]) if teams else None
        team_fit_status = "not_requested" if not teams else "unavailable"
        team_fit_reason = "Nessuna squadra target indicata." if not teams else ""
        roster_source = None
        roster_member_ids: set[int] = set()
        roster_stats = pd.DataFrame()
        roster_strengths: dict[str, float] = {}
        roster_needs: list[dict[str, Any]] = []
        position_depth: dict[str, int] = {}
        positional_needs: dict[str, float] = {}
        candidate_team_fit: dict[Any, dict[str, Any]] = {}
        total_complementarity_pairs = 0
        core_positions = ("PG", "SG", "SF", "PF", "C")

        def safe_season_year(value: Any) -> int | None:
            try:
                return _year(value)
            except (TypeError, ValueError, OverflowError):
                return None

        def position_tokens(value: Any) -> set[str]:
            raw = str(value or "").upper().replace("-", "/").replace(",", "/")
            tokens = {part.strip() for part in raw.split("/") if part.strip()}
            mapped: set[str] = set()
            for token in tokens:
                if token in core_positions:
                    mapped.add(token)
                elif token in {"G", "GUARD", "GUARDS"}:
                    mapped.update(("PG", "SG"))
                elif token in {"F", "FORWARD", "FORWARDS"}:
                    mapped.update(("SF", "PF"))
                elif token in {"C", "CENTER", "CENTRE"}:
                    mapped.add("C")
            return mapped

        def listed_position(player_id: int, fallback: Any = "") -> str:
            meta = metadata.get(_to_int(player_id), {}) or {}
            value = meta.get("position", meta.get("ruolo", fallback))
            return str(value or "").strip().upper()

        def unique_player_rows(frame: pd.DataFrame) -> pd.DataFrame:
            if frame.empty or "player_id" not in frame.columns:
                return frame.iloc[0:0].copy()
            ordered = frame.copy()
            order_columns = [
                column for column in ("games_played", "minutes_per_game", "rating")
                if column in ordered.columns
            ]
            if order_columns:
                ordered = ordered.sort_values(
                    order_columns, ascending=[False] * len(order_columns), na_position="last"
                )
            return ordered.drop_duplicates(subset=["player_id"], keep="first").copy()

        # Prefer the season-specific roster relation. PlayerCompetitionStats
        # supplies the same-context performance observations used in the fit.
        # If no season relation exists, fall back to players with observed stats
        # explicitly attached to this team; the response declares that fallback.
        if teams:
            team_id = _to_int(teams[0])
            raw_stats = self.data.get("player_stats", pd.DataFrame()).copy()
            context_stats = pd.DataFrame()
            exact_team_stats = pd.DataFrame()
            if not raw_stats.empty and {"player_id", "league_id", "season", "competition"}.issubset(raw_stats.columns):
                raw_stats["_year"] = raw_stats["season"].map(safe_season_year)
                stats_mask = (
                    (raw_stats["league_id"].map(_to_int) == _to_int(league_id))
                    & (raw_stats["competition"].map(normalize_competition) == competition)
                    & (raw_stats["_year"] == season)
                )
                context_stats = raw_stats[stats_mask].copy()
                if "team_id" in raw_stats.columns:
                    exact_team_stats = context_stats[
                        context_stats["team_id"].map(_to_int) == team_id
                    ].copy()

            relations = self.data.get("team_player_relations", pd.DataFrame())
            if (
                team_id is not None
                and isinstance(relations, pd.DataFrame)
                and not relations.empty
                and {"player_id", "team_id", "season"}.issubset(relations.columns)
            ):
                relation_rows = relations.copy()
                relation_rows["_year"] = relation_rows["season"].map(safe_season_year)
                relation_rows = relation_rows[
                    (relation_rows["team_id"].map(_to_int) == team_id)
                    & (relation_rows["_year"] == season)
                ]
                if not relation_rows.empty:
                    roster_member_ids.update(
                        pid for pid in relation_rows["player_id"].map(_to_int).tolist()
                        if pid is not None
                    )
                    roster_source = "season_roster_relations"

            observed_team_ids = {
                pid for pid in exact_team_stats.get("player_id", pd.Series(dtype=object)).map(_to_int).tolist()
                if pid is not None
            }
            if observed_team_ids:
                roster_member_ids.update(observed_team_ids)
                roster_source = (
                    "season_roster_relations_plus_observed_stats"
                    if roster_source == "season_roster_relations"
                    else "observed_player_competition_stats"
                )
            if roster_member_ids and not context_stats.empty:
                roster_stats = unique_player_rows(
                    context_stats[context_stats["player_id"].map(_to_int).isin(roster_member_ids)]
                )
                if "games_played" in roster_stats.columns:
                    appeared = pd.to_numeric(
                        roster_stats["games_played"], errors="coerce"
                    ).fillna(0) > 0
                    roster_stats = roster_stats[appeared].copy()
            if not roster_member_ids:
                team_fit_reason = "Il roster della squadra non è disponibile per la stagione richiesta."
            elif len(roster_stats) < 2:
                team_fit_reason = (
                    "Sono disponibili meno di due giocatori del roster con statistiche "
                    "nella stessa lega, stagione e competizione; il fit individuale resta disponibile."
                )
            else:
                has_authoritative_roster = roster_source in {
                    "season_roster_relations",
                    "season_roster_relations_plus_observed_stats",
                }
                has_full_statistics_coverage = len(roster_stats) >= len(roster_member_ids)
                if has_authoritative_roster and has_full_statistics_coverage:
                    team_fit_status = "available"
                else:
                    team_fit_status = "partial"
                    if not has_authoritative_roster:
                        team_fit_reason = (
                            "La relazione stagionale del roster non è disponibile: "
                            "il fit può usare soltanto i giocatori osservati nelle statistiche "
                            "della squadra e non può certificare la copertura dell'intero roster."
                        )
                    else:
                        team_fit_reason = (
                            f"Fit parziale: statistiche utilizzabili per {len(roster_stats)} "
                            f"di {len(roster_member_ids)} membri del roster."
                        )

        # Compute league-relative percentiles for every archetype, not just the
        # requested one. Those profiles identify which dimensions look weakest
        # in the current roster and whether a candidate can help address them.
        all_archetype_metrics = sorted({
            metric for weights in archetype_metrics.values() for metric in weights
        })
        metric_distributions: dict[str, np.ndarray] = {}
        for metric in all_archetype_metrics:
            if metric not in pool.columns:
                continue
            values = pd.to_numeric(pool[metric], errors="coerce").dropna().to_numpy(dtype=float)
            if values.size:
                metric_distributions[metric] = np.sort(values)

        def metric_percentile(metric: str, value: Any) -> float | None:
            distribution = metric_distributions.get(metric)
            number = _finite(value, float("nan"))
            if distribution is None or distribution.size == 0 or not math.isfinite(number):
                return None
            left = int(np.searchsorted(distribution, number, side="left"))
            right = int(np.searchsorted(distribution, number, side="right"))
            return float((left + (right - left) / 2.0) / distribution.size)

        def archetype_strength(record: dict[str, Any], label: str) -> float | None:
            weighted_values: list[tuple[float, float]] = []
            for metric, weight in archetype_metrics[label].items():
                pct = metric_percentile(metric, record.get(metric))
                if pct is None:
                    continue
                if weight < 0:
                    pct = 1.0 - pct
                weighted_values.append((pct, abs(weight)))
            total_weight = sum(weight for _, weight in weighted_values)
            if total_weight <= 0:
                return None
            return 100.0 * sum(value * weight for value, weight in weighted_values) / total_weight

        if team_fit_status in {"available", "partial"}:
            roster_records = roster_stats.to_dict("records")
            # Count upstream archetypes from the already-calculated HoopmetricsEngine
            # offensive, defensive and combined roles. Count each archetype once
            # per roster member even when multiple role dimensions map to it.
            roster_role_archetype_counts: dict[str, int] = {}
            for roster_record in roster_records:
                role_profile = map_advanced_roles(
                    roster_record.get("ruolo_offensivo"),
                    roster_record.get("ruolo_difensivo"),
                    roster_record.get("ruolo_combinato"),
                )
                for role_archetype in set(role_profile["archetypes"]):
                    roster_role_archetype_counts[role_archetype] = (
                        roster_role_archetype_counts.get(role_archetype, 0) + 1
                    )
            for label in archetype_metrics:
                values = [
                    strength for record in roster_records
                    if (strength := archetype_strength(record, label)) is not None
                ]
                if values:
                    roster_strengths[label] = float(np.mean(values))
            roster_needs = [
                {
                    "archetype": label,
                    "roster_strength_score": round(strength, 1),
                    "need_score": round(max(0.0, 100.0 - strength), 1),
                }
                for label, strength in roster_strengths.items()
            ]
            roster_needs.sort(key=lambda item: item["need_score"], reverse=True)

            for pid in roster_member_ids:
                pos = listed_position(pid)
                for token in position_tokens(pos):
                    position_depth[token] = position_depth.get(token, 0) + 1
            # Two listed players at a primary position is a transparent depth
            # heuristic, not a claim about an ideal rotation for every coach.
            positional_needs = {
                pos: round(max(0.0, (2.0 - position_depth.get(pos, 0)) / 2.0 * 100.0), 1)
                for pos in core_positions
            }

            def row_pair_score(first: dict[str, Any], second: dict[str, Any], first_pos: str, second_pos: str) -> float:
                first_usage = _ratio(first.get("usg_pct"), 0.18)
                second_usage = _ratio(second.get("usg_pct"), 0.18)
                usage_overlap = max(0.0, first_usage + second_usage - 0.50)
                first_three = _ratio(first.get("three_point_pct"), 0.33)
                second_three = _ratio(second.get("three_point_pct"), 0.33)
                spacing = float(np.clip((first_three + second_three) / 0.80, 0.0, 1.0))
                creation = float(np.clip(
                    (_finite(first.get("assists"), 3.0) / 10.0 + _finite(second.get("assists"), 3.0) / 10.0) / 1.20,
                    0.0, 1.0,
                ))
                defense = float(np.clip(
                    0.5 + (_finite(first.get("dbpm"), 0.0) / 6.0 + _finite(second.get("dbpm"), 0.0) / 6.0) / 2.0,
                    0.0, 1.0,
                ))
                first_primary = first_pos.split("/")[0].strip() if first_pos else ""
                second_primary = second_pos.split("/")[0].strip() if second_pos else ""
                positional_overlap = 1.0 if first_primary and first_primary == second_primary else 0.0
                return float(np.clip(
                    0.50 + spacing * 0.18 + creation * 0.14 + defense * 0.12
                    - usage_overlap * 0.42 - positional_overlap * 0.10,
                    0.0, 1.0,
                ))

            for candidate_index, candidate in candidates.iterrows():
                candidate_id = _to_int(candidate.get("_pid"))
                if candidate_id is None:
                    continue
                candidate_meta = metadata.get(candidate_id, {}) or {}
                candidate_global_id = str(candidate_meta.get("global_id", "") or "").strip()
                candidate_position = listed_position(candidate_id, candidate.get("_position"))
                pair_values: list[tuple[float, str]] = []
                for teammate in roster_records:
                    teammate_id = _to_int(teammate.get("player_id"))
                    if teammate_id is None:
                        continue
                    teammate_meta = metadata.get(teammate_id, {}) or {}
                    teammate_global_id = str(teammate_meta.get("global_id", "") or "").strip()
                    if teammate_id == candidate_id or (
                        candidate_global_id and teammate_global_id
                        and candidate_global_id == teammate_global_id
                    ):
                        continue
                    teammate_position = listed_position(teammate_id, teammate.get("position"))
                    pair_score = row_pair_score(
                        candidate.to_dict(), teammate, candidate_position, teammate_position
                    )
                    pair_values.append((pair_score, self._player_name(teammate_id)))
                pair_values.sort(key=lambda pair: pair[0])
                pair_count = len(pair_values)
                total_complementarity_pairs += pair_count
                complementarity_score = (
                    100.0 * float(np.mean([value for value, _ in pair_values]))
                    if pair_values else None
                )

                candidate_arch_scores = {
                    label: archetype_strength(candidate.to_dict(), label)
                    for label in archetype_metrics
                }
                need_terms = [
                    (max(0.0, 100.0 - strength), candidate_arch_scores.get(label))
                    for label, strength in roster_strengths.items()
                    if candidate_arch_scores.get(label) is not None
                    and max(0.0, 100.0 - strength) > 0
                ]
                need_weight = sum(weight for weight, _ in need_terms)
                metric_need_alignment_score = (
                    sum(weight * float(value) for weight, value in need_terms) / need_weight
                    if need_weight > 0 else None
                )
                candidate_role_profile = map_advanced_roles(
                    candidate.get("ruolo_offensivo"),
                    candidate.get("ruolo_difensivo"),
                    candidate.get("ruolo_combinato"),
                )
                candidate_role_archetypes = set(candidate_role_profile["archetypes"])
                role_need_values = [
                    max(0.0, 100.0 - 50.0 * roster_role_archetype_counts.get(label, 0))
                    for label in candidate_role_archetypes
                ]
                role_need_alignment_score = (
                    float(np.mean(role_need_values)) if role_need_values else None
                )
                available_need_components = [
                    (0.65, metric_need_alignment_score),
                    (0.35, role_need_alignment_score),
                ]
                available_need_components = [
                    (weight, value) for weight, value in available_need_components
                    if value is not None
                ]
                need_component_weight = sum(weight for weight, _ in available_need_components)
                need_alignment_score = (
                    sum(weight * float(value) for weight, value in available_need_components)
                    / need_component_weight
                    if need_component_weight > 0 else None
                )
                candidate_positions = position_tokens(candidate_position)
                position_values = [
                    positional_needs[pos] for pos in candidate_positions if pos in positional_needs
                ]
                position_need_score = float(np.mean(position_values)) if position_values else None

                score_components: list[tuple[float, float]] = [
                    (0.40, _finite(candidate.get("_scouting_fit_score"), 50.0))
                ]
                if complementarity_score is not None:
                    score_components.append((0.30, complementarity_score))
                if need_alignment_score is not None:
                    score_components.append((0.20, need_alignment_score))
                if position_need_score is not None:
                    score_components.append((0.10, position_need_score))
                component_weight = sum(weight for weight, _ in score_components)
                team_fit_score = (
                    sum(weight * value for weight, value in score_components) / component_weight
                    if component_weight > 0 and complementarity_score is not None else None
                )

                candidate_team_fit[candidate_index] = {
                    "team_fit_score": round(team_fit_score, 1) if team_fit_score is not None else None,
                    "complementarity_score": round(complementarity_score, 1) if complementarity_score is not None else None,
                    "complementarity_pairs": pair_count,
                    "need_alignment_score": round(need_alignment_score, 1) if need_alignment_score is not None else None,
                    "metric_need_alignment_score": round(metric_need_alignment_score, 1) if metric_need_alignment_score is not None else None,
                    "role_need_alignment_score": round(role_need_alignment_score, 1) if role_need_alignment_score is not None else None,
                    "position_need_score": round(position_need_score, 1) if position_need_score is not None else None,
                    "best_roster_match": (
                        {"player": pair_values[-1][1], "score": round(pair_values[-1][0] * 100.0, 1)}
                        if pair_values else None
                    ),
                    "weakest_roster_match": (
                        {"player": pair_values[0][1], "score": round(pair_values[0][0] * 100.0, 1)}
                        if pair_values else None
                    ),
                }

            candidates["_team_fit_score"] = pd.Series(
                {index: values["team_fit_score"] for index, values in candidate_team_fit.items()},
                dtype=float,
            ).reindex(candidates.index)
            candidates["_fit_score"] = candidates["_team_fit_score"].where(
                candidates["_team_fit_score"].notna(), candidates["_scouting_fit_score"]
            )

        if not teams:
            team_fit_payload: dict[str, Any] = {
                "status": "not_requested",
                "team": None,
                "reason": "Indicare una squadra per valutare il roster e la complementarità.",
            }
        elif team_fit_status not in {"available", "partial"}:
            team_fit_payload = {
                "status": "unavailable",
                "team": target_team,
                "season": season,
                "competition": competition,
                "roster_source": roster_source,
                "roster_player_count": len(roster_member_ids),
                "roster_players_with_stats": int(len(roster_stats)),
                "reason": team_fit_reason or "Dati roster insufficienti nel contesto richiesto.",
            }
        else:
            roster_player_names = [
                self._player_name(pid) for pid in sorted(roster_member_ids)
            ]
            members_with_stats = {
                _to_int(pid) for pid in roster_stats.get("player_id", pd.Series(dtype=object)).map(_to_int)
                if _to_int(pid) is not None
            }
            team_fit_payload = {
                "status": team_fit_status,
                "completeness": "full" if team_fit_status == "available" else "partial",
                "team": target_team,
                "league": self._league_name(league_id),
                "season": season,
                "competition": competition,
                "method": "roster_pairwise_complementarity_plus_archetype_and_position_needs",
                "roster_source": roster_source,
                "roster_player_count": len(roster_member_ids),
                "roster_players_with_stats": int(len(roster_stats)),
                "roster_stats_coverage": {
                    "registered_members_in_resolved_scope": int(len(roster_member_ids)),
                    "members_with_usable_stats": int(len(roster_stats)),
                    "members_without_usable_stats": int(max(0, len(roster_member_ids) - len(roster_stats))),
                    "statistics_coverage_pct": round(
                        100.0 * len(roster_stats) / len(roster_member_ids), 1
                    ) if roster_member_ids else 0.0,
                    "membership_source_is_authoritative": roster_source in {
                        "season_roster_relations",
                        "season_roster_relations_plus_observed_stats",
                    },
                    "complete": team_fit_status == "available",
                },
                "completeness_note": (
                    "Copertura roster completa nel contesto richiesto."
                    if team_fit_status == "available"
                    else team_fit_reason
                ),
                "roster_members_without_stats": [
                    self._player_name(pid) for pid in sorted(roster_member_ids - members_with_stats)[:10]
                ],
                "roster_players": roster_player_names[:15],
                "archetype_strengths": {
                    label: round(value, 1) for label, value in roster_strengths.items()
                },
                "roster_needs": roster_needs[:3],
                "position_depth": {pos: int(position_depth.get(pos, 0)) for pos in core_positions},
                "positional_needs": [
                    {"position": pos, "need_score": score}
                    for pos, score in sorted(positional_needs.items(), key=lambda item: item[1], reverse=True)[:3]
                ],
                "positional_depth_target": 2,
                "complementarity_pairs_evaluated": int(total_complementarity_pairs),
                "score_components": {
                    "individual_scouting": 0.40,
                    "roster_complementarity": 0.30,
                    "roster_need_alignment": 0.20,
                    "positional_depth": 0.10,
                },
                "score_note": (
                    "Punteggio analitico 0-100; pesi normalizzati se un componente manca. "
                    "Non è una probabilità né una previsione ML calibrata."
                ),
            }

        ranked = candidates.sort_values(["_fit_score", "rating"], ascending=[False, False]).head(int(spec.get("top_n", 5)))
        acquisition_impact_model: dict[str, Any] | None = None
        acquisition_impact_summary: dict[str, Any] = {
            "status": "not_requested" if not teams else "unavailable",
            "reason": "Nessuna squadra target indicata." if not teams else "Modello d'impatto non valutato.",
            "training_samples": 0,
            "training_seasons": 0,
            "validation": {"samples": 0, "seasons": 0},
        }
        candidate_acquisition_impacts: dict[Any, dict[str, Any]] = {}
        if teams:
            team_id = _to_int(teams[0])
            if team_id is not None:
                acquisition_impact_model = fit_acquisition_impact_model(
                    self.data, int(league_id), competition, through_season=season
                )
                acquisition_impact_summary = {
                    "status": str(acquisition_impact_model.get("status", "uncalibrated")),
                    "reason": str(acquisition_impact_model.get("reason", "")),
                    "method": str(acquisition_impact_model.get("method", "")),
                    "training_samples": int(acquisition_impact_model.get("training_samples", 0)),
                    "training_seasons": int(acquisition_impact_model.get("training_seasons", 0)),
                    "validation": acquisition_impact_model.get("validation", {}),
                    "numeric_estimates_allowed": acquisition_impact_model.get("status") == "validated",
                }
                rotation = self._rotation_ratings(team_id, int(league_id), competition, season)
                top_rotation = rotation[:8]
                if acquisition_impact_model.get("status") == "validated" and len(top_rotation) >= 5:
                    replacement = min(top_rotation, key=lambda item: item[1])
                    replacement_rating = float(replacement[1])
                    rotation_slots = max(1, len(top_rotation))
                    roster_size = self._team_roster_size(
                        team_id, int(league_id), competition, season
                    ) or len({pid for pid, _ in rotation})
                    global_id_by_player: dict[int, str] = {}
                    players_frame = self.data.get("players", pd.DataFrame())
                    if isinstance(players_frame, pd.DataFrame) and {"id", "global_id"}.issubset(players_frame.columns):
                        for identity_row in players_frame[["id", "global_id"]].to_dict("records"):
                            identity_pid = _to_int(identity_row.get("id"))
                            raw_global_id = identity_row.get("global_id")
                            global_id = "" if raw_global_id is None or pd.isna(raw_global_id) else str(raw_global_id).strip()
                            if global_id.lower() in {"nan", "none", "null"}:
                                global_id = ""
                            if identity_pid is not None and global_id:
                                global_id_by_player[identity_pid] = global_id
                    for identity_pid, identity_meta in metadata.items():
                        parsed_pid = _to_int(identity_pid)
                        if parsed_pid is None or parsed_pid in global_id_by_player or not isinstance(identity_meta, dict):
                            continue
                        raw_global_id = identity_meta.get("global_id")
                        global_id = "" if raw_global_id is None or pd.isna(raw_global_id) else str(raw_global_id).strip()
                        if global_id.lower() in {"nan", "none", "null"}:
                            global_id = ""
                        if global_id:
                            global_id_by_player[parsed_pid] = global_id
                    roster_global_ids = {
                        global_id_by_player[pid]
                        for raw_pid in roster_member_ids
                        if (pid := _to_int(raw_pid)) is not None and pid in global_id_by_player
                    }
                    for candidate_index, candidate in ranked.iterrows():
                        candidate_id = _to_int(candidate.get("_pid"))
                        if candidate_id is None:
                            candidate_acquisition_impacts[candidate_index] = {
                                "status": "candidate_identity_unavailable",
                                "estimated_incremental_net_rating": None,
                            }
                            continue
                        candidate_global_id = global_id_by_player.get(candidate_id, "")
                        if candidate_id in roster_member_ids or (
                            candidate_global_id and candidate_global_id in roster_global_ids
                        ):
                            candidate_acquisition_impacts[candidate_index] = {
                                "status": "already_on_roster",
                                "estimated_incremental_net_rating": None,
                                "reason": "Il giocatore risulta già nel roster osservato della squadra.",
                            }
                            continue
                        try:
                            projection = self._project_player_for_team(
                                spec, candidate_id, team_id, int(league_id), int(league_id)
                            )
                            projected_rating = float(projection["rating"])
                            quality_delta = (projected_rating - replacement_rating) / rotation_slots
                            forecast = self._team_acquisition_forecast(
                                team_id, int(league_id), competition, season,
                                rotation_quality_delta=quality_delta,
                                roster_size=roster_size,
                                impact_model=acquisition_impact_model,
                            )
                            impact = forecast.get("impact", {}) if isinstance(forecast.get("impact"), dict) else {}
                            candidate_acquisition_impacts[candidate_index] = {
                                "status": str(impact.get("status", forecast.get("status", "unavailable"))),
                                "estimated_incremental_net_rating": impact.get("estimated_incremental_net_rating") if impact.get("available") else None,
                                "incremental_net_rating_interval_90": impact.get("incremental_net_rating_interval_90") if impact.get("available") else None,
                                "predicted_team_net_rating_change_without_acquisition": impact.get("predicted_team_net_rating_change_without_acquisition") if impact.get("available") else None,
                                "predicted_team_net_rating_change_with_acquisition": impact.get("predicted_team_net_rating_change_with_acquisition") if impact.get("available") else None,
                                "predicted_team_net_rating_change_interval_80": impact.get("predicted_team_net_rating_change_interval_80") if impact.get("available") else None,
                                "target_season": int(season) + 1,
                                "validation": acquisition_impact_summary["validation"],
                            }
                        except (ValueError, RuntimeError, TypeError, KeyError):
                            candidate_acquisition_impacts[candidate_index] = {
                                "status": "candidate_projection_unavailable",
                                "estimated_incremental_net_rating": None,
                                "reason": "Dati previsionali insufficienti per valutare il candidato nel contesto target.",
                            }
                elif acquisition_impact_model.get("status") == "validated":
                    acquisition_impact_summary["status"] = "team_rotation_unavailable"
                    acquisition_impact_summary["reason"] = (
                        "Il modello supera il backtest, ma la rotazione osservata della squadra "
                        "non contiene almeno cinque valutazioni utilizzabili."
                    )
            if isinstance(team_fit_payload, dict):
                team_fit_payload["acquisition_impact_model"] = acquisition_impact_summary

        impact_rankable = [
            index for index, item in candidate_acquisition_impacts.items()
            if item.get("status") == "validated"
            and item.get("estimated_incremental_net_rating") is not None
        ]
        if impact_rankable:
            ranked = ranked.copy()
            ranked["_acquisition_impact_sort"] = ranked.index.map(
                lambda index: _finite(
                    candidate_acquisition_impacts.get(index, {}).get("estimated_incremental_net_rating"),
                    float("-inf"),
                )
            )
            ranked = ranked.sort_values(
                ["_acquisition_impact_sort", "_fit_score", "rating"],
                ascending=[False, False, False],
                na_position="last",
            ).drop(columns=["_acquisition_impact_sort"])
            ranking_basis = "team_fit_plus_acquisition_impact"
        else:
            ranking_basis = (
                "team_fit" if team_fit_status == "available"
                else "team_fit_partial" if team_fit_status == "partial"
                else "individual_scouting"
            )

        results = []
        for _, row in ranked.iterrows():
            strengths = []
            evidence_metrics = {}
            for metric, pct in metric_percentiles.items():
                value = pct.loc[row.name]
                if pd.isna(value):
                    continue
                evidence_metrics[metric] = {"value": round(_finite(row.get(metric)), 4), "percentile": round(float(value), 3)}
                if value >= .75:
                    strengths.append(metric)
            team_detail = candidate_team_fit.get(row.name, {})
            individual_score = _finite(row.get("_scouting_fit_score"), 50.0)
            archetype_scores = []
            for label in archetype_metrics:
                score = archetype_strength(row.to_dict(), label)
                if score is None:
                    continue
                supported_metrics = sum(
                    1 for metric in archetype_metrics[label]
                    if metric in metric_distributions
                    and _finite(row.get(metric), float("nan")) == _finite(row.get(metric), float("nan"))
                )
                expected_metrics = len(archetype_metrics[label])
                archetype_scores.append({
                    "archetype": label,
                    "score": round(score, 1),
                    "evidence_metrics": supported_metrics,
                    "metrics_defined": expected_metrics,
                    "evidence_coverage_pct": round(100.0 * supported_metrics / expected_metrics, 1) if expected_metrics else 0.0,
                    "confidence": "high" if supported_metrics >= 4 else "medium" if supported_metrics >= 2 else "low",
                })
            archetype_scores.sort(key=lambda item: item["score"], reverse=True)
            advanced_roles = map_advanced_roles(
                row.get("ruolo_offensivo"),
                row.get("ruolo_difensivo"),
                row.get("ruolo_combinato"),
            )
            # Upstream HoopmetricsEngine roles are authoritative for the primary
            # archetype labels; percentile profiles remain supporting evidence.
            primary_archetypes = list(advanced_roles["archetypes"])
            for item in archetype_scores:
                if item["score"] >= 65.0 and item["archetype"] not in primary_archetypes:
                    primary_archetypes.append(item["archetype"])
                if len(primary_archetypes) >= 3:
                    break
            primary_archetypes = primary_archetypes[:3]
            results.append({
                "player": row["_name"],
                "fit_score": round(_finite(row.get("_fit_score"), individual_score), 1),
                "scouting_fit_score": round(individual_score, 1),
                "team_fit_score": team_detail.get("team_fit_score"),
                "complementarity_score": team_detail.get("complementarity_score"),
                "complementarity_pairs": int(team_detail.get("complementarity_pairs", 0)),
                "need_alignment_score": team_detail.get("need_alignment_score"),
                "position_need_score": team_detail.get("position_need_score"),
                "best_roster_match": team_detail.get("best_roster_match"),
                "weakest_roster_match": team_detail.get("weakest_roster_match"),
                "acquisition_impact": candidate_acquisition_impacts.get(row.name, {
                    "status": str(acquisition_impact_summary.get("status", "unavailable")),
                    "estimated_incremental_net_rating": None,
                    "reason": str(acquisition_impact_summary.get("reason", "")),
                }) if teams else None,
                "position": row["_position"],
                "nationality": row["_nationality"],
                "age": int(row["_age"]) if row["_age"] is not None and pd.notna(row["_age"]) else None,
                "bb_rating_source_score": round(_finite(row.get("rating")), 3) if pd.notna(row.get("rating")) else None,
                "games_played": int(_finite(row.get("games_played"))),
                "minutes_per_game": round(_finite(row.get("minutes_per_game")), 1),
                "strengths": strengths[:5],
                "advanced_roles": {
                    "offensive": advanced_roles["offensive"],
                    "defensive": advanced_roles["defensive"],
                    "combined": advanced_roles["combined"],
                    "source": advanced_roles["source"],
                    "mapping_coverage": advanced_roles["mapping_coverage"],
                    "unmapped_roles": advanced_roles["unmapped_roles"],
                },
                "archetypes_from_advanced_roles": advanced_roles["archetypes"],
                "archetype_profiles": archetype_scores[:8],
                "archetype_profile_coverage": {
                    "catalog_size": len(archetype_metrics),
                    "scored_profiles": len(archetype_scores),
                    "unscored_profile_count": max(0, len(archetype_metrics) - len(archetype_scores)),
                    "unscored_examples": [
                        label for label in archetype_metrics
                        if label not in {item["archetype"] for item in archetype_scores}
                    ][:5],
                    "reason": "required metrics are missing or unusable in this league-season-competition context",
                },
                "primary_archetypes": primary_archetypes,
                "archetype_evidence": "league_season_competition_percentiles",
                "metrics": evidence_metrics,
            })
        limitations = [
            "Il punteggio individuale per archetipo è un ranking percentile trasparente, non una probabilità calibrata né il BB-Rating.",
            "Nazionalità ed età sono filtri rigidi solo quando i relativi dati d'identità sono disponibili; i record con dato mancante vengono esclusi.",
        ]
        if team_fit_status in {"available", "partial"}:
            limitations.extend([
                "Il Team Fit usa complementarità analitica candidato-compagni, lacune di archetipi e una stima indicativa della profondità per ruolo; non è un modello ML calibrato.",
                "La complementarità confronta il candidato con tutti i membri risolti del roster che dispongono di statistiche utilizzabili nella stessa lega, stagione e competizione.",
                "Il target di profondità di due giocatori per ruolo è euristico e non descrive minuti, sistema tattico o preferenze dello staff.",
            ])
            if team_fit_status == "partial":
                limitations.append(
                    "Team Fit parziale: la classifica usa solo la porzione di roster con evidenze utilizzabili "
                    "e non va interpretata come valutazione completa della squadra."
                )
            if roster_source == "observed_player_competition_stats":
                limitations.append(
                    "Il roster proviene dalle statistiche osservate della squadra perché non è disponibile una relazione stagionale completa."
                )
        else:
            limitations.append(
                "La squadra definisce il contesto, ma il Team Fit completo non è stato calcolato perché i dati di roster/statistiche non sono sufficienti."
            )

        if teams:
            validated_estimate_count = sum(
                1 for item in candidate_acquisition_impacts.values()
                if item.get("status") == "validated"
                and item.get("estimated_incremental_net_rating") is not None
            )
            if validated_estimate_count > 0:
                limitations.append(
                    "Per alcuni candidati della shortlist è disponibile una stima osservazionale dell'impatto incrementale sul Net Rating della stagione successiva. "
                    "La shortlist è pre-selezionata per Team Fit e ordinata per impatto soltanto tra i candidati con stima valida; non è una prova causale del singolo acquisto."
                )
            elif acquisition_impact_summary.get("status") == "validated":
                limitations.append(
                    "Il modello storico supera il backtest, ma nessun candidato in questa shortlist dispone di una stima d'acquisizione utilizzabile; l'ordinamento resta basato sul Team Fit."
                )
            else:
                limitations.append(
                    "La previsione dell'impatto d'acquisto non ha superato i requisiti di validazione per questo contesto; i campi numerici restano null e il ranking usa soltanto lo score analitico."
                )

        evidence = [
            {"type": "same_league_season_competition_pool", "count": int(len(pool))},
            {"type": "eligible_candidates", "count": int(len(accepted))},
            {"type": "missing_identity_exclusions", "count": excluded_missing_identity},
        ]
        if teams:
            evidence.append({"type": "team_roster_members", "count": int(len(roster_member_ids))})
            evidence.append({"type": "roster_members_with_statistics", "count": int(len(roster_stats))})
            evidence.append({
                "type": "validated_acquisition_impact_estimates",
                "count": sum(
                    1 for item in candidate_acquisition_impacts.values()
                    if item.get("status") == "validated" and item.get("estimated_incremental_net_rating") is not None
                ),
            })
            if team_fit_status in {"available", "partial"}:
                evidence.append({"type": "roster_complementarity_pairs", "count": int(total_complementarity_pairs)})
        return {
            "result": {
                "archetype": archetype,
                "role_filter": requested_position or None,
                "nationality_filter": parameters.get("nationality") or None,
                "age_range": {"min": int(min_age) if min_age is not None else None, "max": int(max_age) if max_age is not None else None},
                "team_context": target_team,
                "team_fit": team_fit_payload,
                "ranking_basis": ranking_basis,
                "acquisition_impact_model": acquisition_impact_summary,
                "acquisition_impact_note": (
                    "La shortlist viene pre-selezionata dal Team Fit e poi ordinata per impatto incrementale stimato fra i candidati valutati."
                    if ranking_basis == "team_fit_plus_acquisition_impact"
                    else "L'impatto d'acquisto non è disponibile o non ha superato la validazione; il ranking usa soltanto lo score di scouting/Team Fit."
                ),
                "league": self._league_name(league_id),
                "season": season,
                "competition": competition,
                "candidates": results,
                "candidates_considered": len(accepted),
            },
            "evidence": evidence,
            "support": {
                "method": (
                    "roster_aware_scouting_fit_plus_walk_forward_acquisition_impact"
                    if ranking_basis == "team_fit_plus_acquisition_impact"
                    else "roster_aware_scouting_fit" if team_fit_status == "available"
                    else "partial_roster_aware_scouting_fit" if team_fit_status == "partial"
                    else "transparent_weighted_percentile_scouting"
                ),
                "samples": len(accepted),
                "confidence": _confidence(len(roster_stats)) if team_fit_status in {"available", "partial"} else _confidence(len(accepted)),
            },
            "limitations": limitations,
        }

    def _player_similarity(self, spec, players, teams, source_league, target_league):
        del teams, target_league
        if not players or source_league is None:
            raise ValueError("player and source league are required")
        season, competition = int(spec["season"]), normalize_competition(spec["competition"])
        stats = self.data.get("player_stats", pd.DataFrame()).copy()
        stats["_year"] = stats["season"].map(_year)
        rows = stats[(stats["league_id"].map(_to_int) == _to_int(source_league)) & (stats["competition"].map(normalize_competition) == competition) & (stats["_year"] == season)].copy()
        features = ["usg_pct", "ts_pct", "assists", "three_point_pct", "dbpm", "bpm", "rating"]
        if rows.empty:
            raise ValueError("Comparison pool is unavailable")
        matrix = rows[features].apply(pd.to_numeric, errors="coerce").fillna(rows[features].apply(pd.to_numeric, errors="coerce").median()).fillna(0.0)
        mean, std = matrix.mean(), matrix.std(ddof=0).replace(0, 1.0)
        z = (matrix - mean) / std
        target_index = rows.index[rows["player_id"].map(_to_int) == _to_int(players[0])]
        if len(target_index) == 0:
            raise ValueError("Target player is unavailable in the comparison pool")
        target = z.loc[target_index[0]].to_numpy(dtype=float)
        distances = np.linalg.norm(z.to_numpy(dtype=float) - target, axis=1)
        rows = rows.assign(_distance=distances)
        rows = rows[rows["player_id"].map(_to_int) != _to_int(players[0])].sort_values("_distance")
        similar = [
            {
                "player": self._player_name(_to_int(row["player_id"])),
                "distance": round(float(row["_distance"]), 3),
                "rating": round(_finite(row.get("rating")), 3),
            }
            for row in rows.head(int(spec.get("top_n", 5))).to_dict("records")
        ]
        return {"result": {"player": self._player_name(players[0]), "competition": competition, "similar_players": similar}, "evidence": [{"type": "comparison_pool", "count": len(rows)}], "support": {"method": "standardised_player_profile_distance", "samples": len(rows), "confidence": _confidence(len(rows))}, "limitations": []}

    def _age_trajectory(self, spec, players, teams, source_league, target_league):
        del target_league
        if not players or not teams or source_league is None:
            raise ValueError("player, team and league are required")
        competition = normalize_competition(spec["competition"])
        season = int(spec["season"])
        snapshot = build_historical_snapshot(self.data, season)
        scoped = scope_prediction_context(snapshot, players[0], teams[0], source_league, competition, season)
        engine = StrictWhatIfEngine(self.ensemble, scoped)
        age_range = spec.get("parameters", {}).get("age_range")
        parsed_range = None
        if isinstance(age_range, list) and len(age_range) == 2:
            parsed_range = (max(18, int(age_range[0])), min(45, int(age_range[1])))
        trajectory = engine.predict_age_trajectory(players[0], season_base=season, age_range=parsed_range, team_id=teams[0])
        return {"result": {"player": self._player_name(players[0]), "team": self._team_name(teams[0]), "trajectory": [asdict(point) for point in trajectory]}, "evidence": [], "support": {"method": "strict_supervised_age_trajectory", "samples": len(trajectory), "confidence": "medium"}, "limitations": ["Long-horizon uncertainty grows beyond the one-season training target."]}
