"""Coverage and behavior tests for descriptive/comparative Chat V3 scenarios."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from basketball_ai.api.scenario_contracts_v2 import ScenarioRequestV2
from basketball_ai.data.nationality_codes import nationality_matches, normalize_nationality
from basketball_ai.scenarios.scouting_archetypes import ARCHETYPE_METRICS
from basketball_ai.scenarios.advanced_role_archetypes import map_advanced_roles
from basketball_ai.scenarios.chat_scenario_engine import (
    ChatScenarioEngine,
    _bb_rating_contribution_decomposition,
)


def _analysis_data() -> dict:
    players = pd.DataFrame([
        {"id": 1, "name": "Alpha", "position": "PG", "current_team_id": 101, "current_league_id": 10},
        {"id": 2, "name": "Beta", "position": "SG", "current_team_id": 101, "current_league_id": 10},
        {"id": 3, "name": "Gamma", "position": "SF", "current_team_id": 102, "current_league_id": 10},
        {"id": 4, "name": "Delta", "position": "C", "current_team_id": 102, "current_league_id": 10},
    ])
    teams = pd.DataFrame([
        {"id": 101, "name": "Red", "league_id": 10, "pace": 72.0, "offensive_rating": 112.0, "defensive_rating": 108.0},
        {"id": 102, "name": "Blue", "league_id": 10, "pace": 75.0, "offensive_rating": 114.0, "defensive_rating": 109.0},
    ])
    leagues = pd.DataFrame([
        {"id": 10, "name": "League A", "league_key": "A", "competitiveness_score": .75},
    ])
    rows = []
    for year in (2023, 2024):
        for pid, team_id, rating, usg, ts, ast, three, dbpm, bpm in (
            (1, 101, 7.0 + .2 * (year - 2023), .24, .58, 5.0, .37, .5, 3.0),
            (2, 101, 6.8 + .1 * (year - 2023), .20, .61, 2.0, .41, 1.1, 1.5),
            (3, 102, 7.2 + .1 * (year - 2023), .22, .59, 3.0, .36, .8, 2.2),
            (4, 102, 6.9 + .1 * (year - 2023), .18, .63, 1.5, .18, 1.6, 2.0),
        ):
            rows.append({
                "player_id": pid, "team_id": team_id, "league_id": 10,
                "season": year, "competition": "RS", "rating": rating,
                "games_played": 28, "minutes_per_game": 26 + pid,
                "points": 10 + pid + (year - 2023), "rebounds": 3 + pid, "assists": ast,
                "steals": 1.0, "blocks": .4, "ts_pct": ts, "usg_pct": usg,
                "bpm": bpm, "obpm": bpm - .5, "dbpm": dbpm, "net_rtg": 2 + pid,
                "ortg": 110 + pid, "drtg": 108 - pid * .2,
                "three_point_pct": three, "three_par": .30 + pid * .03,
                "ast_pct": .15 + pid * .02, "tov_pct": .12,
                "raptor_total": bpm * .8, "lebron_total": bpm * .7,
            })
    # Separate playoff context for observed competition comparisons.
    rows.extend([
        {**rows[-8], "season": 2024, "competition": "PO", "rating": 7.6, "games_played": 9, "points": 17, "usg_pct": .28},
        {**rows[-7], "season": 2024, "competition": "PO", "rating": 6.7, "games_played": 9, "points": 12, "usg_pct": .20},
    ])
    team_history = pd.DataFrame([
        {"team_id": 101, "league_id": 10, "season": 2023, "competition": "RS", "pace": 71.0, "offensive_rating": 110.0, "defensive_rating": 109.0, "net_rtg": 1.0, "three_point_attempt_rate": .34, "assists_per_game": 20.0, "star_player_usage": .27},
        {"team_id": 101, "league_id": 10, "season": 2024, "competition": "RS", "pace": 72.0, "offensive_rating": 112.0, "defensive_rating": 108.0, "net_rtg": 4.0, "three_point_attempt_rate": .36, "assists_per_game": 21.0, "star_player_usage": .28},
        {"team_id": 101, "league_id": 10, "season": 2024, "competition": "PO", "pace": 69.0, "offensive_rating": 109.0, "defensive_rating": 106.0, "net_rtg": 3.0, "three_point_attempt_rate": .33, "assists_per_game": 19.0, "star_player_usage": .30},
        {"team_id": 102, "league_id": 10, "season": 2023, "competition": "RS", "pace": 74.0, "offensive_rating": 113.0, "defensive_rating": 110.0, "net_rtg": 3.0, "three_point_attempt_rate": .39, "assists_per_game": 22.0, "star_player_usage": .26},
        {"team_id": 102, "league_id": 10, "season": 2024, "competition": "RS", "pace": 75.0, "offensive_rating": 114.0, "defensive_rating": 109.0, "net_rtg": 5.0, "three_point_attempt_rate": .40, "assists_per_game": 23.0, "star_player_usage": .27},
    ])
    return {
        "player_stats": pd.DataFrame(rows),
        "team_season_stats": team_history,
        "players": players,
        "teams": teams,
        "leagues": leagues,
        "team_player_relations": pd.DataFrame(columns=["player_id", "team_id", "season", "role"]),
        "player_dict": {int(row.id): row.to_dict() for _, row in players.iterrows()},
        "team_dict": {int(row.id): row.to_dict() for _, row in teams.iterrows()},
        "league_dict": {10: leagues.iloc[0].to_dict()},
        "league_teams": {10: [101, 102]},
    }


def _engine() -> ChatScenarioEngine:
    data = _analysis_data()
    for player_id, player in data["player_dict"].items():
        player["global_id"] = f"PLAYER-{player_id}"

    class _FixtureBBRating:
        def rate_player(self, global_id, *, league, season, phase):
            player_id = int(str(global_id).rsplit("-", 1)[1])
            league_id = next(
                key for key, value in data["league_dict"].items()
                if str(value.get("league_key", "")).upper() == league
            )
            rows = data["player_stats"]
            rows = rows[
                (rows["player_id"] == player_id)
                & (rows["league_id"] == league_id)
                & (rows["season"].astype(int) == int(season))
                & (rows["competition"].astype(str).str.upper() == phase)
            ]
            if rows.empty:
                raise ValueError("fixture BB-Rating context unavailable")
            score = int(round(float(rows.iloc[-1]["rating"]) * 10.0))
            return SimpleNamespace(score=score, quality="good", metric_coverage=1.0)

    return ChatScenarioEngine(
        SimpleNamespace(), data, bb_rating_engine=_FixtureBBRating()
    )



def test_teammate_exit_panel_uses_isolated_t_minus_1_to_t_roster_changes(monkeypatch):
    teams = {
        101: ["FA"] + [f"A{i}" for i in range(6)] + ["EXIT"],
        202: ["FB"] + [f"B{i}" for i in range(6)],
        303: ["FC"] + [f"C{i}" for i in range(6)],
        404: ["FD"] + [f"D{i}" for i in range(6)] + ["DEPART"],
        505: ["ARRIVAL", "NEW"],
    }
    player_to_local = {
        player: index + 1
        for index, player in enumerate(sorted({
            player for roster in teams.values() for player in roster
        }))
    }
    player_meta = [
        {
            "id": local_id,
            "global_id": player,
            "name": player,
            "position": ["PG", "SG", "SF", "PF", "C", "G", "F"][local_id % 7],
            "age": 27,
        }
        for player, local_id in player_to_local.items()
    ]
    team_meta = [
        {"id": team_id, "global_id": f"TEAM-{team_id}", "name": f"Team {team_id}"}
        for team_id in teams
    ]
    seasons = [2019, 2020, 2021, 2022]
    player_rows = []
    team_rows = []

    for year in seasons:
        rosters = {team_id: list(players) for team_id, players in teams.items()}
        if year == 2022:
            rosters[101].remove("EXIT")
            rosters[303].append("ARRIVAL")
            rosters[404].remove("DEPART")
            rosters[404].append("NEW")
            rosters[505].remove("ARRIVAL")
            rosters[505].remove("NEW")
            rosters[505].append("EXIT")
            rosters[505].append("DEPART")
        for team_id, members in rosters.items():
            for player in members:
                player_rows.append({
                    "player_id": player_to_local[player],
                    "global_id": player,
                    "season": year,
                    "league_id": 10,
                    "league_key": "EL",
                    "competition": "RS",
                    "team_id": team_id,
                    "minutes_per_game": 24.0 + (player_to_local[player] % 5),
                    "usg_pct": 20.0,
                    "age": 27,
                    "role": player_meta[player_to_local[player] - 1]["position"],
                    "games_played": 30,
                })
            team_rows.append({
                "team_id": team_id,
                "global_id": f"TEAM-{team_id}",
                "season": year,
                "league_id": 10,
                "league_key": "EL",
                "competition": "RS",
                "net_rtg": 1.0,
                "offensive_rating": 110.0,
                "defensive_rating": 109.0,
                "assists_per_game": 18.0,
                "three_point_attempt_rate": 0.38,
                "pace": 72.0,
            })

    data = {
        "player_stats": pd.DataFrame(player_rows),
        "players": pd.DataFrame(player_meta),
        "teams": pd.DataFrame(team_meta),
        "team_season_stats": pd.DataFrame(team_rows),
    }
    engine = ChatScenarioEngine(SimpleNamespace(), data, bb_rating_engine=object())
    monkeypatch.setattr(engine, "_league_key", lambda _league: "EL")
    monkeypatch.setattr(
        engine,
        "_bb_rating_outcome_for_season",
        lambda global_id, _league, year, _competition: (
            60 + (int(year) - 2019) + (player_to_local[str(global_id)] % 3)
        ),
    )

    panel = engine._build_teammate_exit_causal_panel(10, "RS", 2022, expanded_support=False)

    treated = panel[panel["global_id"] == "FA"]
    controls = panel[panel["global_id"] == "FB"]
    assert len(treated) == 1
    assert treated.iloc[0]["treatment"] == 1
    assert treated.iloc[0]["roster_departed_teammates"] == 1
    assert treated.iloc[0]["roster_new_teammates"] == 0
    assert treated.iloc[0]["roster_baseline_season"] == 2020
    assert treated.iloc[0]["transition_season"] == 2022
    assert treated.iloc[0]["baseline_bb_rating"] == pytest.approx(
        60 + (2020 - 2019) + (player_to_local["FA"] % 3)
    )
    assert len(controls) == 1
    assert controls.iloc[0]["treatment"] == 0
    assert controls.iloc[0]["roster_departed_teammates"] == 0
    assert controls.iloc[0]["roster_new_teammates"] == 0
    # Arrival-only and simultaneous join/exit transitions are never forced
    # into the isolated-exit treatment or its stable-roster control group.
    assert "FC" not in set(panel["global_id"])
    assert "FD" not in set(panel["global_id"])
    assert panel.attrs["diagnostics"]["mixed_join_exit_rows"] >= 1
    assert panel.attrs["diagnostics"]["arrival_only_rows"] >= 1


def test_roster_context_panel_uses_prior_season_teammate_ratings_and_role_coverage(monkeypatch):
    seasons = [2019, 2020, 2021, 2022, 2023]
    teams = {
        101: [f"A{i}" for i in range(9)] + ["A9"],
        202: [f"B{i}" for i in range(10)],
        303: [f"C{i}" for i in range(10)],
        404: [f"D{i}" for i in range(9)] + ["X"],
    }
    global_to_local = {
        global_id: 1000 + idx
        for idx, global_id in enumerate(sorted({item for roster in teams.values() for item in roster}))
    }
    position_cycle = ["PG", "SG", "SF", "PF", "C", "G", "F", "C", "PG", "SF"]
    player_rows = []
    player_meta = []
    team_meta = [
        {"id": team_id, "global_id": f"TEAM-{team_id}", "name": f"Team {team_id}", "league_id": 10}
        for team_id in teams
    ]
    for global_id, player_id in global_to_local.items():
        player_meta.append({
            "id": player_id, "global_id": global_id, "name": global_id,
            "position": (
                "F" if global_id in {"A9", "X"}
                else position_cycle[player_id % len(position_cycle)]
            ),
        })

    def roster_for(team_id, year):
        if year < 2022:
            return teams[team_id]
        if team_id == 101:
            return [f"A{i}" for i in range(9)] + ["X"]
        if team_id == 404:
            return [f"D{i}" for i in range(9)] + ["A9"]
        return teams[team_id]

    def team_for(player, year):
        for team_id in teams:
            if player in roster_for(team_id, year):
                return team_id
        raise AssertionError(player)

    for year in seasons:
        for team_id in teams:
            for global_id in roster_for(team_id, year):
                player_id = global_to_local[global_id]
                if global_id in {"A9", "X"}:
                    minutes = 35.0
                else:
                    minutes = 30.0 - (player_id % 9)
                player_rows.append({
                    "player_id": player_id,
                    "team_id": team_id,
                    "team_global_id": f"TEAM-{team_id}",
                    "league_id": 10,
                    "league_key": "EL",
                    "season": year,
                    "competition": "RS",
                    "minutes_per_game": minutes,
                    "usg_pct": 20.0,
                    "age": 26,
                    "role": (
                        "F" if global_id in {"A9", "X"}
                        else position_cycle[player_id % len(position_cycle)]
                    ),
                })

    team_stats = []
    for year in seasons:
        for team_id in teams:
            team_stats.append({
                "team_id": team_id,
                "global_id": f"TEAM-{team_id}",
                "name": f"Team {team_id}",
                "league_id": 10,
                "league_key": "EL",
                "season": year,
                "competition": "RS",
                "net_rtg": 1.0,
                "offensive_rating": 110.0,
                "defensive_rating": 109.0,
                "pace": 72.0,
                "three_point_attempt_rate": 0.38,
                "assists_per_game": 18.0,
            })

    data = {
        "player_stats": pd.DataFrame(player_rows),
        "players": pd.DataFrame(player_meta),
        "teams": pd.DataFrame(team_meta),
        "team_season_stats": pd.DataFrame(team_stats),
    }
    engine = ChatScenarioEngine(
        SimpleNamespace(),
        data,
        bb_rating_engine=object(),
    )
    rating_calls = []

    def canonical_rating(global_id, league_id, season, competition):
        rating_calls.append((str(global_id), int(season)))
        if global_id == "A9":
            return 50
        if global_id == "X":
            return 90
        if season == 2023:
            return 68
        return 65

    monkeypatch.setattr(engine, "_bb_rating_outcome_for_season", canonical_rating)
    monkeypatch.setattr(engine, "_league_key", lambda _league: "EL")

    panel = engine._build_roster_context_causal_panel(
        source_league=10, competition="RS", through_season=2023
    )

    assert not panel.empty
    assert set(panel["roster_baseline_season"]) == {2021}
    assert set(panel["roster_exposure_season"]) == {2022}
    assert set(panel["roster_outcome_season"]) == {2023}
    treated = panel[
        panel["global_id"].str.startswith("A")
        & pd.to_numeric(panel["treatment_upgrade"], errors="coerce").eq(1)
    ]
    controls = panel[
        panel["global_id"].str.startswith(("B", "C"))
        & pd.to_numeric(panel["treatment_upgrade"], errors="coerce").eq(0)
    ]
    deteriorated = panel[
        panel["global_id"].str.startswith("D")
        & pd.to_numeric(panel["treatment_decline"], errors="coerce").eq(1)
    ]
    assert len(treated) == 9
    assert (treated["roster_quality_delta"] >= 2.0).all()
    assert len(controls) == 20
    assert controls["roster_quality_delta"].eq(0.0).all()
    assert len(deteriorated) == 9
    assert deteriorated["treatment_decline"].eq(1).all()
    assert (deteriorated["roster_quality_delta"] <= -2.0).all()
    assert treated["treatment_decline"].isna().all()
    assert deteriorated["treatment_upgrade"].isna().all()
    assert treated["team_pre_id"].equals(treated["team_post_id"])
    assert deteriorated["team_pre_id"].equals(deteriorated["team_post_id"])
    # The arriving player's score is always queried from the t-1 baseline,
    # never from the exposure or outcome season.
    x_calls = [year for player, year in rating_calls if player == "X"]
    assert x_calls and set(x_calls) == {2021}
    assert treated["roster_new_teammates"].eq(1).all()
    assert treated["roster_departed_teammates"].eq(1).all()


def test_bb_prediction_model_uses_direct_official_rating_and_hides_native_rating():
    data = _analysis_data()
    data["player_dict"][1]["global_id"] = "PLAYER-ALPHA"

    class HistoricalBBRating:
        def rate_player(self, global_id, *, league, season, phase):
            assert global_id == "PLAYER-ALPHA"
            assert league == "A"
            return SimpleNamespace(score={2023: 61, 2024: 65}[season])

    class DirectBBPrediction:
        def predict_from_data(self, source_data, **kwargs):
            assert kwargs["player_global_id"] == "PLAYER-ALPHA"
            assert kwargs["source_season"] == 2024
            assert kwargs["target_league"] == "A"
            assert kwargs["target_competition"] == "RS"
            return {
                "source_bb_rating": 65.0,
                "predicted_bb_rating": 72.8,
                "confidence_low_100": 68.3,
                "confidence_high_100": 77.2,
                "target_season": 2025,
                "scenario": "same_context",
                "calibration_level": "scenario",
                "calibration_samples": 120,
            }

    engine = ChatScenarioEngine(
        SimpleNamespace(),
        data,
        bb_rating_engine=HistoricalBBRating(),
        bb_rating_prediction_model=DirectBBPrediction(),
    )
    result = engine.evaluate(
        {
            "scenario": "model_evidence",
            "season": 2024,
            "competition": "RS",
            "parameters": {"question_key": "potential"},
        },
        [1],
        [],
        10,
        None,
    )

    prediction = result["bb_rating_prediction"]
    assert prediction["available"] is True
    assert prediction["target_season"] == 2025
    assert prediction["predicted_bb_rating"] == pytest.approx(72.8)
    assert prediction["source_bb_rating"] == pytest.approx(65.0)
    assert prediction["confidence_low_100"] == pytest.approx(68.3)
    assert prediction["confidence_high_100"] == pytest.approx(77.2)
    assert "BB-Rating contestuale" in prediction["interpretation"]
    assert "current_bb_rating" not in prediction
    assert "delta_vs_current_bb_rating" not in prediction
    assert result["bb_rating"]["score"] == 65
    assert "predicted_rating" not in prediction
    assert "confidence_low" not in prediction
    assert "confidence_high" not in prediction
    assert "base_rating" not in prediction



def test_public_scenario_payload_suppresses_raw_rating_and_preserves_canonical_scores():
    from basketball_ai.api.routes.scenarios_v2 import _sanitize_public_scenario_payload

    payload = {
        "result": {
            "bb_rating": {"available": True, "score": 65},
            "what_if": {
                "projected_rating": 6.9,
                "empirical_transfer_delta": -0.4,
                "league_prior_delta": -0.2,
                "team_fit_delta": 0.1,
                "team_fit": {"compatibility": 0.92},
            },
            "season_comparison": {
                "previous_rating": 7.2,
                "current_rating": 6.8,
                "rating_delta": -0.4,
                "previous_bb_rating": 71,
                "current_bb_rating": 65,
                "bb_rating_delta": -6,
            },
            "metric_explanation": {
                "metrics": [
                    {"metric": "rating", "value": 6.8},
                    {"metric": "bb_rating", "value": 65, "scale": "1-100"},
                ],
            },
            "bb_rating_prediction": {
                "target_season": 2027,
                "predicted_rating_delta": 0.8,
                "outcome": {"label": "meaningful_positive_change"},
                "predicted_rating": 7.25,
                "confidence_low": 6.8,
                "confidence_high": 7.7,
                "predicted_bb_rating": 72.8,
                "confidence_low_100": 68.3,
                "confidence_high_100": 77.2,
            },
        },
    }

    clean = _sanitize_public_scenario_payload(payload)
    encoded = str(clean)
    assert clean["result"]["bb_rating"]["score"] == 65
    for forbidden_key in ("projected_rating", "empirical_transfer_delta", "league_prior_delta", "team_fit_delta"):
        assert forbidden_key not in clean["result"]["what_if"]
    comparison = clean["result"]["season_comparison"]
    assert comparison["previous_bb_rating"] == 71
    assert comparison["current_bb_rating"] == 65
    assert comparison["bb_rating_delta"] == -6
    assert [row["metric"] for row in clean["result"]["metric_explanation"]["metrics"]] == ["bb_rating"]
    forecast = clean["result"]["bb_rating_prediction"]
    assert "predicted_rating_delta" not in forecast
    assert "outcome" not in forecast
    assert forecast["predicted_bb_rating"] == 72.8
    assert forecast["confidence_low_100"] == 68.3
    assert forecast["confidence_high_100"] == 77.2
    assert "target_season" in forecast
    for forbidden_key in (
        "previous_rating", "current_rating", "rating_delta", "predicted_rating",
        "confidence_low", "confidence_high",
    ):
        assert f"'{forbidden_key}':" not in encoded
    assert "'metric': 'rating'" not in encoded


def test_team_competition_compares_playoffs_to_regular_season():
    result = _engine().evaluate(
        {"scenario": "team_competition", "season": 2024, "competition": "PO", "comparison_competition": "RS"},
        [], [101], 10, None,
    )
    assert result["result"]["latest"]["pace"] == 69.0
    assert result["result"]["comparison"]["pace"] == 72.0
    assert result["result"]["deltas"]["pace"] == -3.0
    assert result["support"]["method"] == "observed_data"


def test_player_and_team_trends_return_ordered_series():
    engine = _engine()
    player = engine.evaluate(
        {"scenario": "player_trend", "season": 2024, "competition": "RS"},
        [1], [], 10, None,
    )
    team = engine.evaluate(
        {"scenario": "team_trend", "season": 2024, "competition": "RS"},
        [], [101], 10, None,
    )
    assert [row["season"] for row in player["result"]["series"]] == [2023, 2024]
    assert player["result"]["rating_change"] == pytest.approx(.2)
    assert player["result"]["peak_rating"] == pytest.approx(7.2)
    assert [row["season"] for row in team["result"]["series"]] == [2023, 2024]


def test_rich_player_and_team_compare_stays_in_context():
    engine = _engine()
    players = engine.evaluate(
        {"scenario": "player_compare", "season": 2024, "competition": "RS"},
        [1, 2, 3], [], 10, None,
    )
    teams = engine.evaluate(
        {"scenario": "team_compare", "season": 2024, "competition": "RS"},
        [], [101, 102], 10, None,
    )
    assert [row["player"] for row in players["result"]["players"]] == ["Alpha", "Beta", "Gamma"]
    assert players["result"]["players"][0]["metrics"]["rating"] == pytest.approx(7.2)
    assert [row["team"] for row in teams["result"]["teams"]] == ["Red", "Blue"]
    assert teams["result"]["teams"][1]["metrics"]["net_rtg"] == 5.0


def test_lineup_fit_builds_all_pairwise_combinations():
    result = _engine().evaluate(
        {"scenario": "lineup_fit", "season": 2024, "competition": "RS"},
        [1, 2, 3, 4], [101], 10, None,
    )
    assert len(result["result"]["pairwise"]) == 6
    assert 0.0 <= result["result"]["overall_fit"] <= 1.0
    assert result["evidence"][0]["count"] == 6
    assert result["support"]["method"] == "analytical_lineup_complementarity"


def test_player_similarity_uses_standardised_same_context_pool():
    result = _engine().evaluate(
        {"scenario": "player_similarity", "season": 2024, "competition": "RS", "top_n": 2},
        [1], [], 10, None,
    )
    similar = result["result"]["similar_players"]
    assert len(similar) == 2
    assert all(row["player"] != "Alpha" for row in similar)
    assert similar[0]["distance"] <= similar[1]["distance"]
    assert result["support"]["samples"] == 3


def test_distribution_step_uses_same_context_and_fallback():
    engine = _engine()
    pace_step = engine._distribution_step("pace", 10, "RS", 2024)
    missing_step = engine._distribution_step("star_player_usage", 99, "RS", 2024)
    assert pace_step > 0
    assert missing_step == pytest.approx(.04)


def test_contract_rejects_unknown_scenario_and_bad_nested_keys():
    with pytest.raises(ValidationError):
        ScenarioRequestV2(scenario="invented", season=2025)
    with pytest.raises(ValidationError):
        ScenarioRequestV2(
            scenario="style_change",
            season=2025,
            style_overrides={"secret_metric": "higher"},
        )
    with pytest.raises(ValidationError):
        ScenarioRequestV2(
            scenario="style_change",
            season=2025,
            style_overrides={"pace": "extreme"},
        )
    with pytest.raises(ValidationError):
        ScenarioRequestV2(
            scenario="player_role_change",
            season=2025,
            player_overrides={"salary": 10},
        )


def test_scenarios_fail_explicitly_when_required_entities_are_missing():
    engine = _engine()
    with pytest.raises(ValueError, match="player is required"):
        engine.evaluate(
            {"scenario": "player_trend", "season": 2024, "competition": "RS"},
            [], [], 10, None,
        )
    with pytest.raises(ValueError, match="team is required"):
        engine.evaluate(
            {"scenario": "team_trend", "season": 2024, "competition": "RS"},
            [], [], 10, None,
        )



def test_player_intelligence_analysis_layers():
    engine = _engine()
    for scenario in (
        "metric_explanation",
        "role_analysis",
        "performance_stability",
        "team_usage_analysis",
        "regression_risk",
        "potential_synthesis",
        "shooting_decomposition",
        "defensive_decomposition",
        "performance_attribution",
    ):
        players = [1]
        teams = [101] if scenario == "team_usage_analysis" else []
        result = engine.evaluate(
            {"scenario": scenario, "season": 2024, "competition": "RS"},
            players, teams, 10, None,
        )
        assert result["result"]["player"] == "Alpha"
        assert result["support"]["method"]
        if scenario == "performance_attribution":
            decomposition = result["result"]["observed_change_decomposition"]
            assert decomposition["status"] == "available_descriptive"
            assert decomposition["is_causal"] is False
            assert decomposition["bb_rating_change_points"] is not None
            assert "non assegna quote causali" in decomposition["interpretation"]


def test_metric_explanation_uses_same_context_percentiles():
    data = _analysis_data()
    data["player_dict"][1]["global_id"] = "PLAYER-1"
    extra_row = data["player_stats"][
        (data["player_stats"]["player_id"] == 4)
        & (data["player_stats"]["season"] == 2024)
        & (data["player_stats"]["competition"] == "RS")
    ].iloc[0].to_dict()
    extra_row.update({"player_id": 5, "rating": 7.4, "ts_pct": .66, "usg_pct": .19})
    data["player_stats"] = pd.concat(
        [data["player_stats"], pd.DataFrame([extra_row])],
        ignore_index=True,
    )
    engine = _engine()
    engine.data = data
    engine.advanced = engine.advanced.__class__(data)
    result = engine.evaluate(
        {"scenario": "metric_explanation", "season": 2024, "competition": "RS"},
        [1], [], 10, None,
    )
    metrics = {row["metric"]: row for row in result["result"]["metrics"]}
    assert "rating" not in metrics
    assert metrics["bb_rating"]["value"] == 72
    assert metrics["ts_pct"]["context_percentile"] is not None
    assert metrics["usg_pct"]["meaning"] == "Share of team possessions used"


def test_role_analysis_tracks_current_role_and_history():
    result = _engine().evaluate(
        {"scenario": "role_analysis", "season": 2024, "competition": "RS"},
        [1], [], 10, None,
    )
    assert result["result"]["current_role"] == "scoring_role"
    assert len(result["result"]["history"]) == 2


def test_regression_risk_is_descriptive_not_probability():
    result = _engine().evaluate(
        {"scenario": "regression_risk", "season": 2024, "competition": "RS"},
        [1], [], 10, None,
    )
    assert 0.0 <= result["result"]["risk_index"] <= 1.0
    assert "probabilità calibrata" in result["limitations"][0]


def test_player_intelligence_orchestrates_question_layers():
    result = _engine().evaluate(
        {"scenario": "player_intelligence", "season": 2024, "competition": "RS",
         "parameters": {"question_key": "why_performing"}},
        [1], [], 10, None,
    )
    assert result["result"]["question_key"] == "why_performing"
    assert set(result["result"]["analyses"]) == {"performance_decomposition", "metric_explanation", "model_evidence"}
    assert result["result"]["answer_mode"] == "contextual_synthesis"


def test_player_intelligence_composes_performance_attribution_bundle():
    result = _engine().evaluate(
        {"scenario": "player_intelligence", "season": 2024, "competition": "RS",
         "parameters": {"question_key": "performance_attribution"}},
        [1], [], 10, None,
    )
    analyses = result["result"]["analyses"]
    assert set(analyses) == {
        "performance_decomposition",
        "role_analysis",
        "team_usage_analysis",
        "causal_team_effect",
        "metric_explanation",
        "model_evidence",
    }
    assert analyses["performance_decomposition"]["result"]["previous_season"] == 2023
    assert analyses["team_usage_analysis"]["result"]["team"] == "Red"
    assert analyses["causal_team_effect"]["result"]["causal_identification"] == "unavailable"
    assert analyses["causal_team_effect"]["result"]["causal_effect"] is None


def test_player_intelligence_composes_multiple_question_keys():
    result = _engine().evaluate(
        {"scenario": "player_intelligence", "season": 2024, "competition": "RS",
         "parameters": {"question_keys": ["real_improvement", "current_role", "stability"]}},
        [1], [], 10, None,
    )
    assert result["result"]["question_key"] is None
    assert result["result"]["question_keys"] == ["real_improvement", "current_role", "stability"]
    assert set(result["result"]["analyses"]) == {
        "performance_decomposition",
        "metric_explanation",
        "role_analysis",
        "performance_stability",
        "model_evidence",
    }


def test_teammate_exposure_panel_uses_canonical_bb_rating_and_roster_context():
    engine = _engine()
    engine.data["players"]["global_id"] = engine.data["players"]["id"].map(lambda value: f"PLAYER-{int(value)}")

    # Beta joins Alpha's team in the outcome season. Delta remains on a third
    # team as a never-shared control; Gamma was already Beta's teammate and
    # must be excluded from a new-exposure risk set.
    stats = engine.data["player_stats"]
    stats.loc[(stats["player_id"] == 2) & (stats["season"].astype(int) == 2023), "team_id"] = 102
    stats.loc[(stats["player_id"] == 2) & (stats["season"].astype(int) == 2024), "team_id"] = 101
    stats.loc[stats["player_id"] == 4, "team_id"] = 103
    engine.data["team_season_stats"] = pd.concat([
        engine.data["team_season_stats"],
        pd.DataFrame([
            {"team_id": 103, "league_id": 10, "season": 2023, "competition": "RS",
             "pace": 73.0, "offensive_rating": 111.0, "defensive_rating": 109.0,
             "net_rtg": 2.0, "three_point_attempt_rate": .35, "assists_per_game": 20.0},
            {"team_id": 103, "league_id": 10, "season": 2024, "competition": "RS",
             "pace": 74.0, "offensive_rating": 112.0, "defensive_rating": 109.0,
             "net_rtg": 3.0, "three_point_attempt_rate": .36, "assists_per_game": 21.0},
        ]),
    ], ignore_index=True)

    # A player with only an old historical row must not be included as a
    # control in later transition seasons.
    historical_only = engine.data["player_stats"].iloc[0].copy()
    historical_only["player_id"] = 999
    historical_only["team_id"] = 999
    historical_only["league_id"] = 10
    historical_only["season"] = 2000
    historical_only["competition"] = "RS"
    if "global_id" in historical_only.index:
        historical_only["global_id"] = "PLAYER-HIST"
    engine.data["player_stats"] = pd.concat(
        [engine.data["player_stats"], pd.DataFrame([historical_only])],
        ignore_index=True,
    )
    engine.data["players"] = pd.concat(
        [
            engine.data["players"],
            pd.DataFrame([{"id": 999, "global_id": "PLAYER-HIST"}]),
        ],
        ignore_index=True,
    )

    panel = engine._build_teammate_exposure_causal_panel(
        10, "RS", 2024, "PLAYER-2"
    )
    assert not panel.empty
    assert set(panel["teammate_global_id"]) == {"PLAYER-2"}
    assert set(panel["league_key"]) == {"A"}
    assert set(panel["competition"]) == {"RS"}
    focal_alpha = panel[panel["global_id"] == "PLAYER-1"].iloc[0]
    focal_delta = panel[panel["global_id"] == "PLAYER-4"].iloc[0]
    assert focal_alpha["treatment"] == 1
    assert focal_delta["treatment"] == 0
    # The continuing Beta/Gamma relationship is not treated as a new exposure.
    assert "PLAYER-3" not in set(panel["global_id"])
    assert 1 <= focal_alpha["outcome"] <= 100
    assert "rating" not in panel.columns
    assert "pretrend_delta_bb_rating" in panel.columns
    assert "pretrend_placebo_delta_bb_rating" in panel.columns
    assert "focal_team_changed" in panel.columns
    assert "teammate_team_changed" in panel.columns

    # A global refresh should emit the equivalent named slice for every
    # eligible teammate in this league/competition, in one context build.
    all_teammates = engine._build_teammate_exposure_causal_panel(
        10, "RS", 2024, None
    )
    assert not all_teammates.empty
    assert {"PLAYER-1", "PLAYER-2", "PLAYER-3"}.issubset(set(all_teammates["teammate_global_id"]))
    assert not all_teammates.duplicated(["global_id", "transition_season", "teammate_global_id"]).any()
    assert "PLAYER-HIST" not in set(all_teammates["teammate_global_id"])
    batch_named = all_teammates[all_teammates["teammate_global_id"] == "PLAYER-2"].sort_values("global_id")
    single_named = panel.sort_values("global_id")
    assert batch_named[["global_id", "transition_season", "treatment", "outcome"]].reset_index(drop=True).equals(
        single_named[["global_id", "transition_season", "treatment", "outcome"]].reset_index(drop=True)
    )


def test_empty_teammate_refresh_clears_stale_context_rows():
    engine = _engine()
    engine.data["player_stats"] = pd.DataFrame()

    class FakeConnection:
        def __init__(self, parent):
            self.parent = parent

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, statement, parameters):
            self.parent.statements.append((str(statement), dict(parameters)))
            return SimpleNamespace(rowcount=7)

    class FakeDatabaseEngine:
        def __init__(self):
            self.statements = []

        def begin(self):
            return FakeConnection(self)

    database = FakeDatabaseEngine()
    result = engine.refresh_teammate_exposure_causal_panel(
        database, source_league=10, competition="RS",
        through_season=2024, teammate_global_id=None,
    )

    assert result["status"] == "refreshed"
    assert result["rows"] == 0
    assert result["deleted_rows"] == 7
    statement, parameters = database.statements[0]
    assert 'DELETE FROM "AI_Source"."SimulationCausalPanel"' in statement
    assert "source_type = :source_type" in statement
    assert "teammate_global_id =" not in statement
    assert parameters["source_type"] == "teammate_exposure"
    assert parameters["league_key"] == "A"
    assert parameters["competition"] == "RS"


def test_teammate_exposure_estimator_accepts_pooled_seasons_without_player_repeats():
    from basketball_ai.causal_model.protocol import default_model_spec
    from basketball_ai.scenarios.causal_attribution import estimate_teammate_exposure_att

    rows = []
    for index in range(80):
        baseline_index = index % 40
        treatment = 1 if index < 40 else 0
        rows.append({
            "global_id": f"FOCAL-{index}",
            "teammate_global_id": "TEAMMATE-X",
            "league_key": "EL",
            "competition": "RS",
            "transition_season": 2020 + (baseline_index % 5),
            "treatment": treatment,
            "outcome": 60.0 + (baseline_index % 7) + 1.5 * treatment,
            "baseline_bb_rating": 50.0 + (baseline_index % 10),
            "pretrend_delta_bb_rating": 0.0,
            "pretrend_placebo_delta_bb_rating": 0.0,
            "minutes_pre": np.nan if index in {0, 40} else 20.0 + (baseline_index % 12),
            "usage_pre": np.nan if index in {1, 41} else 0.15 + (baseline_index % 5) * 0.01,
            "age_pre": np.nan if index in {2, 42} else 20.0 + (baseline_index % 15),
            "team_strength_pre": -4.0 + (baseline_index % 9),
            "team_pre_id": baseline_index % 20,
            "team_post_id": baseline_index % 20,
            "focal_team_changed": False,
            "role_pre": ("guard", "wing", "big")[baseline_index % 3],
        })
    result = estimate_teammate_exposure_att(
        pd.DataFrame(rows),
        teammate_global_id="TEAMMATE-X",
        model_spec=default_model_spec(),
    )
    assert result["available"] is True
    assert result["estimand"] == "secondary_named_teammate_exposure_ATT"
    assert result["primary_estimand"] == (
        "average_treatment_effect_on_treated_focal_player_roster_exposures"
    )
    assert result["treatment"] == "new_teammate_joins_focal_team_while_focal_team_stays_constant"
    assert result["diagnostics"]["rows"] == 80
    assert result["diagnostics"]["treated"] == 40
    assert result["diagnostics"]["control"] == 40


def test_historical_bb_rating_helper_preserves_missing_context_reason():
    from basketball_ai.bb_rating.engine import BBRatingEngine

    data = _analysis_data()
    data["players"]["global_id"] = data["players"]["id"].map(
        lambda value: f"PLAYER-{int(value)}"
    )
    data["player_stats"]["league_key"] = "A"
    rating_engine = BBRatingEngine(
        data["player_stats"], data["players"], data["leagues"]
    )
    engine = ChatScenarioEngine(SimpleNamespace(), data, bb_rating_engine=rating_engine)

    detail, diagnostic = engine._bb_rating_detail_for_season_with_diagnostic(
        "PLAYER-1", 10, 2022, "RS"
    )
    assert detail is None
    assert diagnostic["status"] == "rating_context_missing"
    assert diagnostic["reason"] == "no_canonical_bb_rating_rows_for_A_2022_RS"
    assert diagnostic["canonical_context_rows"] == 0


def test_causal_team_effect_exposes_historical_rating_failure_reasons():
    engine = _engine()

    class MissingHistoricalBBRating:
        def rate_player(self, global_id, *, league, season, phase):
            raise ValueError(
                f"No BB-Rating context for league={league} season={season} phase={phase}"
            )

    engine.bb_rating_engine = MissingHistoricalBBRating()
    result = engine.evaluate(
        {"scenario": "causal_team_effect", "season": 2024, "competition": "RS"},
        [1], [], 10, None,
    )
    payload = result["result"]

    assert payload["causal_identification"] == "unavailable"
    assert payload["observations"] == 0
    assert payload["historical_coverage"]["player_source_seasons"] == [2023, 2024]
    assert payload["historical_coverage"]["canonical_bb_rating_seasons"] == []
    assert [item["season"] for item in payload["historical_coverage"]["season_diagnostics"]] == [2023, 2024]
    assert all(
        "No BB-Rating context for league=A" in item["bb_rating_reason"]
        for item in payload["historical_coverage"]["season_diagnostics"]
    )
    assert "2023:" in payload["player_specific_team_attribution"]["reason"]
    assert "2024:" in payload["player_specific_team_attribution"]["reason"]
    causal_report = payload["causal_attribution_model"]
    assert set(causal_report["components"]) == {
        "individual_trajectory",
        "team_context",
        "roster_exposure",
        "lineup_complementarity",
        "joint_transition",
    }
    assert causal_report["decomposition"]["status"] == "not_additive"
    assert causal_report["decomposition"]["sum_of_effects"] is None


def test_team_switch_causal_panel_carries_pretrend_delta_and_team_cluster_ids():
    engine = _engine()
    data = engine.data
    data["players"]["global_id"] = data["players"]["id"].map(
        lambda value: f"PLAYER-{int(value)}"
    )
    prior_rows = data["player_stats"][
        data["player_stats"]["season"].astype(int) == 2023
    ].copy()
    prior_rows_2022 = prior_rows.copy()
    prior_rows_2022["season"] = 2022
    prior_rows_2022["rating"] = pd.to_numeric(prior_rows_2022["rating"], errors="coerce") - 0.1
    prior_rows_2021 = prior_rows.copy()
    prior_rows_2021["season"] = 2021
    prior_rows_2021["rating"] = pd.to_numeric(prior_rows_2021["rating"], errors="coerce") - 0.2
    data["player_stats"] = pd.concat(
        [data["player_stats"], prior_rows_2022, prior_rows_2021], ignore_index=True
    )
    prior_team_rows = data["team_season_stats"][
        data["team_season_stats"]["season"].astype(int) == 2023
    ].copy()
    prior_team_rows["season"] = 2022
    data["team_season_stats"] = pd.concat(
        [data["team_season_stats"], prior_team_rows], ignore_index=True
    )

    panel = engine._build_team_switch_causal_panel(10, "RS", 2024, expanded_support=False)
    assert not panel.empty
    assert {
        "pretrend_delta_bb_rating", "pretrend_placebo_delta_bb_rating",
        "team_pre_id", "team_post_id", "team_context_pre",
        "team_context_post", "team_context_delta", "team_context_change_before_outcome",
        "context_baseline_bb_rating", "context_outcome", "context_pretrend_placebo_delta_bb_rating",
        "context_team_pre_id", "context_team_post_id", "team_changed",
    }.issubset(panel.columns)
    assert panel["team_pre_id"].notna().all()
    assert panel["team_post_id"].notna().all()
    assert panel["pretrend_delta_bb_rating"].notna().any()
    assert panel["pretrend_placebo_delta_bb_rating"].notna().any()
    assert panel["team_context_pre"].notna().any()
    assert panel["team_context_post"].notna().any()
    assert panel["team_context_change_before_outcome"].notna().any()
    assert panel["context_baseline_bb_rating"].notna().any()
    assert panel["context_outcome"].notna().any()
    assert panel["context_pretrend_placebo_delta_bb_rating"].notna().any()


def test_team_switch_panel_falls_back_to_previous_rated_transition():
    """A player whose latest transition is unrated must not vanish from the panel."""
    engine = _engine()
    data = engine.data
    data["players"]["global_id"] = data["players"]["id"].map(
        lambda value: f"PLAYER-{int(value)}"
    )
    base = data["player_stats"][data["player_stats"]["season"].astype(int) == 2023].copy()
    extra = []
    for year in (2020, 2021, 2022):
        rows = base.copy()
        rows["season"] = year
        extra.append(rows)
    data["player_stats"] = pd.concat([data["player_stats"], *extra], ignore_index=True)
    team_rows = data["team_season_stats"][
        data["team_season_stats"]["season"].astype(int) == 2023
    ].copy()
    extra_teams = []
    for year in (2020, 2021, 2022):
        rows = team_rows.copy()
        rows["season"] = year
        extra_teams.append(rows)
    data["team_season_stats"] = pd.concat(
        [data["team_season_stats"], *extra_teams], ignore_index=True
    )

    full = engine._build_team_switch_causal_panel(10, "RS", 2024, expanded_support=False)
    assert not full.empty
    target = str(full.iloc[0]["global_id"])
    assert int(full.iloc[0]["transition_season"]) == 2024

    original = engine._bb_rating_outcome_for_season

    def missing_latest(global_id, league_id, season, competition):
        if str(global_id) == target and int(season) == 2024:
            return None
        return original(global_id, league_id, season, competition)

    engine._bb_rating_outcome_for_season = missing_latest
    panel = engine._build_team_switch_causal_panel(10, "RS", 2024, expanded_support=False)
    row = panel[panel["global_id"] == target]
    assert len(row) == 1
    assert int(row.iloc[0]["transition_season"]) == 2023
    assert len(panel) == len(full)


def test_team_switch_panel_expanded_support_keeps_all_transitions_and_two_stable_seasons():
    engine = _engine()
    data = engine.data
    data["players"]["global_id"] = data["players"]["id"].map(
        lambda value: f"PLAYER-{int(value)}"
    )
    base = data["player_stats"][data["player_stats"]["season"].astype(int) == 2023].copy()
    # Seasons 2022, 2023, 2024 only: three seasons, so the strict four-season
    # panel is empty while the expanded panel has the 2024 transition.
    earlier = base.copy()
    earlier["season"] = 2022
    data["player_stats"] = pd.concat([data["player_stats"], earlier], ignore_index=True)
    team_rows = data["team_season_stats"][
        data["team_season_stats"]["season"].astype(int) == 2023
    ].copy()
    team_rows["season"] = 2022
    data["team_season_stats"] = pd.concat(
        [data["team_season_stats"], team_rows], ignore_index=True
    )

    strict = engine._build_team_switch_causal_panel(10, "RS", 2024, expanded_support=False)
    expanded = engine._build_team_switch_causal_panel(10, "RS", 2024, expanded_support=True)
    assert strict.empty
    assert not expanded.empty
    assert set(expanded["transition_season"]) == {2024}
    assert expanded["pretrend_delta_bb_rating"].isna().all()
    assert expanded["pretrend_placebo_delta_bb_rating"].notna().any()

    # Add 2021: now each player has two valid transitions (2023 and 2024).
    older = base.copy()
    older["season"] = 2021
    data["player_stats"] = pd.concat([data["player_stats"], older], ignore_index=True)
    team_rows21 = team_rows.copy()
    team_rows21["season"] = 2021
    data["team_season_stats"] = pd.concat(
        [data["team_season_stats"], team_rows21], ignore_index=True
    )
    strict = engine._build_team_switch_causal_panel(10, "RS", 2024, expanded_support=False)
    expanded = engine._build_team_switch_causal_panel(10, "RS", 2024, expanded_support=True)
    assert strict["global_id"].is_unique
    assert set(expanded["transition_season"]) == {2023, 2024}
    assert not expanded.duplicated(["global_id", "transition_season"]).any()
    assert len(expanded) == 2 * len(strict)


def test_causal_bb_rating_outcome_is_unrounded_and_rejects_insufficient_quality():
    engine = _engine()
    detail = {"score": 61, "score_unrounded": 60.62, "quality": "high"}
    engine._bb_rating_detail_for_season = lambda *args: dict(detail)
    assert engine._bb_rating_outcome_for_season("PLAYER-1", 10, 2024, "RS") == 60.62

    detail.pop("score_unrounded")
    assert engine._bb_rating_outcome_for_season("PLAYER-1", 10, 2024, "RS") == 61.0

    detail.update(score_unrounded=60.62, quality="insufficient")
    assert engine._bb_rating_outcome_for_season("PLAYER-1", 10, 2024, "RS") is None

    engine._bb_rating_detail_for_season = lambda *args: None
    assert engine._bb_rating_outcome_for_season("PLAYER-1", 10, 2024, "RS") is None


def test_teammate_exit_panel_reports_why_it_is_empty():
    engine = _engine()
    panel = engine._build_teammate_exit_causal_panel(10, "RS", 1999, expanded_support=True)
    assert panel.empty
    assert panel.attrs["diagnostics"]["early_exit_stage"] == "team_switch_base_panel_empty"


def test_team_switch_panel_uses_canonical_team_identity_when_local_ids_drift():
    engine = _engine()
    data = engine.data
    data["players"]["global_id"] = data["players"]["id"].map(
        lambda value: f"PLAYER-{int(value)}"
    )
    canonical_teams = {101: "TEAM-RED", 102: "TEAM-BLUE"}
    data["teams"]["global_id"] = data["teams"]["id"].map(canonical_teams)
    data["player_stats"]["team_global_id"] = data["player_stats"]["team_id"].map(
        canonical_teams
    )

    # Supply four consecutive completed seasons for the strict causal design.
    prior_rows = data["player_stats"][
        data["player_stats"]["season"].astype(int) == 2023
    ].copy()
    prior_2022 = prior_rows.copy()
    prior_2022["season"] = 2022
    prior_2021 = prior_rows.copy()
    prior_2021["season"] = 2021
    data["player_stats"] = pd.concat(
        [data["player_stats"], prior_2022, prior_2021], ignore_index=True
    )

    data["team_season_stats"]["global_id"] = data["team_season_stats"]["team_id"].map(
        canonical_teams
    )
    prior_team_rows = data["team_season_stats"][
        (data["team_season_stats"]["season"].astype(int) == 2023)
        & (data["team_season_stats"]["competition"].astype(str).str.upper() == "RS")
    ].copy()
    prior_team_2022 = prior_team_rows.copy()
    prior_team_2022["season"] = 2022
    data["team_season_stats"] = pd.concat(
        [data["team_season_stats"], prior_team_2022], ignore_index=True
    )

    # The local player-stat IDs change in 2024, and team-stat IDs differ from
    # player-stat IDs throughout. The canonical team identity remains stable.
    current_rows = data["player_stats"]["season"].astype(int) == 2024
    data["player_stats"].loc[current_rows, "team_id"] += 10000
    data["player_stats"].loc[current_rows, "team_global_id"] = (
        data["player_stats"].loc[current_rows, "team_global_id"]
        .map(lambda value: str(value).strip().casefold())
    )
    data["team_season_stats"]["team_id"] = (
        data["team_season_stats"]["team_id"].astype(int) + 20000
    )

    panel = engine._build_team_switch_causal_panel(10, "RS", 2024, expanded_support=False)
    focal = panel[panel["global_id"] == "PLAYER-1"]
    assert not focal.empty
    row = focal.iloc[0]
    assert not bool(row["team_changed"])
    assert row["team_pre_id"] == row["team_post_id"] == "global:team-red"
    assert pd.notna(row["team_context_pre"])
    assert pd.notna(row["team_context_post"])
    assert pd.notna(row["team_context_change_before_outcome"])


def _add_current_season_team_switch_fixture(engine: ChatScenarioEngine, current_year: int) -> None:
    """Extend the small fixture with a real current-year team switch and history."""
    data = engine.data
    canonical_teams = {101: "TEAM-RED", 102: "TEAM-BLUE"}
    data["players"]["age"] = data["players"]["id"].map(lambda value: 25 + int(value))
    data["players"]["global_id"] = data["players"]["id"].map(
        lambda value: f"PLAYER-{int(value)}"
    )
    data["teams"]["global_id"] = data["teams"]["id"].map(canonical_teams)
    data["player_stats"]["team_global_id"] = data["player_stats"]["team_id"].map(canonical_teams)

    player_rows = [data["player_stats"].copy()]
    for year, source_year in ((2021, 2023), (2022, 2023), (2025, 2024), (current_year, 2024)):
        year_rows = data["player_stats"][
            data["player_stats"]["season"].astype(int) == source_year
        ].copy()
        year_rows["season"] = year
        if year == current_year:
            # One focal player changes from TEAM-RED in 2025 to TEAM-BLUE in 2026.
            year_rows.loc[year_rows["player_id"].astype(int) == 1, "team_id"] = 102
            year_rows["games_played"] = 4
        else:
            year_rows["games_played"] = 28
        year_rows["team_global_id"] = year_rows["team_id"].map(canonical_teams)
        player_rows.append(year_rows)
    data["player_stats"] = pd.concat(player_rows, ignore_index=True)

    data["team_season_stats"]["global_id"] = data["team_season_stats"]["team_id"].map(canonical_teams)
    team_rows = [data["team_season_stats"].copy()]
    for year, source_year in ((2021, 2023), (2022, 2023), (2025, 2024), (current_year, 2024)):
        year_rows = data["team_season_stats"][
            (data["team_season_stats"]["season"].astype(int) == source_year)
            & (data["team_season_stats"]["competition"].astype(str).str.upper() == "RS")
        ].copy()
        year_rows["season"] = year
        year_rows["global_id"] = year_rows["team_id"].map(canonical_teams)
        team_rows.append(year_rows)
    data["team_season_stats"] = pd.concat(team_rows, ignore_index=True)

    data["player_dict"] = {
        int(row.id): row.to_dict()
        for _, row in data["players"].iterrows()
    }


def test_current_season_team_switch_cohort_is_separate_and_provisional():
    current_year = int(pd.Timestamp.utcnow().year)
    engine = _engine()
    _add_current_season_team_switch_fixture(engine, current_year)

    provisional_panel = engine._build_team_switch_causal_panel(
        10, "RS", current_year, include_in_progress_outcome=True,
        expanded_support=False,
    )
    assert not provisional_panel.empty
    assert set(provisional_panel["transition_season"].astype(int)) == {current_year}
    assert provisional_panel["games_played_outcome"].ge(3).all()
    focal_panel = provisional_panel[provisional_panel["global_id"] == "PLAYER-1"]
    assert len(focal_panel) == 1
    assert bool(focal_panel.iloc[0]["team_changed"]) is True
    assert int(focal_panel.iloc[0]["games_played_outcome"]) == 4

    # Persisted/default panels remain completed-season-only.
    completed_panel = engine._build_team_switch_causal_panel(10, "RS", current_year, expanded_support=False)
    assert not completed_panel.empty
    assert int(completed_panel["transition_season"].max()) == current_year - 1

    result = engine.evaluate(
        {
            "scenario": "causal_team_effect",
            "season": current_year,
            "competition": "RS",
            "parameters": {"question_keys": ["causal_team_effect"]},
        },
        [1], [], 10, None,
    )
    payload = result["result"]
    scope = payload["causal_temporal_scope"]
    attribution = payload["player_specific_team_attribution"]
    assert scope["requested_season_included_in_provisional_cohort"] is True
    assert scope["causal_outcome_season_cutoff"] == current_year
    assert scope["current_season_cohort_rows_before_game_gate"] == 4
    assert scope["current_season_cohort_rows_after_game_gate"] == 4
    assert attribution["exposure"] == "team_switch"
    assert attribution["requested_transition"]["from_season"] == current_year - 1
    assert attribution["requested_transition"]["to_season"] == current_year
    assert attribution["requested_transition"]["team_changed"] is True
    assert attribution["is_provisional"] is True
    # The fixture is intentionally too small: route into the model, but do not
    # manufacture an ATT or a player-specific causal number when gates fail.
    assert payload["team_switch_cohort_att"]["available"] is False
    assert payload["team_switch_cohort_att"]["reason"] in {
        "team_switch_requires_promoted_causal_attribution_release",
        "team_cluster_support_insufficient",
        "insufficient_treated_control_support",
    }
    assert attribution["status"] == "inconclusive"


def test_current_season_cohort_allows_two_stable_pre_outcome_seasons_without_pretrend_leakage():
    current_year = int(pd.Timestamp.utcnow().year)
    engine = _engine()
    _add_current_season_team_switch_fixture(engine, current_year)

    # Simulate players whose EL history starts at t-2. The current transition
    # can be observed, but the t-3->t-2 covariate must remain missing.
    data = engine.data
    data["player_stats"] = data["player_stats"][
        data["player_stats"]["season"].astype(int) >= current_year - 2
    ].copy()
    data["team_season_stats"] = data["team_season_stats"][
        data["team_season_stats"]["season"].astype(int) >= current_year - 2
    ].copy()

    panel = engine._build_team_switch_causal_panel(
        10, "RS", current_year, include_in_progress_outcome=True,
        expanded_support=False,
    )
    assert not panel.empty
    assert set(panel["transition_season"].astype(int)) == {current_year}
    assert panel["pretrend_delta_bb_rating"].isna().all()
    assert panel["pretrend_placebo_delta_bb_rating"].notna().all()
    assert bool(
        panel.loc[panel["global_id"] == "PLAYER-1", "team_changed"].iloc[0]
    ) is True


def test_causal_team_effect_joins_descriptive_history_by_canonical_team_identity():
    engine = _engine()
    data = engine.data
    data["players"]["global_id"] = data["players"]["id"].map(
        lambda value: f"PLAYER-{int(value)}"
    )
    canonical_teams = {101: "TEAM-RED", 102: "TEAM-BLUE"}
    data["teams"]["global_id"] = data["teams"]["id"].map(canonical_teams)
    data["player_stats"]["team_global_id"] = data["player_stats"]["team_id"].map(
        canonical_teams
    )
    data["team_season_stats"]["global_id"] = data["team_season_stats"]["team_id"].map(
        canonical_teams
    )
    data["player_stats"].loc[
        data["player_stats"]["season"].astype(int) == 2024, "team_id"
    ] += 10000
    data["team_season_stats"]["team_id"] = (
        data["team_season_stats"]["team_id"].astype(int) + 20000
    )

    result = engine.evaluate(
        {"scenario": "causal_team_effect", "season": 2026, "competition": "RS"},
        [1], [], 10, None,
    )
    payload = result["result"]
    assert payload["observations"] == 2
    assert payload["current_context"]["team_context_score"] is not None
    assert payload["observed_change_decomposition"]["team_changed"] is False
    assert payload["causal_temporal_scope"]["requested_season"] == 2026
    assert payload["causal_temporal_scope"]["causal_outcome_season_cutoff"] == 2025
    assert payload["causal_temporal_scope"]["requested_season_excluded_from_causal_estimation"] is True
    assert any("La stagione 2026 è in corso" in item for item in result["limitations"])


def test_causal_team_effect_routes_stayers_to_same_team_context_path():
    engine = _engine()
    data = engine.data
    data["players"]["global_id"] = data["players"]["id"].map(
        lambda value: f"PLAYER-{int(value)}"
    )
    canonical_teams = {101: "TEAM-RED", 102: "TEAM-BLUE"}
    data["teams"]["global_id"] = data["teams"]["id"].map(canonical_teams)
    data["player_stats"]["team_global_id"] = data["player_stats"]["team_id"].map(
        canonical_teams
    )

    # Extend the player's timeline to four consecutive seasons.
    prior_rows = data["player_stats"][
        data["player_stats"]["season"].astype(int) == 2023
    ].copy()
    prior_2022 = prior_rows.copy()
    prior_2022["season"] = 2022
    prior_2021 = prior_rows.copy()
    prior_2021["season"] = 2021
    data["player_stats"] = pd.concat(
        [data["player_stats"], prior_2022, prior_2021], ignore_index=True
    )

    data["team_season_stats"]["global_id"] = data["team_season_stats"]["team_id"].map(
        canonical_teams
    )
    prior_team_rows = data["team_season_stats"][
        (data["team_season_stats"]["season"].astype(int) == 2023)
        & (data["team_season_stats"]["competition"].astype(str).str.upper() == "RS")
    ].copy()
    prior_team_2022 = prior_team_rows.copy()
    prior_team_2022["season"] = 2022
    # Red has a strong relative context in t-2 and a materially worse one in t-1.
    red = prior_team_2022["global_id"].astype(str).str.upper().eq("TEAM-RED")
    prior_team_2022.loc[red, ["offensive_rating", "defensive_rating", "assists_per_game", "three_point_attempt_rate", "pace"]] = [
        125.0, 95.0, 27.0, 0.50, 72.0
    ]
    prior_team_2022.loc[~red, ["offensive_rating", "defensive_rating", "assists_per_game", "three_point_attempt_rate", "pace"]] = [
        95.0, 125.0, 15.0, 0.25, 78.0
    ]
    data["team_season_stats"] = pd.concat(
        [data["team_season_stats"], prior_team_2022], ignore_index=True
    )

    # Different local IDs must not change the exposure classification.
    current_rows = data["player_stats"]["season"].astype(int) == 2024
    data["player_stats"].loc[current_rows, "team_id"] += 10000
    data["team_season_stats"]["team_id"] = (
        data["team_season_stats"]["team_id"].astype(int) + 20000
    )

    result = engine.evaluate(
        {"scenario": "causal_team_effect", "season": 2026, "competition": "RS"},
        [1], [], 10, None,
    )
    attribution = result["result"]["player_specific_team_attribution"]
    # This fixture has no 2025 or 2026 player outcomes. The estimator must not
    # reuse its old 2023->2024 same-team context transition as the requested
    # current-season transition.
    assert attribution["exposure"] == "undetermined"
    assert attribution["status"] == "inconclusive"
    assert attribution["reason"] == "requested_current_season_transition_not_available"
    assert result["result"]["causal_temporal_scope"]["requested_season_included_in_provisional_cohort"] is False
    assert result["result"]["causal_temporal_scope"]["causal_outcome_season_cutoff"] == 2025


def test_teammate_exposure_resolves_team_strength_by_global_identity():
    engine = _engine()
    data = engine.data
    data["players"]["global_id"] = data["players"]["id"].map(lambda value: f"PLAYER-{int(value)}")
    data["teams"]["global_id"] = data["teams"]["id"].map(lambda value: f"TEAM-{int(value)}")
    data["team_season_stats"]["global_id"] = data["team_season_stats"]["team_id"].map(
        lambda value: f"TEAM-{int(value)}"
    )
    # Simulate the source-ID drift that otherwise makes nearly every
    # team_strength_pre value missing despite an exact canonical team identity.
    data["team_season_stats"]["team_id"] = data["team_season_stats"]["team_id"] + 10000

    panel = engine._build_teammate_exposure_causal_panel(10, "RS", 2024, None)

    assert not panel.empty
    assert panel["team_strength_pre"].notna().all()
    assert set(panel.loc[panel["global_id"] == "PLAYER-1", "team_strength_pre"]) == {1.0}


def test_teammate_exposure_uses_aggregate_team_context_without_future_leakage():
    engine = _engine()
    data = engine.data
    data["players"]["global_id"] = data["players"]["id"].map(lambda value: f"PLAYER-{int(value)}")
    data["teams"]["global_id"] = data["teams"]["id"].map(lambda value: f"TEAM-{int(value)}")
    data["team_season_stats"]["global_id"] = data["team_season_stats"]["team_id"].map(
        lambda value: f"TEAM-{int(value)}"
    )
    data["team_season_stats"]["competition"] = "TOT"
    original_team_stats = data["team_season_stats"].copy()

    panel = engine._build_teammate_exposure_causal_panel(10, "RS", 2024, None)
    assert not panel.empty
    assert panel["team_strength_pre"].notna().all()

    # A later season cannot fill a missing pre-treatment team-strength value.
    data["team_season_stats"] = data["team_season_stats"][
        data["team_season_stats"]["season"].astype(int) > 2023
    ].copy()
    no_prior_strength = engine._build_teammate_exposure_causal_panel(10, "RS", 2024, None)
    assert not no_prior_strength.empty
    assert no_prior_strength["team_strength_pre"].isna().all()
    history_diagnostic = no_prior_strength.iloc[0]["_team_strength_diagnostic"]
    assert history_diagnostic["reason"] == "no_pre_treatment_team_season"
    assert history_diagnostic["baseline_year"] == 2023
    assert history_diagnostic["identity_matched_source_rows"] > 0
    assert history_diagnostic["source_rows_after_baseline"] == history_diagnostic[
        "identity_matched_source_rows"
    ]
    assert history_diagnostic["matched_source_seasons"]
    assert min(history_diagnostic["matched_source_seasons"]) > history_diagnostic["baseline_year"]

    # A team-stat value more than one season old is also too stale to impute.
    data["team_season_stats"] = original_team_stats[
        original_team_stats["season"].astype(int) == 2023
    ].copy()
    data["team_season_stats"]["season"] = 2021
    stale_strength = engine._build_teammate_exposure_causal_panel(10, "RS", 2024, None)
    assert not stale_strength.empty
    assert stale_strength["team_strength_pre"].isna().all()


def test_causal_team_effect_uses_canonical_bb_rating_and_controls_role_minutes_usage():
    data = _analysis_data()
    for player_id, player in data["player_dict"].items():
        player["global_id"] = f"PLAYER-{player_id}"
    # A team change and falling BB-Rating are deliberate, while native source
    # rating follows a different trend. The analysis must use only canonical
    # BB-Rating returned by the injected engine.
    data["player_stats"] = pd.concat([
        data["player_stats"],
        pd.DataFrame([
            {
                "player_id": 1, "team_id": 101, "league_id": 10, "season": 2020,
                "competition": "RS", "rating": 9.2, "games_played": 25,
                "minutes_per_game": 28, "points": 12, "assists": 4,
                "ts_pct": .57, "usg_pct": .20, "bpm": 2.0, "dbpm": .3,
            },
            {
                "player_id": 1, "team_id": 101, "league_id": 10, "season": 2021,
                "competition": "RS", "rating": 9.4, "games_played": 26,
                "minutes_per_game": 29, "points": 13, "assists": 4.2,
                "ts_pct": .58, "usg_pct": .21, "bpm": 2.1, "dbpm": .3,
            },
            {
                "player_id": 1, "team_id": 101, "league_id": 10, "season": 2022,
                "competition": "RS", "rating": 8.9, "games_played": 25,
                "minutes_per_game": 25, "points": 11, "assists": 4,
                "ts_pct": .56, "usg_pct": .22, "bpm": 2.0, "dbpm": .3,
            },
        ]),
    ], ignore_index=True)
    target_mask = (
        (data["player_stats"]["player_id"] == 1)
        & (data["player_stats"]["season"].astype(int) == 2024)
        & (data["player_stats"]["competition"].astype(str).str.upper() == "RS")
    )
    data["player_stats"].loc[target_mask, "team_id"] = 102
    data["team_season_stats"] = pd.concat([
        data["team_season_stats"],
        pd.DataFrame([
            {"team_id": 101, "league_id": 10, "season": 2020, "competition": "RS", "pace": 70.0, "offensive_rating": 108.0, "defensive_rating": 111.0, "net_rtg": -1.0, "three_point_attempt_rate": .32, "assists_per_game": 19.0},
            {"team_id": 102, "league_id": 10, "season": 2020, "competition": "RS", "pace": 73.0, "offensive_rating": 112.0, "defensive_rating": 110.0, "net_rtg": 2.0, "three_point_attempt_rate": .38, "assists_per_game": 21.0},
            {"team_id": 101, "league_id": 10, "season": 2021, "competition": "RS", "pace": 70.5, "offensive_rating": 109.0, "defensive_rating": 110.5, "net_rtg": -0.5, "three_point_attempt_rate": .33, "assists_per_game": 19.5},
            {"team_id": 102, "league_id": 10, "season": 2021, "competition": "RS", "pace": 73.5, "offensive_rating": 112.5, "defensive_rating": 109.5, "net_rtg": 2.5, "three_point_attempt_rate": .385, "assists_per_game": 21.5},
            {"team_id": 101, "league_id": 10, "season": 2022, "competition": "RS", "pace": 70.0, "offensive_rating": 108.0, "defensive_rating": 111.0, "net_rtg": -1.0, "three_point_attempt_rate": .32, "assists_per_game": 19.0},
            {"team_id": 102, "league_id": 10, "season": 2022, "competition": "RS", "pace": 73.0, "offensive_rating": 112.0, "defensive_rating": 110.0, "net_rtg": 2.0, "three_point_attempt_rate": .38, "assists_per_game": 21.0},
        ]),
    ], ignore_index=True)
    data["lineup_stints"] = pd.DataFrame([
        {
            "league_key": "A", "season": 2023, "competition": "RS",
            "team_id": 101, "opponent_team_id": 102,
            "player_ids": "1,2,3,4,5", "possessions": 150,
            "net_rtg": 6.0, "ortg": 110.0, "drtg": 104.0,
        },
        {
            "league_key": "A", "season": 2023, "competition": "RS",
            "team_id": 101, "opponent_team_id": 102,
            "player_ids": "2,3,4,5,6", "possessions": 150,
            "net_rtg": 1.0, "ortg": 106.0, "drtg": 105.0,
        },
        {
            "league_key": "A", "season": 2023, "competition": "RS",
            "team_id": 101, "opponent_team_id": 102,
            "player_ids": "1,3,4,5,6", "possessions": 150,
            "net_rtg": 6.0, "ortg": 110.0, "drtg": 104.0,
        },
        {
            "league_key": "A", "season": 2024, "competition": "RS",
            "team_id": 102, "opponent_team_id": 101,
            "player_ids": "1,2,3,4,5", "possessions": 150,
            "net_rtg": -4.0, "ortg": 103.0, "drtg": 107.0,
        },
        {
            "league_key": "A", "season": 2024, "competition": "RS",
            "team_id": 102, "opponent_team_id": 101,
            "player_ids": "2,3,4,5,6", "possessions": 150,
            "net_rtg": -1.0, "ortg": 105.0, "drtg": 106.0,
        },
        {
            "league_key": "A", "season": 2024, "competition": "RS",
            "team_id": 102, "opponent_team_id": 101,
            "player_ids": "1,3,4,5,6", "possessions": 150,
            "net_rtg": -4.0, "ortg": 103.0, "drtg": 107.0,
        },
    ])

    class CanonicalBBRating:
        def rate_player(self, global_id, *, league, season, phase):
            assert global_id == "PLAYER-1"
            assert league == "A"
            assert phase == "RS"
            return SimpleNamespace(score={2020: 80, 2021: 78, 2022: 76, 2023: 70, 2024: 63}[int(season)])

    result = ChatScenarioEngine(
        SimpleNamespace(), data, bb_rating_engine=CanonicalBBRating()
    ).evaluate(
        {"scenario": "causal_team_effect", "season": 2024, "competition": "RS"},
        [1], [], 10, None,
    )
    payload = result["result"]
    assert payload["causal_identification"] == "unavailable"
    assert payload["causal_effect"] is None
    causal_report = payload["causal_attribution_model"]
    assert set(causal_report["components"]) == {
        "individual_trajectory",
        "team_context",
        "roster_exposure",
        "lineup_complementarity",
        "joint_transition",
    }
    # The small synthetic feed exercises the four-cell path but does not
    # meet the production lineup/game support gates. The component must remain
    # present and explicitly observational rather than claiming an estimate.
    assert causal_report["components"]["lineup_complementarity"]["result"]["available"] is False
    assert causal_report["components"]["lineup_complementarity"]["result"]["causal_claim"] is False
    assert causal_report["components"]["lineup_complementarity"]["result"]["supported_pair_count"] == 0
    assert causal_report["components"]["joint_transition"]["result"]["available"] is False
    assert causal_report["decomposition"]["status"] == "not_additive"
    assert payload["association"]["bb_rating_vs_team_context_correlation"] is not None
    assert payload["association"]["adjusted"]["status"] == "insufficient_history"
    assert payload["association"]["adjusted"]["controls"] == [
        "season trend", "minutes per game", "usage", "observed role"
    ]
    assert payload["current_context"]["bb_rating"] == 63
    assert "rating" not in payload["current_context"]
    lineup = payload["lineup_context_association"]
    assert lineup["status"] == "exploratory_observational_association"
    assert lineup["outcome"] == "observed_team_net_rating"
    assert lineup["is_causal"] is False
    assert lineup["seasons_compared"] == 2
    assert lineup["player_lineup_possessions"] == 600
    assert lineup["other_lineup_possessions"] == 300
    assert lineup["net_rating_with_player"] == 1.0
    assert lineup["net_rating_without_player"] == 0.0
    assert lineup["difference"] == 1.0
    beta_association = next(
        item for item in lineup["teammate_associations"]
        if item["teammate"] == "Beta" and item["season"] == 2023
    )
    assert beta_association["status"] == "exploratory_observational_association"
    assert beta_association["possessions_with_both"] == 150
    assert beta_association["possessions_with_player_without_teammate"] == 150
    assert beta_association["difference"] == 0.0
    pair_complementarity = lineup["pair_complementarity_model"]
    assert pair_complementarity
    assert all(item["is_causal"] is False for item in pair_complementarity)
    assert all(item["is_individual_bb_rating_effect"] is False for item in pair_complementarity)
    assert all(item["outcome"] == "team_lineup_net_rating" for item in pair_complementarity)
    assert payload["team_switches"]
    switch = payload["team_switches"][-1]
    assert switch["bb_rating_change"] == -7
    assert switch["minutes_per_game_change"] is not None
    assert "rating_change" not in switch
    assert result["support"]["method"] == "within_player_observational_bb_rating_team_context"
    assert any("effetto causale" in item for item in result["limitations"])

    # Missing optional lineup data must not suppress the core team/BB-Rating analysis.
    result_without_lineups = ChatScenarioEngine(
        SimpleNamespace(),
        {**data, "lineup_stints": pd.DataFrame()},
        bb_rating_engine=CanonicalBBRating(),
    ).evaluate(
        {"scenario": "causal_team_effect", "season": 2024, "competition": "RS"},
        [1], [], 10, None,
    )
    absent_lineup = result_without_lineups["result"]["lineup_context_association"]
    assert absent_lineup["status"] == "unavailable"
    assert absent_lineup["is_causal"] is False
    assert absent_lineup["teammate_associations"] == []
    assert absent_lineup["pair_complementarity_model"] == []
    assert result_without_lineups["result"]["causal_effect"] is None
    assert result_without_lineups["result"]["causal_attribution_model"]["components"][
        "lineup_complementarity"
    ]["result"]["available"] is False


def test_player_intelligence_composes_shooting_and_defensive_evidence_bundles():
    engine = _engine()

    shooting = engine.evaluate(
        {"scenario": "player_intelligence", "season": 2024, "competition": "RS",
         "parameters": {"question_key": "shot_profile"}},
        [1], [], 10, None,
    )
    assert set(shooting["result"]["analyses"]) == {
        "performance_decomposition", "shooting_decomposition",
        "metric_explanation", "model_evidence",
    }

    defense = engine.evaluate(
        {"scenario": "player_intelligence", "season": 2024, "competition": "RS",
         "parameters": {"question_key": "defensive_reason"}},
        [1], [], 10, None,
    )
    assert set(defense["result"]["analyses"]) == {
        "performance_decomposition", "role_analysis",
        "defensive_decomposition", "metric_explanation", "model_evidence",
    }


def test_player_intelligence_expands_team_usage_and_keeps_counterfactual_explicit():
    engine = _engine()
    team_usage = engine.evaluate(
        {"scenario": "player_intelligence", "season": 2024, "competition": "RS",
         "parameters": {"question_key": "team_usage"}},
        [1], [], 10, None,
    )
    assert set(team_usage["result"]["analyses"]) == {
        "role_analysis", "performance_decomposition", "team_usage_analysis",
        "metric_explanation", "model_evidence",
    }

    counterfactual = engine.evaluate(
        {"scenario": "player_intelligence", "season": 2024, "competition": "RS",
         "parameters": {"question_key": "team_counterfactual"}},
        [1], [], 10, None,
    )
    assert set(counterfactual["result"]["analyses"]) == {"player_team", "model_evidence"}
    assert counterfactual["result"]["analyses"]["player_team"]["available"] is False
    evidence = counterfactual["result"]["analyses"]["model_evidence"]
    assert "reason" not in evidence["bb_rating_prediction"]
    assert "target_season" not in evidence["bb_rating_prediction"]


def test_clutch_analysis_uses_full_observed_advance_stats_clutch_profile():
    data = _analysis_data()
    clutch_fields = {
        "clutch_games": [("2023", 5), ("2024", 8)],
        "clutch_pts": [("2023", 2), ("2024", 4)],
        "clutch_fg2m": [("2023", 1), ("2024", 1)],
        "clutch_fg2a": [("2023", 1), ("2024", 2)],
        "clutch_fg3m": [("2023", 0), ("2024", 1)],
        "clutch_fg3a": [("2023", 4), ("2024", 3)],
        "clutch_ftm": [("2023", 0), ("2024", 1)],
        "clutch_fta": [("2023", 0), ("2024", 2)],
        "clutch_ast": [("2023", 1), ("2024", 2)],
        "clutch_orb": [("2023", 1), ("2024", 0)],
        "clutch_drb": [("2023", 1), ("2024", 3)],
        "clutch_stl": [("2023", 0), ("2024", 1)],
        "clutch_blk": [("2023", 0), ("2024", 0)],
        "clutch_tov": [("2023", 0), ("2024", 1)],
        "clutch_fg_pct": [("2023", .2), ("2024", .4)],
        "clutch_fg2_pct": [("2023", 1.0), ("2024", .5)],
        "clutch_fg3_pct": [("2023", 0.0), ("2024", 1/3)],
        "clutch_ft_pct": [("2023", None), ("2024", .5)],
        "clutch_efg_pct": [("2023", .2), ("2024", .5)],
        "clutch_ts_pct": [("2023", .2), ("2024", .48)],
        "clutch_ftr": [("2023", 0.0), ("2024", .4)],
        "clutch_three_par": [("2023", .8), ("2024", .6)],
        "clutch_ast_to_tov": [("2023", None), ("2024", 2.0)],
        "clutch_ortg": [("2023", 89.38), ("2024", 113.64)],
        "clutch_drtg": [("2023", 124.09), ("2024", 110.1)],
        "clutch_net_rtg": [("2023", -34.71), ("2024", 3.54)],
        "clutch_team_id": [("2023", None), ("2024", None)],
        "clutch_clutchness_rating": [("2023", "D"), ("2024", "C")],
    }
    stats = data["player_stats"]
    for column in clutch_fields:
        stats[column] = None
    mask = (
        (stats["player_id"] == 1)
        & (stats["competition"].astype(str).str.upper() == "RS")
    )
    for index in stats[mask].index:
        year = str(int(stats.loc[index, "season"]))
        for column, values in clutch_fields.items():
            match = next((value for row_year, value in values if row_year == year), None)
            stats.loc[index, column] = match

    result = ChatScenarioEngine(SimpleNamespace(), data).evaluate(
        {"scenario": "clutch_analysis", "season": 2024, "competition": "RS"},
        [1], [], 10, None,
    )
    payload = result["result"]
    latest = payload["latest_clutch"]
    assert payload["status"] == "available"
    assert latest["data_available"] is True
    assert latest["clutch_games"] == 8
    assert latest["clutch_pts"] == 4
    assert latest["clutch_pts_per_game"] == .5
    assert latest["clutch_fg2a"] == 2
    assert latest["clutch_fg3m"] == 1
    assert latest["clutch_ast"] == 2
    assert latest["clutch_stl"] == 1
    assert latest["clutch_ortg"] == 113.64
    assert latest["clutch_drtg"] == 110.1
    assert latest["clutch_net_rtg"] == 3.54
    assert latest["clutch_clutchness_rating"] == "C"
    assert payload["seasons_with_clutch_data"] == 2
    assert result["support"]["method"] == "observed_advance_stats_clutch"
    assert result["support"]["samples"] == 13


def test_clutch_analysis_does_not_present_empty_join_defaults_as_observed_zeroes():
    result = _engine().evaluate(
        {"scenario": "clutch_analysis", "season": 2024, "competition": "RS"},
        [1], [], 10, None,
    )
    payload = result["result"]
    assert payload["status"] == "unavailable"
    assert payload["latest_clutch"]["data_available"] is False
    assert "clutch_games" not in payload["latest_clutch"]
    assert "AdvanceStats_Clutch" in payload["reason"]
    assert result["support"]["samples"] == 0


def test_player_intelligence_composes_causal_team_effect_as_observational():
    result = _engine().evaluate(
        {"scenario": "player_intelligence", "season": 2024, "competition": "RS",
         "parameters": {"question_key": "causal_team_effect"}},
        [1], [], 10, None,
    )
    assert set(result["result"]["analyses"]) == {"causal_team_effect", "model_evidence"}
    analysis = result["result"]["analyses"]["causal_team_effect"]
    assert analysis["result"]["causal_identification"] in {
        "unavailable", "component_level_evidence"
    }
    assert analysis["result"]["causal_effect"] is None
    causal_report = analysis["result"]["causal_attribution_model"]
    assert causal_report["architecture_version"]
    assert set(causal_report["components"]) == {
        "individual_trajectory",
        "team_context",
        "roster_exposure",
        "lineup_complementarity",
        "joint_transition",
    }
    assert causal_report["components"]["individual_trajectory"]["contract"]["causal_claim"] is False
    assert causal_report["components"]["lineup_complementarity"]["result"]["causal_claim"] is False
    assert causal_report["decomposition"]["status"] == "not_additive"
    assert causal_report["decomposition"]["individual_residual"] is None


def test_player_intelligence_current_level_keeps_player_competition_separate_from_causal_analysis():
    result = _engine().evaluate(
        {
            "scenario": "player_intelligence",
            "season": 2024,
            "competition": "RS",
            "parameters": {"question_key": "current_level"},
        },
        [1], [], 10, None,
    )
    analyses = result["result"]["analyses"]
    assert "player_competition" in analyses
    assert analyses["player_competition"]["result"]["player"]
    assert "causal_attribution_model" not in analyses["player_competition"]["result"]


def test_player_intelligence_rejects_unknown_question_key():
    with pytest.raises(ValueError, match="unsupported Player Intelligence question_key"):
        _engine().evaluate(
            {"scenario": "player_intelligence", "season": 2024, "competition": "RS",
             "parameters": {"question_key": "unknown"}},
            [1], [], 10, None,
        )


def test_decomposition_uses_canonical_bb_rating_and_rate_adjusted_production():
    result = _engine().evaluate(
        {"scenario": "performance_decomposition", "season": 2024, "competition": "RS"},
        [1], [], 10, None,
    )
    payload = result["result"]
    assert payload["previous_season"] == 2023
    assert payload["current_season"] == 2024
    assert payload["current_season_status"] == "complete"
    assert payload["is_provisional"] is False
    assert set(payload["deltas"]) == {"volume", "efficiency", "role", "impact"}
    assert payload["deltas"]["volume"]["points"] == pytest.approx(1.0)
    # Native statistical rating must not leak through the decomposition payload.
    assert "rating" not in payload["deltas"]["impact"]
    assert "rating" not in payload["previous"]
    assert "rating" not in payload["current"]
    assert payload["previous_bb_rating"] == 70
    assert payload["current_bb_rating"] == 72
    assert payload["bb_rating_delta"] == 2
    assert payload["bb_rating_contribution_decomposition"]["available"] is False
    assert payload["rate_adjusted_production"]["unit"] == "per_36_minutes"
    assert payload["rate_adjusted_production"]["previous_per36"]["points_per36"] == pytest.approx(14.667)
    assert payload["rate_adjusted_production"]["current_per36"]["points_per36"] == pytest.approx(16.0)
    assert payload["interpretation"]["causal_attribution"] == "not_identified"


def test_bb_rating_component_decomposition_reconciles_without_causal_claim():
    previous = {
        "score": 60,
        "rating_composition": {
            "unrounded_bb_rating": 60.2,
            "metrics": [
                {"metric": "A", "display_name": "Efficienza al tiro", "dimension": "offense",
                 "contextual_percentile_pct": 55.0, "effective_weight": 0.5,
                 "score_deviation_from_midpoint_points": 6.0},
                {"metric": "B", "display_name": "Impatto difensivo", "dimension": "defense",
                 "contextual_percentile_pct": 52.0, "effective_weight": 0.5,
                 "score_deviation_from_midpoint_points": 3.7},
            ],
        },
    }
    current = {
        "score": 63,
        "rating_composition": {
            "unrounded_bb_rating": 63.1,
            "metrics": [
                {"metric": "A", "display_name": "Efficienza al tiro", "dimension": "offense",
                 "contextual_percentile_pct": 60.0, "effective_weight": 0.5,
                 "score_deviation_from_midpoint_points": 8.2},
                {"metric": "B", "display_name": "Impatto difensivo", "dimension": "defense",
                 "contextual_percentile_pct": 55.0, "effective_weight": 0.5,
                 "score_deviation_from_midpoint_points": 4.4},
            ],
        },
    }

    result = _bb_rating_contribution_decomposition(previous, current, 2023, 2024)

    assert result is not None
    assert result["available"] is True
    assert result["attribution_type"] == "mathematical_not_causal"
    assert result["bb_rating_delta"] == 3
    assert result["unrounded_bb_rating_delta_points"] == pytest.approx(2.9)
    assert result["sum_component_delta_points"] == pytest.approx(2.9)
    assert result["rounding_residual_points"] == pytest.approx(0.1)
    by_metric = {row["metric"]: row for row in result["components"]}
    assert by_metric["A"]["contribution_delta_points"] == pytest.approx(2.2)
    assert by_metric["B"]["contribution_delta_points"] == pytest.approx(0.7)
    assert result["dimensions"][0]["contribution_delta_points"] == pytest.approx(2.2)


def test_decomposition_marks_current_calendar_season_provisional():
    engine = _engine()
    data = engine.data
    current_year = int(pd.Timestamp.now().year)
    player_rows = data["player_stats"]
    target_mask = (
        (player_rows["player_id"] == 1)
        & (player_rows["league_id"] == 10)
        & (player_rows["competition"].astype(str).str.upper() == "RS")
    )
    base_rows = player_rows[target_mask].copy()
    data["player_stats"] = player_rows.loc[~target_mask].copy()
    previous_row = base_rows[base_rows["season"].astype(int) == 2023].iloc[0].to_dict()
    current_row = base_rows[base_rows["season"].astype(int) == 2024].iloc[0].to_dict()
    previous_row["season"] = current_year - 1
    current_row["season"] = current_year
    current_row["minutes_per_game"] = 35.0
    current_row["points"] = 14.0
    data["player_stats"] = pd.concat(
        [data["player_stats"], pd.DataFrame([previous_row, current_row])],
        ignore_index=True,
    )
    result = engine.evaluate(
        {"scenario": "performance_decomposition", "season": current_year, "competition": "RS"},
        [1], [], 10, None,
    )
    payload = result["result"]
    assert payload["current_season"] == current_year
    assert payload["current_season_status"] == "in_progress"
    assert payload["is_provisional"] is True



def test_player_scouting_filters_identity_and_ranks_playmakers():
    engine = _engine()
    data = engine.data
    data["player_dict"][1].update({"position": "PG", "nationality": "ITA", "birth_date": "2000-01-01"})
    data["player_dict"][2].update({"position": "SG", "nationality": "USA", "birth_date": "1998-01-01"})
    data["player_dict"][3].update({"position": "PG", "nationality": "ITA", "birth_date": "2002-01-01"})
    data["player_dict"][4].update({"position": "C", "nationality": "ITA", "birth_date": "1997-01-01"})
    result = engine.evaluate(
        {"scenario": "player_scouting", "season": 2024, "competition": "RS", "top_n": 5,
         "parameters": {"archetype": "playmaker", "role": "PG", "nationality": "ITA",
                        "age_range": [20, 25], "min_games": 10}},
        [], [], 10, None,
    )
    candidates = result["result"]["candidates"]
    assert candidates
    assert all(row["position"] == "PG" for row in candidates)
    assert all(row["nationality"] == "ITA" for row in candidates)
    assert all(20 <= row["age"] <= 25 for row in candidates)
    assert all(0 <= row["fit_score"] <= 100 for row in candidates)
    assert result["support"]["method"] == "transparent_weighted_percentile_scouting"



def test_player_scouting_scores_roster_complementarity_when_team_is_provided():
    engine = _engine()
    engine.data["team_player_relations"] = pd.DataFrame([
        {"player_id": 1, "team_id": 101, "season": 2024, "role": "PG"},
        {"player_id": 2, "team_id": 101, "season": 2024, "role": "SG"},
    ])
    result = engine.evaluate(
        {
            "scenario": "player_scouting",
            "season": 2024,
            "competition": "RS",
            "top_n": 10,
            "parameters": {"archetype": "balanced", "min_games": 10},
        },
        [],
        [101],
        10,
        None,
    )

    team_fit = result["result"]["team_fit"]
    candidates = {row["player"]: row for row in result["result"]["candidates"]}
    assert team_fit["status"] == "available"
    assert team_fit["completeness"] == "full"
    assert team_fit["team"] == "Red"
    assert team_fit["roster_source"] == "season_roster_relations_plus_observed_stats"
    assert team_fit["roster_player_count"] == 2
    assert team_fit["roster_players_with_stats"] == 2
    assert team_fit["roster_stats_coverage"]["statistics_coverage_pct"] == 100.0
    assert team_fit["roster_stats_coverage"]["complete"] is True
    assert team_fit["roster_needs"]
    assert result["result"]["ranking_basis"] == "team_fit"
    assert result["support"]["method"] == "roster_aware_scouting_fit"

    # Candidates outside the roster are compared with both current roster players;
    # existing roster members are compared with the other member, not themselves.
    assert candidates["Gamma"]["complementarity_pairs"] == 2
    assert candidates["Delta"]["complementarity_pairs"] == 2
    assert candidates["Alpha"]["complementarity_pairs"] == 1
    assert candidates["Beta"]["complementarity_pairs"] == 1
    assert all(
        row["team_fit_score"] is not None
        and 0 <= row["fit_score"] <= 100
        and row["complementarity_score"] is not None
        for row in candidates.values()
    )
    assert team_fit["complementarity_pairs_evaluated"] == 6
    assert result["evidence"][-1] == {"type": "roster_complementarity_pairs", "count": 6}
    assert result["result"]["acquisition_impact_model"]["status"] == "roster_history_unavailable"
    assert all(row["acquisition_impact"]["estimated_incremental_net_rating"] is None for row in candidates.values())



def test_player_scouting_marks_observed_stats_fallback_as_partial_fit():
    engine = _engine()
    result = engine.evaluate(
        {
            "scenario": "player_scouting",
            "season": 2024,
            "competition": "RS",
            "top_n": 10,
            "parameters": {"archetype": "balanced", "min_games": 10},
        },
        [],
        [101],
        10,
        None,
    )

    team_fit = result["result"]["team_fit"]
    assert team_fit["status"] == "partial"
    assert team_fit["completeness"] == "partial"
    assert team_fit["roster_source"] == "observed_player_competition_stats"
    assert team_fit["roster_stats_coverage"]["membership_source_is_authoritative"] is False
    assert team_fit["roster_stats_coverage"]["complete"] is False
    assert result["result"]["ranking_basis"] == "team_fit_partial"
    assert result["support"]["method"] == "partial_roster_aware_scouting_fit"
    assert all(row["team_fit_score"] is not None for row in result["result"]["candidates"])
    assert any("non va interpretata come valutazione completa" in item for item in result["limitations"])


def test_player_scouting_marks_missing_roster_statistics_as_partial_fit():
    engine = _engine()
    engine.data["team_player_relations"] = pd.DataFrame([
        {"player_id": 1, "team_id": 101, "season": 2024, "role": "PG"},
        {"player_id": 2, "team_id": 101, "season": 2024, "role": "SG"},
        {"player_id": 99, "team_id": 101, "season": 2024, "role": "C"},
    ])
    result = engine.evaluate(
        {
            "scenario": "player_scouting",
            "season": 2024,
            "competition": "RS",
            "top_n": 10,
            "parameters": {"archetype": "balanced", "min_games": 10},
        },
        [],
        [101],
        10,
        None,
    )

    team_fit = result["result"]["team_fit"]
    coverage = team_fit["roster_stats_coverage"]
    assert team_fit["status"] == "partial"
    assert team_fit["roster_player_count"] == 3
    assert team_fit["roster_players_with_stats"] == 2
    assert coverage["members_without_usable_stats"] == 1
    assert coverage["statistics_coverage_pct"] == pytest.approx(66.7)
    assert coverage["complete"] is False
    assert result["result"]["ranking_basis"] == "team_fit_partial"


def test_player_scouting_does_not_claim_team_fit_without_roster_context():
    result = _engine().evaluate(
        {
            "scenario": "player_scouting",
            "season": 2024,
            "competition": "RS",
            "top_n": 3,
            "parameters": {"archetype": "balanced", "min_games": 10},
        },
        [],
        [999],
        10,
        None,
    )

    assert result["result"]["team_fit"]["status"] == "unavailable"
    assert result["result"]["ranking_basis"] == "individual_scouting"
    assert all(row["team_fit_score"] is None for row in result["result"]["candidates"])
    assert any("Team Fit completo non è stato calcolato" in item for item in result["limitations"])

def test_player_scouting_rejects_unknown_archetype():
    with pytest.raises(ValueError, match="unsupported scouting archetype"):
        _engine().evaluate(
            {"scenario": "player_scouting", "season": 2024, "competition": "RS",
             "source_league": "10", "parameters": {"archetype": "magic"}},
            [], [], 10, None,
        )



def test_player_scouting_is_registered_in_request_contract():
    request = ScenarioRequestV2(
        scenario="player_scouting",
        source_league="ITA1",
        season=2026,
        competition="RS",
        top_n=10,
        parameters={
            "archetype": "playmaker",
            "nationality": "ITA",
            "min_age": 22,
            "max_age": 28,
            "role": "PG",
        },
    )
    assert request.scenario == "player_scouting"
    assert request.parameters["archetype"] == "playmaker"
    assert request.top_n == 10


def test_player_intelligence_finds_recent_contexts_across_adjacent_seasons():
    data = _analysis_data()
    players = data["players"].copy()
    players["global_id"] = players["id"].map({
        1: "174019", 2: "global-2", 3: "global-3", 4: "global-4"
    })
    players = pd.concat([
        players,
        pd.DataFrame([{
            "id": 5, "name": "Leandro Nicolas Bolmaro", "position": "SG",
            "current_team_id": 201, "current_league_id": 20, "global_id": "174019",
        }]),
    ], ignore_index=True)
    data["players"] = players
    data["player_dict"] = {
        int(row["id"]): row
        for row in players.to_dict("records")
    }

    base_stats = data["player_stats"]
    data["player_stats"] = pd.concat([
        base_stats,
        pd.DataFrame([
            {
                "player_id": 1, "team_id": 101, "league_id": 10,
                "season": 2026, "competition": "RS", "rating": 7.1,
                "games_played": 1, "minutes_per_game": 25.0,
                "points": 11.0, "rebounds": 5.0, "assists": 2.0,
                "global_id": "174019",
            },
            {
                "player_id": 5, "team_id": 201, "league_id": 20,
                "season": 2025, "competition": "RS", "rating": 6.8,
                "games_played": 24, "minutes_per_game": 19.0,
                "points": 6.0, "rebounds": 3.0, "assists": 2.5,
                "global_id": "174019",
            },
            {
                "player_id": 5, "team_id": 201, "league_id": 20,
                "season": 2024, "competition": "RS", "rating": 6.6,
                "games_played": 28, "minutes_per_game": 17.0,
                "points": 5.0, "rebounds": 2.5, "assists": 2.0,
                "global_id": "174019",
            },
        ]),
    ], ignore_index=True)
    engine = ChatScenarioEngine(SimpleNamespace(), data)

    contexts = engine._player_intelligence_context_leagues(
        spec={"season": 2026},
        player_id=1,
        season=2026,
        competition="RS",
        source_league=None,
    )

    # League 10 has a 2026 row; league 20's latest row is 2025. The canonical
    # identity must expose both recent contexts while excluding league 20's 2024
    # row from discovery.
    assert contexts == [10, 20]



def test_nationality_codes_are_canonicalized_and_matched_exactly():
    assert normalize_nationality("DEU") == "DE"
    assert normalize_nationality("GER") == "DE"
    assert normalize_nationality("ITA") == "ITA"
    assert nationality_matches("DE", "DEU")
    assert nationality_matches("DEU", "DE")
    assert nationality_matches("ITA", "ITA")
    assert not nationality_matches("IT", "ITA")
    assert nationality_matches("Germany", "DEU")
    assert not nationality_matches("DE", "DEN")


def test_player_scouting_exposes_extensible_multi_label_archetype_profiles():
    engine = _engine()
    result = engine.evaluate(
        {
            "scenario": "player_scouting",
            "season": 2024,
            "competition": "RS",
            "top_n": 5,
            "parameters": {"archetype": "balanced", "min_games": 0},
        },
        [], [], 10, None,
    )
    candidates = result["result"]["candidates"]
    assert len(ARCHETYPE_METRICS) >= 50
    assert {"playmaker", "scorer", "perimeter_defender", "rim_protector",
            "three_and_d", "high_impact_low_usage", "big"}.issubset(ARCHETYPE_METRICS)
    assert candidates
    for candidate in candidates:
        profiles = candidate["archetype_profiles"]
        assert profiles
        assert len(profiles) <= 8
        assert all(0 <= item["score"] <= 100 for item in profiles)
        assert all(item["confidence"] in {"low", "medium", "high"} for item in profiles)
        assert candidate["archetype_evidence"] == "league_season_competition_percentiles"
        coverage = candidate["archetype_profile_coverage"]
        assert coverage["catalog_size"] == len(ARCHETYPE_METRICS)
        assert coverage["scored_profiles"] + coverage["unscored_profile_count"] == coverage["catalog_size"]
        assert isinstance(candidate["primary_archetypes"], list)


def test_hoopmetrics_advanced_roles_map_to_primary_scouting_archetypes():
    mapped = map_advanced_roles(
        "PRIMARY BALL HANDLER",
        "PERIMETER DEFENDER",
        "ELITE 2-WAY PG",
    )
    assert mapped["offensive"] == "PRIMARY BALL HANDLER"
    assert mapped["defensive"] == "PERIMETER DEFENDER"
    assert mapped["combined"] == "ELITE 2-WAY PG"
    assert {"playmaker", "primary_creator", "perimeter_defender", "two_way"}.issubset(
        set(mapped["archetypes"])
    )
    assert mapped["source"] == "hoopmetrics_engine_advanced_roles"
    assert mapped["mapping_coverage"] == 1.0


def test_hoopmetrics_unknown_advanced_role_is_preserved_and_reported():
    mapped = map_advanced_roles("NEW FUTURE ROLE", None, None)
    assert mapped["offensive"] == "NEW FUTURE ROLE"
    assert mapped["archetypes"] == []
    assert mapped["unmapped_roles"] == [
        {"dimension": "offensive", "role": "NEW FUTURE ROLE"}
    ]



def test_causal_panel_builders_skip_nullable_ids_and_seasons():
    engine = _engine()
    engine.data["players"]["global_id"] = engine.data["players"]["id"].map(
        lambda value: f"PLAYER-{int(value)}"
    )
    engine.data["player_stats"]["global_id"] = engine.data["player_stats"]["player_id"].map(
        lambda value: f"PLAYER-{int(value)}"
    )

    # The strict team-switch design needs t-3, t-2, t-1, t consecutive
    # observations so it can separate an adjustment trend from a distinct
    # pre-treatment placebo period.
    prior_player_rows = engine.data["player_stats"][
        engine.data["player_stats"]["season"].astype(int) == 2023
    ].copy()
    player_rows_2022 = prior_player_rows.copy()
    player_rows_2022["season"] = 2022
    player_rows_2021 = prior_player_rows.copy()
    player_rows_2021["season"] = 2021
    engine.data["player_stats"] = pd.concat(
        [engine.data["player_stats"], player_rows_2022, player_rows_2021],
        ignore_index=True,
    )
    prior_team_rows = engine.data["team_season_stats"][
        engine.data["team_season_stats"]["season"].astype(int) == 2023
    ].copy()
    team_rows_2022 = prior_team_rows.copy()
    team_rows_2022["season"] = 2022
    team_rows_2021 = prior_team_rows.copy()
    team_rows_2021["season"] = 2021
    engine.data["team_season_stats"] = pd.concat(
        [engine.data["team_season_stats"], team_rows_2022, team_rows_2021],
        ignore_index=True,
    )

    invalid_player = engine.data["player_stats"].iloc[0].copy()
    invalid_player["player_id"] = pd.NA
    invalid_player["season"] = 2025
    invalid_player["global_id"] = "PLAYER-1"
    engine.data["player_stats"] = pd.concat(
        [engine.data["player_stats"], pd.DataFrame([invalid_player])],
        ignore_index=True,
    )

    invalid_team = engine.data["team_season_stats"].iloc[0].copy()
    invalid_team["team_id"] = pd.NA
    invalid_team["league_id"] = pd.NA
    invalid_team["season"] = pd.NA
    engine.data["team_season_stats"] = pd.concat(
        [engine.data["team_season_stats"], pd.DataFrame([invalid_team])],
        ignore_index=True,
    )

    team_switch = engine._build_team_switch_causal_panel(10, "RS", 2024, expanded_support=False)
    teammate = engine._build_teammate_exposure_causal_panel(10, "RS", 2024, None)

    assert not team_switch.empty
    assert not teammate.empty
    assert team_switch["transition_season"].notna().all()
    assert teammate["transition_season"].notna().all()

def test_teammate_exposure_records_reason_when_team_strength_metrics_are_missing():
    engine = _engine()
    data = engine.data
    data["players"]["global_id"] = data["players"]["id"].map(lambda value: f"PLAYER-{int(value)}")

    # Make Alpha move from team 101 to 102 so the fixture contains newly observed
    # teammate exposures, and remove all eligible strength metrics for Alpha's
    # baseline team-season.
    move = (
        (data["player_stats"]["player_id"] == 1)
        & (data["player_stats"]["season"].astype(int) == 2024)
        & (data["player_stats"]["competition"].astype(str).str.upper() == "RS")
    )
    data["player_stats"].loc[move, "team_id"] = 102
    missing_strength = (
        (data["team_season_stats"]["team_id"] == 101)
        & (data["team_season_stats"]["season"].astype(int) == 2023)
    )
    for column in ("net_rtg", "offensive_rating", "defensive_rating"):
        data["team_season_stats"].loc[missing_strength, column] = None

    panel = engine._build_teammate_exposure_causal_panel(10, "RS", 2024, None)
    assert not panel.empty
    focal_alpha = panel[panel["global_id"] == "PLAYER-1"]
    assert not focal_alpha.empty
    assert focal_alpha["team_strength_pre"].isna().all()
    diagnostic = focal_alpha.iloc[0]["_team_strength_diagnostic"]
    assert diagnostic["status"] == "missing"
    assert diagnostic["reason"] == "team_strength_metrics_missing"
    assert diagnostic["match_method"] == "team_id"

def test_teammate_exposure_uses_canonical_team_global_id_when_local_ids_differ():
    engine = _engine()
    data = engine.data
    data["players"]["global_id"] = data["players"]["id"].map(
        lambda value: f"PLAYER-{int(value)}"
    )

    canonical_teams = {101: "TEAM-RED", 102: "TEAM-BLUE"}
    data["teams"]["global_id"] = data["teams"]["id"].map(canonical_teams)

    # Alpha switches from team 101 to 102. The player source carries the
    # canonical identity while local team IDs in the team-stat feed differ.
    move = (
        (data["player_stats"]["player_id"] == 1)
        & (data["player_stats"]["season"].astype(int) == 2024)
        & (data["player_stats"]["competition"].astype(str).str.upper() == "RS")
    )
    data["player_stats"].loc[move, "team_id"] = 102
    data["player_stats"]["team_global_id"] = data["player_stats"]["team_id"].map(
        canonical_teams
    )

    data["team_season_stats"]["team_id"] = (
        data["team_season_stats"]["team_id"].astype(int) + 1000
    )
    data["team_season_stats"]["global_id"] = data["team_season_stats"]["team_id"].map(
        {1101: "TEAM-RED", 1102: "TEAM-BLUE"}
    )

    panel = engine._build_teammate_exposure_causal_panel(10, "RS", 2024, None)
    focal_alpha = panel[panel["global_id"] == "PLAYER-1"]
    assert not focal_alpha.empty
    assert focal_alpha["team_strength_pre"].notna().all()
    assert focal_alpha["team_strength_pre"].eq(1.0).all()
    assert focal_alpha["_team_strength_diagnostic"].map(
        lambda item: item["match_method"]
    ).eq("global_id").all()


def test_teammate_exit_away_context_uses_full_regular_season_roster(monkeypatch):
    """AWAY absences must not be interpreted as roster exits."""
    seasons = [2019, 2020, 2021, 2022]
    members = ["FOCAL", "T0", "T1", "T2", "T3", "T4", "T5"]
    positions = ["PG", "SG", "SF", "PF", "C", "G", "F"]
    player_to_local = {player: index + 1 for index, player in enumerate(members)}

    players = pd.DataFrame([
        {
            "id": player_to_local[player],
            "global_id": player,
            "name": player,
            "position": positions[index],
            "age": 27,
        }
        for index, player in enumerate(members)
    ])
    teams = pd.DataFrame([{"id": 101, "global_id": "TEAM-101", "name": "Team 101"}])

    player_rows = []
    for year in seasons:
        # The actual RS roster is unchanged across every season.
        for player in members:
            player_rows.append({
                "player_id": player_to_local[player],
                "season": year,
                "league_id": 10,
                "competition": "RS",
                "team_id": 101,
                "minutes_per_game": 24.0,
                "games_played": 30,
                "role": positions[player_to_local[player] - 1],
            })

        # AWAY is only a descriptive split: T5 has no away appearance in 2022,
        # but remains an RS teammate and must not be marked as a roster exit.
        away_members = members if year < 2022 else members[:-1]
        for player in away_members:
            player_rows.append({
                "player_id": player_to_local[player],
                "season": year,
                "league_id": 10,
                "competition": "AWAY",
                "team_id": 101,
                "minutes_per_game": 24.0,
                "games_played": 15,
                "role": positions[player_to_local[player] - 1],
            })

    team_rows = [
        {
            "team_id": 101,
            "season": year,
            "league_id": 10,
            "competition": "AWAY",
            "net_rtg": 1.0,
            "offensive_rating": 110.0,
            "defensive_rating": 109.0,
            "assists_per_game": 18.0,
            "three_point_attempt_rate": 0.38,
            "pace": 72.0,
        }
        for year in seasons
    ]
    data = {
        "player_stats": pd.DataFrame(player_rows),
        "players": players,
        "teams": teams,
        "team_season_stats": pd.DataFrame(team_rows),
    }
    engine = ChatScenarioEngine(SimpleNamespace(), data, bb_rating_engine=object())
    monkeypatch.setattr(engine, "_league_key", lambda _league: "EL")

    rating_calls = []

    def mock_rating(global_id, _league, year, competition):
        rating_calls.append((str(global_id), int(year), str(competition)))
        return 60 + (int(year) - 2019) + (player_to_local[str(global_id)] % 3)

    monkeypatch.setattr(engine, "_bb_rating_outcome_for_season", mock_rating)

    panel = engine._build_teammate_exit_causal_panel(10, "AWAY", 2022, expanded_support=False)
    focal = panel[panel["global_id"] == "FOCAL"]

    assert len(focal) == 1
    assert focal.iloc[0]["treatment"] == 0
    assert focal.iloc[0]["roster_departed_teammates"] == 0
    assert focal.iloc[0]["roster_new_teammates"] == 0
    assert all(
        (player, 2020, "RS") in rating_calls
        for player in members
        if player != "FOCAL"
    )



def test_depurated_outcome_drops_team_context_metrics():
    engine = ChatScenarioEngine(
        None, {}, bb_rating_engine=object(),
        outcome_exclude_metrics=("RAPTOR", "VORP"),
    )
    detail = {
        "score": 70,
        "metrics": {
            "RAPTOR": {"percentile": 1.0, "weight": 0.5},
            "VORP": {"percentile": 1.0, "weight": 0.1},
            "TS%": {"percentile": 0.5, "weight": 0.2},
            "PER": {"percentile": 0.5, "weight": 0.1},
            "AST%": {"percentile": 0.5, "weight": 0.1},
            "POINTS": {"percentile": 0.9, "weight": 0.0},
        },
    }
    assert engine._depurated_outcome(detail) == pytest.approx(0.5 * 99.0 + 1.0)
    detail["metrics"] = {"RAPTOR": {"percentile": 1.0, "weight": 0.5}, "TS%": {"percentile": 0.5, "weight": 0.2}}
    assert engine._depurated_outcome(detail) is None


def _scouting_pool(league_ids=(10,)):
    rows, players = [], {}
    pid = 0
    for league_id in league_ids:
        for i in range(12):
            pid += 1
            rows.append({
                "player_id": pid, "league_id": league_id, "season": 2024, "competition": "RS",
                "team_id": 1, "games_played": 30, "minutes_per_game": 25.0, "rating": 5.0 + i * 0.1,
                "assists": float(i), "ast_pct": 0.05 + 0.02 * i, "tov_pct": 0.15, "bpm": float(i) / 4,
                "ts_pct": 0.55, "usg_pct": 0.20,
            })
            players[pid] = {
                "id": pid, "position": "PG", "nationality": "ITA" if i < 2 else "USA",
                "birth_date": "2000-01-01", "global_id": f"P{pid}",
            }
    leagues = {lid: {"id": lid, "name": f"L{lid}", "league_key": f"L{lid}"} for lid in league_ids}
    return {
        "player_stats": pd.DataFrame(rows), "player_dict": players,
        "team_dict": {}, "league_dict": leagues, "players": pd.DataFrame(players.values()),
        "teams": pd.DataFrame(), "leagues": pd.DataFrame(leagues.values()),
        "team_season_stats": pd.DataFrame(), "team_player_relations": pd.DataFrame(),
    }


def test_scouting_percentiles_use_the_whole_league_pool_not_the_filtered_candidates():
    engine = ChatScenarioEngine(None, _scouting_pool())
    result = engine.evaluate(
        {"scenario": "player_scouting", "season": 2024, "competition": "RS", "top_n": 5,
         "parameters": {"archetype": "playmaker", "role": "PG", "nationality": "ITA", "min_games": 10}},
        [], [], 10, None,
    )
    candidates = result["result"]["candidates"]
    assert candidates and all(row["percentile_reference"] == "league_pool" for row in candidates)
    # The two Italians are the league's weakest passers: they must not score high
    # just because they are the only candidates.
    assert max(row["fit_score"] for row in candidates) < 40


def test_scouting_without_league_searches_all_leagues_and_merges():
    engine = ChatScenarioEngine(None, _scouting_pool((10, 20)))
    result = engine.evaluate(
        {"scenario": "player_scouting", "season": 2024, "competition": "RS", "top_n": 3,
         "parameters": {"archetype": "playmaker", "nationality": "ITA", "min_games": 10}},
        [], [], None, None,
    )
    assert sorted(result["result"]["leagues_searched"]) == ["L10", "L20"]
    assert {row["league"] for row in result["result"]["candidates"]} <= {"L10", "L20"}
    assert result["support"]["method"] == "multi_league_transparent_scouting"
    assert all("ranking_score" in row for row in result["result"]["candidates"])


def test_teammate_exit_panel_judges_turnover_on_the_rotation_not_the_whole_roster(monkeypatch):
    """Bench churn must not turn every stable team into a 'mixed join/exit' row."""
    teams = {
        # Rotation untouched; only a bench player leaves and another joins.
        101: ["FA"] + [f"A{i}" for i in range(6)] + ["BENCH_OUT"],
        # A rotation player leaves and a bench player already on the roster is promoted.
        202: ["FB"] + [f"B{i}" for i in range(6)] + ["STAR", "PROMOTED"],
        # Two rotation exits and one rotation arrival: mixed for the strict panel,
        # a valid treated row for validation cohorts (<= 1 concurrent arrival).
        303: ["FC"] + [f"C{i}" for i in range(6)] + ["X1", "X2"],
    }
    local = {player: index + 1 for index, player in enumerate(sorted({p for r in teams.values() for p in r} | {"BENCH_IN", "Y1"}))}
    meta = [
        {"id": i, "global_id": p, "name": p, "position": ["PG", "SG", "SF", "PF", "C", "G", "F"][i % 7], "age": 27}
        for p, i in local.items()
    ]
    rows, team_rows = [], []
    for year in (2019, 2020, 2021, 2022):
        rosters = {team: list(members) for team, members in teams.items()}
        if year == 2022:
            rosters[101].remove("BENCH_OUT")
            rosters[101].append("BENCH_IN")
            rosters[202].remove("STAR")
            rosters[303].remove("X1")
            rosters[303].remove("X2")
            rosters[303].append("Y1")
        for team, members in rosters.items():
            for player in members:
                bench = player in {"BENCH_OUT", "BENCH_IN"} or (player == "PROMOTED" and year < 2022)
                rows.append({
                    "player_id": local[player], "global_id": player, "season": year, "league_id": 10,
                    "league_key": "EL", "competition": "RS", "team_id": team,
                    "minutes_per_game": 3.0 if bench else 25.0, "games_played": 2 if bench else 30,
                    "usg_pct": 20.0, "age": 27, "role": meta[local[player] - 1]["position"],
                })
            team_rows.append({
                "team_id": team, "global_id": f"TEAM-{team}", "season": year, "league_id": 10,
                "league_key": "EL", "competition": "RS", "net_rtg": 1.0, "offensive_rating": 110.0,
                "defensive_rating": 109.0, "assists_per_game": 18.0, "three_point_attempt_rate": 0.38, "pace": 72.0,
            })
    data = {
        "player_stats": pd.DataFrame(rows), "players": pd.DataFrame(meta),
        "teams": pd.DataFrame([{"id": t, "global_id": f"TEAM-{t}", "name": f"Team {t}"} for t in teams]),
        "team_season_stats": pd.DataFrame(team_rows),
    }
    engine = ChatScenarioEngine(SimpleNamespace(), data, bb_rating_engine=object())
    monkeypatch.setattr(engine, "_league_key", lambda _league: "EL")
    monkeypatch.setattr(
        engine, "_bb_rating_outcome_for_season",
        lambda global_id, _league, year, _competition: 60 + (int(year) - 2019) + (local[str(global_id)] % 3),
    )

    panel = engine._build_teammate_exit_causal_panel(10, "RS", 2022, expanded_support=False)

    control = panel[panel["global_id"] == "FA"]
    treated = panel[panel["global_id"] == "FB"]
    assert len(control) == 1 and control.iloc[0]["treatment"] == 0
    assert control.iloc[0]["roster_departed_teammates"] == 0 and control.iloc[0]["roster_new_teammates"] == 0
    assert len(treated) == 1 and treated.iloc[0]["treatment"] == 1
    assert treated.iloc[0]["roster_departed_teammates"] == 1 and treated.iloc[0]["roster_new_teammates"] == 0
    # Continuous doses: minutes share of the departed rotation player x BB-Rating(t-1)/100.
    star_rating = 60 + 2 + (local["STAR"] % 3)
    assert abs(treated.iloc[0]["exit_dose"] - (1 / 7) * star_rating / 100) < 1e-9
    assert control.iloc[0]["exit_dose"] == 0.0 and control.iloc[0]["arrival_dose"] == 0.0
    assert treated.iloc[0]["exit_dose_unrated_share"] == 0.0
    diagnostics = panel.attrs["diagnostics"]
    assert diagnostics["mixed_join_exit_rows"] == 7 and "top 9 by minutes" in diagnostics["rotation_rule"]

    assert "FC" not in set(panel["global_id"])  # strict panel: arrival + exit is excluded
    expanded = engine._build_teammate_exit_causal_panel(10, "RS", 2022, expanded_support=True)
    mixed = expanded[(expanded["global_id"] == "FC") & (expanded["transition_season"] == 2022)]
    assert len(mixed) == 1
    assert mixed.iloc[0]["roster_departed_teammates"] == 2 and mixed.iloc[0]["roster_new_teammates"] == 1
    assert mixed.iloc[0]["exit_dose"] > 0 and mixed.iloc[0]["arrival_dose"] > 0
    from basketball_ai.scenarios.causal_attribution import classify_exit_transitions, roster_change_thresholds
    thresholds = roster_change_thresholds(
        {"treated_min_departures": 2, "control_max_departures": 1, "maximum_concurrent_arrivals": 1},
        "teammate_exit_exposure",
    )
    eligible, treatment, _ = classify_exit_transitions(
        expanded["roster_departed_teammates"], expanded["roster_new_teammates"],
        pd.Series(True, index=expanded.index), thresholds,
    )
    assert bool(eligible[mixed.index[0]]) and int(treatment[mixed.index[0]]) == 1

    funnel = engine._causal_data_funnel(10, "RS", 2022)
    by_stage = {item["stage"]: item for item in funnel["stages"]}
    assert funnel["league_key"] == "EL" and funnel["competition"] == "RS"
    ordered = [by_stage[name]["rows"] for name in (
        "player_season_rows", "with_canonical_identity", "with_team", "with_at_least_10_games", "with_usable_bb_rating",
    )]
    assert ordered == sorted(ordered, reverse=True)
    assert by_stage["with_at_least_10_games"]["rows"] < by_stage["with_team"]["rows"]  # bench rows dropped
    assert by_stage["rated_in_two_consecutive_seasons"]["rows"] >= by_stage["rated_in_three_consecutive_seasons"]["rows"]
    assert by_stage["team_switch_transitions"]["rows"] == 0
    assert by_stage["stable_team_transitions"]["rows"] > 0
    assert funnel["distinct_teams"] == 3 and funnel["rated_seasons"] == [2019, 2020, 2021, 2022]


def test_roster_role_bucket_falls_through_archetype_to_position():
    from basketball_ai.scenarios.causal_panels import _first_role_bucket, _role_bucket

    # ruolo_combinato is an archetype label, not a position: the position
    # column must still be used when the archetype does not map to G/F/C.
    assert _first_role_bucket("PRIMARY CREATOR", None, "PG") == "G"
    assert _first_role_bucket("Rim Protector", "", "C") == "C"
    assert _first_role_bucket("scorer", None, None) is None
    assert _role_bucket("Centro") == "C"
    assert _role_bucket("Pívot") == "C"
    assert _role_bucket("Guardia") == "G"


def test_role_bucket_handles_mixed_position_codes():
    from basketball_ai.scenarios.causal_panels import _role_bucket

    for value, expected in {
        "PG": "G", "SG": "G", "PF": "F", "SF": "F", "C": "C",
        "PG/SG": "G", "SG-SF": "G", "SF/PF": "F", "PF/C": "C",
        "PG SG": "G", "SF, PF": "F", "PF C": "C",
    }.items():
        assert _role_bucket(value) == expected, value
