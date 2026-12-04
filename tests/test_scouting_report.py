from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from basketball_ai.scenarios import scouting_report as sr
from basketball_ai.scenarios.chat_scenario_engine import ChatScenarioEngine


def test_grade_scale_is_20_to_80_in_steps_of_five():
    assert sr.grade_20_80(0.0) == 20
    assert sr.grade_20_80(1.0) == 80
    assert sr.grade_20_80(0.5) == 50
    assert sr.grade_20_80(None) is None


def test_skill_grades_use_league_percentiles_and_invert_negative_metrics():
    dists = {
        "assists": np.arange(100.0), "ast_pct": np.arange(100.0), "tov_pct": np.arange(100.0),
    }
    good = sr.skill_grades({"assists": 95, "ast_pct": 95, "tov_pct": 5}, dists)["playmaking"]
    bad = sr.skill_grades({"assists": 5, "ast_pct": 5, "tov_pct": 95}, dists)["playmaking"]
    assert good["grade"] >= 70 and bad["grade"] <= 30
    assert "scoring" not in sr.skill_grades({"assists": 1}, dists)


def test_trajectory_age_stage_and_physical_profile():
    rising = sr.trajectory([(2021, 55.0), (2022, 60.0), (2023, 66.0)])
    assert rising["label"] == "in_crescita" and rising["seasons_observed"] == 3
    assert sr.trajectory([(2023, 50.0)])["label"] == "non_valutabile"
    assert sr.age_stage(20) == "prospect" and sr.age_stage(27) == "prime" and sr.age_stage(None) is None
    assert sr.physical_profile("PG", 198, 90)["size_for_position"] == "grande_per_il_ruolo"
    assert sr.physical_profile("C", 205, 100)["size_for_position"] == "piccolo_per_il_ruolo"
    assert sr.physical_profile("SF", None, None)["size_for_position"] is None


def test_flags_tier_and_role():
    flags = sr.reliability_flags(
        games=10, minutes=12, history_scores=[50.0, 70.0], age=None,
        usage_percentile=0.9, ts_percentile=0.3,
    )
    assert {"campione_ridotto", "minutaggio_basso", "possibile_regressione",
            "efficienza_bassa_con_alto_usage", "eta_non_disponibile"} <= set(flags)
    assert sr.recommendation_tier(80, []) == "A_obiettivo"
    assert sr.recommendation_tier(80, ["campione_ridotto"]) == "B_opzione_forte"
    assert sr.recommendation_tier(40, ["campione_ridotto"]) == "D_profondita"
    rotation = [8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.0, 4.5, 4.0]
    assert sr.projected_role(7.8, rotation)["role"] == "starter_level"
    assert sr.projected_role(5.2, rotation)["role"] == "rotazione"
    assert sr.projected_role(3.0, rotation)["role"] == "profondita"
    assert sr.projected_role(None, rotation)["status"] == "non_disponibile"


def test_need_alignment_weights_candidate_strength_by_need():
    needs = [{"archetype": "playmaker", "need_score": 80}, {"archetype": "rim_protector", "need_score": 20}]
    assert sr.need_alignment({"playmaker": 90.0, "rim_protector": 10.0}, needs) == pytest.approx(74.0)
    assert sr.need_alignment({}, needs) is None


def _data(league_ids=(10, 20), per_league=14):
    rows, players, team_dict = [], {}, {}
    pid = 0
    for league_id in league_ids:
        team_dict[league_id * 10] = {"id": league_id * 10, "league_id": league_id, "name": f"T{league_id}"}
        for i in range(per_league):
            pid += 1
            rows.append({
                "player_id": pid, "league_id": league_id, "season": 2024, "competition": "RS",
                "team_id": league_id * 10, "games_played": 30, "minutes_per_game": 25.0,
                "rating": 5.0 + i * 0.2 + (0.3 if league_id == 20 else 0.0),
                "assists": float(i), "ast_pct": 0.05 + 0.02 * i, "tov_pct": 0.15, "bpm": float(i) / 4,
                "ts_pct": 0.5 + 0.01 * i, "usg_pct": 0.18 + 0.005 * i, "points": 6.0 + i,
                "three_point_pct": 0.30 + 0.01 * i, "three_point_attempts": 2.0 + i / 4, "ft_pct": 0.7,
                "rebounds": 3.0, "blocks": 0.3, "steals": 0.8, "dbpm": 0.1,
            })
            rows.append({**rows[-1], "season": 2023, "rating": rows[-1]["rating"] - 0.4})
            players[pid] = {
                "id": pid, "position": "PG", "nationality": "ITA" if i >= 10 else "USA", "name": f"Player {pid}",
                "birth_date": "2000-01-01", "global_id": f"P{pid}", "height_cm": 190, "weight_kg": 85,
            }
    leagues = {lid: {"id": lid, "name": f"L{lid}", "league_key": f"L{lid}"} for lid in league_ids}
    return {
        "player_stats": pd.DataFrame(rows), "player_dict": players, "team_dict": team_dict,
        "league_dict": leagues, "players": pd.DataFrame(players.values()),
        "teams": pd.DataFrame(team_dict.values()), "leagues": pd.DataFrame(leagues.values()),
        "team_season_stats": pd.DataFrame(), "team_player_relations": pd.DataFrame(),
    }


def _spec(**parameters):
    return {"scenario": "player_scouting", "season": 2024, "competition": "RS", "top_n": 3,
            "parameters": {"archetype": "playmaker", "min_games": 10, **parameters}}


def test_scouting_candidates_carry_a_scout_report_without_private_ids():
    engine = ChatScenarioEngine(None, _data())
    result = engine.evaluate(_spec(nationality="ITA"), [], [], 10, None)
    candidates = result["result"]["candidates"]
    assert candidates
    for row in candidates:
        assert "_player_id" not in row and "_league_id" not in row
        report = row["scouting_report"]
        assert report["skill_grades_20_80"]["playmaking"]["grade"] is not None
        assert report["age_stage"] == "in_sviluppo"
        assert report["physical"]["size_for_position"] == "nella_media" or report["physical"]["height_cm"] == 190
        assert report["tier"][0] in "ABCD"
        assert any(line.startswith("Valutazione") for line in report["summary"])
        assert report["trajectory"]["seasons_observed"] >= 0


def test_cross_league_search_for_a_team_translates_other_leagues():
    engine = ChatScenarioEngine(None, _data())
    spec = {**_spec(all_leagues=True, nationality="ITA"), "top_n": 6}
    result = engine.evaluate(spec, [], [100], 10, None)
    scopes = {row["search_scope"] for row in result["result"]["candidates"]}
    assert "altra_lega_tradotta" in scopes
    assert result["support"]["method"] == "multi_league_team_aware_scouting"
    translated = [r for r in result["result"]["candidates"] if r["search_scope"] == "altra_lega_tradotta"]
    for row in translated:
        block = row["scouting_report"]["for_team"]
        assert block["translation"]["status"] == "translated"
        assert block["translation"]["direction"] in {"downgrade", "neutral", "upgrade"}
        assert "team_ranking_score" in block
    ordered = [r["scouting_report"]["for_team"]["team_ranking_score"] for r in result["result"]["candidates"]]
    assert ordered == sorted(ordered, reverse=True)


def test_scouting_result_reports_calibration_status_and_comparables():
    engine = ChatScenarioEngine(None, _data())
    result = engine.evaluate(_spec(nationality="ITA"), [], [], 10, None)
    assert result["support"]["scouting_config"] == {"version": 0, "source": "default"}
    for row in result["result"]["candidates"]:
        comparables = row["scouting_report"]["comparables"]
        assert 1 <= len(comparables) <= 3
        assert row["player"] not in [c["player"] for c in comparables]
        assert all(0 <= c["similarity"] <= 100 for c in comparables)
        assert any(line.startswith("Giocatori simili") for line in row["scouting_report"]["summary"])


def test_saved_config_drives_tiers_comparables_and_reliability():
    from basketball_ai.scenarios.scouting_config import ScoutingConfig

    engine = ChatScenarioEngine(None, _data())
    engine.scouting_config = ScoutingConfig.build(
        {"tier.a": 100, "tier.b": 99, "tier.c": 98, "comparables.count": 1, "reliability.min_games": 60},
        {}, version=3,
    )
    result = engine.evaluate(_spec(nationality="ITA"), [], [], 10, None)
    assert result["support"]["scouting_config"] == {"version": 3, "source": "global"}
    for row in result["result"]["candidates"]:
        report = row["scouting_report"]
        assert report["tier"] == "D_profondita"
        assert len(report["comparables"]) == 1
        assert "campione_ridotto" in report["reliability_flags"]


def test_per_league_override_applies_only_to_that_league_and_competition():
    from basketball_ai.scenarios.scouting_config import ScoutingConfig

    config = ScoutingConfig.build({}, {"l10:rs": {"comparables.count": 0}}, version=1)
    engine = ChatScenarioEngine(None, _data())
    engine.scouting_config = config
    in_scope = engine.evaluate(_spec(nationality="ITA"), [], [], 10, None)
    other = engine.evaluate(_spec(nationality="ITA"), [], [], 20, None)
    assert all(r["scouting_report"]["comparables"] == [] for r in in_scope["result"]["candidates"])
    assert in_scope["support"]["scouting_config"]["source"] == "override"
    assert all(r["scouting_report"]["comparables"] for r in other["result"]["candidates"])
    assert other["support"]["scouting_config"]["source"] == "default"


def test_translation_uses_moves_in_both_directions_and_exposes_a_role_band():
    rows = []
    for i in range(12):  # 10 -> 20 : rating drops 0.5
        base = {"games_played": 30, "minutes_per_game": 25.0, "competition": "RS"}
        rows.append({**base, "player_id": 100 + i, "league_id": 10, "season": 2023, "rating": 6.0 + i * 0.1})
        rows.append({**base, "player_id": 100 + i, "league_id": 20, "season": 2024, "rating": 5.5 + i * 0.1})
    for i in range(12):  # 20 -> 10 : rating rises 0.5, i.e. -0.5 when read as 10 -> 20
        base = {"games_played": 30, "minutes_per_game": 25.0, "competition": "RS"}
        rows.append({**base, "player_id": 200 + i, "league_id": 20, "season": 2023, "rating": 6.0 + i * 0.1})
        rows.append({**base, "player_id": 200 + i, "league_id": 10, "season": 2024, "rating": 6.5 + i * 0.1})
    data = {
        "player_stats": pd.DataFrame(rows), "player_dict": {}, "team_dict": {},
        "league_dict": {10: {"id": 10, "name": "L10", "league_key": "L10"}, 20: {"id": 20, "name": "L20", "league_key": "L20"}},
        "players": pd.DataFrame(), "teams": pd.DataFrame(), "leagues": pd.DataFrame(),
    }
    engine = ChatScenarioEngine(None, data)
    translated, info = engine._scouting_translation(10, 20, "RS", 2023, 7.0)
    assert info["samples"] == 24
    assert info["samples_both_directions"] == {"verso_la_lega_target": 12, "dalla_lega_target": 12}
    assert translated == pytest.approx(6.5, abs=0.2)
    assert info["direction"] == "downgrade" and info["confidence"] == "media"
    band = sr.role_range(translated, info["_half_width"], [8.0, 7.5, 7.0, 6.5, 6.0, 5.5, 5.0, 4.5])
    assert set(band) == {"pessimistico", "atteso", "ottimistico"}
    assert sr.role_range(None, 0.5, [7.0]) is None


def test_archetype_scores_are_regraded_against_the_target_league():
    weak_league = {m: np.arange(0.0, 50.0) for m in ("assists", "ast_pct", "tov_pct", "bpm", "ts_pct", "usg_pct")}
    strong_league = {m: np.arange(0.0, 200.0, 4.0) for m in weak_league}
    line = {"assists": 40, "ast_pct": 40, "tov_pct": 5, "bpm": 40, "ts_pct": 40, "usg_pct": 40}
    in_weak = sr.archetype_scores_in(line, weak_league)["playmaker"]
    in_strong = sr.archetype_scores_in(line, strong_league)["playmaker"]
    assert in_weak > in_strong


def test_similarity_to_pool_ignores_rows_with_too_little_overlap():
    matrix = np.array([[0.1] * 8, [0.9] * 8, [np.nan] * 7 + [0.1]])
    scores = sr.similarity_to_pool(np.array([0.1] * 8), matrix)
    assert scores[0] == pytest.approx(1.0) and scores[1] == pytest.approx(0.2) and np.isnan(scores[2])
