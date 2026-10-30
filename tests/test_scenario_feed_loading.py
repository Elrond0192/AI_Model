from __future__ import annotations

import pandas as pd

from basketball_ai.data import postgres_loader as loader


class _Engine:
    def dispose(self):
        pass


def test_training_loader_can_use_physical_feature_store(monkeypatch):
    monkeypatch.setenv("POSTGRES_TRAINING_SOURCE", "serving")
    views = loader._core_source_views()
    assert views["player_stats"] == "TrainingPlayerCompetitionStats"
    assert views["team_season_stats"] == "TrainingTeamCompetitionStats"


def test_training_loader_auto_selects_ready_feature_store(monkeypatch):
    monkeypatch.setenv("POSTGRES_TRAINING_SOURCE", "auto")
    monkeypatch.setattr(loader, "_serving_tables_ready", lambda engine, schema: True)
    views = loader._core_source_views(
        _Engine(), "AI_Source", prefer_serving=True
    )
    assert views["player_stats"] == "TrainingPlayerCompetitionStats"


def test_training_loader_auto_falls_back_to_canonical(monkeypatch):
    monkeypatch.setenv("POSTGRES_TRAINING_SOURCE", "auto")
    monkeypatch.setattr(loader, "_serving_tables_ready", lambda engine, schema: False)
    views = loader._core_source_views(
        _Engine(), "AI_Source", prefer_serving=True
    )
    assert views["player_stats"] == "PlayerCompetitionStats"


def test_analysis_loader_keeps_canonical_contexts_in_auto_mode(monkeypatch):
    monkeypatch.setenv("POSTGRES_TRAINING_SOURCE", "auto")
    monkeypatch.setattr(loader, "_serving_tables_ready", lambda engine, schema: True)
    views = loader._core_source_views(_Engine(), "AI_Source")
    assert views["player_stats"] == "PlayerCompetitionStats"


def test_predictive_scenario_does_not_open_database(monkeypatch):
    monkeypatch.setattr(loader, "get_engine", lambda url=None: (_ for _ in ()).throw(AssertionError("database opened")))
    result = loader.load_scenario_feeds(
        "player_team",
        player_ids=[1],
        team_ids=[2],
        league_keys=["ITA1"],
        season=2025,
        competition="RS",
    )
    assert all(frame.empty for frame in result.values())


def test_advanced_scenario_query_is_explicit_and_bounded(monkeypatch):
    statements = []
    monkeypatch.setattr(loader, "get_engine", lambda url=None: _Engine())
    monkeypatch.setattr(loader, "_scenario_cache", {})

    def fake_read_sql(statement, engine, params):
        statements.append((str(statement), params))
        return pd.DataFrame()

    monkeypatch.setattr(loader.pd, "read_sql", fake_read_sql)
    result = loader.load_scenario_feeds(
        "defensive_matchup",
        player_ids=[11, 22],
        team_ids=[33],
        league_keys=["EL"],
        season=2025,
        competition="PO",
    )

    assert len(statements) == 2
    for sql, params in statements:
        assert "SELECT *" not in sql.upper()
        assert "season BETWEEN" in sql
        assert "upper(competition)" in sql
        assert "league_key IN" in sql
        assert params["season_min"] == 2022
        assert params["season_max"] == 2025
        assert params["competition"] == "PO"
    assert result["play_type_stats"].empty


def test_scenario_feed_cache_avoids_second_query(monkeypatch):
    calls = 0
    monkeypatch.setattr(loader, "get_engine", lambda url=None: _Engine())
    monkeypatch.setattr(loader, "_scenario_cache", {})

    def fake_read_sql(statement, engine, params):
        nonlocal calls
        calls += 1
        return pd.DataFrame()

    monkeypatch.setattr(loader.pd, "read_sql", fake_read_sql)
    kwargs = {
        "player_ids": [11],
        "team_ids": [],
        "league_keys": ["ITA1"],
        "season": 2025,
        "competition": "RS",
    }
    loader.load_scenario_feeds("shot_profile_counterfactual", **kwargs)
    loader.load_scenario_feeds("shot_profile_counterfactual", **kwargs)
    assert calls == 1



def test_player_intelligence_attribution_loads_bounded_lineup_and_causal_feeds(monkeypatch):
    statements = []
    monkeypatch.setattr(loader, "get_engine", lambda url=None: _Engine())
    monkeypatch.setattr(loader, "_scenario_cache", {})

    def fake_read_sql(statement, engine, params):
        sql = str(statement)
        statements.append((sql, params))
        if '"SimulationCausalPanel"' in sql:
            feed = "causal_panel"
        elif '"SimulationLineupGameStints"' in sql:
            feed = "lineup_game_stints"
        else:
            feed = "lineup_stints"
        return pd.DataFrame(columns=loader._OPTIONAL_COLUMNS[feed])

    monkeypatch.setattr(loader.pd, "read_sql", fake_read_sql)
    result = loader.load_scenario_feeds(
        "player_intelligence_team_attribution",
        player_ids=[11],
        team_ids=[33, 44],
        league_keys=["EL"],
        season=2025,
        competition="RS",
    )

    assert len(statements) == 3
    causal_sql, causal_params = next(
        (sql, params) for sql, params in statements if '"SimulationCausalPanel"' in sql
    )
    assert "transition_season BETWEEN :season_min AND :season_max" in causal_sql
    assert "source_type IN (:team_switch_source, :teammate_exposure_source, :roster_context_source, :roster_context_upgrade_source)" in causal_sql
    assert "upper(competition) = :competition" in causal_sql
    assert "league_key IN (:league_0)" in causal_sql
    assert causal_params["season_min"] == 2022
    assert causal_params["season_max"] == 2025
    assert causal_params["roster_context_source"] == "roster_context"
    assert causal_params["roster_context_upgrade_source"] == "roster_context_upgrade"
    assert causal_params["league_0"] == "EL"

    lineup_sql, lineup_params = next(
        (sql, params) for sql, params in statements if '"ScenarioLineupStats"' in sql
    )
    assert "season BETWEEN" in lineup_sql
    assert "upper(competition)" in lineup_sql
    assert "league_key IN" in lineup_sql
    assert lineup_params["season_min"] == 2022
    assert lineup_params["season_max"] == 2025
    assert list(result["lineup_stints"].columns) == list(loader._OPTIONAL_COLUMNS["lineup_stints"])
    assert list(result["lineup_game_stints"].columns) == list(loader._OPTIONAL_COLUMNS["lineup_game_stints"])
    assert list(result["causal_panel"].columns) == list(loader._OPTIONAL_COLUMNS["causal_panel"])

    game_sql, game_params = next(
        (sql, params) for sql, params in statements if '"SimulationLineupGameStints"' in sql
    )
    assert "focus_lineup" in game_sql
    assert "source_rows.\"team_id\"" in game_sql
    assert "game_id" in game_sql
    assert game_params["season_min"] == 2022
    assert game_params["season_max"] == 2025



def test_missing_optional_lineup_feed_degrades_to_empty_evidence(monkeypatch):
    monkeypatch.setattr(loader, "get_engine", lambda url=None: _Engine())
    monkeypatch.setattr(loader, "_scenario_cache", {})

    def fail_read_sql(statement, engine, params):
        raise RuntimeError('permission denied for relation "ScenarioLineupStats"')

    monkeypatch.setattr(loader.pd, "read_sql", fail_read_sql)
    result = loader.load_scenario_feeds(
        "player_intelligence_team_attribution",
        player_ids=[11],
        team_ids=[33],
        league_keys=["EL"],
        season=2025,
        competition="RS",
    )
    assert result["lineup_stints"].empty
    assert list(result["lineup_stints"].columns) == list(
        loader._OPTIONAL_COLUMNS["lineup_stints"]
    )


def test_lineup_feed_scope_uses_recent_player_teams_in_requested_league():
    from basketball_ai.api.routes.scenarios_v2 import _lineup_feed_scope

    data = {
        "player_stats": pd.DataFrame([
            {"player_id": 11, "team_id": 101, "league_id": 10, "season": 2021, "competition": "RS"},
            {"player_id": 11, "team_id": 102, "league_id": 10, "season": 2024, "competition": "RS"},
            {"player_id": 11, "team_id": 103, "league_id": 10, "season": 2020, "competition": "RS"},
            {"player_id": 11, "team_id": 201, "league_id": 20, "season": 2024, "competition": "RS"},
            {"player_id": 12, "team_id": 301, "league_id": 10, "season": 2024, "competition": "RS"},
            {"player_id": 11, "team_id": 401, "league_id": 10, "season": 2024, "competition": "PO"},
        ])
    }

    scoped = _lineup_feed_scope(
        data, [11], [999], source_league_id=10, season=2024, competition="RS"
    )
    assert scoped == [101, 102, 999]
