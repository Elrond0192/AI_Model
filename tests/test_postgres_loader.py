import json

import pandas as pd
import pytest


def test_profiles_require_explicit_selection(tmp_path, monkeypatch):
    from basketball_ai.data import connection_profiles as profiles
    monkeypatch.setattr(profiles, "PROFILE_FILE", tmp_path / "profiles.json")
    profiles.PROFILE_FILE.write_text(json.dumps({"one":{"host":"db1"},"two":{"host":"db2"}}))
    monkeypatch.delenv("DATABASE_PROFILE", raising=False)
    with pytest.raises(RuntimeError): profiles.active_profile_name()


def test_profile_url_encodes_credentials(tmp_path, monkeypatch):
    from basketball_ai.data import connection_profiles as profiles
    monkeypatch.setattr(profiles, "PROFILE_FILE", tmp_path / "profiles.json")
    profiles.save_profile("prod", {"host":"host.docker.internal","port":5432,"database":"hoopmetrics","user":"ai user","password":"p@ss"})
    assert profiles.profile_url("prod") == "postgresql+psycopg://ai+user:p%40ss@host.docker.internal:5432/hoopmetrics"


def test_loader_rejects_unsafe_schema(monkeypatch):
    import basketball_ai.data.postgres_loader as loader
    monkeypatch.setattr(loader, "get_engine", lambda *_: object())
    with pytest.raises(ValueError): loader.load_all_data("postgresql+psycopg://u:p@h/d", 'ai_source;DROP')


def test_causal_team_effect_loads_context_bounded_team_and_teammate_panels(monkeypatch):
    import basketball_ai.data.postgres_loader as loader

    class FakeEngine:
        disposed = False

        def dispose(self):
            self.disposed = True

    engine = FakeEngine()
    monkeypatch.setattr(loader, "get_engine", lambda *_args, **_kwargs: engine)
    loader._scenario_cache.clear()
    queries = []

    def fake_read_sql(statement, _engine, params=None):
        sql = str(statement)
        queries.append((sql, dict(params or {})))
        if '"SimulationCausalPanel"' in sql:
            return pd.DataFrame({
                "source_type": [
                    "team_switch", "teammate_exposure", "roster_context",
                    "roster_context_upgrade",
                ],
                "global_id": ["player-1", "player-2", "player-3", "player-4"],
                "teammate_global_id": [None, "teammate-1", None, None],
                "league_key": ["ITA1", "ITA1", "ITA1", "ITA1"],
                "competition": ["RS", "RS", "RS", "RS"],
                "transition_season": [2025, 2025, 2025, 2025],
                "treatment": [1, 0, 1, 0],
                "next_outcome": [45.0, 51.0, 62.0, 58.0],
            })
        feed = (
            "lineup_game_stints" if '"SimulationLineupGameStints"' in sql
            else "lineup_stints"
        )
        return pd.DataFrame(columns=loader._OPTIONAL_COLUMNS[feed])

    monkeypatch.setattr(loader.pd, "read_sql", fake_read_sql)
    for scenario in ("causal_team_effect", "player_intelligence_team_attribution"):
        result = loader.load_scenario_feeds(
            scenario,
            player_ids=[1],
            team_ids=[],
            league_keys=["ITA1"],
            season=2026,
            competition="RS",
            url="postgresql+psycopg://u:p@h/d",
        )

        causal = result["causal_panel"]
        assert len(causal) == 4
        assert set(causal["source_type"]) == {
            "team_switch", "teammate_exposure", "roster_context", "roster_context_upgrade"
        }
    assert "causal_panel" in loader._SCENARIO_FEEDS["causal_team_effect"]
    assert "causal_panel" in loader._SCENARIO_FEEDS["player_intelligence_team_attribution"]
    assert "lineup_game_stints" in loader._SCENARIO_FEEDS["causal_team_effect"]
    assert "lineup_game_stints" in loader._SCENARIO_FEEDS["player_intelligence_team_attribution"]
    causal_queries = [(sql, params) for sql, params in queries if '"SimulationCausalPanel"' in sql]
    assert len(causal_queries) == 2
    for sql, params in causal_queries:
        assert "transition_season BETWEEN :season_min AND :season_max" in sql
        assert "source_type IN (:team_switch_source, :teammate_exposure_source, :roster_context_source, :roster_context_upgrade_source)" in sql
        assert params["roster_context_upgrade_source"] == "roster_context_upgrade"
        assert params["roster_context_source"] == "roster_context"
        assert "league_key IN (:league_0)" in sql
        assert params["season_min"] == 2022
        assert params["season_max"] == 2025
        assert params["league_0"] == "ITA1"
    assert engine.disposed is True
