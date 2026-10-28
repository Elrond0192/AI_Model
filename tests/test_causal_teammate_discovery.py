import pandas as pd

from basketball_ai.scenarios.causal_attribution import discover_focal_new_teammates


def test_discover_focal_new_teammates_is_exact_transition_and_requires_team_stability():
    panel = pd.DataFrame([
        {
            "global_id": "PLAYER-X",
            "teammate_global_id": "NEW-A",
            "transition_season": 2025,
            "league_key": "ITA1",
            "competition": "RS",
            "treatment": 1,
            "focal_team_changed": False,
        },
        {
            "global_id": "PLAYER-X",
            "teammate_global_id": "NEW-B",
            "transition_season": 2025,
            "league_key": "ITA1",
            "competition": "RS",
            "treatment": 1,
            "focal_team_changed": True,
        },
        {
            "global_id": "PLAYER-X",
            "teammate_global_id": "OLD-SEASON",
            "transition_season": 2024,
            "league_key": "ITA1",
            "competition": "RS",
            "treatment": 1,
            "focal_team_changed": False,
        },
        {
            "global_id": "PLAYER-X",
            "teammate_global_id": "CONTROL",
            "transition_season": 2025,
            "league_key": "ITA1",
            "competition": "RS",
            "treatment": 0,
            "focal_team_changed": False,
        },
        {
            "global_id": "OTHER-PLAYER",
            "teammate_global_id": "OTHER-TEAMMATE",
            "transition_season": 2025,
            "league_key": "ITA1",
            "competition": "RS",
            "treatment": 1,
            "focal_team_changed": False,
        },
    ])

    result = discover_focal_new_teammates(
        panel,
        focal_global_id="player-x",
        transition_season=2025,
        league_key="ita1",
        competition="rs",
    )

    assert result["available"] is True
    assert result["teammate_global_ids"] == ["NEW-A"]
    assert result["team_stability_confirmed"] is True
    assert result["transition_season"] == 2025


def test_discover_focal_new_teammates_does_not_backfill_an_older_transition():
    panel = pd.DataFrame([
        {
            "global_id": "PLAYER-X",
            "teammate_global_id": "OLD-TEAMMATE",
            "transition_season": 2024,
            "league_key": "ITA1",
            "competition": "RS",
            "treatment": 1,
            "focal_team_changed": False,
        },
    ])

    result = discover_focal_new_teammates(
        panel,
        focal_global_id="PLAYER-X",
        transition_season=2025,
        league_key="ITA1",
        competition="RS",
    )

    assert result["available"] is False
    assert result["teammate_global_ids"] == []
    assert result["reason"] == "no_new_teammate_exposure_for_focal_player_in_requested_transition"
