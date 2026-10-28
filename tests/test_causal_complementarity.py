from itertools import combinations

import pandas as pd

from basketball_ai.causal_model.complementarity import estimate_lineup_complementarity


def _synthetic_lineup_panel(pair_effect=8.0):
    other_ids = list(range(3, 16))
    records = []
    base_lineups = {
        "11": [(1, 2, *combo) for combo in combinations(other_ids, 3)],
        "10": [(1, *combo) for combo in combinations(other_ids, 4)],
        "01": [(2, *combo) for combo in combinations(other_ids, 4)],
        "00": [combo for combo in combinations(other_ids, 5)],
    }
    for season, team_id, context_offset in [(2023, 101, -2.0), (2024, 102, 3.0)]:
        for cell, lineups in base_lineups.items():
            selected = lineups[:8]
            for index, lineup in enumerate(selected):
                focal = int(1 in lineup)
                teammate = int(2 in lineup)
                noise = float((index % 4) - 1.5) * 0.15
                net_rating = (
                    context_offset
                    + 2.0 * focal
                    + 3.0 * teammate
                    + pair_effect * focal * teammate
                    + noise
                )
                records.append({
                    "league_key": "ITA1",
                    "season": season,
                    "competition": "RS",
                    "team_id": team_id,
                    "opponent_team_id": 201 + (index % 2),
                    "player_ids": ",".join(map(str, lineup)),
                    "possessions": 150.0,
                    "net_rtg": net_rating,
                })
    return pd.DataFrame(records)


def test_lineup_complementarity_estimates_pair_interaction_beyond_additive_player_effects():
    result = estimate_lineup_complementarity(
        _synthetic_lineup_panel(pair_effect=8.0),
        focal_player_id=1,
        teammate_player_id=2,
    )

    assert result["available"] is True
    assert result["status"] == "exploratory_adjusted_interaction"
    assert result["effect_net_rating_points_per_100_possessions"] > 3.0
    assert result["cells"]["11"]["possessions"] >= 100.0
    assert result["cells"]["10"]["possessions"] >= 100.0
    assert result["cells"]["01"]["possessions"] >= 100.0
    assert result["cells"]["00"]["possessions"] >= 100.0
    assert result["team_season_contexts"] == 2
    assert result["is_causal"] is False
    assert result["is_individual_bb_rating_effect"] is False
    assert result["confidence_interval_95"] is None
    assert result["p_value"] is None


def test_lineup_complementarity_does_not_fit_when_any_counterfactual_cell_lacks_support():
    panel = _synthetic_lineup_panel()
    panel = panel[~panel["player_ids"].map(
        lambda value: 1 not in {int(item) for item in value.split(",")}
        and 2 in {int(item) for item in value.split(",")}
    )]

    result = estimate_lineup_complementarity(
        panel,
        focal_player_id=1,
        teammate_player_id=2,
    )

    assert result["available"] is False
    assert result["effect_net_rating_points_per_100_possessions"] is None
    assert result["causal_identification"] == "not_established"
    assert result["diagnostics"]["gate_failures"]


def test_game_level_lineup_complementarity_reports_game_cluster_bootstrap_interval():
    other_ids = list(range(3, 18))
    lineups = {
        "11": [(1, 2, *combo) for combo in combinations(other_ids, 3)],
        "10": [(1, *combo) for combo in combinations(other_ids, 4)],
        "01": [(2, *combo) for combo in combinations(other_ids, 4)],
        "00": [combo for combo in combinations(other_ids, 5)],
    }
    rows = []
    for game_index in range(12):
        for cell, options in lineups.items():
            for lineup_index, lineup in enumerate(options[:2]):
                focal = int(1 in lineup)
                teammate = int(2 in lineup)
                rows.append({
                    "game_id": f"game-{game_index:02d}",
                    "league_key": "ITA1",
                    "season": 2024,
                    "competition": "RS",
                    "team_id": 101,
                    "opponent_team_id": 201 + (game_index % 2),
                    "player_ids": ",".join(map(str, lineup)),
                    "possessions": 150.0,
                    "net_rtg": (
                        -1.0 + game_index * 0.1 + 2.0 * focal + 3.0 * teammate
                        + 8.0 * focal * teammate + (lineup_index * 0.1)
                    ),
                })
    result = estimate_lineup_complementarity(
        pd.DataFrame(rows),
        focal_player_id=1,
        teammate_player_id=2,
    )

    assert result["available"] is True
    assert result["inference_available"] is True
    assert result["status"] == "game_cluster_bootstrapped_adjusted_interaction"
    assert result["confidence_interval_95"] is not None
    assert result["confidence_interval_95"][0] > 0.0
    assert result["diagnostics"]["game_level_data"] is True
    assert result["diagnostics"]["distinct_games"] == 12
    assert result["diagnostics"]["bootstrap_successful"] >= 80
    assert result["causal_identification"] == "observational_adjusted_interaction_with_game_cluster_bootstrap"
    assert result["is_causal"] is False


def test_lineup_complementarity_requires_distinct_focal_and_teammate():
    result = estimate_lineup_complementarity(
        _synthetic_lineup_panel(),
        focal_player_id=1,
        teammate_player_id=1,
    )
    assert result["available"] is False
    assert result["reason"] == "focal_and_teammate_must_be_different_players"
