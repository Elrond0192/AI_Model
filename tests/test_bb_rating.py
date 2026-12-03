"""Tests for the deterministic contextual BB-Rating engine and API."""
from __future__ import annotations

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from basketball_ai.bb_rating.calibration import (
    BBRatingCalibrationConfig,
    build_calibration_report,
)
from basketball_ai.bb_rating.competition_tiers import (
    competition_tier,
    competition_tier_label,
)
from basketball_ai.bb_rating.engine import BBRatingEngine
from basketball_ai.bb_rating.uncertainty import BBRatingUncertainty
from basketball_ai.api.routes.bb_rating_v2 import router

def test_percentile_does_not_mutate_read_only_array():
    values = pd.Series([1.0, 2.0, 3.0, 4.0])
    raw = values.to_numpy()
    raw.setflags(write=False)
    readonly_values = pd.Series(raw, copy=False)

    assert BBRatingEngine._percentile(readonly_values, 2.5, "higher_better") == pytest.approx(0.5)


def test_local_competition_tier_overrides_stale_database_tier():
    stats = pd.DataFrame([{
        "league_key": "ITA1",
        "league_id": 123,
        "season": 2025,
        "competition": "RS",
        "player_global_id": "tier-check",
    }])
    stale_leagues = pd.DataFrame([{"id": 123, "name": "ITA1", "tier": 1}])

    prepared = BBRatingEngine._prepare_frame(stats, None, stale_leagues)

    assert prepared.loc[0, "competition_tier"] == 2
    assert prepared.loc[0, "competition_tier_label"] == "National first division"


def test_net_rtg_diff_zero_is_missing_for_bb_rating():
    frame = pd.DataFrame([
        {
            "league_key": "ITA1",
            "season": 2025,
            "competition": "RS",
            "player_global_id": "p1",
            "position": "PG",
            "age": 25,
            "ruolo_combinato": "",
            "net_rtg_diff": 0.0,
        },
        {
            "league_key": "ITA1",
            "season": 2025,
            "competition": "RS",
            "player_global_id": "p2",
            "position": "PG",
            "age": 25,
            "ruolo_combinato": "",
            "net_rtg_diff": 3.0,
        },
    ])
    assert pd.isna(BBRatingEngine._normalise_value("net_rtg_diff", 0.0))
    assert BBRatingEngine._normalise_value("net_rtg_diff", 3.0) == 3.0


def test_net_rtg_diff_zero_component_remains_valid():
    stats = make_stats()
    stats["on_net_rtg"] = 1.0
    stats["off_net_rtg"] = -2.0
    stats["net_rtg_diff"] = 3.0

    # Exact zero in one On/Off component is a valid observation, not a
    # missing-value marker. The player remains eligible for NET_RTG_DIFF.
    stats.loc[59, "on_net_rtg"] = 0.0
    stats.loc[59, "off_net_rtg"] = -3.0
    stats.loc[59, "net_rtg_diff"] = 3.0

    engine = BBRatingEngine(stats, make_players())
    result = engine.rate_player("G60", league="ITA1", season=2025, phase="RS")

    assert result.metrics["NET_RTG_DIFF"].value == 3.0
    assert result.metrics["NET_RTG_DIFF"].percentile is not None




def make_stats() -> pd.DataFrame:
    rows = []
    for index in range(60):
        x = float(index)
        rows.append(
            {
                "player_id": index + 1,
                "player_global_id": f"G{index + 1}",
                "league_key": "ITA1",
                "season": 2025,
                "competition": "RS",
                "position": "PG",
                "age": 25,
                "ruolo_combinato": "Creator",
                "points": 10.0 + x / 3.0,
                "assists": 2.0 + x / 20.0,
                "rebounds": 3.0 + x / 15.0,
                "fg_pct": 0.40 + x / 300.0,
                "three_point_pct": 0.25 + x / 400.0,
                "ft_pct": 0.65 + x / 500.0,
                "minutes_per_game": 15.0 + x / 6.0,
                "games_played": 20 + int(x % 10),
                "starter_pct": x / 59.0,
                "plus_minus": -5.0 + x / 6.0,
                "pts_per_40": 15.0 + x / 4.0,
                "ast_per_40": 4.0 + x / 10.0,
                "three_par": 0.25 + x / 500.0,
                "true_usg_pct": 0.18 + x / 350.0,
                "clutch_ts_pct": 0.45 + x / 800.0,
                "clutch_net_rtg": -8.0 + x / 4.0,
                "ortg_diff": -6.0 + x / 3.0,
                "net_rtg": -3.0 + x / 2.0,
                "raptor_total": x / 5.0,
                "lebron_total": x / 6.0,
                "vorp": x / 12.0,
                "per": 10.0 + x / 8.0,
                "ts_pct": 0.48 + x / 1200.0,
                "scoring_efficiency": 0.75 + x / 100.0,
                "ast_pct": 0.10 + x / 300.0,
                "tov_pct": 0.18 - x / 1000.0,
                "raptor_def": -3.0 + x / 10.0,
                "dbpm": -2.0 + x / 20.0,
                "net_rtg_diff": -10.0 + x / 2.0,
                "stl_pct": 0.01 + x / 3000.0,
                "blk_pct": 0.01 + x / 6000.0,
                "reb_pct": 0.08 + x / 500.0,
                "hustle_index": 30.0 + x,
                "foul_drawing_rate": 0.05 + x / 1000.0,
                "usg_pct": 0.18 + x / 300.0,
            }
        )
    return pd.DataFrame(rows)


def make_players() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": list(range(1, 61)),
            "global_id": [f"G{i}" for i in range(1, 61)],
            "name": [f"Player {i}" for i in range(1, 61)],
            "age": [25] * 60,
            "position": ["PG"] * 60,
        }
    )


def test_bb_rating_is_deterministic_and_contextual():
    engine = BBRatingEngine(make_stats(), make_players())
    result = engine.rate_player("G60", league="ITA1", season=2025, phase="RS")

    assert 1 <= result.score <= 100
    assert result.score >= 90
    assert result.peer_group["definition"] == "league+season+phase"
    assert result.peer_group["sample_size"] == 60
    assert result.peer_group["competition_tier"] == 2
    assert result.peer_group["competition_tier_label"] == "National first division"
    assert result.quality == "high"
    assert 0.0 <= result.metric_coverage <= 1.0
    assert "RAPTOR" in result.metrics
    assert result.metrics["RAPTOR"].percentile is not None
    payload = result.to_dict()
    assert payload["metrics"]["RAPTOR"]["meaning"]
    assert payload["metrics"]["RAPTOR"]["interpretation"]
    assert result.metrics["TOV%"].direction == "lower_better"
    payload_metrics = result.to_dict()["metrics"]
    for key in ("POINTS", "FG%", "MINUTES", "CLUTCH_TS%", "NET_RTG"):
        assert key in payload_metrics
        assert payload_metrics[key]["interpretation"]

    composition = payload["rating_composition"]
    assert composition["method"] == "weighted_contextual_percentile_components_v1"
    assert composition["effective_weight_total"] == pytest.approx(1.0)
    assert composition["scoring_metric_count"] == len(composition["metrics"])
    assert composition["metrics"]
    assert all(row["display_name"] for row in composition["metrics"])
    centered_total = sum(
        row["score_deviation_from_midpoint_points"] for row in composition["metrics"]
    )
    assert centered_total == pytest.approx(
        composition["unrounded_bb_rating"] - composition["neutral_reference_score"],
        abs=2e-5,
    )
    assert composition["unrounded_bb_rating"] == pytest.approx(
        1.0 + 99.0 * composition["composite_percentile"], abs=2e-5
    )



def test_bb_rating_exposes_unrounded_score_consistent_with_integer_score():
    engine = BBRatingEngine(make_stats(), make_players())
    result = engine.rate_player("G60", league="ITA1", season=2025, phase="RS")

    assert result.score_unrounded is not None
    assert abs(result.score_unrounded - result.score) <= 0.5 + 1e-9
    assert result.to_dict()["bb_rating_unrounded"] == pytest.approx(
        result.score_unrounded, abs=1e-4
    )


def test_competition_tier_mapping_distinguishes_level_without_changing_context():
    assert competition_tier("EL") == 1
    assert competition_tier_label("EC") == "European elite"
    assert competition_tier("BEL1") == 2
    assert competition_tier("ITA1") == 2
    assert competition_tier("ITA2") == 3
    assert competition_tier("UNKNOWN") is None
    assert competition_tier_label("UNKNOWN") is None


def test_competition_tier_is_exposed_without_changing_bb_rating_score():
    stats = make_stats()
    engine = BBRatingEngine(stats, make_players())

    base = engine.rate_player("G60", league="ITA1", season=2025, phase="RS")
    payload = base.to_dict()

    assert payload["competition_tier"] == 2
    assert payload["competition_tier_label"] == "National first division"
    assert payload["bb_rating"] == base.score
    assert payload["peer_group"]["competition_tier"] == 2


def test_league_context_precedes_position_role_even_when_role_group_is_large():
    stats = make_stats().copy()
    stats.loc[:14, "age"] = 25
    stats.loc[15:, "age"] = 30

    engine = BBRatingEngine(stats, make_players())
    result = engine.rate_player("G1", league="ITA1", season=2025, phase="RS")

    assert result.peer_group["definition"] == "league+season+phase"
    assert result.peer_group["sample_size"] == 60
    assert result.peer_group["context_sample_size"] == 60


def test_usg_is_explanatory_but_does_not_change_score():
    stats = make_stats()
    engine_a = BBRatingEngine(stats, make_players())
    score_a = engine_a.rate_player("G60", league="ITA1", season=2025, phase="RS")

    modified = stats.copy()
    modified.loc[modified["player_global_id"] == "G60", "usg_pct"] = 0.60
    engine_b = BBRatingEngine(modified, make_players())
    score_b = engine_b.rate_player("G60", league="ITA1", season=2025, phase="RS")

    assert score_b.score == score_a.score
    assert score_b.metrics["USG%"].percentile is not None
    assert "USG%" in score_b.explanation
    assert score_b.to_dict()["metrics"]["USG%"]["interpretation"]


def test_lower_turnover_rate_increases_metric_percentile():
    engine = BBRatingEngine(make_stats(), make_players())
    result = engine.rate_player("G1", league="ITA1", season=2025, phase="RS")
    # G1 has the worst raw TOV%, but lower is better, so its contextual
    # percentile must be low and the best turnover player must be higher.
    best = engine.rate_player("G60", league="ITA1", season=2025, phase="RS")
    assert best.metrics["TOV%"].percentile > result.metrics["TOV%"].percentile


def test_missing_metrics_are_reported_and_weight_is_renormalised():
    stats = make_stats().drop(columns=["vorp", "raptor_def", "dbpm"])
    engine = BBRatingEngine(stats, make_players())
    result = engine.rate_player("G60", league="ITA1", season=2025, phase="RS")

    assert result.metrics["VORP"].percentile is None
    assert result.metrics["RAPTOR_DEF"].percentile is None
    assert result.metrics["DBPM"].percentile is None
    assert result.metric_coverage < 1.0
    assert result.score >= 1



def test_calibration_uses_league_context_as_primary():
    stats = make_stats().copy()
    stats.loc[:14, "age"] = 25
    stats.loc[15:, "age"] = 30

    report = build_calibration_report(
        {"player_stats": stats, "players": make_players(), "source_contract": "test"}
    )

    peer_sources = {item["peer_source"] for item in report["peer_sources"]}
    assert peer_sources == {"league+season+phase"}
    assert report["validation_signals"]["primary_context_share"] == pytest.approx(1.0)
    assert report["validation_signals"]["peer_fallback_share"] == pytest.approx(0.0)
    assert (
        report["validation_signals"]["peer_source_shares"]["league+season+phase"]
        == pytest.approx(1.0)
    )

def test_calibration_warns_on_constant_scoring_metric():
    stats = make_stats()
    stats["net_rtg_diff"] = 0.0
    report = build_calibration_report(
        {"player_stats": stats, "players": make_players(), "source_contract": "test"}
    )

    assert "NET_RTG_DIFF" in report["validation_signals"]["constant_scoring_metrics"]
    assert any("NET_RTG_DIFF" in warning for warning in report["warnings"])


def test_missing_context_raises():
    engine = BBRatingEngine(make_stats(), make_players())
    with pytest.raises(ValueError, match="No BB-Rating context"):
        engine.rate_player("G60", league="ESP1", season=2025, phase="RS")


def test_dbpm_is_explanation_only_when_derived_into_raptor_def():
    stats = make_stats()
    engine = BBRatingEngine(stats, make_players())
    result = engine.rate_player("G60", league="ITA1", season=2025, phase="RS")

    metric = result.metrics["DBPM"]
    assert metric.weight == pytest.approx(0.0)
    assert metric.percentile is not None
    assert result.metrics["RAPTOR_DEF"].weight > 0


def test_lebron_is_explanation_only_when_derived_from_raptor():
    stats = make_stats()
    engine = BBRatingEngine(stats, make_players())
    result = engine.rate_player("G60", league="ITA1", season=2025, phase="RS")

    metric = result.metrics["LEBRON"]
    assert metric.weight == pytest.approx(0.0)
    assert metric.percentile is not None
    assert result.metrics["RAPTOR"].weight > 0


def test_scoring_efficiency_is_explanation_only():
    stats = make_stats()
    engine = BBRatingEngine(stats, make_players())
    result = engine.rate_player("G60", league="ITA1", season=2025, phase="RS")

    metric = result.metrics["SCORING_EFFICIENCY"]
    assert metric.weight == pytest.approx(0.0)
    assert metric.percentile is not None
    assert result.metrics["TS%"].percentile is not None


def test_api_player_endpoint():
    app = FastAPI()
    app.state.bb_rating_engine = BBRatingEngine(make_stats(), make_players())
    app.include_router(router)

    client = TestClient(app)
    response = client.post(
        "/api/v2/bb-rating/player",
        json={
            "player_global_id": "G60",
            "league": "ITA1",
            "season": "2025-26",
            "phase": "RS",
            "include_history": True,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert 1 <= payload["bb_rating"] <= 100
    assert payload["bb_rating_version"] == "1.9"
    assert payload["competition_tier"] == 2
    assert payload["competition_tier_label"] == "National first division"
    assert payload["peer_group"]["definition"] == "league+season+phase"
    assert payload["metrics"]["USG%"]["percentile"] is not None
    assert payload["rating_composition"]["method"] == "weighted_contextual_percentile_components_v1"
    assert payload["rating_composition"]["effective_weight_total"] == pytest.approx(1.0)

    assert payload["history"] == [{"season": 2025, "bb_rating": payload["bb_rating"]}]


def test_bb_rating_calibration_reuses_peer_and_percentile_contract():
    stats = pd.concat(
        [
            make_stats().assign(season=2025),
            make_stats().assign(
                season=2024,
                player_global_id=lambda frame: frame["player_global_id"] + "-2024",
            ),
            make_stats().assign(
                season=2023,
                player_global_id=lambda frame: frame["player_global_id"] + "-2023",
            ),
            make_stats().assign(
                season=2022,
                player_global_id=lambda frame: frame["player_global_id"] + "-2022",
            ),
        ],
        ignore_index=True,
    )
    report = build_calibration_report(
        {"player_stats": stats, "players": make_players(), "source_contract": "test"}
    )

    assert report["calibration_version"] == "1.17"
    assert report["bb_rating_version"] == "1.9"
    assert report["dataset"]["rows"] == 240
    assert report["score_distribution"]["n"] == 240
    assert report["validation_signals"]["registry_columns_ok"] is True
    assert report["validation_signals"]["scoring_metrics_present"] is True
    assert report["validation_signals"]["explainable_metric_count"] == len(
        report["registry_audit"]
    )
    assert "uncertainty_validation" in report
    assert "uncertainty_calibration" in report

def test_small_context_stays_in_requested_context():
    stats = make_stats().head(12).copy()
    engine = BBRatingEngine(stats, make_players())
    result = engine.rate_player("G12", league="ITA1", season=2025, phase="RS")

    assert result.peer_group["definition"] == "league+season+phase"
    assert result.peer_group["sample_size"] == 12
    assert result.peer_group["context_sample_size"] == 12
    assert result.quality == "low"


def test_tiny_context_is_explicitly_limited():
    stats = make_stats().head(9).copy()
    engine = BBRatingEngine(stats, make_players())
    result = engine.rate_player("G9", league="ITA1", season=2025, phase="RS")

    assert result.peer_group["definition"] == "limited_context"
    assert result.peer_group["sample_size"] == 9
    assert result.peer_group["context_sample_size"] == 9



def test_oos_uncertainty_validation_is_temporal_and_exposure_aware():
    chunks = []
    for season in range(2019, 2026):
        chunk = make_stats().copy()
        chunk["season"] = season
        # Preserve player identity across seasons so the validator forms true
        # consecutive player-season transitions.
        chunk["player_global_id"] = [f"G{i}" for i in range(1, 61)]
        chunk["player_id"] = list(range(1, 61))
        # Introduce a modest season-specific change in metric ordering so the
        # transition target is not mechanically identical in every season.
        if season % 2:
            chunk["raptor_total"] = chunk["raptor_total"].iloc[::-1].to_numpy()
        chunks.append(chunk)

    stats = pd.concat(chunks, ignore_index=True)
    report = build_calibration_report(
        {
            "player_stats": stats,
            "players": make_players(),
            "source_contract": "test",
        },
        config=BBRatingCalibrationConfig(
            min_peer_samples=25,
            min_context_samples=10,
            uncertainty_min_samples=10,
        ),
    )

    uncertainty = report["uncertainty_validation"]
    assert uncertainty["status"] == "validated_oos"
    assert uncertainty["method"] == "expanding_walk_forward_empirical_quantiles"
    assert uncertainty["first_possible_test_season"] == 2021
    assert uncertainty["test_seasons"] == [2021, 2022, 2023, 2024]
    assert uncertainty["excluded_target_seasons"] == [2025]
    assert len(uncertainty["folds"]) == 4
    assert all(
        fold["training_target_seasons"]
        for fold in uncertainty["folds"]
    )

    models = {
        model["model"]: model
        for model in uncertainty["models"]
    }
    assert set(models) == {"global", "league", "exposure", "league+exposure"}
    assert all(models[name]["n_oos"] > 0 for name in models)
    assert all(
        models[name]["coverage"]["p90"] is not None
        for name in models
    )

    selected = uncertainty["selected_structure"]
    assert selected["features"] == ["league", "exposure_band"]
    assert selected["primary_share"] > 0.0
    assert selected["coverage"]["p90"] is not None

    assert "stability" not in report
    assert "stability_diagnostics" not in report
    assert "reliability" not in report



def test_final_uncertainty_fit_excludes_latest_target_and_persists_cells():
    rows = []
    for season in (2018, 2019, 2020, 2021):
        block = make_stats().assign(
            season=season,
            player_global_id=lambda frame: frame["player_global_id"],
            minutes_total=lambda frame, season=season: 400 + frame.index * 10,
        )
        rows.append(block)
    stats = pd.concat(rows, ignore_index=True)

    report = build_calibration_report(
        {"player_stats": stats, "players": make_players(), "source_contract": "test"},
        config=BBRatingCalibrationConfig(uncertainty_min_samples=25),
    )
    fit = report["uncertainty_calibration"]

    assert fit["status"] == "fitted"
    assert fit["excluded_target_seasons"] == [2021]
    assert fit["training_target_seasons"] == [2019, 2020]
    assert fit["source_current_seasons"] == [2018, 2019]
    assert fit["features"] == ["league", "exposure_band"]
    assert fit["fallback_order"] == [
        "league+exposure", "league", "exposure", "global"
    ]
    assert fit["tables"]["global"]["n"] >= 50
    assert fit["tables"]["league_exposure"]
    assert fit["exposure_band_definition"]["league_edges_minutes"]



def test_api_player_endpoint_includes_uncertainty_when_loaded():
    stats = make_stats().copy()
    stats["minutes_total"] = 800.0
    app = FastAPI()
    app.state.bb_rating_engine = BBRatingEngine(stats, make_players())
    app.state.bb_rating_uncertainty = BBRatingUncertainty(
        {
            "status": "fitted",
            "calibration_version": "1.17",
            "bb_rating_version": "1.9",
            "min_samples": 50,
            "exposure_band_definition": {
                "global_edges_minutes": [200.0, 400.0, 600.0],
                "league_edges_minutes": {
                    "ITA1": [200.0, 400.0, 600.0],
                },
            },
            "tables": {
                "global": {"n": 60, "p50": 4.0, "p75": 8.0, "p90": 12.0},
                "league": [
                    {"league_key": "ITA1", "n": 60, "p50": 3.0, "p75": 7.0, "p90": 11.0},
                ],
                "exposure": [
                    {"exposure_band": 4, "n": 60, "p50": 5.0, "p75": 9.0, "p90": 13.0},
                ],
                "league_exposure": [
                    {"league_key": "ITA1", "exposure_band": 4, "n": 60, "p50": 2.0, "p75": 6.0, "p90": 10.0},
                ],
            },
        }
    )
    app.include_router(router)

    client = TestClient(app)
    response = client.post(
        "/api/v2/bb-rating/player",
        json={
            "player_global_id": "G60",
            "league": "ITA1",
            "season": "2025-26",
            "phase": "RS",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["bb_rating_version"] == "1.9"
    assert payload["uncertainty"]["available"] is True
    assert payload["uncertainty"]["calibration_version"] == "1.17"
    assert payload["uncertainty"]["source"] == "league+exposure"
    assert payload["uncertainty"]["sample_size"] == 60
    assert payload["uncertainty"]["exposure_band"] == 4
    assert payload["uncertainty"]["absolute_change"]["p90"] == 10.0
    assert payload["uncertainty"]["p90_score_range"] == {
        "lower": max(1, payload["bb_rating"] - 10),
        "upper": min(100, payload["bb_rating"] + 10),
    }


def test_api_player_endpoint_reports_missing_uncertainty_artifact():
    app = FastAPI()
    app.state.bb_rating_engine = BBRatingEngine(make_stats(), make_players())
    app.state.bb_rating_uncertainty = None
    app.include_router(router)

    client = TestClient(app)
    response = client.post(
        "/api/v2/bb-rating/player",
        json={
            "player_global_id": "G60",
            "league": "ITA1",
            "season": "2025-26",
            "phase": "RS",
        },
    )

    assert response.status_code == 200
    assert response.json()["uncertainty"]["available"] is False
    assert response.json()["uncertainty"]["reason"] == "uncertainty_artifact_unavailable"



def test_uncertainty_serving_uses_league_exposure_then_fallback():
    stats = make_stats().copy()
    stats["minutes_total"] = 800.0
    service = BBRatingUncertainty(
        {
            "status": "fitted",
            "calibration_version": "1.17",
            "bb_rating_version": "1.9",
            "min_samples": 50,
            "exposure_band_definition": {
                "global_edges_minutes": [200.0, 400.0, 600.0],
                "league_edges_minutes": {"ITA1": [200.0, 400.0, 600.0]},
            },
            "tables": {
                "global": {"n": 60, "p50": 4.0, "p75": 8.0, "p90": 12.0},
                "league": [
                    {"league_key": "ITA1", "n": 60, "p50": 3.0, "p75": 7.0, "p90": 11.0}
                ],
                "exposure": [
                    {"exposure_band": 4, "n": 60, "p50": 5.0, "p75": 9.0, "p90": 13.0}
                ],
                "league_exposure": [
                    {"league_key": "ITA1", "exposure_band": 4, "n": 60, "p50": 2.0, "p75": 6.0, "p90": 10.0}
                ],
            },
        }
    )
    result = service.for_player(
        stats,
        player_global_id="G60",
        league="ITA1",
        season=2025,
        phase="RS",
        score=74,
    )
    assert result["available"] is True
    assert result["source"] == "league+exposure"
    assert result["absolute_change"] == {"p50": 2.0, "p75": 6.0, "p90": 10.0}
    assert result["p90_score_range"] == {"lower": 64, "upper": 84}

    # Remove the exact cell but keep the league table: the documented fallback
    # must become league rather than skipping directly to global.
    service.league_exposure_tables.clear()
    fallback = service.for_player(
        stats,
        player_global_id="G60",
        league="ITA1",
        season=2025,
        phase="RS",
        score=74,
    )
    assert fallback["source"] == "league"
    assert fallback["absolute_change"]["p90"] == 11.0
