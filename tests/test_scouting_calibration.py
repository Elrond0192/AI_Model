from __future__ import annotations

import json

import numpy as np
import pytest

from basketball_ai import cli
from basketball_ai.scenarios import scouting_calibration as cal
from basketball_ai.scenarios.chat_scenario_engine import ChatScenarioEngine
from tests.test_scouting_report import _data


def test_learn_weights_follow_the_component_that_predicts_the_outcome():
    rng = np.random.default_rng(0)
    n = 2000
    fit, bb = rng.normal(size=n), rng.normal(size=n)
    outcome = 0.1 * fit + 1.0 * bb + rng.normal(scale=0.3, size=n)
    learned = cal.learn_weights(fit, bb, outcome)
    assert learned["status"] == "learned"
    assert learned["bb"] > learned["fit"]
    assert learned["fit"] + learned["bb"] == pytest.approx(1.0)
    assert 0.0 < learned["shrinkage"] < 1.0


def test_learn_weights_fall_back_to_defaults_on_small_samples():
    learned = cal.learn_weights(np.arange(50.0), np.arange(50.0), np.arange(50.0))
    assert learned["status"] == "insufficient_samples"
    assert learned["fit"] == pytest.approx(0.5) and learned["bb"] == pytest.approx(0.5)


def test_tier_cuts_are_quantiles_and_need_enough_samples():
    scores = np.linspace(0.0, 100.0, 400)
    a, b, c = cal.tier_cuts_from_scores(scores)
    assert a > b > c and a == pytest.approx(90.0, abs=1.0)
    assert cal.tier_cuts_from_scores(scores[:50]) is None


def test_load_calibration_accepts_only_valid_calibrated_files(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({
        "status": "calibrated", "rank_weights": {"fit": 0.3, "bb": 0.5, "pred": 0.2},
        "tier_cuts": [80, 70, 60], "samples": 900, "seasons": [2022, 2023],
    }))
    loaded = cal.load_calibration(good)
    assert loaded.status == "calibrated" and loaded.tier_cuts == (80.0, 70.0, 60.0)
    assert loaded.rank_weights["bb"] == pytest.approx(0.5)
    for payload in (
        {"status": "insufficient_samples", "rank_weights": {"fit": 0.3, "bb": 0.5, "pred": 0.2}, "tier_cuts": [80, 70, 60]},
        {"status": "calibrated", "rank_weights": {"fit": 0.3}, "tier_cuts": [80, 70, 60]},
        {"status": "calibrated", "rank_weights": {"fit": 0.3, "bb": 0.5, "pred": 0.2}, "tier_cuts": [60, 70, 80]},
    ):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(payload))
        assert cal.load_calibration(path).status == "default_heuristic"
    assert cal.load_calibration(tmp_path / "missing.json").status == "default_heuristic"
    assert cal.load_calibration(None).rank_weights == cal.DEFAULT_RANK_WEIGHTS


def _engine_with_known_outcomes():
    data = _data(league_ids=(10, 20), per_league=150)
    engine = ChatScenarioEngine(None, data)
    ratings = {}
    for record in data["player_stats"].to_dict("records"):
        ratings[(record["player_id"], int(record["season"]))] = float(record["rating"]) * 10.0

    def outcome(global_id, league_id, season, competition):
        return ratings.get((int(str(global_id)[1:]), int(season)))

    engine._bb_rating_outcome_for_season = outcome
    return engine


def test_calibrate_scouting_backtests_next_season_and_reports_tier_precision(tmp_path):
    engine = _engine_with_known_outcomes()
    report = cal.calibrate_scouting(engine, competition="RS", seasons=[2023], max_players_per_league=150)
    assert report["samples"] == 300
    assert report["status"] == "calibrated"
    assert sum(report["rank_weights"].values()) == pytest.approx(1.0)
    assert report["rank_weights"]["pred"] == pytest.approx(0.2)
    assert report["component_spearman"]["observed_bb_vs_next_bb_rating"] > 0.9
    assert report["tier_precision"] and report["tier_precision"][0]["tier"] == "A_obiettivo"
    path = cal.save_calibration(report, tmp_path / "out" / "cal.json")
    assert cal.load_calibration(path).status == "calibrated"


def test_calibrate_scouting_without_bb_history_keeps_defaults():
    engine = ChatScenarioEngine(None, _data())
    report = cal.calibrate_scouting(engine, competition="RS", seasons=[2023])
    assert report["status"] == "no_data"
    assert report["rank_weights"] == cal.DEFAULT_RANK_WEIGHTS


def test_cli_exposes_the_scouting_calibration_mode():
    args = cli.parse_args(["--mode", "scouting-calibrate", "--min-season", "2022", "--max-season", "2024"])
    assert args.mode == "scouting-calibrate" and args.scouting_output.endswith("scouting_calibration.json")
    with pytest.raises(SystemExit):
        cli.mode_scouting_calibrate(args.__class__(**{**vars(args), "min_season": None}))
