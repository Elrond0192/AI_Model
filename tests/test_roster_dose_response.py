import numpy as np
import pandas as pd

from basketball_ai.causal_model.training import _dose_response_report
from basketball_ai.scenarios.causal_attribution import (
    estimate_roster_dose_response,
    summarise_dose_response,
)


def _panel(effect=-6.0, teams=24, per_team=6, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for team in range(teams):
        dose_team = max(0.0, rng.normal(0.12, 0.12)) if team % 3 else 0.0
        for k in range(per_team):
            base = rng.normal(50, 8)
            rows.append({
                "global_id": f"p{team}_{k}", "team_pre_id": f"t{team}", "transition_season": 2020 + (k % 2),
                "baseline_bb_rating": base, "minutes_pre": rng.normal(20, 4), "usage_pre": rng.normal(20, 3),
                "age_pre": rng.normal(26, 3), "team_strength_pre": rng.normal(0, 1),
                "roster_quality_pre": rng.normal(50, 5), "roster_complementarity_pre": rng.uniform(0.5, 1),
                "role_pre": "G" if k % 2 else "F", "pretrend_delta_bb_rating": rng.normal(0, 2),
                "exit_dose": dose_team, "arrival_dose": max(0.0, rng.normal(0.05, 0.05)),
                "outcome": base + effect * dose_team / 0.10 + rng.normal(0, 1.5),
            })
    return pd.DataFrame(rows)


def test_dose_response_recovers_known_effect():
    result = estimate_roster_dose_response(_panel(), dose="exit_dose", other_dose="arrival_dose")
    assert result["available"]
    assert abs(result["effect_per_0_10_dose_bb_rating_points"] - (-6.0)) < 1.5
    assert result["ci_excludes_zero"]
    assert not result["linearity_flag"]
    assert [g["group"] for g in result["descriptive_groups"]] == ["zero", "low", "high"]


def test_dose_response_uses_few_cluster_inference_and_refuses_thin_support():
    few = _panel(teams=8, per_team=10)
    result = estimate_roster_dose_response(few, dose="exit_dose")
    assert result["available"] and "wild_bootstrap" in result["standard_error_method"]
    thin = estimate_roster_dose_response(_panel(teams=4, per_team=20), dose="exit_dose")
    assert not thin["available"] and "team_clusters_below_6" in thin["reason"]
    flat = _panel().assign(exit_dose=0.0)
    assert not estimate_roster_dose_response(flat, dose="exit_dose")["available"]


def test_dose_summary_and_report_are_informational():
    a = estimate_roster_dose_response(_panel(seed=1), dose="exit_dose")
    b = estimate_roster_dose_response(_panel(seed=2), dose="exit_dose")
    summary = summarise_dose_response([a, b, {"available": False}])
    assert summary["available"] and summary["contexts"] == 2
    report = _dose_response_report(
        {(1, "REG"): {"league_id": 1, "league_key": "L", "competition": "REG", "exit_dose": a, "arrival_dose": b}},
        [{"league_id": 1, "competition": "REG", "nominal_available": True, "nominal_effect_bb_rating_points": -1.0}],
    )
    assert report["role"] == "informational_not_a_gate"
    assert report["contexts"][0]["sign_matches_binary_exit_att"] is True
    assert not summarise_dose_response([])["available"]
