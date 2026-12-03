import numpy as np
import pandas as pd

import basketball_ai.scenarios.causal_attribution as causal_attribution
from basketball_ai.scenarios.causal_attribution import (
    estimate_team_switch_att,
    estimate_teammate_exposure_att,
    estimate_teammate_exit_att,
    estimate_roster_context_upgrade_att,
    estimate_roster_context_decline_att,
    persist_causal_panel,
)


def _candidate_spec():
    """Use the built-in versioned protocol explicitly for estimator unit tests."""
    from basketball_ai.causal_model.protocol import default_model_spec

    return default_model_spec()


def _panel(n=240, seed=19):
    rng = np.random.default_rng(seed)
    baseline = rng.normal(60, 8, n)
    minutes = np.clip(rng.normal(22, 5, n), 5, 38)
    usage = np.clip(rng.normal(.20, .05, n), .05, .4)
    age = np.clip(rng.normal(27, 4, n), 18, 38)
    strength = rng.normal(0, 1, n)
    treatment = rng.binomial(1, .45, n)
    outcome = 0.65 * baseline + 0.12 * minutes + 8 * treatment + 2 * strength + rng.normal(0, 3, n)
    return pd.DataFrame({
        "global_id": [f"p{i}" for i in range(n)],
        "treatment": treatment,
        "outcome": outcome,
        "baseline_bb_rating": baseline,
        "minutes_pre": minutes,
        "usage_pre": usage,
        "age_pre": age,
        "team_strength_pre": strength,
        "transition_season": rng.integers(2018, 2026, n),
        "role_pre": rng.choice(["G", "F", "C"], n),
    })


def test_team_switch_att_requires_adequate_support():
    result = estimate_team_switch_att(_panel(25), model_spec=_candidate_spec())
    assert result["available"] is False
    assert result["effect_bb_rating_points"] is None
    assert result["identification"] == "unavailable"


def test_team_switch_att_returns_cohort_effect_only_with_support_and_balance():
    result = estimate_team_switch_att(_panel(), model_spec=_candidate_spec())
    assert result["estimand"] == "average_treatment_effect_on_treated_team_switchers"
    assert result["identification"] in {"observational_assumptions_required", "unavailable"}
    if result["available"]:
        assert result["effect_bb_rating_points"] is not None
        assert result["target_population"] == "treated_team_switchers_retained_within_propensity_common_support_[0.05,0.95]"
        assert result["confidence_interval_95"][0] <= result["effect_bb_rating_points"] <= result["confidence_interval_95"][1]
        assert "No unmeasured confounding" in result["assumptions"][0]
        assert "not all switchers or an individual player's causal effect" in result["limitations"][0]


def test_team_switch_att_uses_change_score_and_requires_pretrend_placebo_in_strict_mode():
    rng = np.random.default_rng(20261027)
    panel = _panel(600, seed=20261027)
    panel["treatment"] = rng.binomial(1, 0.45, len(panel))
    panel.loc[panel.index[0], "treatment"] = 1
    panel["outcome"] = panel["baseline_bb_rating"] + (
        0.12 * panel["minutes_pre"]
        + 8.0 * panel["treatment"]
        + 0.8 * panel["team_strength_pre"]
        + rng.normal(0, 1.0, len(panel))
    )
    panel["pretrend_delta_bb_rating"] = 0.0
    panel["pretrend_placebo_delta_bb_rating"] = 0.0
    panel["team_pre_id"] = np.arange(len(panel)) % 31
    panel["team_post_id"] = np.arange(len(panel)) % 37

    result = estimate_team_switch_att(
        panel,
        require_pretrend_validation=True,
        focus_global_id="p0",
        model_spec=_candidate_spec(),
    )

    assert result["available"] is True, result
    assert result["estimator"] == "doubly_robust_ATT_on_BB_Rating_change"
    assert abs(result["effect_bb_rating_points"] - 8.0) < 1.0
    assert result["outcome"] == "change_in_next_observed_season_canonical_bb_rating_points"
    assert result["pretrend_placebo"]["status"] == "passed"
    assert result["pretrend_placebo"]["placebo_att_bb_rating_points"] == 0.0
    assert result["pretrend_placebo"]["pretrend_smd_after_weighting"] == 0.0
    assert result["uncertainty_method"] == "two_way_team_cluster_robust_influence_function"
    # The primary estimate now uses two-way clustering; the effective
    # minimum support is the smaller of departure and destination team counts.
    assert result["team_cluster_count"] == 31
    focus = result["focus_player_counterfactual"]
    assert focus["status"] == "modelled_counterfactual"
    assert focus["global_id"] == "p0"
    assert focus["observed_minus_no_switch_counterfactual_points"] > 0.0
    assert len(focus["predicted_change_without_team_switch_interval_95"]) == 2
    assert len(focus["observed_minus_no_switch_counterfactual_interval_95"]) == 2

    # Build the same explicit pre-treatment context contract used by the
    # production walk-forward validator. The treatment is derived from the
    # context delta, not copied from the team-switch treatment flag.
    from basketball_ai.causal_model.training import _prepare_team_context_decline_panel

    context_panel = panel.copy()
    context_panel["team_post_id"] = context_panel["team_pre_id"]
    context_panel["team_changed"] = False
    context_treatment = rng.binomial(1, 0.45, len(context_panel))
    # Keep the focal p0 in the treated arm so its counterfactual fields are
    # evaluated, rather than receiving a not-applicable control response.
    context_treatment[0] = 1
    context_panel["team_context_change_before_outcome"] = np.where(
        context_treatment == 1, -0.20, 0.0
    )
    context_panel["context_baseline_bb_rating"] = context_panel["baseline_bb_rating"]
    context_panel["context_outcome"] = (
        context_panel["baseline_bb_rating"]
        + 8.0 * context_treatment
        + rng.normal(0.0, 1.0, len(context_panel))
    )
    context_panel["context_minutes_pre"] = context_panel["minutes_pre"]
    context_panel["context_usage_pre"] = context_panel["usage_pre"]
    context_panel["context_age_pre"] = context_panel["age_pre"]
    context_panel["context_team_strength_pre"] = context_panel["team_strength_pre"]
    context_panel["context_role_pre"] = context_panel["role_pre"]
    context_panel["context_team_pre_id"] = context_panel["team_pre_id"]
    context_panel["context_team_post_id"] = context_panel["team_pre_id"]
    context_panel["context_pretrend_placebo_delta_bb_rating"] = 0.0
    context_panel["context_baseline_season"] = (
        context_panel["transition_season"] - 2
    )
    context_panel = _prepare_team_context_decline_panel(context_panel)
    context_result = estimate_team_switch_att(
        context_panel,
        require_pretrend_validation=True,
        focus_global_id="p0",
        treatment_label="team_context_decline",
        model_spec=_candidate_spec(),
    )
    assert context_result["available"] is True, context_result
    assert context_result["estimand"] == "average_treatment_effect_on_treated_same_team_context_decliners"
    assert context_result["treatment"] == "same_team_context_score_decline_from_t_minus_2_to_t_minus_1_at_least_0.10"
    context_focus = context_result["focus_player_counterfactual"]
    assert context_focus["baseline_season"] == context_focus["transition_season"] - 2
    assert context_focus["counterfactual_label"] == "without_material_team_context_decline"
    assert context_result["focus_player_counterfactual"]["counterfactual_label"] == (
        "without_material_team_context_decline"
    )


def test_team_switch_att_withholds_estimate_when_pretrend_placebo_is_not_equivalent():
    rng = np.random.default_rng(20261028)
    panel = _panel(600, seed=20261028)
    panel["treatment"] = rng.binomial(1, 0.45, len(panel))
    panel["outcome"] = panel["baseline_bb_rating"] + (
        2.0 * panel["treatment"] + rng.normal(0, 1.0, len(panel))
    )
    panel["pretrend_delta_bb_rating"] = rng.normal(0, 0.2, len(panel))
    panel["pretrend_placebo_delta_bb_rating"] = (
        panel["treatment"].astype(float) * 5.0 + rng.normal(0, 0.2, len(panel))
    )
    panel["team_pre_id"] = np.arange(len(panel)) % 31
    panel["team_post_id"] = np.arange(len(panel)) % 37

    result = estimate_team_switch_att(panel, require_pretrend_validation=True, model_spec=_candidate_spec())

    assert result["available"] is False
    assert result["reason"] in {
        "propensity_overlap_failed", "pretrend_placebo_failed",
        "pretrend_placebo_inconclusive", "covariate_balance_failed",
    }


def test_team_switch_att_rejects_missing_covariates():
    result = estimate_team_switch_att(pd.DataFrame({"treatment": [0, 1], "outcome": [50, 60]}), model_spec=_candidate_spec())
    assert result["available"] is False
    assert result["reason"].startswith("causal_panel_missing_columns")


def test_teammate_exposure_att_requires_explicit_panel_contract():
    panel = _panel(80)
    panel["teammate_global_id"] = ["TEAMMATE-X"] * len(panel)
    panel["league_key"] = "EL"
    panel["competition"] = "RS"
    panel["focal_team_changed"] = False
    result = estimate_teammate_exposure_att(panel, teammate_global_id="TEAMMATE-X", model_spec=_candidate_spec())
    assert result["estimand"] == "secondary_named_teammate_exposure_ATT"
    assert result["primary_estimand"] == (
        "average_treatment_effect_on_treated_focal_player_roster_exposures"
    )
    assert result["teammate_global_id"] == "TEAMMATE-X"
    assert result["identification"] in {"observational_assumptions_required", "unavailable"}
    assert any("not the named focal player's individual causal effect" in item for item in result["limitations"])


def test_teammate_exposure_att_excludes_focal_team_switchers(monkeypatch):
    from basketball_ai.causal_model.protocol import default_model_spec

    panel = _panel(80)
    panel["teammate_global_id"] = "TEAMMATE-X"
    panel["league_key"] = "EL"
    panel["competition"] = "RS"
    panel["team_pre_id"] = np.arange(len(panel)) % 20
    panel["team_post_id"] = panel["team_pre_id"]
    panel["focal_team_changed"] = False
    panel.loc[panel.index[:5], "focal_team_changed"] = True
    observed = {}

    def fake_estimator(filtered, **kwargs):
        observed["global_ids"] = set(filtered["global_id"].astype(str))
        observed["require_pretrend_validation"] = kwargs["require_pretrend_validation"]
        observed["treatment_label"] = kwargs["treatment_label"]
        return {"available": False, "reason": "synthetic support gate", "limitations": []}

    monkeypatch.setattr(causal_attribution, "estimate_team_switch_att", fake_estimator)
    result = estimate_teammate_exposure_att(
        panel,
        teammate_global_id="TEAMMATE-X",
        require_pretrend_validation=True,
        model_spec=default_model_spec(),
    )

    assert result["teammate_global_id"] == "TEAMMATE-X"
    assert observed["require_pretrend_validation"] is True
    assert observed["treatment_label"] == "teammate_exposure"
    assert len(observed["global_ids"]) == 75
    assert not set(panel.loc[panel.index[:5], "global_id"]).intersection(observed["global_ids"])


def test_teammate_exposure_att_reads_canonical_stability_from_persisted_details(monkeypatch):
    from basketball_ai.causal_model.protocol import default_model_spec

    panel = _panel(80)
    panel["teammate_global_id"] = "TEAMMATE-X"
    panel["league_key"] = "EL"
    panel["competition"] = "RS"
    # Source-local IDs differ between seasons, but persisted details contains
    # the canonical team identity comparison made by the panel builder.
    panel["team_pre_id"] = 10
    panel["team_post_id"] = 20
    panel["details"] = [{"focal_team_changed": False} for _ in range(len(panel))]
    panel.loc[panel.index[:5], "details"] = '{"focal_team_changed": true}'
    observed = {}

    def fake_estimator(filtered, **kwargs):
        observed["global_ids"] = set(filtered["global_id"].astype(str))
        observed["focus_global_id"] = kwargs.get("focus_global_id")
        return {
            "available": False,
            "reason": "synthetic support gate",
            "limitations": [],
            "focus_player_counterfactual": {"status": "modelled_counterfactual"},
        }

    monkeypatch.setattr(causal_attribution, "estimate_team_switch_att", fake_estimator)
    result = estimate_teammate_exposure_att(
        panel,
        teammate_global_id="TEAMMATE-X",
        require_pretrend_validation=True,
        model_spec=default_model_spec(),
        focus_global_id="p10",
    )

    assert result["reason"] == "synthetic support gate"
    assert result["focus_player_counterfactual"]["status"] == "modelled_counterfactual"
    assert observed["focus_global_id"] == "p10"
    assert len(observed["global_ids"]) == 75
    assert not set(panel.loc[panel.index[:5], "global_id"]).intersection(observed["global_ids"])


def test_teammate_exposure_att_does_not_infer_transfer_from_different_local_team_ids():
    panel = _panel(80)
    panel["teammate_global_id"] = "TEAMMATE-X"
    panel["league_key"] = "EL"
    panel["competition"] = "RS"
    panel["team_pre_id"] = 10
    panel["team_post_id"] = 20
    # No canonical flag/details: unequal local IDs are ambiguous, not proof
    # that the focal player changed teams.
    result = estimate_teammate_exposure_att(panel, teammate_global_id="TEAMMATE-X", model_spec=_candidate_spec())
    assert result["available"] is False
    assert result["reason"] == "focal_team_stability_unobservable_in_persisted_panel"
    assert result["diagnostics"]["focal_team_stability_unknown_rows"] == 80


def test_teammate_exposure_att_rejects_mixed_context_and_missing_teammate():
    panel = _panel(80)
    panel["teammate_global_id"] = ["TEAMMATE-X"] * len(panel)
    panel["league_key"] = "EL"
    panel["competition"] = "RS"
    panel["focal_team_changed"] = False
    mixed = panel.copy()
    mixed.loc[mixed.index[-1], "competition"] = "PO"
    result = estimate_teammate_exposure_att(mixed, teammate_global_id="TEAMMATE-X", model_spec=_candidate_spec())
    assert result["available"] is False
    assert result["reason"] == "teammate_panel_mixes_league_or_competition"
    missing = estimate_teammate_exposure_att(panel, teammate_global_id="NO-SUCH-TEAMMATE", model_spec=_candidate_spec())
    assert missing["available"] is False
    assert missing["reason"] == "named_teammate_not_in_panel"



def test_roster_context_upgrade_att_requires_roster_covariates_and_keeps_experimental_status():
    incomplete = _panel(100)
    incomplete["team_pre_id"] = np.arange(len(incomplete)) % 20
    incomplete["team_post_id"] = incomplete["team_pre_id"]
    result = estimate_roster_context_upgrade_att(incomplete)
    assert result["available"] is False
    assert "roster_quality_pre" in result["reason"]
    assert result["estimand"] == "average_treatment_effect_on_treated_roster_support_upgrades"

    rng = np.random.default_rng(20261030)
    n = 800
    panel = _panel(n, seed=20261030)
    panel["treatment"] = rng.binomial(1, 0.45, n)
    panel.loc[panel.index[0], "treatment"] = 1
    panel["pretrend_delta_bb_rating"] = 0.0
    panel["pretrend_placebo_delta_bb_rating"] = 0.0
    panel["team_pre_id"] = np.arange(n) % 40
    panel["team_post_id"] = panel["team_pre_id"]
    panel["roster_quality_pre"] = rng.normal(64, 5, n)
    panel["roster_complementarity_pre"] = rng.uniform(0.45, 0.95, n)
    panel["roster_quality_delta"] = np.where(panel["treatment"].eq(1), 3.5, 0.0)
    panel["roster_complementarity_delta"] = np.where(panel["treatment"].eq(1), 0.12, 0.0)
    panel["roster_turnover_share"] = np.where(panel["treatment"].eq(1), 0.25, 0.05)
    panel["outcome"] = panel["baseline_bb_rating"] + (
        2.5 * panel["treatment"] + rng.normal(0, 1.0, n)
    )

    result = estimate_roster_context_upgrade_att(panel, focus_global_id="p0")
    assert result["estimand"] == "average_treatment_effect_on_treated_roster_support_upgrades"
    assert result["causal_model"]["release_status"] == "partial_not_promoted"
    assert result["causal_model"]["feature_version"] == "roster-quality-role-coverage-pre-treatment-v1"
    assert result["treatment"].startswith("roster_quality_or_role_coverage")
    assert result["outcome_window"] == "baseline_t_minus_1_to_outcome_t_plus_1_after_roster_exposure_in_t"
    assert result["available"] is True, result
    assert result["effect_bb_rating_points"] > 1.0
    assert result["focus_player_counterfactual"]["counterfactual_label"] == "without_roster_support_upgrade"
    assert any("proxy di complementarità strutturale" in item for item in result["limitations"])



def test_roster_context_decline_att_estimates_deterioration_separately_from_stable_rosters():
    rng = np.random.default_rng(20261031)
    n = 800
    panel = _panel(n, seed=20261031)
    panel["treatment"] = rng.binomial(1, 0.45, n)
    panel.loc[panel.index[0], "treatment"] = 1
    panel["pretrend_delta_bb_rating"] = 0.0
    panel["pretrend_placebo_delta_bb_rating"] = 0.0
    panel["team_pre_id"] = np.arange(n) % 40
    panel["team_post_id"] = panel["team_pre_id"]
    panel["roster_quality_pre"] = rng.normal(64, 5, n)
    panel["roster_complementarity_pre"] = rng.uniform(0.45, 0.95, n)
    panel["roster_quality_delta"] = np.where(panel["treatment"].eq(1), -3.5, 0.0)
    panel["roster_complementarity_delta"] = np.where(panel["treatment"].eq(1), -0.12, 0.0)
    panel["roster_turnover_share"] = np.where(panel["treatment"].eq(1), 0.25, 0.05)
    panel["outcome"] = panel["baseline_bb_rating"] + (
        -2.5 * panel["treatment"] + rng.normal(0, 1.0, n)
    )

    result = estimate_roster_context_decline_att(panel, focus_global_id="p0")
    assert result["available"] is True, result
    assert result["estimand"] == "average_treatment_effect_on_treated_roster_support_declines"
    assert result["causal_model"]["version"] == "experimental-roster-context-0.2.0"
    assert result["causal_model"]["release_status"] == "partial_not_promoted"
    assert result["treatment"] == (
        "roster_quality_or_role_coverage_deteriorates_between_baseline_and_exposure_season_while_focal_team_is_stable"
    )
    assert result["effect_bb_rating_points"] < -1.0
    assert result["focus_player_counterfactual"]["counterfactual_label"] == (
        "without_roster_support_deterioration"
    )
    assert result["outcome_window"] == "baseline_t_minus_1_to_outcome_t_plus_1_after_roster_exposure_in_t"


def test_persist_causal_panel_rejects_native_rating_and_noncanonical_outcomes():
    panel = _panel(40)
    panel["league_key"] = "EL"
    panel["competition"] = "RS"
    panel["rating"] = 7.2
    rejected = persist_causal_panel(
        panel, None, source_type="team_switch", league_key="EL", competition="RS"
    )
    assert rejected["status"] == "not_written"
    assert rejected["reason"] == "native_rating_columns_forbidden_use_canonical_bb_rating"

    panel = _panel(40)
    panel["league_key"] = "EL"
    panel["competition"] = "RS"
    panel["outcome"] = 0.72
    rejected = persist_causal_panel(
        panel, None, source_type="team_switch", league_key="EL", competition="RS"
    )
    assert rejected["status"] == "not_written"
    assert rejected["reason"] == "canonical_bb_rating_outcome_required"



def test_team_switch_overlap_failure_reports_arm_specific_propensity_diagnostics():
    rng = np.random.default_rng(20261023)
    n_per_arm = 80
    panel = _panel(n_per_arm * 2, seed=2026)
    panel["treatment"] = np.r_[
        np.ones(n_per_arm, dtype=int),
        np.zeros(n_per_arm, dtype=int),
    ]
    # Make treated and control cohorts strongly separated on several pre-treatment
    # covariates so the fitted propensity model has insufficient common support.
    panel["baseline_bb_rating"] = np.r_[
        rng.normal(90, 0.8, n_per_arm), rng.normal(30, 0.8, n_per_arm)
    ]
    panel["minutes_pre"] = np.r_[
        rng.normal(36, 0.6, n_per_arm), rng.normal(7, 0.6, n_per_arm)
    ]
    panel["usage_pre"] = np.r_[
        rng.normal(0.38, 0.008, n_per_arm), rng.normal(0.07, 0.008, n_per_arm)
    ]
    panel["age_pre"] = np.r_[
        rng.normal(35, 0.5, n_per_arm), rng.normal(19, 0.5, n_per_arm)
    ]
    panel["team_strength_pre"] = np.r_[
        rng.normal(4, 0.12, n_per_arm), rng.normal(-4, 0.12, n_per_arm)
    ]
    panel["role_pre"] = ["G"] * n_per_arm + ["C"] * n_per_arm
    panel["outcome"] = rng.normal(60, 5, n_per_arm * 2)

    result = estimate_team_switch_att(panel, model_spec=_candidate_spec())

    assert result["available"] is False
    assert result["reason"] == "propensity_overlap_failed"
    overlap = result["diagnostics"]["propensity_overlap"]
    assert overlap["required_treated_overlap_share"] == 0.80
    assert overlap["lower_bound"] == 0.05
    assert overlap["upper_bound"] == 0.95
    assert overlap["rows_in_overlap"] < 0.80 * len(panel)
    assert overlap["treated"]["rows"] == n_per_arm
    assert overlap["control"]["rows"] == n_per_arm
    assert "treated_overlap_share_below_0.80" in overlap["failure_reasons"]
    assert {"p05", "p50", "p95"}.issubset(overlap["treated"]["quantiles"])
    assert {"p05", "p50", "p95"}.issubset(overlap["control"]["quantiles"])
    assert "treated_overlap_below_20" in overlap["failure_reasons"]
    assert "control_overlap_below_20" in overlap["failure_reasons"]



def test_att_overlap_gate_uses_treated_retention_and_still_checks_balance():
    rng = np.random.default_rng(2026)
    treated_count, low_controls, comparable_controls = 24, 250, 163
    n = treated_count + low_controls + comparable_controls

    def draw(mean, sd, count):
        return rng.normal(mean, sd, count)

    panel = _panel(n, seed=2026)
    panel["treatment"] = np.r_[
        np.ones(treated_count, dtype=int),
        np.zeros(low_controls + comparable_controls, dtype=int),
    ]
    panel["baseline_bb_rating"] = np.r_[
        draw(64, 5, treated_count), draw(45, 5, low_controls), draw(64, 5, comparable_controls)
    ]
    panel["minutes_pre"] = np.r_[
        draw(29, 4, treated_count), draw(14, 4, low_controls), draw(29, 4, comparable_controls)
    ]
    panel["usage_pre"] = np.r_[
        draw(.23, .04, treated_count), draw(.12, .03, low_controls), draw(.23, .04, comparable_controls)
    ]
    panel["age_pre"] = draw(27, 4, n)
    panel["team_strength_pre"] = np.r_[
        draw(.5, .7, treated_count), draw(-.7, .7, low_controls), draw(.5, .7, comparable_controls)
    ]
    panel["transition_season"] = np.r_[
        rng.integers(2018, 2026, treated_count),
        rng.integers(2018, 2026, low_controls),
        rng.integers(2018, 2026, comparable_controls),
    ]
    panel["role_pre"] = np.r_[
        rng.choice(["G", "F", "C"], treated_count),
        rng.choice(["G", "F", "C"], low_controls),
        rng.choice(["G", "F", "C"], comparable_controls),
    ]

    result = estimate_team_switch_att(panel, model_spec=_candidate_spec())
    diagnostics = result["diagnostics"]

    assert diagnostics["propensity_overlap_share"] < 0.80
    assert diagnostics["treated_overlap_share"] >= 0.80
    assert diagnostics["control_effective_sample_size"] >= 20
    # A low all-row retention percentage must not itself reject ATT, but weighted
    # balance remains decisive for whether a numeric estimate is available.
    assert result["reason"] == "covariate_balance_failed"
    assert diagnostics["max_abs_smd_after"] > 0.25
    assert diagnostics["max_abs_smd_covariate"] in diagnostics["standardized_mean_difference_after"]
    assert diagnostics["standardized_mean_difference_before"]
    assert diagnostics["standardized_mean_difference_common_support_unweighted"]
    assert diagnostics["standardized_mean_difference_after"]
    assert diagnostics["max_abs_smd_after"] == diagnostics["standardized_mean_difference_after"][
        diagnostics["max_abs_smd_covariate"]
    ]


def test_att_overlap_gate_rejects_low_effective_control_sample_size(monkeypatch):
    class FakePropensityModel:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, treatment):
            return self

        def predict_proba(self, x):
            scores = np.r_[np.full(40, 0.5), np.full(39, 0.05), 0.95]
            return np.column_stack([1.0 - scores, scores])

    panel = _panel(80, seed=81)
    panel["treatment"] = np.r_[np.ones(40, dtype=int), np.zeros(40, dtype=int)]
    monkeypatch.setattr(causal_attribution, "LogisticRegression", FakePropensityModel)

    result = estimate_team_switch_att(panel, model_spec=_candidate_spec())

    assert result["available"] is False
    assert result["reason"] == "control_effective_sample_size_below_20"
    assert result["diagnostics"]["propensity_overlap_share"] == 1.0
    assert result["diagnostics"]["treated_overlap_share"] == 1.0
    assert result["diagnostics"]["control_effective_sample_size"] < 20


def test_pooled_teammate_exposure_deduplicates_focal_players(monkeypatch):
    from basketball_ai.causal_model.protocol import default_model_spec

    captured = {}

    def fake_impl(panel, **kwargs):
        captured["panel"] = panel.copy()
        captured["kwargs"] = kwargs
        return {
            "available": True,
            "effect_bb_rating_points": 1.25,
            "confidence_interval_95": [0.2, 2.3],
            "diagnostics": {"rows": len(panel), "treated": int(panel["treatment"].sum()),
                            "control": int((1 - panel["treatment"]).sum())},
        }

    monkeypatch.setattr(causal_attribution, "_estimate_team_switch_att_impl", fake_impl)
    rows = []
    for focal_index in range(40):
        for teammate_index in range(2):
            rows.append({
                "global_id": f"focal-{focal_index}",
                "teammate_global_id": f"teammate-{teammate_index}",
                "league_key": "ITA1",
                "competition": "RS",
                "treatment": int(focal_index < 20 and teammate_index == 0),
                "outcome": 50.0 + focal_index / 10,
                "baseline_bb_rating": 50.0,
                "minutes_pre": 25.0,
                "usage_pre": 0.20,
                "age_pre": 27.0,
                "team_strength_pre": 0.5,
                "transition_season": 2024,
                "role_pre": "forward",
                "team_pre_id": focal_index % 20,
                "team_post_id": focal_index % 20,
                "focal_team_changed": False,
                "pretrend_delta_bb_rating": 0.0,
                "pretrend_placebo_delta_bb_rating": 0.0,
            })

    legacy_spec = default_model_spec()
    legacy_spec["teammate_exposure"]["treated_min_new_teammates"] = 1
    legacy_spec["teammate_exposure"]["control_max_new_teammates"] = 0
    result = causal_attribution.estimate_teammate_exposure_att(
        pd.DataFrame(rows),
        teammate_global_id=None,
        require_pretrend_validation=True,
        model_spec=legacy_spec,
    )

    assert result["available"] is True
    assert result["exposure_unit"] == "focal_player_transition_with_any_new_teammate"
    assert len(captured["panel"]) == 40
    assert captured["panel"]["global_id"].nunique() == 40
    assert int(captured["panel"]["treatment"].sum()) == 20
    assert result["diagnostics"]["rows_before_player_aggregation"] == 80
    assert result["diagnostics"]["unique_focal_player_rows"] == 40


def test_teammate_exit_att_isolates_departures_and_excludes_mixed_or_team_switch_rows(monkeypatch):
    captured = {}

    def fake_team_switch_att(panel, **kwargs):
        captured["panel"] = panel.copy()
        captured["kwargs"] = kwargs
        return {
            "available": True,
            "effect_bb_rating_points": -2.5,
            "confidence_interval_95": [-3.5, -1.5],
            "diagnostics": {"rows": len(panel), "treated": int(panel["treatment"].sum()),
                            "control": int((1 - panel["treatment"]).sum())},
        }

    monkeypatch.setattr(causal_attribution, "estimate_team_switch_att", fake_team_switch_att)
    panel = pd.DataFrame({
        "global_id": ["p1", "p2", "p3", "p4", "p5", "p6", "p7"],
        "roster_departed_teammates": [1, 2, 0, 0, 1, 2, 1],
        "roster_new_teammates": [0, 0, 0, 0, 1, 1, 0],
        "focal_team_changed": [False, False, False, False, False, False, True],
        "outcome": [45, 48, 52, 55, 43, 46, 40],
        "baseline_bb_rating": [50, 50, 50, 50, 50, 50, 50],
        "minutes_pre": [25] * 7,
        "usage_pre": [.2] * 7,
        "age_pre": [27] * 7,
        "team_strength_pre": [0.5] * 7,
        "pretrend_delta_bb_rating": [0.0] * 7,
        "pretrend_placebo_delta_bb_rating": [0.0] * 7,
        "transition_season": [2024] * 7,
        "role_pre": ["forward"] * 7,
        "team_pre_id": [10, 11, 12, 13, 14, 15, 16],
        "team_post_id": [10, 11, 12, 13, 14, 15, 17],
    })

    legacy_spec = {"teammate_exit_exposure": {
        "treated_min_departures": 1, "control_max_departures": 0,
        "maximum_concurrent_arrivals": 0,
    }}
    result = estimate_teammate_exit_att(
        panel, focus_global_id="p1", propensity_c=0.25, model_spec=legacy_spec
    )

    assert result["available"] is True
    assert result["estimand"] == "average_treatment_effect_on_treated_focal_player_teammate_exit_exposures"
    assert captured["kwargs"]["treatment_label"] == "teammate_exit_exposure"
    assert captured["kwargs"]["focus_global_id"] == "p1"
    assert captured["kwargs"]["propensity_c"] == 0.25
    assert set(captured["panel"]["global_id"]) == {"p1", "p2", "p3", "p4"}
    assert captured["panel"].set_index("global_id")["treatment"].to_dict() == {
        "p1": 1, "p2": 1, "p3": 0, "p4": 0,
    }
    assert result["excluded_mixed_transitions"] == 2


def test_pooled_teammate_exposure_requires_v1_3_or_newer_promoted_protocol(monkeypatch):
    from basketball_ai.causal_model import protocol

    spec = protocol.default_model_spec()
    spec["feature_version"] = protocol.PREVIOUS_FEATURE_VERSION
    teammate = spec["teammate_exposure"]
    teammate["feature_version"] = protocol.PREVIOUS_FEATURE_VERSION
    teammate["estimand"] = "average_treatment_effect_on_treated_new_teammate_exposures"
    teammate["treatment"] = "new_teammate_joins_focal_team_while_focal_team_stays_constant"
    monkeypatch.setattr(protocol, "load_active_model", lambda: {
        "model_version": "1.2.0",
        "release_status": "promoted",
        "spec": spec,
    })

    panel = pd.DataFrame({
        "global_id": ["p1", "p2"],
        "teammate_global_id": ["t1", "t1"],
        "league_key": ["ITA1", "ITA1"],
        "competition": ["RS", "RS"],
        "treatment": [1, 0],
        "outcome": [48.0, 52.0],
        "baseline_bb_rating": [50.0, 50.0],
        "pretrend_delta_bb_rating": [0.0, 0.0],
        "pretrend_placebo_delta_bb_rating": [0.0, 0.0],
        "minutes_pre": [25.0, 25.0],
        "usage_pre": [0.2, 0.2],
        "age_pre": [27.0, 27.0],
        "team_strength_pre": [0.5, 0.5],
        "transition_season": [2024, 2024],
        "role_pre": ["forward", "forward"],
        "team_pre_id": [10, 20],
        "team_post_id": [10, 20],
        "focal_team_changed": [False, False],
    })

    result = estimate_teammate_exposure_att(panel, teammate_global_id=None)

    assert result["available"] is False
    assert result["reason"] == "pooled_teammate_exposure_requires_promoted_v1_3_or_newer_protocol"


def test_pooled_teammate_exposure_preserves_pooled_estimand_under_v1_3_release(monkeypatch):
    from basketball_ai.causal_model import protocol

    spec = protocol.default_model_spec()
    spec["feature_version"] = protocol.PREVIOUS_POOLED_FEATURE_VERSION
    spec["teammate_exposure"]["feature_version"] = protocol.PREVIOUS_POOLED_FEATURE_VERSION
    monkeypatch.setattr(protocol, "load_active_model", lambda: {
        "model_version": "1.3.0",
        "release_status": "promoted",
        "spec": spec,
    })
    calls = {}

    def fake_impl(panel, **kwargs):
        calls.update(kwargs)
        return {
            "available": True,
            "effect_bb_rating_points": -1.5,
            "confidence_interval_95": [-2.0, -1.0],
            "diagnostics": {"rows": len(panel), "treated": 1, "control": 1},
        }

    monkeypatch.setattr(causal_attribution, "_estimate_team_switch_att_impl", fake_impl)
    panel = pd.DataFrame({
        "global_id": ["p1", "p2"],
        "teammate_global_id": ["t1", "t1"],
        "league_key": ["ITA1", "ITA1"],
        "competition": ["RS", "RS"],
        "treatment": [1, 0],
        "outcome": [48.0, 52.0],
        "baseline_bb_rating": [50.0, 50.0],
        "pretrend_delta_bb_rating": [0.0, 0.0],
        "pretrend_placebo_delta_bb_rating": [0.0, 0.0],
        "minutes_pre": [25.0, 25.0],
        "usage_pre": [0.2, 0.2],
        "age_pre": [27.0, 27.0],
        "team_strength_pre": [0.5, 0.5],
        "transition_season": [2024, 2024],
        "role_pre": ["forward", "forward"],
        "team_pre_id": [10, 20],
        "team_post_id": [10, 20],
        "focal_team_changed": [False, False],
    })

    result = estimate_teammate_exposure_att(panel, teammate_global_id=None)

    assert result["available"] is True
    assert result["estimand"] == "average_treatment_effect_on_treated_focal_player_roster_exposures"
    assert result["causal_model"]["feature_version"] == protocol.PREVIOUS_POOLED_FEATURE_VERSION
    assert calls["treatment_label"] == "teammate_exposure"


def test_pooled_teammate_exposure_compares_material_arrivals_with_low_churn(monkeypatch):
    from basketball_ai.causal_model.protocol import default_model_spec

    captured = {}

    def fake_impl(panel, **kwargs):
        captured["panel"] = panel.copy()
        return {
            "available": True,
            "effect_bb_rating_points": 0.5,
            "confidence_interval_95": [0.0, 1.0],
            "diagnostics": {"rows": len(panel)},
        }

    monkeypatch.setattr(causal_attribution, "_estimate_team_switch_att_impl", fake_impl)
    arrivals_by_focal = [0] * 5 + [1] * 5 + [2] * 5 + [4] * 5
    rows = []
    for focal_index, arrivals in enumerate(arrivals_by_focal):
        for teammate_index in range(max(arrivals, 1)):
            rows.append({
                "global_id": f"focal-{focal_index}",
                "teammate_global_id": f"teammate-{focal_index}-{teammate_index}",
                "league_key": "ITA1", "competition": "RS",
                "treatment": int(teammate_index < arrivals),
                "outcome": 50.0, "baseline_bb_rating": 50.0,
                "minutes_pre": 25.0, "usage_pre": 0.2, "age_pre": 27.0,
                "team_strength_pre": 0.5, "transition_season": 2024,
                "role_pre": "forward", "team_pre_id": focal_index,
                "team_post_id": focal_index, "focal_team_changed": False,
                "pretrend_delta_bb_rating": 0.0,
                "pretrend_placebo_delta_bb_rating": 0.0,
            })

    result = causal_attribution.estimate_teammate_exposure_att(
        pd.DataFrame(rows), teammate_global_id=None, model_spec=default_model_spec(),
    )

    panel = captured["panel"].set_index("global_id")
    # Default thresholds: >=2 new teammates is treated, <=1 is control.
    assert int(panel["treatment"].sum()) == 10
    assert int((panel["treatment"] == 0).sum()) == 10
    assert panel.loc["focal-7", "treatment"] == 0   # one arrival is low churn
    assert panel.loc["focal-12", "treatment"] == 1  # two arrivals are material
    assert result["diagnostics"]["roster_change_thresholds"] == {"treated_min": 2, "control_max": 1}


def test_teammate_exit_low_churn_thresholds_keep_swaps_as_controls_and_drop_heavy_churn(monkeypatch):
    from basketball_ai.causal_model.protocol import default_model_spec

    captured = {}

    def fake_team_switch_att(panel, **kwargs):
        captured["panel"] = panel.copy()
        return {"available": True, "effect_bb_rating_points": -1.0,
                "confidence_interval_95": [-2.0, 0.0], "diagnostics": {"rows": len(panel)}}

    monkeypatch.setattr(causal_attribution, "estimate_team_switch_att", fake_team_switch_att)
    ids = ["none", "one_out", "one_swap", "two_out", "three_out_one_in", "two_out_two_in", "moved"]
    panel = pd.DataFrame({
        "global_id": ids,
        "roster_departed_teammates": [0, 1, 1, 2, 3, 2, 3],
        "roster_new_teammates": [0, 0, 1, 0, 1, 2, 0],
        "focal_team_changed": [False] * 6 + [True],
        "outcome": [50] * 7, "baseline_bb_rating": [50] * 7,
    })

    result = estimate_teammate_exit_att(panel, model_spec=default_model_spec())

    treatment = captured["panel"].set_index("global_id")["treatment"].to_dict()
    assert treatment == {
        "none": 0, "one_out": 0, "one_swap": 0, "two_out": 1, "three_out_one_in": 1,
    }
    assert result["excluded_mixed_transitions"] == 1  # two out, two in


def _repeated_player_panel(players=120, transitions=(2023, 2024), seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for player in range(players):
        for season in transitions:
            treated = int(rng.random() < 0.4)
            baseline = float(rng.normal(55, 8))
            rows.append({
                "global_id": f"p{player}", "transition_season": season,
                "treatment": treated,
                "baseline_bb_rating": baseline,
                "outcome": baseline + float(rng.normal(0, 3)),
                "minutes_pre": float(rng.normal(22, 5)), "usage_pre": float(rng.normal(0.2, 0.03)),
                "age_pre": float(rng.normal(26, 3)), "team_strength_pre": float(rng.normal(0, 1)),
                "role_pre": "forward", "team_pre_id": f"T{(player + season) % 24}",
                "team_post_id": f"T{(player + season + treated) % 24}",
                "pretrend_delta_bb_rating": float(rng.normal(0, 1)),
                "pretrend_placebo_delta_bb_rating": float(rng.normal(0, 1)),
            })
    return pd.DataFrame(rows)


def test_estimator_keeps_one_row_per_player_and_transition_and_clusters_players():
    panel = _repeated_player_panel()
    result = causal_attribution._estimate_team_switch_att_impl(
        panel, require_pretrend_validation=False
    )
    assert result["diagnostics"]["rows"] >= 200  # both transitions kept, not 120
    if result.get("available"):
        assert "player_cluster" in result["uncertainty_method"] or "player_cluster" in str(result)


def test_player_cluster_se_is_conservative_for_repeated_players():
    n = 40
    t = np.array([1, 0] * (n // 2))
    outcome = np.where(t == 1, 2.0, 0.0) + np.tile([1.0, -1.0], n // 2)
    model = np.zeros(n)
    propensity = np.full(n, 0.5)
    # Perfectly correlated duplicate rows per player
    players = np.repeat(np.arange(n // 2), 2)
    base = (1.0, "team", 10)
    adjusted = causal_attribution._with_player_cluster_se(
        base, outcome, model, t, propensity, 2.0, players
    )
    assert adjusted[0] >= base[0]
    assert "player_cluster" in adjusted[1]
    unique = causal_attribution._with_player_cluster_se(
        base, outcome, model, t, propensity, 2.0, np.arange(n)
    )
    assert unique == base
