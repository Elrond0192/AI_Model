"""Versioned causal-attribution protocol and active-release discovery.

The "model" is the versioned estimation protocol, not a universal coefficient
vector: propensity and outcome nuisance models are fit within each comparable
league/competition/transition cohort. This avoids transporting coefficients
blindly between different basketball contexts.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from basketball_ai.causal_model.architecture import default_architecture, validate_architecture_contract

MODEL_SLUG = "causal_attribution"
MODEL_ARTIFACT_NAME = "BBallstatCausalAttributionModel"
MODEL_VERSION = "1.5.0"
FEATURE_VERSION = "causal-five-component-attribution-v4"
LEGACY_FEATURE_VERSION = "causal-team-switch-pre-treatment-v1"
PREVIOUS_FEATURE_VERSION = "causal-team-switch-pre-treatment-v2"
PREVIOUS_POOLED_FEATURE_VERSION = "causal-team-switch-and-pooled-roster-exposure-v3"
LEGACY_FEATURES = [
    "baseline_bb_rating",
    "pretrend_delta_bb_rating",
    "minutes_pre",
    "usage_pre",
    "age_pre",
    "team_strength_pre",
    "team_strength_pre_missing",
    "role_pre",
    "transition_season",
]

DEFAULT_SPEC: dict[str, Any] = {
    "estimand": "average_treatment_effect_on_treated_team_switchers",
    "estimator": "doubly_robust_AIPW_ATT",
    "feature_version": FEATURE_VERSION,
    "target": "change_in_next_observed_season_canonical_bb_rating_points",
    "target_scale": [1, 100],
    "features": [
        "baseline_bb_rating",
        "pretrend_delta_bb_rating",
        "minutes_pre",
        "minutes_pre_missing",
        "usage_pre",
        "usage_pre_missing",
        "age_pre",
        "age_pre_missing",
        "team_strength_pre",
        "team_strength_pre_missing",
        "role_pre",
        "transition_season",
    ],
    "hyperparameters": {
        "propensity_model": "LogisticRegression",
        "propensity_c": 0.5,
        "propensity_solver": "lbfgs",
        "propensity_max_iter": 2000,
        "outcome_model": "LinearRegression",
    },
    "gates": {
        "minimum_total_rows": 60,
        "minimum_per_arm": 20,
        "propensity_overlap_lower": 0.05,
        "propensity_overlap_upper": 0.95,
        "minimum_treated_overlap_share": 0.80,
        "minimum_control_effective_sample_size": 20.0,
        "maximum_weighted_smd": 0.25,
        "minimum_team_clusters": 6,
        "asymptotic_team_clusters": 10,
        "few_cluster_inference": "webb_wild_cluster_score_bootstrap_t_with_t_quantile_floor_below_asymptotic_clusters",
        "minimum_pretrend_per_arm": 20,
        "minimum_pretrend_control_ess": 20.0,
        "maximum_pretrend_weighted_smd": 0.10,
        "pretrend_equivalence_margin_bb_rating_points": 2.0,
    },
    "validation_policy": {
        "minimum_temporal_folds": 5,
        "minimum_distinct_transition_seasons": 3,
        "minimum_distinct_context_season_cohorts": 8,
        "minimum_distinct_context_teammate_cohorts": 8,
        "minimum_distinct_context_roster_exit_cohorts": 8,
        "minimum_distinct_context_team_decline_cohorts": 8,
        "minimum_passed_folds": 3,
        "maximum_propensity_specification_effect_spread_bb_rating_points": 3.0,
        "propensity_sensitivity_c_values": [0.25, 0.5, 1.0],
    },
    "team_context_decline": {
        "estimand": "average_treatment_effect_on_treated_same_team_context_decliners",
        "treatment": "same_team_context_score_decline_from_t_minus_2_to_t_minus_1_at_least_0.10_with_focal_team_identity_unchanged_across_both_seasons",
        "feature_version": FEATURE_VERSION,
        "estimator": "doubly_robust_AIPW_ATT",
        "exposure_unit": "unique_focal_player_transition_same_team_context_decline",
        "target": "cumulative_canonical_bb_rating_change_from_t_minus_2_to_t",
        "target_scale": [1, 100],
        "features": [
            "baseline_bb_rating", "minutes_pre", "minutes_pre_missing",
            "usage_pre", "usage_pre_missing", "age_pre", "age_pre_missing",
            "team_strength_pre", "team_strength_pre_missing",
            "role_pre", "transition_season",
        ],
    },
    "teammate_exposure": {
        "estimand": "average_treatment_effect_on_treated_focal_player_roster_exposures",
        "treatment": "material_new_teammate_arrivals_vs_low_churn_while_focal_player_stays",
        "treated_min_new_teammates": 2,
        "control_max_new_teammates": 1,
        "feature_version": FEATURE_VERSION,
        "estimator": "doubly_robust_AIPW_ATT",
        "exposure_unit": "unique_focal_player_transition_any_new_teammate",
        "target": "change_in_next_observed_season_canonical_bb_rating_points",
        "target_scale": [1, 100],
        "features": [
            "baseline_bb_rating", "pretrend_delta_bb_rating",
            "minutes_pre", "minutes_pre_missing", "usage_pre", "usage_pre_missing",
            "age_pre", "age_pre_missing", "team_strength_pre",
            "team_strength_pre_missing", "role_pre", "transition_season",
        ],
    },
    "architecture": default_architecture(),
    "teammate_exit_exposure": {
        "estimand": "average_treatment_effect_on_treated_focal_player_teammate_exit_exposures",
        "treatment": "material_teammate_exits_with_limited_concurrent_arrivals_vs_low_churn_while_focal_player_stays",
        "treated_min_departures": 2,
        "control_max_departures": 1,
        "maximum_concurrent_arrivals": 1,
        "feature_version": FEATURE_VERSION,
        "estimator": "doubly_robust_AIPW_ATT",
        "exposure_unit": "unique_focal_player_transition_any_teammate_exit_without_concurrent_arrival",
        "target": "change_in_canonical_bb_rating_from_pre_exit_baseline_t_minus_2_to_outcome_t",
        "target_scale": [1, 100],
        "features": [
            "baseline_bb_rating", "pretrend_delta_bb_rating",
            "minutes_pre", "minutes_pre_missing", "usage_pre", "usage_pre_missing",
            "age_pre", "age_pre_missing", "team_strength_pre",
            "team_strength_pre_missing", "role_pre", "roster_quality_pre",
            "roster_complementarity_pre", "transition_season",
        ],
    },
    "lineup_complementarity": {
        "estimand": "additive_adjusted_focal_teammate_lineup_interaction",
        "feature_version": "lineup-pair-interaction-v1",
        "estimator": "possession_weighted_ridge_with_team_game_effects_and_player_membership_indicators_when_available",
        "outcome": "team_lineup_net_rating_points_per_100_possessions",
        "features": [
            "team_season_context", "opponent_if_available", "player_membership_indicators",
            "focal_teammate_pair_interaction",
        ],
        "hyperparameters": {
            "ridge_alpha": 1.0,
            "sample_weight": "possessions_over_median_clipped_0.25_to_4.0",
        },
        "gates": {
            "minimum_total_lineups": 20,
            "minimum_lineup_rows_per_cell": 3,
            "minimum_possessions_per_cell": 100.0,
            "lineup_player_count": 5,
            "minimum_distinct_games": 10,
            "minimum_games_per_cell": 3,
            "cluster_bootstrap_replicates": 100,
            "minimum_successful_bootstrap_share": 0.8,
        },
        "identification_policy": {
            "causal_claim_allowed": False,
            "confidence_interval_policy": "game_cluster_bootstrap_if_game_level_support_passes_else_none",
            "reason": "lineup_selection_is_observational_and_unmeasured_confounding_remains",
        },
    },
}


def default_model_spec() -> dict[str, Any]:
    """Return an isolated copy so callers cannot mutate the global protocol."""
    return copy.deepcopy(DEFAULT_SPEC)


def resolve_model_root(root: str | Path | None = None) -> Path:
    if root is not None:
        return Path(root)
    explicit = os.getenv("CAUSAL_ATTRIBUTION_MODEL_DIR", "").strip()
    if explicit:
        path = Path(explicit)
        return path.parent if path.name == "metadata.json" else path
    configured = Path(os.getenv("MODEL_DIR", "models_saved"))
    candidates = [configured, configured.parent]
    for candidate in candidates:
        if (candidate / MODEL_SLUG / "metadata.json").is_file():
            return candidate
    # API runs with MODEL_DIR=/.../models_saved/production while the auxiliary
    # registries live one level above; admin runs with MODEL_DIR=/.../models_saved.
    return configured.parent if configured.name == "production" else configured


def load_active_model(root: str | Path | None = None) -> dict[str, Any]:
    """Load the promoted protocol, or safe built-in defaults before first promotion."""
    model_root = resolve_model_root(root)
    path = model_root / MODEL_SLUG / "metadata.json"
    if not path.is_file():
        return {
            "model": MODEL_ARTIFACT_NAME,
            "model_version": "builtin-" + MODEL_VERSION,
            "release_status": "builtin_default",
            "spec": default_model_spec(),
        }
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Promoted causal-attribution artifact is unreadable: {exc}") from exc
    status = validate_model_artifact(artifact)
    if not status.get("valid"):
        raise RuntimeError("Promoted causal-attribution artifact failed validation: " + str(status.get("reason")))
    return {
        "model": MODEL_ARTIFACT_NAME,
        "model_version": str(artifact["model_version"]),
        "release_status": "promoted",
        "spec": artifact["spec"],
    }


def validate_model_artifact(artifact: Any) -> dict[str, Any]:
    """Validate causal protocol metadata separately from causal identification."""
    if not isinstance(artifact, dict):
        return {"valid": False, "reason": "metadata.json must contain a JSON object"}
    if artifact.get("model") != MODEL_ARTIFACT_NAME:
        return {"valid": False, "reason": "Causal Attribution model identifier is missing or invalid"}
    if not artifact.get("model_version"):
        return {"valid": False, "reason": "Causal Attribution model version is missing"}
    spec = artifact.get("spec")
    if not isinstance(spec, dict):
        return {"valid": False, "reason": "Versioned causal protocol spec is missing"}
    if spec.get("estimator") != DEFAULT_SPEC["estimator"]:
        return {"valid": False, "reason": "Unsupported causal estimator"}
    feature_version = spec.get("feature_version")
    if feature_version == FEATURE_VERSION:
        expected_features = DEFAULT_SPEC["features"]
        expected_teammate_features = DEFAULT_SPEC["teammate_exposure"]["features"]
    elif feature_version in {PREVIOUS_FEATURE_VERSION, PREVIOUS_POOLED_FEATURE_VERSION}:
        expected_features = DEFAULT_SPEC["features"]
        expected_teammate_features = DEFAULT_SPEC["teammate_exposure"]["features"]
    elif feature_version == LEGACY_FEATURE_VERSION:
        expected_features = LEGACY_FEATURES
        expected_teammate_features = LEGACY_FEATURES
    else:
        return {"valid": False, "reason": "Causal feature contract version is incompatible"}
    if artifact.get("feature_version") not in (None, feature_version):
        return {"valid": False, "reason": "Artifact and specification feature versions disagree"}
    if spec.get("target_scale") != [1, 100]:
        return {"valid": False, "reason": "Causal outcome must use canonical BB-Rating scale 1–100"}
    if spec.get("estimand") != DEFAULT_SPEC["estimand"]:
        return {"valid": False, "reason": "Unsupported causal estimand"}
    if spec.get("target") != DEFAULT_SPEC["target"]:
        return {"valid": False, "reason": "Causal outcome definition is incompatible"}
    if spec.get("features") != expected_features:
        return {"valid": False, "reason": "Causal pre-treatment feature contract is incompatible"}
    if feature_version == FEATURE_VERSION:
        context_spec = spec.get("team_context_decline")
        if not isinstance(context_spec, dict):
            return {"valid": False, "reason": "Versioned same-team context-decline estimand is missing"}
        for key, expected in DEFAULT_SPEC["team_context_decline"].items():
            if key not in context_spec or context_spec[key] != expected:
                return {"valid": False, "reason": f"Invalid team-context decline protocol field: {key}"}
    teammate_spec = spec.get("teammate_exposure")
    if not isinstance(teammate_spec, dict):
        return {"valid": False, "reason": "Versioned teammate-exposure estimand is missing"}
    for key, expected in DEFAULT_SPEC["teammate_exposure"].items():
        if key == "feature_version":
            expected = feature_version
        elif key == "features":
            expected = expected_teammate_features
        elif feature_version in {LEGACY_FEATURE_VERSION, PREVIOUS_FEATURE_VERSION} and key == "estimand":
            expected = "average_treatment_effect_on_treated_new_teammate_exposures"
        elif feature_version in {LEGACY_FEATURE_VERSION, PREVIOUS_FEATURE_VERSION} and key == "treatment":
            expected = "new_teammate_joins_focal_team_while_focal_team_stays_constant"
        elif feature_version in {LEGACY_FEATURE_VERSION, PREVIOUS_FEATURE_VERSION} and key == "exposure_unit":
            continue
        if key not in teammate_spec or teammate_spec[key] != expected:
            return {"valid": False, "reason": f"Invalid teammate-exposure protocol field: {key}"}
    if feature_version == FEATURE_VERSION:
        architecture_status = validate_architecture_contract(spec.get("architecture"))
        if not architecture_status.get("valid"):
            return {"valid": False, "reason": str(architecture_status.get("reason"))}
    if feature_version == FEATURE_VERSION:
        exit_spec = spec.get("teammate_exit_exposure")
        if not isinstance(exit_spec, dict):
            return {"valid": False, "reason": "Versioned teammate-exit estimand is missing"}
        for key, expected in DEFAULT_SPEC["teammate_exit_exposure"].items():
            if key not in exit_spec or exit_spec[key] != expected:
                return {"valid": False, "reason": f"Invalid teammate-exit protocol field: {key}"}
    complementarity_spec = spec.get("lineup_complementarity")
    if not isinstance(complementarity_spec, dict):
        return {"valid": False, "reason": "Versioned lineup-complementarity estimator is missing"}
    for key, expected in DEFAULT_SPEC["lineup_complementarity"].items():
        if key not in complementarity_spec or complementarity_spec[key] != expected:
            return {"valid": False, "reason": f"Invalid lineup-complementarity protocol field: {key}"}
    gates = spec.get("gates")
    hyper = spec.get("hyperparameters")
    policy = spec.get("validation_policy")
    if not isinstance(gates, dict) or not isinstance(hyper, dict) or not isinstance(policy, dict):
        return {"valid": False, "reason": "Causal gates, hyperparameters or validation policy are missing"}
    for key, expected in DEFAULT_SPEC["gates"].items():
        if key not in gates or gates[key] != expected:
            return {"valid": False, "reason": f"Invalid or unsupported causal gate: {key}"}
    for key, expected in DEFAULT_SPEC["hyperparameters"].items():
        if key not in hyper or hyper[key] != expected:
            return {"valid": False, "reason": f"Invalid or unsupported causal hyperparameter: {key}"}
    for key, expected in DEFAULT_SPEC["validation_policy"].items():
        # These gates were added in protocol v1.4; promoted v1.1-v1.3
        # artifacts retain their original, complete validation contracts.
        if feature_version != FEATURE_VERSION and key in {
            "minimum_distinct_context_roster_exit_cohorts",
            "minimum_distinct_context_team_decline_cohorts",
        }:
            continue
        if key not in policy or policy[key] != expected:
            return {"valid": False, "reason": f"Invalid or unsupported validation policy: {key}"}
    validation = artifact.get("validation")
    if not isinstance(validation, dict):
        return {"valid": False, "reason": "Temporal validation report is missing"}
    if not artifact.get("promotion_gate_passed"):
        failures = validation.get("gate_failures") or []
        detail = "; ".join(str(item) for item in failures[:3])
        return {
            "valid": False,
            "reason": "Causal protocol promotion gates failed" + (f": {detail}" if detail else ""),
        }
    required = DEFAULT_SPEC["validation_policy"]
    if int(validation.get("temporal_folds") or 0) < required["minimum_temporal_folds"]:
        return {"valid": False, "reason": "Insufficient temporal validation folds"}
    if int(validation.get("distinct_transition_seasons") or 0) < required["minimum_distinct_transition_seasons"]:
        return {"valid": False, "reason": "Insufficient distinct transition seasons"}
    if int(validation.get("validated_context_season_cohorts") or 0) < required["minimum_distinct_context_season_cohorts"]:
        return {"valid": False, "reason": "Insufficient validated context-season cohorts"}
    if int(validation.get("passed_folds") or 0) < required["minimum_passed_folds"]:
        return {"valid": False, "reason": "Insufficient passing temporal folds"}
    if validation.get("propensity_specification_sensitivity_passed") is not True:
        return {"valid": False, "reason": "Team-switch propensity specification sensitivity gate failed"}
    if feature_version == FEATURE_VERSION:
        context_validation = validation.get("team_context_decline")
        if not isinstance(context_validation, dict):
            return {"valid": False, "reason": "Team-context decline temporal validation report is missing"}
        if int(context_validation.get("temporal_folds") or 0) < required["minimum_temporal_folds"]:
            return {"valid": False, "reason": "Insufficient team-context decline temporal folds"}
        if int(context_validation.get("distinct_transition_seasons") or 0) < required["minimum_distinct_transition_seasons"]:
            return {"valid": False, "reason": "Insufficient team-context decline transition seasons"}
        if int(context_validation.get("validated_context_decline_cohorts") or 0) < required["minimum_distinct_context_team_decline_cohorts"]:
            return {"valid": False, "reason": "Insufficient validated team-context decline cohorts"}
        if int(context_validation.get("passed_folds") or 0) < required["minimum_passed_folds"]:
            return {"valid": False, "reason": "Insufficient team-context decline passing temporal folds"}
        if context_validation.get("propensity_specification_sensitivity_passed") is not True:
            return {"valid": False, "reason": "Team-context decline propensity specification sensitivity gate failed"}
    teammate_validation = validation.get("teammate_exposure")
    if not isinstance(teammate_validation, dict):
        return {"valid": False, "reason": "Teammate-exposure temporal validation report is missing"}
    if int(teammate_validation.get("temporal_folds") or 0) < required["minimum_temporal_folds"]:
        return {"valid": False, "reason": "Insufficient teammate-exposure temporal folds"}
    if int(teammate_validation.get("distinct_transition_seasons") or 0) < required["minimum_distinct_transition_seasons"]:
        return {"valid": False, "reason": "Insufficient teammate-exposure transition seasons"}
    if int(teammate_validation.get("validated_context_teammate_cohorts") or 0) < required["minimum_distinct_context_teammate_cohorts"]:
        return {"valid": False, "reason": "Insufficient validated context-teammate cohorts"}
    if int(teammate_validation.get("passed_folds") or 0) < required["minimum_passed_folds"]:
        return {"valid": False, "reason": "Insufficient teammate-exposure passing transition seasons"}
    if teammate_validation.get("propensity_specification_sensitivity_passed") is not True:
        return {"valid": False, "reason": "Teammate-exposure propensity specification sensitivity gate failed"}
    if feature_version == FEATURE_VERSION:
        exit_validation = validation.get("teammate_exit_exposure")
        if not isinstance(exit_validation, dict):
            return {"valid": False, "reason": "Teammate-exit temporal validation report is missing"}
        if int(exit_validation.get("temporal_folds") or 0) < required["minimum_temporal_folds"]:
            return {"valid": False, "reason": "Insufficient teammate-exit temporal folds"}
        if int(exit_validation.get("distinct_transition_seasons") or 0) < required["minimum_distinct_transition_seasons"]:
            return {"valid": False, "reason": "Insufficient teammate-exit transition seasons"}
        if int(exit_validation.get("validated_context_exit_cohorts") or 0) < required["minimum_distinct_context_roster_exit_cohorts"]:
            return {"valid": False, "reason": "Insufficient validated teammate-exit context cohorts"}
        if int(exit_validation.get("passed_folds") or 0) < required["minimum_passed_folds"]:
            return {"valid": False, "reason": "Insufficient teammate-exit passing temporal folds"}
        if exit_validation.get("propensity_specification_sensitivity_passed") is not True:
            return {"valid": False, "reason": "Teammate-exit propensity specification sensitivity gate failed"}
    return {
        "valid": True,
        "model": MODEL_SLUG,
        "version": str(artifact["model_version"]),
        "feature_version": str(spec.get("feature_version")),
        "promotion_gate_passed": True,
        "validation": validation,
    }
