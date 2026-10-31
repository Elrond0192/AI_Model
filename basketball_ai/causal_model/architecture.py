"""Frozen reporting contract for the Causal Attribution Model.

The architecture separates observed player trajectory, contextual estimands,
lineup interaction evidence and inseparable transition-package effects. It
never adds overlapping estimates into a fabricated player-level decomposition.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

ARCHITECTURE_VERSION = "1.2.0"

COMPONENTS: dict[str, dict[str, Any]] = {
    "individual_trajectory": {
        "role": "reference",
        "estimand": "observed_within_player_change_in_canonical_bb_rating",
        "outcome": "canonical_bb_rating_points_1_100",
        "causal_claim": False,
        "interpretation": "Observed trajectory; not a causal residual or an identified individual treatment effect.",
    },
    "team_context": {
        "role": "causal_cohort_estimand",
        "estimand": "average_treatment_effect_on_treated_same_team_context_decliners",
        "treatment": "material_relative_team_context_decline_while_focal_player_stays_with_same_team_identity_in_exposure_and_outcome_windows",

        "outcome": "cumulative_canonical_bb_rating_change_from_t_minus_2_to_t",
        "exposure_window": "relative_team_context_decline_from_t_minus_2_to_t_minus_1",
        "causal_claim": "conditional_on_identification_gates",
        "interpretation": "Same-team change in team context; team transfers are handled only by the joint transition package.",

    },
    "roster_exposure": {
        "role": "causal_cohort_estimand",
        "estimand": "separate_pooled_arrival_and_exit_att_estimands",
        "treatment": "at_least_one_new_teammate_arrives_or_at_least_one_existing_teammate_exits_while_focal_team_stays",

        "exposure_unit": "unique_focal_player_transition",
        "outcome": "canonical_bb_rating_change_in_component_specific_post_exposure_window",
        "arrival_window": "baseline_t_minus_1_to_outcome_t_after_new_teammate_arrives_at_start_of_t",
        "exit_window": "baseline_t_minus_2_to_outcome_t_after_exit_exposure_in_t_minus_1",
        "causal_claim": "conditional_on_identification_gates",
        "interpretation": "Arrival and exit effects are separate pooled ATT estimates; mixed join-and-exit transitions are not used to isolate exits, and effects are never summed.",

    },
    "lineup_complementarity": {
        "role": "supporting_observational_estimand",
        "estimand": "additive_adjusted_focal_teammate_lineup_interaction",
        "outcome": "team_lineup_net_rating_points_per_100_possessions",
        "causal_claim": False,
        "interpretation": "Lineup synergy evidence, not an individual BB-Rating effect and not additive to ATT estimates.",
    },
    "joint_transition": {
        "role": "inseparable_package_estimand",
        "estimand": "average_treatment_effect_on_treated_team_switchers_as_full_transition_package",
        "treatment": "team_switch_including_the_concurrent_destination_roster_and_team_context_package",

        "outcome": "next_observed_season_change_in_canonical_bb_rating",
        "causal_claim": "conditional_on_joint_support_and_identification_gates",
        "interpretation": "The overall observed team-switch package effect; this reuses the team-switch cohort ATT and is never added to same-team context or roster ATT estimates.",

    },
}


def default_architecture() -> dict[str, Any]:
    """Return an isolated immutable-by-convention architecture contract."""
    return {
        "version": ARCHITECTURE_VERSION,
        "reporting_policy": "non_additive_component_evidence",
        "unavailable_policy": "null_effect_with_reason_never_zero_or_imputed",
        "individual_effect_policy": "observed_reference_not_causal",
        "components": deepcopy(COMPONENTS),
    }


def validate_architecture_contract(value: Any) -> dict[str, Any]:
    """Fail closed when a release changes component semantics or reporting."""
    expected = default_architecture()
    if not isinstance(value, dict):
        return {"valid": False, "reason": "Causal architecture contract is missing"}
    if value != expected:
        return {"valid": False, "reason": "Causal architecture contract differs from frozen version"}
    return {"valid": True, "version": ARCHITECTURE_VERSION}


def compose_causal_attribution_report(
    *,
    observed_change_bb_rating: float | None,
    component_results: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compose a stable five-component response without double-counting effects.

    Component results are passed through as evidence. This function deliberately
    does not calculate a residual individual effect or sum cohort ATT estimates.
    """
    supplied = component_results or {}
    components: dict[str, dict[str, Any]] = {}
    for key, contract in COMPONENTS.items():
        result = supplied.get(key)
        if not isinstance(result, dict):
            result = {
                "status": "not_evaluated",
                "available": False,
                "effect": None,
                "reason": "component_not_evaluated",
            }
        else:
            result = dict(result)
            available = bool(result.get("available"))
            if not available:
                result["effect"] = None
                result.setdefault("status", "insufficient_evidence")
                result.setdefault("reason", "identification_or_support_gate_not_passed")
            else:
                result.setdefault("status", "available")
        components[key] = {
            "contract": deepcopy(contract),
            "result": result,
        }

    return {
        "architecture_version": ARCHITECTURE_VERSION,
        "observed_change_bb_rating_points": (
            float(observed_change_bb_rating) if observed_change_bb_rating is not None else None
        ),
        "components": components,
        "decomposition": {
            "status": "not_additive",
            "sum_of_effects": None,
            "individual_residual": None,
            "reason": (
                "The component estimands have different populations, treatments or outcomes; "
                "they are evidence layers, not mutually exclusive terms in an arithmetic decomposition."
            ),
        },
    }
