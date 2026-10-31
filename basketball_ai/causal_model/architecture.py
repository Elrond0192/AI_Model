"""Frozen reporting contract for the Causal Attribution Model.

The architecture separates observed player trajectory, contextual estimands,
lineup interaction evidence and inseparable transition-package effects. It
never adds overlapping estimates into a fabricated player-level decomposition.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

ARCHITECTURE_VERSION = "1.0.0"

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
        "estimand": "average_treatment_effect_on_treated_team_switchers",
        "treatment": "team_switch",
        "outcome": "next_observed_season_change_in_canonical_bb_rating",
        "causal_claim": "conditional_on_identification_gates",
        "interpretation": "Effect of the observed team transition package unless roster composition is separately held constant or identified.",
    },
    "roster_exposure": {
        "role": "causal_cohort_estimand",
        "estimand": "average_treatment_effect_on_treated_focal_player_roster_exposures",
        "treatment": "any_new_teammate_or_teammate_exit_while_focal_team_stays",
        "exposure_unit": "unique_focal_player_transition",
        "outcome": "next_observed_season_change_in_canonical_bb_rating",
        "causal_claim": "conditional_on_identification_gates",
        "interpretation": "Pooled roster-change effect; named teammate estimates are secondary and never summed.",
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
        "estimand": "average_treatment_effect_on_treated_joint_team_and_roster_transition",
        "treatment": "team_switch_and_roster_change_in_same_transition",
        "outcome": "next_observed_season_change_in_canonical_bb_rating",
        "causal_claim": "conditional_on_joint_support_and_identification_gates",
        "interpretation": "Combined move-package effect when separate team and roster effects are not identified.",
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
