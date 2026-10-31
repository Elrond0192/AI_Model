from __future__ import annotations

from basketball_ai.causal_model.architecture import (
    ARCHITECTURE_VERSION,
    COMPONENTS,
    compose_causal_attribution_report,
    default_architecture,
    validate_architecture_contract,
)


def test_frozen_architecture_has_exactly_five_stable_components():
    contract = default_architecture()
    assert contract["version"] == ARCHITECTURE_VERSION == "1.2.0"
    assert set(contract["components"]) == {
        "individual_trajectory",
        "team_context",
        "roster_exposure",
        "lineup_complementarity",
        "joint_transition",
    }
    assert contract["components"] == COMPONENTS
    assert validate_architecture_contract(contract)["valid"] is True


def test_architecture_contract_rejects_semantic_drift():
    contract = default_architecture()
    contract["components"]["individual_trajectory"]["causal_claim"] = True
    result = validate_architecture_contract(contract)
    assert result["valid"] is False


def test_report_never_adds_non_comparable_effects_or_fabricates_individual_residual():
    report = compose_causal_attribution_report(
        observed_change_bb_rating=-15.0,
        component_results={
            "team_context": {"available": True, "effect": -3.0},
            "roster_exposure": {"available": False, "effect": -8.0, "reason": "overlap_failed"},
        },
    )
    assert len(report["components"]) == 5
    assert report["components"]["team_context"]["result"]["effect"] == -3.0
    assert report["components"]["roster_exposure"]["result"]["effect"] is None
    assert report["components"]["roster_exposure"]["result"]["reason"] == "overlap_failed"
    assert report["components"]["individual_trajectory"]["result"]["available"] is False
    assert report["decomposition"]["status"] == "not_additive"
    assert report["decomposition"]["sum_of_effects"] is None
    assert report["decomposition"]["individual_residual"] is None
