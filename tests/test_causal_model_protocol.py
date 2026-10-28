import json

import basketball_ai.scenarios.causal_attribution as causal_attribution
from basketball_ai.admin_web.model_lifecycle import inspect_model, promote_model, rollback_model
from basketball_ai.causal_model.protocol import (
    DEFAULT_SPEC,
    MODEL_ARTIFACT_NAME,
    MODEL_VERSION,
    default_model_spec,
    load_active_model,
    validate_model_artifact,
)


def _passing_artifact():
    return {
        "model": MODEL_ARTIFACT_NAME,
        "model_version": MODEL_VERSION,
        "feature_version": DEFAULT_SPEC["feature_version"],
        "spec": default_model_spec(),
        "promotion_gate_passed": True,
        "validation": {
            "temporal_folds": 5,
            "distinct_transition_seasons": 5,
            "passed_folds": 3,
            "validated_context_season_cohorts": 8,
            "propensity_specification_sensitivity_passed": True,
            "gate_failures": [],
        },
    }


def test_protocol_artifact_must_pass_temporal_and_sensitivity_gates():
    artifact = _passing_artifact()
    assert validate_model_artifact(artifact)["valid"] is True

    artifact["promotion_gate_passed"] = False
    artifact["validation"]["gate_failures"] = ["propensity_specification_sensitivity_failed"]
    assert validate_model_artifact(artifact)["valid"] is False

    artifact = _passing_artifact()
    artifact["validation"]["temporal_folds"] = 2
    assert validate_model_artifact(artifact)["valid"] is False

    artifact = _passing_artifact()
    artifact["spec"]["validation_policy"]["minimum_temporal_folds"] = 1
    assert validate_model_artifact(artifact)["valid"] is False


def test_active_protocol_loads_only_a_valid_promoted_release(tmp_path):
    root = tmp_path / "causal_attribution"
    root.mkdir()
    (root / "metadata.json").write_text(
        json.dumps(_passing_artifact()), encoding="utf-8"
    )

    active = load_active_model(tmp_path)
    assert active["release_status"] == "promoted"
    assert active["model_version"] == MODEL_VERSION
    assert active["spec"]["feature_version"] == DEFAULT_SPEC["feature_version"]

    (root / "metadata.json").write_text(
        json.dumps({"model": MODEL_ARTIFACT_NAME, "model_version": "broken"}),
        encoding="utf-8",
    )
    try:
        load_active_model(tmp_path)
    except RuntimeError as exc:
        assert "failed validation" in str(exc)
    else:
        raise AssertionError("Invalid promoted release must fail closed")


def test_causal_model_candidate_lifecycle_supports_promotion_and_rollback(tmp_path):
    first = tmp_path / "candidates" / "causal-attribution" / "candidate-1"
    first.mkdir(parents=True)
    (first / "metadata.json").write_text(
        json.dumps(_passing_artifact()), encoding="utf-8"
    )

    assert inspect_model(tmp_path, "causal-attribution")["candidate"]["valid"] is True
    promoted = promote_model(tmp_path, "causal-attribution", "candidate-1")
    assert promoted["promoted"] is True
    assert (tmp_path / "causal_attribution" / "metadata.json").is_file()
    assert load_active_model(tmp_path)["release_status"] == "promoted"

    second = tmp_path / "candidates" / "causal-attribution" / "candidate-2"
    second.mkdir(parents=True)
    alternative = _passing_artifact()
    alternative["model_version"] = "1.0.1"
    (second / "metadata.json").write_text(json.dumps(alternative), encoding="utf-8")
    promote_model(tmp_path, "causal-attribution", "candidate-2")
    assert load_active_model(tmp_path)["model_version"] == "1.0.1"

    rolled = rollback_model(tmp_path, "causal-attribution")
    assert rolled["rolled_back"] is True
    assert load_active_model(tmp_path)["model_version"] == MODEL_VERSION


def test_team_switch_estimator_uses_active_protocol_hyperparameter(monkeypatch):
    from basketball_ai.causal_model import protocol

    calls = {}

    def fake_impl(panel, **kwargs):
        calls.update(kwargs)
        return {"available": False, "reason": "test"}

    monkeypatch.setattr(protocol, "load_active_model", lambda: {
        "model_version": "1.0.7",
        "release_status": "promoted",
        "spec": {
            **default_model_spec(),
            "hyperparameters": {**default_model_spec()["hyperparameters"], "propensity_c": 1.0},
        },
    })
    monkeypatch.setattr(causal_attribution, "_estimate_team_switch_att_impl", fake_impl)

    result = causal_attribution.estimate_team_switch_att(None, require_pretrend_validation=True)
    assert calls["propensity_c"] == 1.0
    assert result["causal_model"]["version"] == "1.0.7"
    assert result["causal_model"]["propensity_c"] == 1.0
