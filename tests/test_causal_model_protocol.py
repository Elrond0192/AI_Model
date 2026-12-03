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
            "team_context_decline": {
                "temporal_folds": 5,
                "distinct_transition_seasons": 5,
                "passed_folds": 3,
                "validated_context_decline_cohorts": 8,
                "propensity_specification_sensitivity_passed": True,
                "gate_failures": [],
            },
            "teammate_exposure": {
                "temporal_folds": 5,
                "distinct_transition_seasons": 5,
                "passed_folds": 3,
                "validated_context_teammate_cohorts": 8,
                "propensity_specification_sensitivity_passed": True,
                "gate_failures": [],
            },
            "teammate_exit_exposure": {
                "temporal_folds": 5,
                "distinct_transition_seasons": 5,
                "passed_folds": 3,
                "validated_context_exit_cohorts": 8,
                "propensity_specification_sensitivity_passed": True,
                "gate_failures": [],
            },
        },
    }


def test_protocol_accepts_existing_v1_1_promoted_release():
    artifact = _passing_artifact()
    legacy_features = [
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
    artifact["model_version"] = "1.1.0"
    artifact["feature_version"] = "causal-team-switch-pre-treatment-v1"
    artifact["spec"]["feature_version"] = "causal-team-switch-pre-treatment-v1"
    artifact["spec"]["features"] = legacy_features
    artifact["spec"]["teammate_exposure"]["feature_version"] = (
        "causal-team-switch-pre-treatment-v1"
    )
    artifact["spec"]["teammate_exposure"]["features"] = legacy_features.copy()
    artifact["spec"]["teammate_exposure"]["estimand"] = (
        "average_treatment_effect_on_treated_new_teammate_exposures"
    )
    artifact["spec"]["teammate_exposure"]["treatment"] = (
        "new_teammate_joins_focal_team_while_focal_team_stays_constant"
    )
    artifact["spec"]["teammate_exposure"].pop("exposure_unit", None)
    status = validate_model_artifact(artifact)
    assert status["valid"] is True
    assert status["feature_version"] == "causal-team-switch-pre-treatment-v1"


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


def test_teammate_estimator_uses_promoted_teammate_estimand(monkeypatch):
    from basketball_ai.causal_model import protocol

    calls = {}

    def fake_impl(panel, **kwargs):
        calls.update(kwargs)
        return {"available": True, "effect_bb_rating_points": -2.0}

    spec = default_model_spec()
    monkeypatch.setattr(protocol, "load_active_model", lambda: {
        "model_version": "1.0.8",
        "release_status": "promoted",
        "spec": spec,
    })
    monkeypatch.setattr(causal_attribution, "_estimate_team_switch_att_impl", fake_impl)

    panel = __import__("pandas").DataFrame({
        "global_id": ["p1", "p2"],
        "teammate_global_id": ["new-star", "new-star"],
        "league_key": ["ITA1", "ITA1"],
        "competition": ["RS", "RS"],
        "treatment": [1, 0],
        "outcome": [48.0, 52.0],
        "baseline_bb_rating": [50.0, 50.0],
        "minutes_pre": [28.0, 24.0],
        "usage_pre": [0.22, 0.18],
        "age_pre": [27.0, 29.0],
        "team_strength_pre": [2.0, 0.5],
        "transition_season": [2024, 2024],
        "role_pre": ["forward", "guard"],
        "team_pre_id": [10, 20],
        "team_post_id": [10, 20],
        "focal_team_changed": [False, False],
    })
    result = causal_attribution.estimate_teammate_exposure_att(
        panel, teammate_global_id="new-star"
    )
    assert result["available"] is True
    assert result["causal_model"]["version"] == "1.0.8"
    assert result["causal_model"]["estimand"] == "average_treatment_effect_on_treated_focal_player_roster_exposures"
    assert calls["treatment_label"] == "teammate_exposure"
    assert calls["propensity_c"] == 0.5


def test_candidate_promotion_requires_teammate_exposure_gates():
    artifact = _passing_artifact()
    artifact["validation"]["teammate_exposure"]["propensity_specification_sensitivity_passed"] = False
    artifact["validation"]["teammate_exposure"]["gate_failures"] = [
        "teammate_propensity_specification_sensitivity_failed"
    ]
    artifact["promotion_gate_passed"] = False
    artifact["validation"]["gate_failures"] = [
        "teammate_propensity_specification_sensitivity_failed"
    ]
    result = validate_model_artifact(artifact)
    assert result["valid"] is False
    assert "promotion gates failed" in result["reason"]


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


def test_training_builds_a_promotable_candidate_only_after_temporal_and_sensitivity_gates(
    monkeypatch, tmp_path
):
    import pandas as pd

    from basketball_ai.causal_model import training

    current_year = int(pd.Timestamp.utcnow().year)
    seasons = list(range(current_year - 8, current_year + 1))
    stats = pd.DataFrame({
        "league_id": [1] * len(seasons),
        "league_key": ["ITA1"] * len(seasons),
        "competition": ["RS"] * len(seasons),
        "season": seasons,
    })

    class FakeRatingEngine:
        def __init__(self, *_args, **_kwargs):
            pass

    class FakeScenarioEngine:
        def __init__(self, *_args, **_kwargs):
            pass

        def _build_team_switch_causal_panel(self, _league, _competition, transition_year, **_kwargs):
            # Simulate the production builder's expanding pre-treatment context panel.
            rows = []
            for year in range(current_year - 8, transition_year + 1):
                for focal_index in range(100):
                    rows.append({
                        "global_id": f"ctx-{year}-{focal_index}",
                        "transition_season": year,
                        "team_changed": False,
                        "team_context_change_before_outcome": -0.15 if focal_index < 40 else 0.0,
                        "context_baseline_bb_rating": 50.0,
                        "context_outcome": 48.0 if focal_index < 40 else 50.0,
                        "context_minutes_pre": 25.0,
                        "context_usage_pre": 0.20,
                        "context_age_pre": 27.0,
                        "context_team_strength_pre": 0.5,
                        "context_role_pre": "forward",
                        "context_team_pre_id": focal_index % 20,
                        "context_team_post_id": focal_index % 20,
                        "context_pretrend_placebo_delta_bb_rating": 0.0,
                        "pretrend_delta_bb_rating": 0.0,
                    })
            return pd.DataFrame(rows)

        def _build_teammate_exposure_causal_panel(self, _league, _competition, transition_year, _teammate):
            rows = []
            for teammate_index in range(8):
                for focal_index in range(100):
                    # Treated focal players receive two new teammates (material
                    # churn); controls receive none.
                    for arrival in range(2 if focal_index < 40 else 1):
                        rows.append({
                            "global_id": f"focal-{teammate_index}-{focal_index}",
                            "teammate_global_id": f"teammate-{teammate_index}-{arrival}",
                            "transition_season": transition_year,
                            "treatment": 1 if focal_index < 40 else 0,
                            "league_key": "ITA1",
                            "competition": "RS",
                        })
            return pd.DataFrame(rows)

        def _build_teammate_exit_causal_panel(self, _league, _competition, through_season, **_kwargs):
            rows = []
            for year in range(current_year - 8, through_season + 1):
                for focal_index in range(100):
                    rows.append({
                        "global_id": f"exit-{year}-{focal_index}",
                        "transition_season": year,
                        "treatment": 1 if focal_index < 40 else 0,
                        "roster_departed_teammates": 2 if focal_index < 40 else 0,
                        "roster_new_teammates": 0,
                        "focal_team_changed": False,
                        "baseline_bb_rating": 60.0,
                        "outcome": 61.0,
                        "pretrend_delta_bb_rating": 0.0,
                        "pretrend_placebo_delta_bb_rating": 0.0,
                        "team_pre_id": f"TEAM-{focal_index % 12}",
                        "team_post_id": f"TEAM-{focal_index % 12}",
                        "minutes_pre": 25.0,
                        "usage_pre": 0.20,
                        "age_pre": 27.0,
                        "team_strength_pre": 1.0,
                        "role_pre": "forward",
                        "roster_quality_pre": 60.0,
                        "roster_complementarity_pre": 0.7,
                    })
            return pd.DataFrame(rows)

    team_panel_sizes = []

    def fake_estimator(_panel, **kwargs):
        effects = {0.25: 1.0, 0.5: 1.5, 1.0: 2.0}
        value = float(kwargs["propensity_c"])
        return {
            "available": True,
            "effect_bb_rating_points": effects[value],
            "confidence_interval_95": [0.5, 2.5],
            "diagnostics": {"rows": 100, "treated": 40, "control": 60},
        }

    monkeypatch.setattr(training, "BBRatingEngine", FakeRatingEngine)
    monkeypatch.setattr(training, "ChatScenarioEngine", FakeScenarioEngine)

    def fake_team_switch_estimator(panel, **kwargs):
        team_panel_sizes.append(len(panel))
        return fake_estimator(panel, **kwargs)

    monkeypatch.setattr(training, "estimate_team_switch_att", fake_team_switch_estimator)
    monkeypatch.setattr(training, "estimate_teammate_exposure_att", fake_estimator)
    monkeypatch.setattr(training, "estimate_teammate_exit_att", fake_estimator)

    result = training.train_causal_attribution_candidate(
        {"player_stats": stats},
        tmp_path,
    )

    artifact = result["artifact"]
    validation = artifact["validation"]
    assert result["candidate_created"] is True
    assert artifact["promotion_gate_passed"] is True
    assert validation["temporal_folds"] >= 5
    assert validation["validated_context_season_cohorts"] >= 8
    assert validation["passed_folds"] >= 3
    assert validation["propensity_specification_sensitivity_passed"] is True
    assert validation["propensity_specification_sensitivity_status"] == "passed"
    assert validation["team_context_decline"]["propensity_specification_sensitivity_status"] == "passed"
    assert validation["team_context_decline"]["validated_context_decline_cohorts"] >= 8
    assert validation["teammate_exit_exposure"]["propensity_specification_sensitivity_status"] == "passed"
    assert validation["teammate_exit_exposure"]["validated_context_exit_cohorts"] >= 8
    assert max(team_panel_sizes) > 1
    assert max(item["transition_season"] for item in validation["transition_seasons"]) == current_year - 1
    assert (tmp_path / "candidates" / "causal-attribution" / result["candidate_id"] / "metadata.json").is_file()


def test_training_candidate_is_unpromotable_when_cohort_estimator_fails_gates(
    monkeypatch, tmp_path
):
    import pandas as pd

    from basketball_ai.causal_model import training

    current_year = int(pd.Timestamp.utcnow().year)
    seasons = list(range(current_year - 8, current_year + 1))
    stats = pd.DataFrame({
        "league_id": [1] * len(seasons),
        "league_key": ["ITA1"] * len(seasons),
        "competition": ["RS"] * len(seasons),
        "season": seasons,
    })

    class FakeRatingEngine:
        def __init__(self, *_args, **_kwargs):
            pass

    class FakeScenarioEngine:
        def __init__(self, *_args, **_kwargs):
            pass

        def _build_team_switch_causal_panel(self, _league, _competition, transition_year, **_kwargs):
            return pd.DataFrame({"transition_season": [transition_year]})

        def _build_teammate_exposure_causal_panel(self, _league, _competition, transition_year, _teammate):
            rows = []
            for teammate_index in range(8):
                for focal_index in range(100):
                    # Treated focal players receive two new teammates (material
                    # churn); controls receive none.
                    for arrival in range(2 if focal_index < 40 else 1):
                        rows.append({
                            "global_id": f"focal-{teammate_index}-{focal_index}",
                            "teammate_global_id": f"teammate-{teammate_index}-{arrival}",
                            "transition_season": transition_year,
                            "treatment": 1 if focal_index < 40 else 0,
                            "league_key": "ITA1",
                            "competition": "RS",
                        })
            return pd.DataFrame(rows)

        def _build_teammate_exit_causal_panel(self, _league, _competition, through_season, **_kwargs):
            return pd.DataFrame()

    def unavailable_estimator(_panel, **_kwargs):
        return {"available": False, "effect_bb_rating_points": None, "reason": "insufficient_overlap"}

    monkeypatch.setattr(training, "BBRatingEngine", FakeRatingEngine)
    monkeypatch.setattr(training, "ChatScenarioEngine", FakeScenarioEngine)
    monkeypatch.setattr(training, "estimate_team_switch_att", unavailable_estimator)
    monkeypatch.setattr(training, "estimate_teammate_exposure_att", unavailable_estimator)
    monkeypatch.setattr(training, "estimate_teammate_exit_att", unavailable_estimator)

    result = training.train_causal_attribution_candidate(
        {"player_stats": stats},
        tmp_path,
    )
    artifact = result["artifact"]
    assert result["candidate_created"] is False
    assert result["candidate_id"] is None
    assert result["candidate_dir"] is None
    assert artifact["promotion_gate_passed"] is False
    assert "insufficient_validated_context_season_cohorts" in artifact["validation"]["gate_failures"]
    assert "team_switch_propensity_specification_sensitivity_not_evaluable" in artifact["validation"]["gate_failures"]
    assert artifact["validation"]["propensity_specification_sensitivity_status"] == "not_evaluable"
    assert validate_model_artifact(artifact)["valid"] is False
    assert not (tmp_path / "candidates" / "causal-attribution").exists()


def test_protocol_keeps_v1_2_named_teammate_release_backward_compatible():
    artifact = _passing_artifact()
    artifact["model_version"] = "1.2.0"
    previous_feature_version = "causal-team-switch-pre-treatment-v2"
    artifact["feature_version"] = previous_feature_version
    artifact["spec"]["feature_version"] = previous_feature_version
    teammate = artifact["spec"]["teammate_exposure"]
    teammate["feature_version"] = previous_feature_version
    teammate["estimand"] = "average_treatment_effect_on_treated_new_teammate_exposures"
    teammate["treatment"] = "new_teammate_joins_focal_team_while_focal_team_stays_constant"
    teammate.pop("exposure_unit", None)

    status = validate_model_artifact(artifact)
    assert status["valid"] is True
    assert status["feature_version"] == previous_feature_version


def test_protocol_keeps_v1_3_pooled_arrival_release_backward_compatible():
    artifact = _passing_artifact()
    pooled_feature_version = "causal-team-switch-and-pooled-roster-exposure-v3"
    artifact["model_version"] = "1.3.0"
    artifact["feature_version"] = pooled_feature_version
    spec = artifact["spec"]
    spec["feature_version"] = pooled_feature_version
    spec.pop("architecture", None)
    spec.pop("team_context_decline", None)
    spec.pop("teammate_exit_exposure", None)
    spec["validation_policy"].pop("minimum_distinct_context_roster_exit_cohorts", None)
    spec["validation_policy"].pop("minimum_distinct_context_team_decline_cohorts", None)
    teammate = spec["teammate_exposure"]
    teammate["feature_version"] = pooled_feature_version
    validation = artifact["validation"]
    validation.pop("team_context_decline", None)
    validation.pop("teammate_exit_exposure", None)

    status = validate_model_artifact(artifact)
    assert status["valid"] is True
    assert status["feature_version"] == pooled_feature_version


def test_same_team_context_decline_excludes_context_changes_that_coincide_with_a_team_move():
    import pandas as pd

    from basketball_ai.causal_model.training import _prepare_team_context_decline_panel

    panel = pd.DataFrame({
        "global_id": ["same-decline", "team-move-decline", "same-control"],
        "team_changed": [False, False, "False"],
        "team_context_change_before_outcome": [-0.15, -0.20, -0.01],
        "context_team_pre_id": [10, 20, 30],
        "context_team_post_id": [10, 21, 30],
        "context_baseline_bb_rating": [50.0, 50.0, 50.0],
        "context_outcome": [45.0, 40.0, 52.0],
        "context_minutes_pre": [25.0] * 3,
        "context_usage_pre": [0.2] * 3,
        "context_age_pre": [27.0] * 3,
        "context_team_strength_pre": [0.5] * 3,
        "context_role_pre": ["forward"] * 3,
        "context_pretrend_placebo_delta_bb_rating": [0.0] * 3,
        "transition_season": [2024] * 3,
    })

    cohort = _prepare_team_context_decline_panel(panel)

    assert cohort["global_id"].tolist() == ["same-decline", "same-control"]
    assert cohort.set_index("global_id")["treatment"].to_dict() == {
        "same-decline": 1,
        "same-control": 0,
    }


def test_team_switch_serving_requires_a_promoted_causal_release(monkeypatch):
    from basketball_ai.causal_model import protocol

    monkeypatch.setattr(protocol, "load_active_model", lambda: {
        "model_version": "builtin-1.4.0",
        "release_status": "builtin_default",
        "spec": default_model_spec(),
    })

    result = causal_attribution.estimate_team_switch_att(None)

    assert result["available"] is False
    assert result["reason"] == "team_switch_requires_promoted_causal_attribution_release"


def test_training_excludes_home_away_tot_splits_from_independent_validation(monkeypatch, tmp_path):
    import pandas as pd

    from basketball_ai.causal_model import training

    current_year = int(pd.Timestamp.utcnow().year)
    seasons = list(range(current_year - 8, current_year))
    frames = []
    for competition in ("RS", "HOME", "AWAY", "TOT"):
        frames.append(pd.DataFrame({
            "league_id": [1] * len(seasons),
            "league_key": ["ITA1"] * len(seasons),
            "competition": [competition] * len(seasons),
            "season": seasons,
        }))
    stats = pd.concat(frames, ignore_index=True)
    seen_competitions = set()

    class FakeRatingEngine:
        def __init__(self, *_args, **_kwargs):
            pass

    class FakeScenarioEngine:
        def __init__(self, *_args, **_kwargs):
            pass

        def _build_team_switch_causal_panel(self, _league, competition, transition_year, **_kwargs):
            seen_competitions.add(competition)
            return pd.DataFrame()

        def _build_teammate_exposure_causal_panel(self, _league, competition, *_args, **_kwargs):
            seen_competitions.add(competition)
            return pd.DataFrame()

        def _build_teammate_exit_causal_panel(self, _league, competition, *_args, **_kwargs):
            seen_competitions.add(competition)
            return pd.DataFrame()

    monkeypatch.setattr(training, "BBRatingEngine", FakeRatingEngine)
    monkeypatch.setattr(training, "ChatScenarioEngine", FakeScenarioEngine)

    result = training.train_causal_attribution_candidate({"player_stats": stats}, tmp_path)

    assert seen_competitions == {"RS"}
    design = result["validation"]["cohort_design"]
    assert design["excluded_descriptive_split_contexts"] == ["ITA1:AWAY", "ITA1:HOME", "ITA1:TOT"]


def test_input_data_provenance_is_order_independent_and_detects_changes():
    import pandas as pd
    from basketball_ai.causal_model.training import input_data_provenance

    stats = pd.DataFrame({
        "global_id": ["a", "b", "c"], "player_id": [1, 2, 3], "league_id": [1, 1, 1],
        "season": [2022, 2023, 2023], "competition": ["RS"] * 3,
    })
    one = input_data_provenance({"player_stats": stats})
    shuffled = input_data_provenance({"player_stats": stats.sample(frac=1.0, random_state=1)})
    assert one["player_stats"]["sha256"] == shuffled["player_stats"]["sha256"]
    changed = stats.copy()
    changed.loc[0, "season"] = 2021
    assert input_data_provenance({"player_stats": changed})["player_stats"]["sha256"] != one["player_stats"]["sha256"]
    assert input_data_provenance({})["player_stats"]["sha256"] is None
