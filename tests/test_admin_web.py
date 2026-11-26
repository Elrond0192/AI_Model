from __future__ import annotations

import json
from datetime import date, datetime, time as datetime_time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from fastapi import HTTPException, Response
from fastapi.testclient import TestClient
from starlette.requests import Request

import basketball_ai.admin_web.app as admin


def _data(seasons=range(2021, 2026)):
    rows = []
    for season in seasons:
        rows.append(
            {
                "player_id": 1,
                "league_id": 10,
                "season": season,
                "competition": "RS",
                "league_key": "RS",
                "games_played": 10,
                "rating": 7.0,
            }
        )
    return {
        "players": pd.DataFrame([{"id": 1, "global_id": "p1", "name": "Player", "position": "PG"}]),
        "teams": pd.DataFrame([{"id": 2, "global_id": "t1", "name": "Team", "league_id": 10}]),
        "player_stats": pd.DataFrame(rows),
        "team_season_stats": pd.DataFrame(
            [
                {
                    "team_id": 2,
                    "global_id": "t1",
                    "league_id": 10,
                    "league_key": "ITA1",
                    "season": season,
                    "competition": "RS",
                    "pace": 72.0,
                    "offensive_rating": 110.0,
                    "defensive_rating": 105.0,
                }
                for season in seasons
            ]
        ),
        "source_contract": "competition-v1",
    }


@pytest.mark.parametrize(
    ("job_name", "attribute"),
    [
        ("training", "training"),
        ("bb-rating", "bb_rating"),
        ("future-performance", "future_performance"),
        ("bb-rating-prediction", "bb_rating_prediction_job"),
    ],
)
def test_cancel_training_job_requests_cancellation_for_each_model(job_name, attribute):
    _reset_state()
    event = admin._new_cancel_event(job_name)
    with admin.STATE.lock:
        job = getattr(admin.STATE, attribute)
        job.update(status="running", cancel_requested=False)

    result = admin.cancel_training_job(
        job_name,
        {"username": "admin", "role": "admin", "token": "test"},
    )

    assert result["ok"] is True
    assert result["status"] == "cancellation_requested"
    assert event.is_set() is True
    assert getattr(admin.STATE, attribute)["cancel_requested"] is True
    _reset_state()


def test_cancel_checkpoint_raises_only_when_requested():
    import threading

    event = threading.Event()
    admin._check_cancelled(event)
    event.set()
    with pytest.raises(admin.TrainingCancelled):
        admin._check_cancelled(event)


def test_training_seasons_filters_in_progress_and_blocks_unknown(monkeypatch, tmp_path):
    _reset_state()
    data = _data(seasons=range(2021, 2027))
    lifecycle_path = tmp_path / "season-lifecycle.json"
    lifecycle_path.write_text(
        json.dumps(
            {
                "2021": {"status": "complete"},
                "2022": {"status": "complete"},
                "2023": {"status": "complete"},
                "2024": {"status": "complete"},
                "2025": {"status": "complete"},
                "2026": {"status": "in_progress"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(admin, "SEASON_LIFECYCLE_FILE", lifecycle_path)

    training, excluded, blocked = admin._training_seasons(admin._seasons(data))
    assert training == [2021, 2022, 2023, 2024, 2025]
    assert excluded == [2026]
    assert blocked == []

    filtered = admin._filter_training_data(data)
    assert sorted(filtered["player_stats"]["season"].tolist()) == [2021, 2022, 2023, 2024, 2025]

    lifecycle_path.write_text(
        json.dumps(
            {
                "2021": {"status": "complete"},
                "2022": {"status": "complete"},
                "2023": {"status": "complete"},
                "2024": {"status": "complete"},
                "2025": {"status": "complete"},
                "2026": {"status": "unclassified"},
            }
        ),
        encoding="utf-8",
    )
    training, excluded, blocked = admin._training_seasons(admin._seasons(data))
    assert training == [2021, 2022, 2023, 2024, 2025]
    assert excluded == []
    assert blocked == [2026]



def test_future_performance_training_uses_historical_in_progress_seasons(monkeypatch, tmp_path):
    """Only the latest in-progress season is excluded from Future Performance."""
    seasons = list(range(2018, 2027))
    lifecycle_path = tmp_path / "season-lifecycle.json"
    lifecycle_path.write_text(
        json.dumps({
            "2018": {"status": "in_progress"},
            "2019": {"status": "in_progress"},
            "2020": {"status": "complete"},
            "2021": {"status": "in_progress"},
            "2022": {"status": "complete"},
            "2023": {"status": "in_progress"},
            "2024": {"status": "complete"},
            "2025": {"status": "in_progress"},
            "2026": {"status": "in_progress"},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(admin, "SEASON_LIFECYCLE_FILE", lifecycle_path)

    training, excluded, blocking = admin._future_performance_training_seasons(seasons)

    # 2018 is source-only; eligible target years are 2019–2025.
    assert training == list(range(2019, 2026))
    assert excluded == [2026]
    assert blocking == []


def test_future_performance_accepts_legacy_historical_seasons_without_lifecycle_rows(monkeypatch, tmp_path):
    """Historical observed seasons predate the lifecycle registry; only the frontier is excluded."""
    seasons = list(range(2018, 2027))
    lifecycle_path = tmp_path / "season-lifecycle.json"
    # Simulate a lifecycle file populated only for newer seasons. Historical
    # observed years without entries must not prevent retraining the model.
    lifecycle_path.write_text(
        json.dumps({
            "2024": {"status": "complete"},
            "2025": {"status": "unclassified"},
            "2026": {"status": "unclassified"},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(admin, "SEASON_LIFECYCLE_FILE", lifecycle_path)

    training, excluded, blocking = admin._future_performance_training_seasons(seasons)

    assert training == list(range(2019, 2026))
    assert excluded == [2026]
    assert blocking == []


def test_future_performance_with_no_lifecycle_file_uses_observed_history(monkeypatch, tmp_path):
    """A missing optional lifecycle file must not block all legacy Future Performance data."""
    lifecycle_path = tmp_path / "missing-season-lifecycle.json"
    monkeypatch.setattr(admin, "SEASON_LIFECYCLE_FILE", lifecycle_path)

    training, excluded, blocking = admin._future_performance_training_seasons(list(range(2018, 2027)))

    assert training == list(range(2019, 2026))
    assert excluded == [2026]
    assert blocking == []


def test_future_performance_training_keeps_locked_seasons_blocking(monkeypatch, tmp_path):
    lifecycle_path = tmp_path / "season-lifecycle.json"
    lifecycle_path.write_text(
        json.dumps({
            "2022": {"status": "complete"},
            "2023": {"status": "locked"},
            "2024": {"status": "complete"},
            "2025": {"status": "in_progress"},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(admin, "SEASON_LIFECYCLE_FILE", lifecycle_path)

    training, excluded, blocking = admin._future_performance_training_seasons([2022, 2023, 2024, 2025])

    # 2022 is source-only; 2024 is the only eligible unlocked target.
    assert training == [2024]
    assert excluded == [2025]
    assert blocking == [2023]

def _request(cookies: dict[str, str] | None = None) -> Request:
    cookie = "; ".join(f"{k}={v}" for k, v in (cookies or {}).items())
    headers = [(b"cookie", cookie.encode())] if cookie else []
    return Request({"type": "http", "method": "GET", "path": "/", "headers": headers})


def _reset_state():
    with admin.STATE.lock:
        admin.STATE.data = None
        admin.STATE.active_profile = None
        admin.STATE.summary = {}
        admin.STATE.snapshot = None
        admin.STATE.cancel_events.clear()
        admin.STATE.future_performance = {
            "status": "idle",
            "stage": "Ready",
            "progress": 0,
            "message": "No Future Performance training run in progress.",
            "error": None,
            "started_at": None,
            "finished_at": None,
            "future_performance_version": None,
            "feature_version": None,
            "output": None,
        }
        admin.STATE.bb_rating_prediction_job = {"status": "idle", "stage": "Ready", "progress": 0, "message": "No BB Prediction Model training run in progress.", "error": None, "started_at": None, "finished_at": None, "output": None}
        admin.STATE.bb_rating = {
            "status": "idle",
            "stage": "Ready",
            "progress": 0,
            "message": "No BB-Rating calibration run in progress.",
            "error": None,
            "started_at": None,
            "finished_at": None,
            "calibration_version": None,
            "bb_rating_version": None,
            "output": None,
        }
        admin.STATE.training = {
            "status": "idle",
            "stage": "Ready",
            "progress": 0,
            "message": "No training run in progress.",
            "run_id": None,
            "error": None,
            "started_at": None,
            "finished_at": None,
        }

    with admin.STATE.lock:
        admin.STATE.causal_model_job = {
            "status": "idle", "stage": "Ready", "progress": 0,
            "message": "Nessun training del Causal Attribution Model eseguito.",
            "error": None, "started_at": None, "finished_at": None,
            "cancel_requested": False, "output": None,
        }
    admin.DATA_ONBOARDING_CANCEL_EVENT.clear()
    admin.CAUSAL_REFRESH_CANCEL_EVENT.clear()
    with admin.CAUSAL_REFRESH_LOCK:
        admin.CAUSAL_REFRESH_JOB.update(
            status="idle", kind=None, stage="Ready", progress=0,
            message="Nessun refresh causale eseguito.", results=[],
            summary=None, error=None, cancel_requested=False,
            started_at=None, finished_at=None,
        )
        admin.CAUSAL_SUPPORT_DIAGNOSTICS_ACTIVE = False
    with admin.DATA_ONBOARDING_LOCK:
        admin.DATA_ONBOARDING_JOB.update(
            status="idle", stage="Pronto", progress=0,
            message="Nessun aggiornamento completo eseguito.", seasons=[],
            rebuild_source_contract=False, active_cancel_key=None,
            results=[], warnings=[], training_failures=[], error=None,
            cancel_requested=False, started_at=None, finished_at=None,
        )


def test_data_onboarding_payload_requires_unique_bounded_seasons():
    assert admin.DataOnboardingPayload(seasons=[2024, 2025]).seasons == [2024, 2025]
    with pytest.raises(Exception):
        admin.DataOnboardingPayload(seasons=[])
    with pytest.raises(Exception):
        admin.DataOnboardingPayload(seasons=[2024] * 21)


def test_data_onboarding_rejects_schema_rebuild_for_non_admin(monkeypatch):
    _reset_state()
    with admin.STATE.lock:
        admin.STATE.active_profile = "production"
    with pytest.raises(HTTPException) as exc:
        admin.start_data_onboarding(
            admin.DataOnboardingPayload(seasons=[2025], rebuild_source_contract=True),
            {"username": "analyst", "role": "analyst", "token": "test"},
        )
    assert exc.value.status_code == 403
    _reset_state()


def test_data_onboarding_runs_model_candidates_in_sequence(monkeypatch):
    _reset_state()
    calls = []

    class Result:
        def mappings(self):
            return self

        def all(self):
            return [{
                "LeagueKey": "ITA1", "Season": 2025, "Status": "available",
                "PbpRows": 10, "PbpEventRows": 20, "LineupRows": 3,
                "ShotProfileRows": 1, "PlayTypeRows": 0, "Details": "",
            }]

        def scalar(self):
            return False

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, statement, parameters=None):
            sql = str(statement)
            if "RefreshContextSeasonal" in sql:
                calls.append("refresh:" + str(parameters["season"]))
                return None
            if "SimulationSourceRefreshState" in sql:
                return Result()
            if "to_regclass" in sql:
                return Result()
            raise AssertionError("SQL inatteso: " + sql)

    class Engine:
        def begin(self):
            return Connection()

        def connect(self):
            return Connection()

        def dispose(self):
            pass

    monkeypatch.setattr(admin, "load_profiles", lambda: {"production": {"source_schema": "AI_Source"}})
    monkeypatch.setattr(admin, "profile_url", lambda _name: "postgresql://test")
    monkeypatch.setattr(admin, "get_engine", lambda _url: Engine())
    monkeypatch.setattr(admin, "_apply_onboarding_sql_contract", lambda _engine, filename: calls.append("sql:" + filename))
    monkeypatch.setattr(admin, "load_all_data", lambda *args, **kwargs: _data(range(2021, 2026)))
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)

    model_steps = [
        ("bb_rating", "_bb_rating_worker", "BB-Rating calibration"),
        ("bb_rating_prediction_job", "_bb_rating_prediction_job_worker", "BB Prediction Model (1–100)"),
        ("future_performance", "_future_performance_worker", "Future Performance"),
        ("causal_model_job", "_causal_model_training_worker", "Causal Attribution Model"),
    ]
    for attribute, function_name, label in model_steps:
        def fake_worker(_profile, _actor, _event, attribute=attribute, label=label):
            calls.append(label)
            with admin.STATE.lock:
                getattr(admin.STATE, attribute).update(
                    status="complete", stage="Candidate validato", progress=100,
                    message="ok", error=None, output={"candidate_id": label},
                )
        monkeypatch.setattr(admin, function_name, fake_worker)

    admin._run_data_onboarding([2025], True, "production", "tester")

    assert calls == [
        "sql:ai_source_full.sql",
        "sql:ai_scenario_serving.sql",
        "refresh:2025",
        "BB-Rating calibration",
        "BB Prediction Model (1–100)",
        "Future Performance",
        "Causal Attribution Model",
    ]
    assert admin.DATA_ONBOARDING_JOB["status"] == "complete"
    assert admin.DATA_ONBOARDING_JOB["progress"] == 100
    assert any(
        item["step"] == "Metric Rating distributions" and item["status"] == "skipped"
        for item in admin.DATA_ONBOARDING_JOB["results"]
    )
    assert not any("promote" in call.lower() for call in calls)
    _reset_state()





def test_candidate_panel_refresh_updates_all_panels_and_keeps_roster_experimental(monkeypatch):
    from types import SimpleNamespace

    calls = []

    class DatabaseEngine:
        def connect(self):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def dispose(self):
            calls.append("dispose")

    class ScenarioEngine:
        def refresh_team_switch_causal_panel(self, *_args, **_kwargs):
            calls.append("team_switch")
            return {"status": "refreshed", "rows": 120}

        def refresh_teammate_exposure_causal_panel(self, *_args, **_kwargs):
            calls.append("teammate_exposure")
            return {"status": "refreshed", "rows": 84}

        def refresh_roster_context_causal_panel(self, *_args, **_kwargs):
            calls.append("roster_context")
            return {"status": "failed", "rows": 0, "reason": "experimental panel write failed"}

    contexts = [{
        "league_id": 1, "league": "ITA1", "competition": "RS", "through_season": 2025,
    }]
    monkeypatch.setattr(admin, "_causal_refresh_contexts", lambda _data: contexts)
    monkeypatch.setattr(admin, "BBRatingEngine", lambda *args, **kwargs: object())
    monkeypatch.setattr(admin, "StrictProductionEnsembleModel", lambda: object())
    monkeypatch.setattr(admin, "ChatScenarioEngine", lambda *args, **kwargs: ScenarioEngine())
    monkeypatch.setattr(admin, "get_engine", lambda _url: DatabaseEngine())
    monkeypatch.setattr(admin, "profile_url", lambda _profile: "postgresql://test")
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)

    result = admin._refresh_causal_panels_before_candidate(
        {"player_stats": object()}, "production", "tester", None
    )

    assert calls == ["team_switch", "teammate_exposure", "roster_context", "dispose"]
    assert result["core_refresh_ok"] is True
    assert result["team_switch"]["rows_written"] == 120
    assert result["teammate_exposure"]["rows_written"] == 84
    assert result["roster_context_experimental"]["contexts_failed"] == 1
    assert result["roster_refresh_warning"] is True


def test_causal_candidate_worker_refreshes_panels_before_temporal_validation(monkeypatch, tmp_path):
    import basketball_ai.causal_model.training as causal_training

    _reset_state()
    calls = []
    candidate_dir = tmp_path / "candidate"
    candidate_dir.mkdir()
    data = {"player_stats": pd.DataFrame({"season": [2021, 2022, 2023, 2024, 2025]})}
    panel_summary = {
        "core_refresh_ok": True,
        "roster_refresh_warning": False,
        "team_switch": {"contexts_refreshed": 1, "rows_written": 120},
        "teammate_exposure": {"contexts_refreshed": 1, "rows_written": 84},
        "roster_context_experimental": {"contexts_refreshed": 1, "rows_written": 24},
    }

    monkeypatch.setattr(admin, "load_profiles", lambda: {"production": {"source_schema": "AI_Source"}})
    monkeypatch.setattr(admin, "profile_url", lambda _profile: "postgresql://test")
    monkeypatch.setattr(admin, "load_all_data", lambda *args, **kwargs: data)
    monkeypatch.setattr(admin, "_seasons", lambda _data: [2021, 2022, 2023, 2024, 2025])
    monkeypatch.setattr(admin, "_future_performance_training_seasons", lambda _years: ([], [], []))

    def refresh(*args, **kwargs):
        calls.append("refresh")
        return panel_summary

    def train(*args, **kwargs):
        calls.append("walk_forward_validation")
        kwargs["progress"](50, "fold temporale di test")
        return {
            "candidate_id": "candidate-123",
            "candidate_dir": str(candidate_dir),
            "artifact": {"promotion_gate_passed": True, "model_version": "1.0.0"},
            "validation": {"gate_failures": [], "temporal_folds": 5},
        }

    monkeypatch.setattr(admin, "_refresh_causal_panels_before_candidate", refresh)
    monkeypatch.setattr(causal_training, "train_causal_attribution_candidate", train)
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)
    monkeypatch.setattr(admin, "MODEL_ROOT", tmp_path / "models")

    admin._causal_model_training_worker("production", "tester", None)

    assert calls == ["refresh", "walk_forward_validation"]
    assert admin.STATE.causal_model_job["status"] == "complete"
    assert admin.STATE.causal_model_job["output"]["panel_refresh"] == panel_summary
    assert admin.STATE.causal_model_job["output"]["promotion_gate_passed"] is True
    _reset_state()


def test_causal_candidate_worker_stops_when_core_panel_refresh_fails(monkeypatch):
    import basketball_ai.causal_model.training as causal_training

    _reset_state()
    calls = []
    data = {"player_stats": pd.DataFrame({"season": [2021, 2022, 2023, 2024, 2025]})}
    panel_summary = {
        "core_refresh_ok": False,
        "roster_refresh_warning": False,
        "team_switch": {"contexts_failed": 1},
        "teammate_exposure": {"contexts_failed": 0},
    }

    monkeypatch.setattr(admin, "load_profiles", lambda: {"production": {"source_schema": "AI_Source"}})
    monkeypatch.setattr(admin, "profile_url", lambda _profile: "postgresql://test")
    monkeypatch.setattr(admin, "load_all_data", lambda *args, **kwargs: data)
    monkeypatch.setattr(admin, "_seasons", lambda _data: [2021, 2022, 2023, 2024, 2025])
    monkeypatch.setattr(admin, "_future_performance_training_seasons", lambda _years: ([], [], []))
    monkeypatch.setattr(admin, "_refresh_causal_panels_before_candidate", lambda *args, **kwargs: panel_summary)
    monkeypatch.setattr(
        causal_training,
        "train_causal_attribution_candidate",
        lambda *args, **kwargs: calls.append("must_not_run"),
    )
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)

    admin._causal_model_training_worker("production", "tester", None)

    assert calls == []
    assert admin.STATE.causal_model_job["status"] == "failed"
    assert "Refresh delle coorti principali non completato" in admin.STATE.causal_model_job["error"]
    assert admin.STATE.causal_model_job["output"]["panel_refresh"] == panel_summary
    _reset_state()


def test_causal_model_admin_removes_separate_refresh_and_diagnostic_controls():
    static_root = Path(admin.__file__).with_name("static")
    html = (static_root / "index.html").read_text(encoding="utf-8")
    javascript = (static_root / "app.js").read_text(encoding="utf-8")

    for control in (
        "causal-refresh-team-switch",
        "causal-refresh-teammate",
        "causal-refresh-roster-context",
        "causal-teammate-diagnose",
    ):
        assert control not in html
        assert control not in javascript
    assert "Valida / crea candidate" in html
    assert "aggiorna automaticamente le coorti persistite" in html
    assert "causalButtons=" not in javascript




def test_data_onboarding_connect_denial_stops_before_refresh_or_candidate_steps(monkeypatch):
    _reset_state()
    calls = []

    class DeniedEngine:
        def connect(self):
            calls.append("connect")
            raise RuntimeError('permission denied for database "hoopmetrics"')

        def dispose(self):
            calls.append("dispose")

    monkeypatch.setattr(admin, "load_profiles", lambda: {
        "production": {"source_schema": "AI_Source", "database": "hoopmetrics", "user": "hm_admin"}
    })
    monkeypatch.setattr(admin, "profile_url", lambda _name: "postgresql://test")
    monkeypatch.setattr(admin, "get_engine", lambda _url: DeniedEngine())
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)
    monkeypatch.setattr(admin, "_apply_onboarding_sql_contract", lambda *_args: calls.append("apply_contract"))
    monkeypatch.setattr(admin, "load_all_data", lambda *_args, **_kwargs: calls.append("load_data"))
    monkeypatch.setattr(admin, "_onboarding_run_model_step", lambda **_kwargs: calls.append("candidate_step"))

    admin._run_data_onboarding([2025], False, "production", "tester")

    assert calls == ["connect", "dispose"]
    assert admin.DATA_ONBOARDING_JOB["status"] == "failed"
    assert "permission denied for database" in admin.DATA_ONBOARDING_JOB["error"]
    assert 'GRANT CONNECT ON DATABASE "hoopmetrics" TO "hm_admin";' in admin.DATA_ONBOARDING_JOB["error"]
    _reset_state()


def test_database_connect_failure_message_identifies_only_the_profile_role():
    detail = admin._database_connect_failure_detail(
        RuntimeError('permission denied for database "hoopmetrics"'),
        {"database": "hoopmetrics", "user": "hm_admin", "password": "do-not-display"},
        "production",
    )
    assert "CONNECT" in detail
    assert '"hoopmetrics"' in detail
    assert '"hm_admin"' in detail
    assert "GRANT CONNECT ON DATABASE" in detail
    assert "do-not-display" not in detail


def test_causal_candidate_worker_does_not_materialize_candidate_when_cohort_gates_fail(monkeypatch):
    _reset_state()
    data = {"player_stats": pd.DataFrame({"season": [2021, 2022, 2023, 2024, 2025]})}
    validation = {
        "gate_failures": ["insufficient_validated_context_season_cohorts"],
        "temporal_folds": 2,
        "validated_context_season_cohorts": 0,
    }
    panel_summary = {
        "core_refresh_ok": True,
        "roster_refresh_warning": False,
        "team_switch": {"contexts_refreshed": 1, "rows_written": 25},
        "teammate_exposure": {"contexts_refreshed": 1, "rows_written": 10},
        "roster_context_experimental": {"contexts_refreshed": 1, "rows_written": 0},
    }

    monkeypatch.setattr(admin, "load_profiles", lambda: {"production": {"source_schema": "AI_Source"}})
    monkeypatch.setattr(admin, "profile_url", lambda _profile: "postgresql://test")
    monkeypatch.setattr(admin, "load_all_data", lambda *args, **kwargs: data)
    monkeypatch.setattr(admin, "_seasons", lambda _data: [2021, 2022, 2023, 2024, 2025])
    monkeypatch.setattr(admin, "_future_performance_training_seasons", lambda _years: ([], [], []))
    monkeypatch.setattr(admin, "_refresh_causal_panels_before_candidate", lambda *args, **kwargs: panel_summary)
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "basketball_ai.causal_model.training.train_causal_attribution_candidate",
        lambda *args, **kwargs: {
            "candidate_created": False,
            "candidate_id": None,
            "candidate_dir": None,
            "artifact": {"promotion_gate_passed": False, "model_version": "1.0.0"},
            "validation": validation,
            "gate_failures": validation["gate_failures"],
        },
    )

    admin._causal_model_training_worker("production", "tester", None)

    assert admin.STATE.causal_model_job["status"] == "validation_failed"
    assert admin.STATE.causal_model_job["output"]["candidate_created"] is False
    assert admin.STATE.causal_model_job["output"]["promotion_gate_passed"] is False
    assert admin.STATE.causal_model_job["output"]["gate_failures"] == validation["gate_failures"]
    assert "Candidate NON creata" in admin.STATE.causal_model_job["message"]
    _reset_state()




def test_ai_source_contracts_grant_database_connect_separately_from_table_access():
    data_dir = Path(admin.__file__).parents[1] / "data"
    source_sql = (data_dir / "ai_source_full.sql").read_text(encoding="utf-8")
    serving_sql = (data_dir / "ai_scenario_serving.sql").read_text(encoding="utf-8")
    for contract in (source_sql, serving_sql):
        assert "GRANT CONNECT ON DATABASE %I TO %I" in contract
        assert "current_database()" in contract
        assert "'hm_admin'" in contract
        assert "'hm_local_workers'" in contract
    assert "GRANT SELECT ON TABLE" in source_sql
    assert "GRANT EXECUTE ON PROCEDURE" in serving_sql




def test_full_onboarding_start_handler_is_bound_before_status_render_and_has_status_label():
    javascript = (Path(admin.__file__).with_name("static") / "app.js").read_text(encoding="utf-8")
    html = (Path(admin.__file__).with_name("static") / "index.html").read_text(encoding="utf-8")
    start = javascript.index("async function renderModelReleases(){")
    end = javascript.index("\nasync function ", start + 10)
    function_body = javascript[start:end]
    handler_pos = function_body.index("onboardingStartButton.onclick=async()=>{")
    first_fetch_pos = function_body.index("const data=await api('/admin-api/model-releases')")
    render_pos = function_body.index("const renderOnboardingJob=current=>{")
    first_render_pos = function_body.index("renderOnboardingJob(onboardingJob);")
    status_pos = function_body.index("const statusLabel=onboardingStatusLabels[current.status]")
    assert handler_pos < first_fetch_pos < render_pos < first_render_pos
    assert status_pos > render_pos
    start_pos = html.index('id="data-onboarding-start"')
    assert 'type="button"' in html[start_pos-40:start_pos+100]
    assert 'href="/assets/app.css?v=2.7.5"' in html
    app_state = javascript[:javascript.index("const $=")]
    assert "dataOnboardingTimer:null" in app_state
    navigate_start = javascript.index("async function navigate(page)")
    navigate_end = javascript.index("function kpi(", navigate_start)
    navigate_body = javascript[navigate_start:navigate_end]
    assert "clearTimeout(App.dataOnboardingTimer)" in navigate_body
    assert "App.dataOnboardingTimer=null" in navigate_body



def test_model_release_promotion_passes_selected_candidate_id(monkeypatch, tmp_path):
    selected = {}

    def fake_promote(root, model, candidate_id=None):
        selected.update(root=Path(root), model=model, candidate_id=candidate_id)
        return {"promoted": True, "model": model, "version": "1.18"}

    monkeypatch.setattr(admin, "MODEL_ROOT", tmp_path / "models")
    monkeypatch.setattr(admin, "promote_model", fake_promote)
    monkeypatch.setattr(admin, "_restart_inference_api", lambda: {"ok": True})
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)

    response = admin.promote_auxiliary_model(
        "bb-rating",
        admin.ConfirmPayload(confirm=True, candidate_id="candidate-1"),
        {"username": "admin", "role": "admin", "token": "test"},
    )

    assert selected == {
        "root": tmp_path / "models",
        "model": "bb-rating",
        "candidate_id": "candidate-1",
    }
    assert response["promoted"] is True
    assert response["api_restart"]["ok"] is True


def test_api_prefers_managed_bb_rating_release_over_legacy_sibling(monkeypatch, tmp_path):
    from basketball_ai.api.main import _load_bb_rating_uncertainty
    from basketball_ai.bb_rating.uncertainty import BBRatingUncertainty

    monkeypatch.delenv("BB_RATING_UNCERTAINTY_PATH", raising=False)
    production_model_dir = tmp_path / "production"
    production_model_dir.mkdir()
    managed = tmp_path / "bb_rating_calibration" / "bb_rating_uncertainty.json"
    managed.parent.mkdir()
    managed.write_text('{"source": "managed"}', encoding="utf-8")
    legacy = tmp_path / "bb_rating_uncertainty.json"
    legacy.write_text('{"source": "legacy"}', encoding="utf-8")

    monkeypatch.setattr(
        BBRatingUncertainty,
        "from_file",
        classmethod(lambda cls, path: {"loaded_path": Path(path)}),
    )

    loaded = _load_bb_rating_uncertainty(str(production_model_dir))

    assert loaded["loaded_path"] == managed


def test_causal_panel_refresh_endpoint_uses_canonical_bb_rating_and_audit(monkeypatch):
    from types import SimpleNamespace
    payload = admin.CausalPanelRefreshPayload(
        kind="team_switch", league="ITA1", competition="RS", through_season=2025
    )
    monkeypatch.setattr(admin.STATE, "data", {
        "player_stats": object(), "league_dict": {1: {"league_key": "ITA1"}},
        "players": object(), "leagues": object(),
    })
    monkeypatch.setattr(admin.STATE, "active_profile", "production")
    monkeypatch.setattr(admin, "BBRatingEngine", lambda *args, **kwargs: object())
    monkeypatch.setattr(admin, "ChatScenarioEngine", lambda *args, **kwargs: SimpleNamespace(
        refresh_team_switch_causal_panel=lambda *args, **kwargs: {"status": "complete", "rows": 120}
    ))
    monkeypatch.setattr(admin, "StrictProductionEnsembleModel", lambda: object())
    monkeypatch.setattr(admin, "get_engine", lambda url: object())
    monkeypatch.setattr(admin, "profile_url", lambda name: "postgresql+psycopg://test")
    audit = []
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: audit.append(args))
    result = admin.refresh_causal_panel(payload, {"username": "admin", "role": "admin", "token": "test"})
    assert result["status"] == "complete"
    assert result["kind"] == "team_switch"
    assert audit and audit[0][1] == "causal_panel_refresh"



def test_roster_context_refresh_endpoint_and_bulk_payload_are_supported(monkeypatch):
    from types import SimpleNamespace

    payload = admin.CausalPanelRefreshPayload(
        kind="roster_context", league="ITA1", competition="RS", through_season=2025
    )
    bulk_payload = admin.CausalPanelBulkRefreshPayload(kind="roster_context")
    assert bulk_payload.kind == "roster_context"

    monkeypatch.setattr(admin.STATE, "data", {
        "player_stats": object(), "league_dict": {1: {"league_key": "ITA1"}},
        "players": object(), "leagues": object(),
    })
    monkeypatch.setattr(admin.STATE, "active_profile", "production")
    monkeypatch.setattr(admin, "BBRatingEngine", lambda *args, **kwargs: object())
    monkeypatch.setattr(admin, "ChatScenarioEngine", lambda *args, **kwargs: SimpleNamespace(
        refresh_roster_context_causal_panel=lambda *args, **kwargs: {
            "status": "refreshed", "rows": 24, "source_type": "roster_context",
        }
    ))
    monkeypatch.setattr(admin, "StrictProductionEnsembleModel", lambda: object())
    monkeypatch.setattr(admin, "get_engine", lambda url: object())
    monkeypatch.setattr(admin, "profile_url", lambda name: "postgresql+psycopg://test")
    audit = []
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: audit.append(args))

    result = admin.refresh_causal_panel(
        payload, {"username": "admin", "role": "admin", "token": "test"}
    )
    assert result["ok"] is True
    assert result["kind"] == "roster_context"
    assert result["source_type"] == "roster_context"
    assert result["rows"] == 24
    assert audit and audit[0][1] == "causal_panel_refresh"


def test_causal_refresh_contexts_enumerate_all_league_competitions(monkeypatch):
    data = {
        "player_stats": pd.DataFrame([
            {"league_id": 1, "league_key": "ITA1", "competition": "RS", "season": 2022},
            {"league_id": 1, "league_key": "ITA1", "competition": "RS", "season": 2023},
            {"league_id": 1, "league_key": "ITA1", "competition": "RS", "season": 2024},
            {"league_id": 1, "league_key": "ITA1", "competition": "PO", "season": 2022},
            {"league_id": 1, "league_key": "ITA1", "competition": "PO", "season": 2023},
            {"league_id": 2, "league_key": "ITA2", "competition": "RS", "season": 2022},
            {"league_id": 2, "league_key": "ITA2", "competition": "RS", "season": 2023},
            {"league_id": 2, "league_key": "ITA2", "competition": "RS", "season": 2024},
        ])
    }
    monkeypatch.setattr(admin, "_season_lifecycle", lambda: {
        "2022": {"status": "complete"},
        "2023": {"status": "complete"},
        "2024": {"status": "in_progress"},
    })

    contexts = admin._causal_refresh_contexts(data)
    actual = {(row["league"], row["competition"]): row["through_season"] for row in contexts}
    assert actual == {("ITA1", "RS"): 2023, ("ITA1", "PO"): 2023, ("ITA2", "RS"): 2023}
    assert len(contexts) == 3


def test_schedule_validation_accepts_all_or_multiple_leagues_without_competition():
    all_leagues = admin._validate_schedule_parameters(
        "refresh_scenario_serving", {"season": 2025, "leagues": ["ALL"]}
    )
    assert all_leagues == {"season": 2025, "leagues": ["ALL"]}

    selected = admin._validate_schedule_parameters(
        "refresh_training_serving", {"season": "2024", "leagues": ["ita1", "ita2", "ITA1"]}
    )
    assert selected == {"season": 2024, "leagues": ["ITA1", "ITA2"]}
    assert "competition" not in selected

    with pytest.raises(HTTPException) as missing:
        admin._validate_schedule_parameters("refresh_scenario_serving", {"season": 2025})
    assert "Seleziona Tutte" in missing.value.detail
    with pytest.raises(HTTPException) as mixed_all:
        admin._validate_schedule_parameters(
            "refresh_training_serving", {"season": 2025, "leagues": ["ALL", "ITA1"]}
        )
    assert "'ALL' non può" in mixed_all.value.detail


def test_scheduled_refresh_expands_selected_leagues_to_every_available_competition(monkeypatch):
    calls = []

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def execute(self, statement, parameters):
            calls.append((str(statement), dict(parameters)))

    class FakeEngine:
        def begin(self):
            return FakeConnection()

    engine = FakeEngine()
    contexts = [("ITA1", "RS"), ("ITA1", "PO"), ("ITA2", "RS")]
    monkeypatch.setattr(admin, "_scheduler_engine", lambda: engine)
    monkeypatch.setattr(admin, "_available_source_contexts", lambda _: contexts)

    status, result = admin._execute_scheduled_task(
        "refresh_scenario_serving", {"season": 2025, "leagues": ["ITA1"]}, "admin"
    )
    assert status == "complete"
    assert result["contexts_total"] == 2
    assert result["contexts_completed"] == 2
    assert result["contexts_failed"] == 0
    assert {(row["league"], row["competition"]) for row in result["operations"]} == {
        ("ITA1", "RS"), ("ITA1", "PO")
    }
    assert {parameters["competition"] for _, parameters in calls} == {"RS", "PO"}


def test_model_release_buttons_use_node_list_and_cancel_jobs_are_exposed():
    static = Path(admin.STATIC_ROOT)
    js = (static / "app.js").read_text(encoding="utf-8")
    future_js = (static / "future_performance_ui.js").read_text(encoding="utf-8")
    assert "$('.release-promote').forEach" in js
    assert "$('.release-rollback').forEach" in js
    assert not any(line.strip().startswith("$('.release-promote').forEach") for line in js.splitlines())
    assert not any(line.strip().startswith("$('.release-rollback').forEach") for line in js.splitlines())
    assert "candidate_id:item.candidate?.id" in js
    assert "/admin-api/jobs/training/cancel" in js
    assert "/admin-api/jobs/bb-rating/cancel" in js
    assert "/admin-api/jobs/bb-rating-prediction/cancel" in js
    assert "/admin-api/jobs/future-performance/cancel" in future_js


def test_helpers_and_static_assets(monkeypatch, tmp_path):
    _reset_state()
    data = _data()
    assert admin._seasons(data) == [2021, 2022, 2023, 2024, 2025]
    assert admin._competitions(data) == ["RS"]
    summary = admin._summary(data)
    assert summary["player_rows"] == 5
    assert summary["season_min"] == 2021
    assert summary["season_max"] == 2025
    assert admin._summary(None) == {}

    monkeypatch.setattr(admin, "load_profiles", lambda: {"production": {"password": "secret"}})
    assert "secret" not in admin._safe_error(RuntimeError("password secret leaked"))

    monkeypatch.setattr(admin, "get_promotion_status", lambda _: {"production": {"run_id": "run-1"}, "candidate": None, "previous": None, "history": []})
    assert admin._registry()["production"]["run_id"] == "run-1"
    monkeypatch.setattr(admin, "get_promotion_status", lambda _: (_ for _ in ()).throw(RuntimeError("bad registry")))
    assert admin._registry()["production"] is None

    quality = admin._candidate_quality(
        {
            "backtest": {
                "overall": {"rmse": 1.1, "mae": 0.9, "r2": 0.5, "interval_coverage": 0.9, "n": 42},
                "folds": [{"valid": True, "target_season": 2025, "rmse": 1.2}],
                "by_competition": {"RS": {"n": 42}},
            }
        }
    )
    assert quality["competitions"] == 1
    assert quality["folds"][0]["target_season"] == 2025

    audit_path = tmp_path / "audit.log"
    audit_path.write_text('{"ts":"now","action":"login","actor":"admin"}\ninvalid\n', encoding="utf-8")
    monkeypatch.setattr(admin, "AUDIT_LOG_FILE", audit_path)
    assert admin._audit_rows(20)[0]["action"] == "login"

    html = (admin.STATIC_ROOT / "index.html").read_text(encoding="utf-8")
    css = (admin.STATIC_ROOT / "app.css").read_text(encoding="utf-8")
    js = (admin.STATIC_ROOT / "app.js").read_text(encoding="utf-8")
    enter_start = js.index("async function enterBackOffice(user){")
    enter_end = js.index("function updateClock()", enter_start)
    enter_body = js[enter_start:enter_end]
    assert enter_body.index("await navigate('overview')") < enter_body.index("api('/admin-api/auto-load'")
    assert "if(App.user===user&&App.page==='overview')await navigate('overview')" in enter_body
    assert "keepAlive:true" in enter_body
    assert "function scrollPageToTop()" in js
    navigate_start = js.index("async function navigate(page){")
    navigate_end = js.index("function kpi(", navigate_start)
    navigate_body = js[navigate_start:navigate_end]
    assert "mountTemplate(page);" in navigate_body
    assert "scrollPageToTop();" in navigate_body
    api_start = js.index("async function api(path,options={}){")
    api_end = js.index("function showLogin()", api_start)
    api_body = js[api_start:api_end]
    assert "const {keepAlive=false,...requestOptions}=options;" in api_body
    assert "if(!keepAlive)App.controllers.add(controller);" in api_body
    assert "if(!requestOptions.signal&&!keepAlive)fetchOptions.signal=controller.signal;" in api_body
    assert 'src="/assets/app.js?v=2.7.5"' in html
    assert 'class="dashboard-footer"' not in html
    assert "Stati e percentuali provengono dalle API operative." not in html
    assert "<footer>© AI Model Control Center v2.6.0</footer>" in html
    assert "Attività modello" in html
    assert "Salute del sistema" in html
    future_page_start = html.index('<template id="page-future-performance">')
    future_page_end = html.index("</template>", future_page_start)
    future_page = html[future_page_start:future_page_end]
    assert "<h1>Player Future Performance</h1>" in future_page
    assert 'class="page-title-with-icon"' not in future_page
    assert 'future-performance-icon-svg' not in future_page
    assert ".page-title-icon" not in css

    sidebar_start = html.index('<button class="nav-item" data-page="future-performance">')
    sidebar_end = html.index("</button>", sidebar_start)
    sidebar_item = html[sidebar_start:sidebar_end]
    assert '<svg viewBox="0 0 24 24"' in sidebar_item
    model_registry_label_start = html.index('<div class="eyebrow dashboard-section-eyebrow"><i class="ph ph-git-branch"')
    model_registry_label_end = html.index("</div>", model_registry_label_start)
    assert "MODEL REGISTRY" in html[model_registry_label_start:model_registry_label_end]
    system_health_label_start = html.index('<div class="eyebrow dashboard-section-eyebrow"><i class="ph ph-heartbeat"')
    system_health_label_end = html.index("</div>", system_health_label_start)
    assert "SYSTEM HEALTH" in html[system_health_label_start:system_health_label_end]
    future_label_start = html.index('<div class="eyebrow">FUTURE PERFORMANCE</div>', html.index("dashboard-bottom-cards"))
    future_label_end = html.index("</div>", future_label_start)
    future_label = html[future_label_start:future_label_end]
    assert "<svg" not in future_label
    assert "<i " not in future_label
    assert "Forecast statistico" in html[future_label_end:future_label_end + 80]
    assert "future-performance-overview-icon" not in html
    assert ".dashboard-v2 .dashboard-section-eyebrow i" in css
    assert ".dashboard-v2 .dashboard-section-eyebrow svg" not in css
    assert 'href="/assets/app.css?v=2.7.5"' in html
    # Phosphor files live under STATIC_ROOT/assets/phosphor, while STATIC_ROOT is mounted at /assets.
    assert 'href="/assets/assets/phosphor/regular/style.css"' in html
    assert 'href="/assets/assets/phosphor/fill/style.css"' in html
    assert "Come funziona" in html
    assert "Caricato automaticamente dal DB" in html
    assert "Ricarica da PostgreSQL" in js
    assert "Dati e snapshot" in html
    assert "Model Registry" not in html
    assert 'id="page-training"' not in html
    assert 'id="page-backtests"' not in html
    assert 'id="page-registry"' not in html
    assert "Model Releases" in html
    assert 'id="causal-model-train"' in html
    assert 'id="release-causal-attribution"' in html
    assert "/admin-api/causal-model/train" in js
    assert "/admin-api/causal-model/cancel" in js
    assert "causal-attribution" in js
    assert "bb-rating-prediction" in js
    assert "MAE baseline" in js
    assert "Cause del rifiuto" in js
    assert "Segmenti con regressione" in js
    assert "admin-api/auto-load" in js
    assert "async function enterBackOffice" in js
    assert "await enterBackOffice(s.user)" in js
    assert "await enterBackOffice(d.user)" in js
    assert "Prediction 1–100 calibration" not in html
    # DOM iteration must use $$ (querySelectorAll), not $ (querySelector).
    mount_template = js[js.index("function mountTemplate"):js.index("async function navigate")]
    assert "$$('.admin-only',root).forEach" in mount_template
    assert "$$('.jump',root).forEach" in mount_template
    assert "));$('.admin-only',root).forEach" not in mount_template
    assert ";$('.jump',root).forEach" not in mount_template

    assert "Native Prediction Model (0–10)" not in html
    assert "data-model=\"prediction\"" not in html
    assert "renderModelReleases" in js
    assert "/admin-api/model-releases" in js
    assert "BB-Rating" in html
    assert 'id="diag-team-search"' in html
    assert 'id="diag-team"' in html
    assert "bb-rating-calibrate" in html
    assert "--sidebar" in css
    assert "renderOverview" in js
    assert "renderBBRating" in js
    assert "/admin-api/bb-rating" in js
    assert "AbortController" in js
    assert "$('.diag-run').forEach" in js
    assert "\n    running++; $('.diag-run').forEach" not in js
    assert "App.controllers.forEach" in js
    future_js = (admin.STATIC_ROOT / "future_performance_ui.js").read_text(encoding="utf-8")
    assert "renderGeneration" in future_js
    assert "page.isConnected" in future_js
    assert "const setHtml" in future_js
    assert "streamlit" not in (html + css + js).lower()
    assert admin.healthz() == {"status": "ok"}
    response = admin.index()
    assert response.status_code == 200
    assert b"Model Releases" in response.body



    assert 'data-page="ai-jobs"' in html
    assert 'id="page-ai-jobs"' in html
    assert "if(page==='ai-jobs')await renderAiJobs()" in js
    assert "/admin-api/bb-rating-prediction/train" in js
    assert "/admin-api/bb-rating/calibrate" in js
    assert "/admin-api/future-performance/train" in future_js
    assert '"AI_Source"."AIModelScheduledJob"' in (Path(admin.__file__).parents[1] / "data" / "ai_scenario_serving.sql").read_text(encoding="utf-8")
    assert "/admin-api/scheduler/jobs" in js
    assert "refresh_context_seasonal" in js
    jobs_start = html.index('<template id="page-ai-jobs">')
    jobs_end = html.index("</template>", jobs_start)
    jobs_page = html[jobs_start:jobs_end]
    assert "<h1>Pianificazione</h1>" in jobs_page
    assert "Pianificazione AI_Model" not in jobs_page
    assert '<h2>BB Prediction Model</h2>' not in jobs_page
    assert '<h2>Calibrazione BB-Rating</h2>' not in jobs_page
    assert '<h2>Future Performance</h2>' not in jobs_page
    assert 'id="ai-job-prediction-run"' not in jobs_page
    assert 'id="ai-job-rating-run"' not in jobs_page
    assert 'id="ai-job-future-run"' not in jobs_page
    assert "Pianificazioni ricorrenti" in jobs_page
    assert 'id="ai-schedule-all-leagues"' in jobs_page
    assert 'name="schedule_league"' in js
    assert ("$" * 2 + "('input[name=\"schedule_league\"]',leagueOptions).forEach") in js
    assert "loadScheduleOptions(true)" in js
    assert 'name="competition"' not in jobs_page
    assert 'name="league"' not in jobs_page
    assert "/admin-api/scheduler/options" in js
    releases_start = html.index('<template id="page-model-releases">')
    releases_end = html.index("</template>", releases_start)
    releases_page = html[releases_start:releases_end]
    causal_heading = releases_page.index("<h2>Causal Attribution Model</h2>")
    causal_panel_start = releases_page.rfind('<section class="panel">', 0, causal_heading)
    causal_panel_end = releases_page.index("</section>", causal_heading)
    causal_panel = releases_page[causal_panel_start:causal_panel_end]
    assert "<h2>Refresh pannelli causali</h2>" not in releases_page
    assert 'id="causal-maintenance"' not in causal_panel
    assert "Valida / crea candidate" in causal_panel
    assert "aggiorna automaticamente le coorti persistite" in causal_panel
    for control_id in (
        "causal-refresh-team-switch", "causal-refresh-teammate",
        "causal-refresh-roster-context", "causal-refresh-cancel",
        "causal-refresh-progress", "causal-refresh-result", "causal-teammate-diagnose",
        "causal-teammate-diagnostics-result", "causal-teammate-diagnostic-download",
    ):
        assert f'id="{control_id}"' not in causal_panel
        assert control_id not in js
    assert "/admin-api/causal-model/train" in js
    assert "/admin-api/causal-model/cancel" in js



def test_teammate_support_diagnostics_endpoint_and_csv_download(monkeypatch):
    report_bytes = b"teammate_global_id,league_key,competition,transition_seasons,first_transition_season,last_transition_season,status\\n"
    summary = {
        "panel_rows": 100, "groups_total": 2, "groups_raw_support_passed": 0,
        "groups_diagnostics_evaluated": 0, "groups_with_statistical_gates_passed": 0,
        "status_counts": {"insufficient_treated_control_support": 2},
        "missingness_by_field": {
            "missing_team_strength_pre_rows": {"rows": 90, "percent": 90.0},
        },
    }
    monkeypatch.setattr(admin.STATE, "active_profile", "production")
    monkeypatch.setattr(
        admin, "_build_teammate_support_diagnostics",
        lambda profile: {"summary": summary, "csv_bytes": report_bytes},
    )
    audit = []
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: audit.append(args))
    admin.CAUSAL_SUPPORT_REPORTS.clear()

    result = admin.run_teammate_support_diagnostics({"username": "analyst", "role": "analyst"})
    assert result["ok"] is True
    assert result["summary"] == summary
    assert result["download_url"].endswith(".csv")
    report_id = result["report_id"]
    response = admin.download_teammate_support_diagnostics_csv(
        report_id, {"username": "analyst", "role": "analyst"}
    )
    assert response.body == report_bytes
    assert "text/csv" in response.media_type
    assert audit and audit[0][1] == "teammate_exposure_support_diagnostics"


def test_causal_bulk_refresh_cancel_requests_cooperative_stop(monkeypatch):
    admin.CAUSAL_REFRESH_CANCEL_EVENT.clear()
    with admin.CAUSAL_REFRESH_LOCK:
        admin.CAUSAL_REFRESH_JOB.update(
            status="running", kind="team_switch", cancel_requested=False,
            progress=20, message="In corso",
        )
    audit = []
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: audit.append(args))
    try:
        result = admin.cancel_causal_panel_refresh_all(
            {"username": "admin", "role": "admin", "token": "test"}
        )
        assert result["ok"] is True
        assert result["status"] == "cancellation_requested"
        assert admin.CAUSAL_REFRESH_CANCEL_EVENT.is_set()
        assert result["job"]["cancel_requested"] is True
        assert audit and audit[-1][1] == "causal_panel_refresh_all_cancel_requested"
    finally:
        admin.CAUSAL_REFRESH_CANCEL_EVENT.clear()
        with admin.CAUSAL_REFRESH_LOCK:
            admin.CAUSAL_REFRESH_JOB.update(
                status="idle", kind=None, cancel_requested=False, progress=0,
                message="Nessun refresh causale eseguito.", results=[], summary=None,
                error=None, started_at=None, finished_at=None,
            )


def test_causal_bulk_refresh_worker_stops_at_safe_context_boundary(monkeypatch):
    from types import SimpleNamespace

    contexts = [
        {"league_id": i, "league": f"ITA{i}", "competition": "RS", "through_season": 2025}
        for i in range(1, 4)
    ]
    calls = []

    class FakeScenarioEngine:
        def refresh_team_switch_causal_panel(self, *_args, **_kwargs):
            calls.append("context")
            admin.CAUSAL_REFRESH_CANCEL_EVENT.set()
            return {"status": "refreshed", "rows": 3}

    admin.CAUSAL_REFRESH_CANCEL_EVENT.clear()
    monkeypatch.setattr(admin, "_causal_refresh_contexts", lambda _data: contexts)
    monkeypatch.setattr(admin, "BBRatingEngine", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(admin, "ChatScenarioEngine", lambda *_args, **_kwargs: FakeScenarioEngine())
    monkeypatch.setattr(admin, "StrictProductionEnsembleModel", lambda: object())
    monkeypatch.setattr(admin, "get_engine", lambda _url: SimpleNamespace(dispose=lambda: None))
    monkeypatch.setattr(admin, "profile_url", lambda _profile: "postgresql+psycopg://test")
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)
    with admin.CAUSAL_REFRESH_LOCK:
        admin.CAUSAL_REFRESH_JOB.update(
            status="queued", kind="team_switch", progress=0, cancel_requested=False,
            message="Refresh globale accodato.", results=[], summary=None, error=None,
            started_at=admin._utcnow(), finished_at=None,
        )
    try:
        admin._run_causal_panel_refresh_all(
            "team_switch", "admin", "production",
            {"player_stats": object(), "players": None, "leagues": None},
        )
        with admin.CAUSAL_REFRESH_LOCK:
            job = dict(admin.CAUSAL_REFRESH_JOB)
        assert len(calls) == 1
        assert job["status"] == "cancelled"
        assert job["summary"]["contexts_processed"] == 1
        assert job["progress"] < 100
    finally:
        admin.CAUSAL_REFRESH_CANCEL_EVENT.clear()
        with admin.CAUSAL_REFRESH_LOCK:
            admin.CAUSAL_REFRESH_JOB.update(
                status="idle", kind=None, cancel_requested=False, progress=0,
                message="Nessun refresh causale eseguito.", results=[], summary=None,
                error=None, started_at=None, finished_at=None,
            )


def test_bb_rating_status_reads_calibration_artifacts(monkeypatch, tmp_path):
    _reset_state()
    root = tmp_path / "models_saved"
    calibration = root / "bb_rating_calibration"
    calibration.mkdir(parents=True)
    (calibration / "bb_rating_calibration.json").write_text(
        json.dumps(
            {
                "calibration_version": "1.17",
                "bb_rating_version": "1.9",
                "dataset": {
                    "rows": 53625,
                    "players": 4337,
                    "season_min": 2018,
                    "season_max": 2026,
                    "leagues": ["ITA1"],
                    "competitions": ["RS", "PO", "TOT"],
                    "source_contract": "competition-v2:canonical",
                },
                "configuration": {"uncertainty_min_samples": 50},
                "validation_signals": {
                    "score_available_rate": 0.99,
                    "primary_context_share": 0.95,
                    "limited_context_share": 0.01,
                    "explainable_metric_count": 25,
                },
                "uncertainty_calibration": {
                    "status": "ready",
                    "training_target_seasons": [2019, 2020, 2021, 2022, 2023, 2024, 2025],
                    "excluded_target_seasons": [2026],
                    "training_rows": 49000,
                    "support": {
                        "available_exact_cells": 120,
                        "primary_exact_share": 0.91,
                    },
                },
                "uncertainty_validation": {
                    "selected_structure": {
                        "mean_interval_width_p90": 8.5,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (calibration / "bb_rating_uncertainty.json").write_text(
        json.dumps({"status": "fitted", "calibration_version": "1.17", "bb_rating_version": "1.9"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(admin, "MODEL_ROOT", root)
    result = admin._bb_rating_status()
    assert result["ready"] is True
    assert result["calibration_version"] == "1.17"
    assert result["bb_rating_version"] == "1.9"
    assert result["dataset"]["rows"] == 53625
    assert result["uncertainty"]["support"]["available_exact_cells"] == 120
    assert result["files"]["uncertainty"].endswith("bb_rating_uncertainty.json")


def test_bb_rating_calibration_start(monkeypatch, tmp_path):
    _reset_state()
    monkeypatch.setattr(admin, "MODEL_ROOT", tmp_path / "models_saved")
    with admin.STATE.lock:
        admin.STATE.active_profile = "production"

    class Executor:
        def __init__(self):
            self.submitted = []

        def submit(self, fn, *args):
            self.submitted.append((fn, args))

    executor = Executor()
    monkeypatch.setattr(admin.STATE, "bb_rating_executor", executor)
    monkeypatch.setattr(admin, "_utcnow", lambda: "now")
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)
    result = admin.start_bb_rating_calibration(
        {"username": "admin", "role": "admin", "token": "x"}
    )
    assert result["ok"] is True
    assert result["profile"] == "production"
    assert result["job"]["status"] == "queued"
    assert executor.submitted







def test_bb_rating_prediction_worker_writes_candidate_without_touching_production(monkeypatch, tmp_path):
    _reset_state()
    root = tmp_path / "models_saved"
    monkeypatch.setattr(admin, "MODEL_ROOT", root)
    monkeypatch.setattr(admin, "_utcnow", lambda: "now")
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)

    metadata = {
        "promotion_gate_passed": True,
        "oof_samples": 620,
        "overall_metrics": {"mae": 6.1, "rmse": 8.4},
        "scenario_metrics": [{"scenario": "same_context", "n": 400}],
        "target_seasons": [2022, 2023, 2024],
    }

    class FakeModel:
        def __init__(self, min_oof_samples):
            assert min_oof_samples == 500
            self.metadata = {}

        def fit(self, data, include_latest_target_season=False):
            assert data["source_contract"] == "canonical"
            assert include_latest_target_season is False
            return metadata

        def save(self, output_dir):
            output_dir.mkdir(parents=True, exist_ok=False)
            (output_dir / "bb_rating_future_model.joblib").write_bytes(b"model")
            (output_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            return {"model_version": "1.0"}

    import basketball_ai.bb_rating.future_prediction as model_module
    import basketball_ai.data.postgres_loader as loader
    monkeypatch.setattr(model_module, "BBRatingFuturePredictionModel", FakeModel)
    monkeypatch.setattr(loader, "load_all_data", lambda **kwargs: {"source_contract": "canonical"})
    import basketball_ai.admin_web.model_lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "validate_artifact", lambda *args: {"valid": True})

    admin._bb_rating_prediction_job_worker("production", "admin")

    job = admin.STATE.bb_rating_prediction_job
    assert job["status"] == "complete"
    assert job["output"]["oof_samples"] == 620
    assert job["output"]["mae"] == 6.1
    assert (root / "candidates" / "bb-rating-prediction" / job["candidate_id"] / "bb_rating_future_model.joblib").is_file()
    assert not (root / "bb_rating_future_prediction").exists()
    _reset_state()


def test_bb_rating_prediction_gate_failure_preserves_validation_diagnostics(monkeypatch, tmp_path):
    _reset_state()
    root = tmp_path / "models_saved"
    monkeypatch.setattr(admin, "MODEL_ROOT", root)
    monkeypatch.setattr(admin, "_utcnow", lambda: "now")
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)

    metadata = {
        "promotion_gate_passed": False,
        "oof_samples": 620,
        "oof_mae_after_calibration": 6.4,
        "oof_rmse_after_calibration": 8.7,
        "oof_baseline_mae": 5.8,
        "target_seasons": [2021, 2022, 2023, 2024],
        "walk_forward_target_seasons": [2022, 2023],
        "walk_forward_fold_count": 2,
        "minimum_walk_forward_target_seasons": 3,
        "segment_regressions": [
            {"dimension": "scenario", "group": "same_context", "n": 420, "mae": 7.3, "baseline_mae": 6.1}
        ],
        "under_supported_segments": [{"dimension": "scenario", "group": "league_transfer", "n": 12}],
        "scenario_metrics": {"same_context": {"n": 420, "mae": 7.3, "baseline_mae": 6.1}},
    }

    class GateFailModel:
        def __init__(self, min_oof_samples):
            assert min_oof_samples == 500
            self.metadata = {}

        def fit(self, data, include_latest_target_season=False):
            assert include_latest_target_season is False
            return metadata

    import basketball_ai.bb_rating.future_prediction as model_module
    import basketball_ai.data.postgres_loader as loader
    monkeypatch.setattr(model_module, "BBRatingFuturePredictionModel", GateFailModel)
    monkeypatch.setattr(loader, "load_all_data", lambda **kwargs: {"source_contract": "canonical"})

    admin._bb_rating_prediction_job_worker("production", "admin")

    job = admin.STATE.bb_rating_prediction_job
    assert job["status"] == "failed"
    assert job["stage"] == "Validation gates failed"
    assert "MAE modello 6.400" in job["error"]
    assert "baseline 5.800" in job["error"]
    assert "Solo 2 stagioni OOF" in job["error"]
    assert job["output"]["promotion_gate_passed"] is False
    assert job["output"]["segment_regression_count"] == 1
    assert job["output"]["segment_regressions"][0]["group"] == "same_context"
    assert not (root / "candidates" / "bb-rating-prediction").exists()
    _reset_state()


def test_bb_rating_prediction_worker_removes_candidate_when_training_fails(monkeypatch, tmp_path):
    _reset_state()
    root = tmp_path / "models_saved"
    monkeypatch.setattr(admin, "MODEL_ROOT", root)
    monkeypatch.setattr(admin, "_utcnow", lambda: "now")
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)

    class FailingModel:
        def __init__(self, min_oof_samples):
            pass

        def fit(self, *args, **kwargs):
            raise RuntimeError("walk-forward failed before artifact write")

    import basketball_ai.bb_rating.future_prediction as model_module
    import basketball_ai.data.postgres_loader as loader
    monkeypatch.setattr(model_module, "BBRatingFuturePredictionModel", FailingModel)
    monkeypatch.setattr(loader, "load_all_data", lambda **kwargs: {"source_contract": "canonical"})

    admin._bb_rating_prediction_job_worker("production", "admin")

    job = admin.STATE.bb_rating_prediction_job
    assert job["status"] == "failed"
    assert "walk-forward failed before artifact write" in job["error"]
    candidate_root = root / "candidates" / "bb-rating-prediction"
    assert not candidate_root.exists() or not list(candidate_root.iterdir())
    assert job["candidate_id"] is None
    assert job["output"] is None
    _reset_state()



def test_model_release_read_cleans_stale_candidate_only_when_idle(monkeypatch, tmp_path):
    _reset_state()
    root = tmp_path / "models_saved"
    stale = root / "candidates" / "bb-rating-prediction" / "20261018T175520Z-d99e8891"
    stale.mkdir(parents=True)
    monkeypatch.setattr(admin, "MODEL_ROOT", root)
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)

    removed = admin._cleanup_idle_incomplete_model_candidates()
    assert removed["bb-rating-prediction"] == ["20261018T175520Z-d99e8891"]
    assert not stale.exists()

    active = root / "candidates" / "bb-rating-prediction" / "active-job"
    active.mkdir(parents=True)
    with admin.STATE.lock:
        admin.STATE.bb_rating_prediction_job["status"] = "running"

    removed = admin._cleanup_idle_incomplete_model_candidates()
    assert "bb-rating-prediction" not in removed
    assert active.exists()
    _reset_state()


def test_bb_rating_prediction_start_queues_candidate_job(monkeypatch, tmp_path):
    _reset_state()
    monkeypatch.setattr(admin, "MODEL_ROOT", tmp_path / "models_saved")
    with admin.STATE.lock:
        admin.STATE.active_profile = "production"

    class Executor:
        def __init__(self):
            self.submitted = []

        def submit(self, fn, *args):
            self.submitted.append((fn, args))

    executor = Executor()
    monkeypatch.setattr(admin.STATE, "bb_rating_prediction_job_executor", executor)
    monkeypatch.setattr(admin, "_utcnow", lambda: "now")
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)
    result = admin.start_bb_rating_prediction(
        {"username": "admin", "role": "admin", "token": "x"}
    )
    assert result["ok"] is True
    assert result["profile"] == "production"
    assert result["job"]["status"] == "queued"
    assert executor.submitted
    assert executor.submitted[0][0] is admin._bb_rating_prediction_job_worker


def test_diagnostic_request_builds_whitelisted_payloads():
    prediction = admin._diagnostic_request(
        admin.DiagnosticPayload(
            model="bb_rating_prediction",
            player_global_id="p1",
            league="ita1",
            season=2025,
            competition="po",
        )
    )
    assert prediction == (
        "/api/v2/bb-rating-prediction/player",
        {
            "player_global_id": "p1",
            "source_season": 2025,
            "source_league": "ITA1",
            "source_competition": "PO",
            "target_league": "ITA1",
            "target_competition": "PO",
        },
    )
    bb = admin._diagnostic_request(
        admin.DiagnosticPayload(model="bb_rating", player_global_id="p1")
    )
    assert bb[0] == "/api/v2/bb-rating/player"
    assert bb[1]["include_history"] is True
    future = admin._diagnostic_request(
        admin.DiagnosticPayload(model="future_performance", player_global_id="p1")
    )
    assert future[0] == "/api/v2/future-performance/player"
    metric = admin._diagnostic_request(
        admin.DiagnosticPayload(model="metric_rating", player_global_id="p1")
    )
    assert metric[0] == "/api/v2/metric-rating/player-snapshot"
    assert metric[1]["metrics"] == ["RAPTOR", "LEBRON", "VORP"]


def test_diagnostic_assertions_validate_model_response():
    bb = admin._diagnostic_assertions(
        "bb_rating",
        {"ok": True, "body": {"bb_rating": 78, "history": [], "uncertainty": {}}},
    )
    assert all(check["ok"] for check in bb)
    future = admin._diagnostic_assertions(
        "future_performance",
        {"ok": True, "body": {"targets": {"PTS/36": {}}, "future_performance_version": "1.0"}},
    )
    assert all(check["ok"] for check in future)
    prediction = admin._diagnostic_assertions(
        "bb_rating_prediction",
        {"ok": True, "body": {"prediction": {
            "predicted_bb_rating": 78.0,
            "confidence_low_100": 68.0,
            "confidence_high_100": 88.0,
            "scenario": "same_context",
        }}},
    )
    assert all(check["ok"] for check in prediction)


def test_diagnostic_endpoint_uses_internal_api(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        admin,
        "_api_request",
        lambda path, payload: captured.update(path=path, payload=payload) or {
            "ok": True,
            "status": 200,
            "latency_ms": 42.5,
            "body": {"bb_rating": 82, "history": [], "uncertainty": {}},
        },
    )
    monkeypatch.setattr(admin, "_audit", lambda *args, **kwargs: None)
    result = admin.diagnostics_test(
        admin.DiagnosticPayload(model="bb_rating", player_global_id="p1", league="ITA1", season=2025),
        {"username": "admin", "role": "admin", "token": "x"},
    )
    assert result["overall_ok"] is True
    assert captured["path"] == "/api/v2/bb-rating/player"
    assert captured["payload"]["player_global_id"] == "p1"


def test_authentication_helpers_and_csrf(monkeypatch):
    monkeypatch.setattr(admin, "validate_session_token", lambda token: ("admin", "admin") if token == "good" else None)
    user = admin._user_from_request(_request({admin.SESSION_COOKIE: "good"}))
    assert user["username"] == "admin"
    with pytest.raises(HTTPException) as exc:
        admin._user_from_request(_request())
    assert exc.value.status_code == 401

    assert admin._operator({"username": "analyst", "role": "analyst", "token": "x"})["role"] == "analyst"
    with pytest.raises(HTTPException):
        admin._operator({"username": "viewer", "role": "viewer", "token": "x"})
    with pytest.raises(HTTPException):
        admin._admin({"username": "analyst", "role": "analyst", "token": "x"})

    req = _request({admin.CSRF_COOKIE: "csrf"})
    assert admin._csrf(req, "csrf", {"username": "admin", "role": "admin", "token": "x"})["username"] == "admin"
    with pytest.raises(HTTPException) as exc:
        admin._csrf(req, "wrong", {"username": "admin", "role": "admin", "token": "x"})
    assert exc.value.status_code == 403


def test_scenario_player_search_exposes_multiple_league_contexts():
    _reset_state()
    data = _data()
    data["players"].loc[0, "name"] = "Leandro Nicolas Bolmaro"
    data["players"].loc[0, "global_id"] = "174019"
    data["players"].loc[0, "current_league_key"] = "EL"
    data["players"].loc[0, "current_team_id"] = 2
    data["teams"].loc[0, "name"] = "Panathinaikos"
    data["teams"].loc[0, "global_id"] = "team-el"

    data["player_stats"]["player_global_id"] = "174019"
    data["player_stats"]["league_key"] = "EL"
    data["player_stats"]["team_id"] = 2
    data["player_stats"].loc[data["player_stats"].index[0], "league_key"] = "ITA1"
    data["player_stats"].loc[data["player_stats"].index[0], "team_id"] = 3
    data["player_stats"].loc[data["player_stats"].index[0], "competition"] = "RS"

    data["teams"] = pd.concat(
        [
            data["teams"],
            pd.DataFrame(
                [
                    {
                        "id": 3,
                        "global_id": "team-ita",
                        "name": "Virtus Bologna",
                        "league_id": 20,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    with admin.STATE.lock:
        admin.STATE.data = data

    result = admin.scenario_entities(
        entity="player",
        q="Bolmaro",
        limit=12,
        user={"username": "admin", "role": "admin", "token": "x"},
    )
    item = result["items"][0]
    assert item["league_keys"] == ["EL", "ITA1"]
    assert {context["league_key"] for context in item["contexts"]} == {"EL", "ITA1"}


def test_scenario_entity_endpoint_does_not_require_loaded_state(monkeypatch):
    _reset_state()
    expected = [{"selection_id": "1", "global_id": "p1", "name": "Player"}]
    monkeypatch.setattr(admin, "_scenario_entity_rows", lambda entity, q, limit: expected)

    result = admin.scenario_entities(
        entity="player",
        q="Player",
        limit=12,
        user={"username": "admin", "role": "admin", "token": "x"},
    )
    assert result["items"] == expected


def test_scenario_entity_lookup_uses_only_canonical_columns(monkeypatch):
    _reset_state()
    captured: list[tuple[str, dict[str, object]]] = []

    class Result:
        def __init__(self, rows):
            self._rows = rows

        def mappings(self):
            return self

        def all(self):
            return self._rows

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, statement, params):
            sql = str(statement)
            captured.append((sql, dict(params)))
            assert "text" not in statement._bindparams
            if '"Players"' in sql:
                return Result(
                    [
                        {
                            "id": 1,
                            "global_id": "p1",
                            "name": "Player",
                            "position": "PG",
                        }
                    ]
                )
            return Result(
                [
                    {
                        "id": 2,
                        "global_id": "t1",
                        "name": "Team",
                        "league_id": 10,
                    }
                ]
            )

    class Engine:
        def connect(self):
            return Connection()

    monkeypatch.setattr(admin, "load_profiles", lambda: {"production": {"source_schema": "AI_Source"}})
    monkeypatch.setattr(admin, "profile_url", lambda _: "postgresql+psycopg://test")
    monkeypatch.setattr(admin, "get_engine", lambda _: Engine())

    with admin.STATE.lock:
        admin.STATE.active_profile = "production"
        admin.STATE.data = None

    players = admin.scenario_entities(
        entity="player",
        q="Player",
        limit=12,
        user={"username": "admin", "role": "admin", "token": "x"},
    )
    teams = admin.scenario_entities(
        entity="team",
        q="Team",
        limit=12,
        user={"username": "admin", "role": "admin", "token": "x"},
    )

    assert players["items"][0]["global_id"] == "p1"
    assert teams["items"][0]["global_id"] == "t1"
    assert captured
    assert "current_league_key" not in captured[0][0]
    assert "current_team_id" not in captured[0][0]
    assert '"Players"' in captured[0][0]
    assert '"Teams"' in captured[1][0]
    assert "short_name" not in captured[1][0]
    assert "league_key" not in captured[1][0]


def test_scenario_entity_search_uses_loaded_dataset():
    _reset_state()
    data = _data()
    data["players"].loc[0, "name"] = "Leandro Nicolas Bolmaro"
    data["players"].loc[0, "global_id"] = "174019"
    data["players"].loc[0, "current_league_key"] = "EL"
    data["players"].loc[0, "current_team_id"] = 2
    data["teams"].loc[0, "name"] = "Virtus Bologna"
    data["teams"].loc[0, "global_id"] = "933060010445620088"
    data["teams"].loc[0, "short_name"] = "Virtus"

    with admin.STATE.lock:
        admin.STATE.active_profile = "production"
        admin.STATE.data = data

    players = admin.scenario_entities(
        entity="player",
        q="Bolmaro",
        limit=12,
        user={"username": "admin", "role": "admin", "token": "x"},
    )
    assert players["items"][0]["name"] == "Leandro Nicolas Bolmaro"
    assert players["items"][0]["global_id"] == "174019"
    assert players["items"][0]["identity_status"] == "canonical"
    assert players["items"][0]["current_team_global_id"] == "933060010445620088"
    assert players["items"][0]["current_team_name"] == "Virtus Bologna"

    teams = admin.scenario_entities(
        entity="team",
        q="Virtus",
        limit=12,
        user={"username": "admin", "role": "admin", "token": "x"},
    )
    assert teams["items"][0]["name"] == "Virtus Bologna"
    assert teams["items"][0]["global_id"] == "933060010445620088"
    assert teams["items"][0]["subtitle"] == "Virtus"


def test_scenario_proxy_passes_api_key(monkeypatch):
    monkeypatch.setenv("API_KEY", "internal-key")
    captured = {}

    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return b'{"scenario":"player_team","result":{"rating":7.1}}'

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["api_key"] = request.get_header("X-api-key")
        captured["payload"] = json.loads(request.data)
        assert timeout == 45.0
        return Response()

    monkeypatch.setattr(admin, "urlopen", fake_urlopen)
    response = admin._evaluate_scenario({"scenario": "player_team"})
    assert response["scenario"] == "player_team"
    assert captured["url"].endswith("/api/v2/scenarios/evaluate")
    assert captured["api_key"] == "internal-key"
    assert captured["payload"] == {"scenario": "player_team"}


def test_login_session_logout(monkeypatch):
    monkeypatch.setattr(admin, "check_credentials", lambda u, p: (True, {"role": "admin"}))
    monkeypatch.setattr(admin, "create_session_token", lambda u, r, ttl_days: "raw-token")
    response = admin.login(admin.LoginPayload(username="Admin", password="password"))
    assert response.status_code == 200
    assert admin.SESSION_COOKIE in response.headers.get("set-cookie", "")

    monkeypatch.setattr(admin, "check_credentials", lambda u, p: (False, {}))
    with pytest.raises(HTTPException) as exc:
        admin.login(admin.LoginPayload(username="Admin", password="bad"))
    assert exc.value.status_code == 401

    assert admin.session({"username": "admin", "role": "admin", "token": "x"})["authenticated"] is True
    revoked = []
    monkeypatch.setattr(admin, "revoke_session_token", lambda token: revoked.append(token))
    out = admin.logout(_request(), {"username": "admin", "role": "admin", "token": "x"})
    assert out.status_code == 200
    assert revoked == ["x"]


@pytest.mark.asyncio
async def test_security_headers():
    async def call_next(_):
        return Response("ok")

    response = await admin.security_headers(_request(), call_next)
    assert response.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]


def test_startup(monkeypatch):
    calls = []
    monkeypatch.setattr(admin, "ensure_default_admin", lambda: calls.append(True))
    admin.startup()
    assert calls == [True]


@pytest.mark.asyncio
async def test_overview(monkeypatch):
    _reset_state()
    data = _data()
    with admin.STATE.lock:
        admin.STATE.data = data
        admin.STATE.active_profile = "production"
        admin.STATE.summary = admin._summary(data)
        admin.STATE.summary["team_rows"] = max(1, admin.STATE.summary.get("team_rows", 0))
    monkeypatch.setattr(
        admin,
        "_registry",
        lambda: {
            "production": {"run_id": "prod-1"},
            "candidate": {"run_id": "cand-1", "backtest": {"overall": {"rmse": 1.0}, "folds": [], "by_competition": {}}},
            "previous": None,
            "history": [],
        },
    )
    monkeypatch.setattr(admin, "_probe", lambda path: {"ok": True, "status": 200, "body": {"status": "alive"}})
    monkeypatch.setattr(admin, "_probe_internal_health", lambda: {"ok": True, "status": 200, "body": {
        "status": "ok",
        "bb_rating_future_prediction_loaded": True,
        "bb_rating_future_prediction_version": "1.0",
    }})
    monkeypatch.setattr(admin, "_bb_rating_status", lambda: {"ready": True, "status": "ready"})
    monkeypatch.setattr(admin, "_future_performance_status", lambda: {"ready": True, "status": "ready"})
    result = await admin.overview({"username": "admin", "role": "admin", "token": "x"})
    assert result["database"] == "production"
    assert result["api"]["online"] is True
    assert all(row["status"] == "ok" for row in result["readiness"])


def test_profiles_and_save(monkeypatch):
    _reset_state()
    with admin.STATE.lock:
        admin.STATE.active_profile = "production"
    profiles_map = {
        "production": {
            "host": "host.docker.internal",
            "port": 5432,
            "database": "hoopmetrics",
            "user": "ai_model",
            "password": "secret",
            "source_schema": "ai_source",
            "ai_schema": "ai",
        }
    }
    monkeypatch.setattr(admin, "load_profiles", lambda: profiles_map)
    result = admin.profiles({"username": "admin", "role": "admin", "token": "x"})
    assert result["profiles"]["production"]["password"] == "••••••••"

    saved = {}
    monkeypatch.setattr(admin, "save_profile", lambda name, profile: saved.update(name=name, profile=profile))
    payload = admin.ProfilePayload(
        name="production",
        host="host.docker.internal",
        database="hoopmetrics",
        user="ai_model",
        password="",
    )
    out = admin.save_database_profile(payload, {"username": "admin", "role": "admin", "token": "x"})
    assert out["ok"] is True
    assert saved["profile"]["password"] == "secret"

    monkeypatch.setattr(admin, "load_profiles", lambda: {})
    with pytest.raises(HTTPException):
        admin.save_database_profile(payload, {"username": "admin", "role": "admin", "token": "x"})


@pytest.mark.asyncio
async def test_profile_test_and_load(monkeypatch):
    _reset_state()
    profile = {"source_schema": "ai_source"}
    monkeypatch.setattr(admin, "load_profiles", lambda: {"production": profile})
    monkeypatch.setattr(admin, "profile_url", lambda name: "postgresql://redacted")

    class Conn:
        def exec_driver_sql(self, sql):
            assert sql == "SELECT 1"

    class Context:
        def __enter__(self):
            return Conn()
        def __exit__(self, *args):
            return False

    class Engine:
        def connect(self):
            return Context()

    monkeypatch.setattr(admin, "get_engine", lambda url: Engine())
    tested = await admin.test_database_profile("production", {"username": "admin", "role": "admin", "token": "x"})
    assert tested["ok"] is True

    data = _data()
    received = {}

    def fake_load_all_data(url, schema, *, include_optional=None, purpose="analysis"):
        assert purpose == "training"
        received.update(url=url, schema=schema, include_optional=include_optional)
        return data

    monkeypatch.setattr(admin, "load_all_data", fake_load_all_data)
    monkeypatch.setattr(
        admin,
        "create_training_snapshot",
        lambda data, *, profile: {"snapshot_id": "snapshot-1", "profile": profile},
    )
    loaded = await admin.load_database_profile("production", {"username": "admin", "role": "admin", "token": "x"})
    assert loaded["summary"]["player_rows"] == 5
    assert admin.STATE.active_profile == "production"
    assert received["include_optional"] is False
    assert loaded["snapshot"]["snapshot_id"] == "snapshot-1"

    with pytest.raises(HTTPException):
        await admin.test_database_profile("missing", {"username": "admin", "role": "admin", "token": "x"})


@pytest.mark.asyncio
async def test_auto_load_database_when_back_office_opens(monkeypatch):
    _reset_state()
    monkeypatch.delenv("DATABASE_PROFILE", raising=False)
    monkeypatch.setattr(admin, "load_profiles", lambda: {"production": {"database": "hoopmetrics"}})

    calls = []

    async def fake_load(name, user):
        calls.append((name, user["username"]))
        return {"ok": True, "profile": name, "summary": {"player_rows": 123}, "snapshot": {"snapshot_id": "snap-1"}}

    monkeypatch.setattr(admin, "load_database_profile", fake_load)
    user = {"username": "admin", "role": "admin", "token": "x"}
    loaded = await admin.auto_load_database(user)

    assert loaded["loaded"] is True
    assert loaded["profile"] == "production"
    assert loaded["summary"]["player_rows"] == 123
    assert calls == [("production", "admin")]

    # Never silently choose a database when several profiles exist and none is active.
    _reset_state()
    monkeypatch.setattr(admin, "load_profiles", lambda: {"production": {}, "staging": {}})
    not_loaded = await admin.auto_load_database(user)
    assert not_loaded["loaded"] is False
    assert "più profili" in not_loaded["message"]
    assert calls == [("production", "admin")]


@pytest.mark.asyncio
async def test_snapshot_list_and_activation(monkeypatch):
    _reset_state()
    data = _data()
    manifest = {"snapshot_id": "snapshot-1", "profile": "production", "sha256": "abc"}
    monkeypatch.setattr(admin, "list_training_snapshots", lambda: [manifest])
    monkeypatch.setattr(admin, "load_training_snapshot", lambda snapshot_id: data)

    listed = admin.snapshots({"username": "admin", "role": "admin", "token": "x"})
    assert listed["snapshots"] == [manifest]
    activated = await admin.activate_snapshot(
        "snapshot-1", {"username": "admin", "role": "admin", "token": "x"}
    )
    assert activated["snapshot"] == manifest
    assert admin.STATE.snapshot == manifest
    assert admin.STATE.summary["player_rows"] == 5


def test_training_view_and_start(monkeypatch):
    _reset_state()
    data = _data()
    with admin.STATE.lock:
        admin.STATE.data = data
        admin.STATE.active_profile = "production"
        admin.STATE.summary = admin._summary(data)
    lifecycle = {str(season): {"status": "complete"} for season in admin._seasons(data)}
    lifecycle_path = Path("/tmp/test-season-lifecycle.json")
    lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")
    monkeypatch.setattr(admin, "SEASON_LIFECYCLE_FILE", lifecycle_path)
    view = admin.training({"username": "admin", "role": "admin", "token": "x"})
    assert view["can_start"] is True
    assert len(view["contract"]) == 4

    submitted = []

    class Executor:
        def submit(self, fn, *args):
            submitted.append((fn, args))

    monkeypatch.setattr(admin.STATE, "executor", Executor())
    result = admin.start_training({"username": "admin", "role": "admin", "token": "x"})
    assert result["ok"] is True
    assert submitted
    with pytest.raises(HTTPException) as exc:
        admin.start_training({"username": "admin", "role": "admin", "token": "x"})
    assert exc.value.status_code == 409

    _reset_state()
    with pytest.raises(HTTPException):
        admin.start_training({"username": "admin", "role": "admin", "token": "x"})


def test_training_worker_success_and_failure(monkeypatch, tmp_path):
    data = _data(seasons=range(2021, 2027))
    lifecycle_path = tmp_path / "season-lifecycle.json"
    lifecycle_path.write_text(
        json.dumps(
            {
                "2021": {"status": "complete"},
                "2022": {"status": "complete"},
                "2023": {"status": "complete"},
                "2024": {"status": "complete"},
                "2025": {"status": "complete"},
                "2026": {"status": "in_progress"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(admin, "SEASON_LIFECYCLE_FILE", lifecycle_path)
    monkeypatch.setattr(admin, "MODEL_ROOT", tmp_path)
    captured = {}

    class Model:
        def train(self, data):
            captured["seasons"] = sorted(data["player_stats"]["season"].tolist())
            return {"metric": 1}
        def save(self, path, metadata):
            Path(path).mkdir(parents=True, exist_ok=True)

    import basketball_ai.models.strict_production as strict
    import basketball_ai.models.backtest as backtest
    import basketball_ai.models.promote as promote

    monkeypatch.setattr(strict, "StrictProductionEnsembleModel", Model)
    monkeypatch.setattr(backtest, "run_backtest", lambda *a, **k: {"valid": True, "folds": [{"valid": True, "target_season": 2025, "rmse": 1.0}], "overall": {"rmse": 1.0}})
    registered = []
    monkeypatch.setattr(promote, "register_candidate", lambda *a, **k: registered.append(a))
    admin._training_worker(data, "production")
    assert admin.STATE.training["status"] == "complete"
    assert admin.STATE.training["run_id"]
    assert captured["seasons"] == [2021, 2022, 2023, 2024, 2025]
    assert registered

    class BrokenModel:
        def train(self, data):
            raise RuntimeError("boom")

    monkeypatch.setattr(strict, "StrictProductionEnsembleModel", BrokenModel)
    admin._training_worker(data, "production")
    assert admin.STATE.training["status"] == "failed"
    assert "boom" in admin.STATE.training["error"]


def test_backtests_registry_promote_rollback(monkeypatch):
    registry_data = {
        "production": {"run_id": "prod"},
        "candidate": {"run_id": "cand", "backtest": {"overall": {"rmse": 1.2}, "folds": [], "by_competition": {}}},
        "previous": {"run_id": "prev"},
        "history": [],
    }
    monkeypatch.setattr(admin, "_registry", lambda: registry_data)
    assert admin.backtests({"username": "admin", "role": "admin", "token": "x"})["candidate"]["run_id"] == "cand"
    assert admin.registry({"username": "admin", "role": "admin", "token": "x"})["production"]["run_id"] == "prod"

    monkeypatch.setattr(admin, "promote_if_better", lambda _: {"promoted": True, "reason": "ok"})
    assert admin.promote(admin.ConfirmPayload(confirm=True), {"username": "admin", "role": "admin", "token": "x"})["promoted"]
    with pytest.raises(HTTPException):
        admin.promote(admin.ConfirmPayload(confirm=False), {"username": "admin", "role": "admin", "token": "x"})
    monkeypatch.setattr(admin, "promote_if_better", lambda _: {"promoted": False, "reason": "gates"})
    with pytest.raises(HTTPException) as exc:
        admin.promote(admin.ConfirmPayload(confirm=True), {"username": "admin", "role": "admin", "token": "x"})
    assert exc.value.status_code == 409

    monkeypatch.setattr(admin, "rollback_to_previous", lambda _: {"rolled_back": True, "reason": "ok"})
    assert admin.rollback(admin.ConfirmPayload(confirm=True), {"username": "admin", "role": "admin", "token": "x"})["rolled_back"]
    with pytest.raises(HTTPException):
        admin.rollback(admin.ConfirmPayload(confirm=False), {"username": "admin", "role": "admin", "token": "x"})


def test_scenario_entity_search_and_server_side_resolution():
    _reset_state()
    data = _data()
    with admin.STATE.lock:
        admin.STATE.data = data
    user = {"username": "admin", "role": "admin", "token": "x"}

    players = admin.scenario_entities("player", "play", 12, user)
    assert players["items"][0]["selection_id"] == "1"
    assert players["items"][0]["name"] == "Player"
    assert players["items"][0]["identity_status"] == "canonical"
    assert players["items"][0]["league_keys"] == ["RS"]
    assert players["items"][0]["contexts"][0]["league_key"] == "RS"

    teams = admin.scenario_entities("team", "team", 12, user)
    assert teams["items"][0]["selection_id"] == "2"
    assert teams["items"][0]["name"] == "Team"
    assert teams["items"][0]["league_keys"] == ["ITA1"]

    resolved = admin._resolve_scenario_selections(
        {
            "scenario": "player_team",
            "player_selection_ids": ["1"],
            "team_selection_ids": ["2"],
        }
    )
    assert resolved["player_global_ids"] == ["p1"]
    assert resolved["team_global_ids"] == ["t1"]
    assert "player_selection_ids" not in resolved
    assert "team_selection_ids" not in resolved


def test_automatic_api_restart_waits_for_readiness(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setattr(admin.time, "sleep", lambda _: None)
    monkeypatch.setattr(admin, "_probe", lambda path: {"ok": path == "/health/ready", "status": 200})

    class Response:
        status = 202
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return b'{"accepted": true}'

    captured = {}
    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["key"] = request.get_header("X-api-key")
        return Response()

    monkeypatch.setattr(admin, "urlopen", fake_urlopen)
    result = admin._restart_inference_api(timeout_seconds=5)
    assert result["ok"] is True
    assert result["status"] == "ready"
    assert captured["url"].endswith("/internal/restart")
    assert captured["method"] == "POST"
    assert captured["key"] == "test-api-key"


def test_automatic_api_restart_fails_closed_without_api_key(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    result = admin._restart_inference_api()
    assert result["ok"] is False
    assert "API_KEY" in result["error"]


def test_internal_health_probe_uses_api_key(monkeypatch):
    monkeypatch.setenv("API_KEY", "internal-health-key")
    monkeypatch.setattr(admin, "API_BASE_URL", "http://api:8000")

    class Response:
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return b'{"status":"ok","bb_rating_loaded":true}'

    captured = {}
    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["key"] = request.get_header("X-api-key")
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(admin, "urlopen", fake_urlopen)
    result = admin._probe_internal_health()
    assert result["ok"] is True
    assert result["body"]["bb_rating_loaded"] is True
    assert captured["url"] == "http://api:8000/internal/health/details"
    assert captured["key"] == "internal-health-key"


def test_internal_health_probe_fails_closed_without_api_key(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    result = admin._probe_internal_health()
    assert result["ok"] is False
    assert "API_KEY" in result["error"]


@pytest.mark.asyncio
async def test_api_health(monkeypatch):
    monkeypatch.setattr(admin, "_probe", lambda path: {"ok": path.endswith("live"), "status": 200 if path.endswith("live") else 503})
    monkeypatch.setattr(admin, "_probe_internal_health", lambda: {
        "ok": True,
        "status": 200,
        "body": {
            "status": "ok",
            "bb_rating_loaded": True,
            "bb_rating_uncertainty_loaded": True,
            "bb_rating_calibration_version": "1.17",
            "bb_rating_future_prediction_loaded": True,
            "bb_rating_future_prediction_version": "1.0",
            "future_performance_loaded": True,
        },
    })
    result = await admin.api_health({"username": "admin", "role": "admin", "token": "x"})
    assert result["live"]["ok"] is True
    assert result["ready"]["ok"] is False
    assert result["diagnostics_available"] is True
    assert result["bb_rating"]["loaded"] is True
    assert result["bb_rating"]["uncertainty_loaded"] is True
    assert result["bb_rating_prediction"]["loaded"] is True
    assert result["bb_rating_prediction"]["target_scale"] == "1-100"
    assert "prediction_model" not in result
    assert "/api/v2/scenarios/evaluate" in result["endpoints"][-1]


@pytest.mark.asyncio
async def test_api_health_distinguishes_unavailable_diagnostics_from_missing_models(monkeypatch):
    monkeypatch.setattr(admin, "_probe", lambda path: {"ok": True, "status": 200})
    monkeypatch.setattr(admin, "_probe_internal_health", lambda: {
        "ok": False,
        "status": 401,
        "body": None,
        "error": "HTTP Error 401: Unauthorized",
    })
    result = await admin.api_health({"username": "admin", "role": "admin", "token": "x"})
    assert result["diagnostics_available"] is False
    assert result["bb_rating"]["loaded"] is None
    assert result["bb_rating"]["uncertainty_loaded"] is None
    assert result["bb_rating_prediction"]["loaded"] is None


def test_audit_settings_and_password(monkeypatch, tmp_path):
    audit_path = tmp_path / "audit.log"
    audit_path.write_text(json.dumps({"action": "login", "actor": "admin"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(admin, "AUDIT_LOG_FILE", audit_path)
    assert admin.audit(10, {"username": "admin", "role": "admin", "token": "x"})["entries"]

    _reset_state()
    with admin.STATE.lock:
        admin.STATE.active_profile = "production"
    settings = admin.settings({"username": "admin", "role": "admin", "token": "x"})
    assert settings["runtime"]["database_profile"] == "production"
    assert "min_improvement_pct" in settings["promotion_gates"]

    monkeypatch.setattr(admin, "change_password", lambda u, old, new: True)
    revoked = []
    monkeypatch.setattr(admin, "revoke_user_sessions", lambda u: revoked.append(u))
    response = admin.update_password(
        admin.PasswordPayload(old_password="OldPassword1!", new_password="NewPassword2!"),
        _request(),
        {"username": "admin", "role": "admin", "token": "x"},
    )
    assert response.status_code == 200
    assert revoked == ["admin"]

    monkeypatch.setattr(admin, "change_password", lambda u, old, new: False)
    with pytest.raises(HTTPException):
        admin.update_password(
            admin.PasswordPayload(old_password="bad", new_password="NewPassword2!"),
            _request(),
            {"username": "admin", "role": "admin", "token": "x"},
        )

def test_daily_scheduler_runs_at_selected_rome_clock_time():
    zone = ZoneInfo("Europe/Rome")
    now = datetime(2026, 10, 22, 12, 30, tzinfo=zone)
    next_run = admin._next_scheduled_run(
        now, "daily", 1440, daily_time=datetime_time(2, 15),
    )
    assert next_run is not None
    assert next_run.astimezone(zone) == datetime(2026, 10, 23, 2, 15, tzinfo=zone)


def test_daily_scheduler_honors_optional_inclusive_start_and_end_dates():
    zone = ZoneInfo("Europe/Rome")
    now = datetime(2026, 10, 22, 12, 30, tzinfo=zone)
    next_run = admin._next_scheduled_run(
        now, "daily", 1440, daily_time=datetime_time(2, 15),
        start_date=date(2026, 10, 24), end_date=date(2026, 10, 25),
    )
    assert next_run is not None
    assert next_run.astimezone(zone) == datetime(2026, 10, 24, 2, 15, tzinfo=zone)

    no_future_occurrence = admin._next_scheduled_run(
        now, "daily", 1440, daily_time=datetime_time(2, 15),
        end_date=date(2026, 10, 22),
    )
    assert no_future_occurrence is None


def test_interval_scheduler_waits_until_optional_start_date():
    zone = ZoneInfo("Europe/Rome")
    now = datetime(2026, 10, 22, 10, 0, tzinfo=zone)
    next_run = admin._next_scheduled_run(
        now, "interval", 360, start_date=date(2026, 10, 24),
    )
    assert next_run is not None
    assert next_run.astimezone(zone) == datetime(2026, 10, 24, 0, 0, tzinfo=zone)


def test_scheduler_database_contract_preflight_is_read_only():
    statements = []

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, statement):
            statements.append(str(statement))
            return object()

    class FakeEngine:
        def connect(self):
            return FakeConnection()

    admin._check_scheduler_database_contract(FakeEngine())

    combined = "\\n".join(statements).lower()
    assert len(statements) == 3
    assert 'from "ai_source"."playercompetitionstats"' in combined
    assert 'from "ai_source"."aimodelscheduledjob"' in combined
    assert 'from "ai_source"."aimodeljobrun"' in combined
    assert "alter table" not in combined


def test_scheduler_engine_returns_actionable_503_when_postgres_contract_is_unavailable(monkeypatch):
    class BrokenConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, _statement):
            raise RuntimeError('permission denied for table "AIModelScheduledJob"')

    class BrokenEngine:
        def connect(self):
            return BrokenConnection()

    monkeypatch.setattr(admin.STATE, "active_profile", "production")
    monkeypatch.setattr(admin, "profile_url", lambda _profile: "postgresql+psycopg://redacted")
    monkeypatch.setattr(admin, "get_engine", lambda _url: BrokenEngine())

    with pytest.raises(HTTPException) as exc:
        admin._scheduler_engine()

    assert exc.value.status_code == 503
    assert "ai_scenario_serving.sql" in exc.value.detail
    assert "permission denied" in exc.value.detail


def test_schedule_payload_accepts_daily_time_and_optional_date_bounds():
    payload = admin.ScheduleJobPayload.model_validate({
        "name": "Nightly context refresh",
        "task_key": "refresh_context_seasonal",
        "interval_minutes": 1440,
        "schedule_mode": "daily",
        "daily_time": "02:30",
        "start_date": "2026-10-24",
        "end_date": "2026-11-30",
        "enabled": True,
        "parameters": {"season": 2026},
    })
    assert payload.schedule_mode == "daily"
    assert payload.daily_time == datetime_time(2, 30)
    assert payload.start_date == date(2026, 10, 24)
    assert payload.end_date == date(2026, 11, 30)


def test_scheduler_ui_has_calendar_fields_switch_and_no_pr76_copy():
    static_root = Path(admin.__file__).with_name("static")
    html = (static_root / "index.html").read_text(encoding="utf-8")
    js = (static_root / "app.js").read_text(encoding="utf-8")
    assert "Operazioni dati della PR #76" not in html
    assert 'name="schedule_mode"' in html
    assert 'name="daily_time"' in html
    assert 'name="start_date" type="date"' in html
    assert 'name="end_date" type="date"' in html
    assert 'name="enabled" type="checkbox" checked' in html
    assert "data-toggle-schedule" in js
    assert "ogni giorno alle " in js



def test_browser_login_form_post_never_puts_credentials_in_url(monkeypatch):
    monkeypatch.setattr(admin, "check_credentials", lambda u, p: (True, {"role": "admin"}))
    monkeypatch.setattr(admin, "create_session_token", lambda u, r, ttl_days: "browser-form-token")
    client = TestClient(admin.app)

    response = client.post(
        "/admin-api/login",
        data={"username": "Admin", "password": "private-test-password"},
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert response.headers["location"] == "/"
    assert "private-test-password" not in response.headers["location"]
    assert "username=" not in response.headers["location"]
    assert admin.SESSION_COOKIE in response.headers.get("set-cookie", "")


def test_failed_browser_login_redirects_without_credentials(monkeypatch):
    monkeypatch.setattr(admin, "check_credentials", lambda u, p: (False, {}))
    client = TestClient(admin.app)

    response = client.post(
        "/admin-api/login",
        data={"username": "test-user", "password": "private-test-password"},
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert response.headers["location"] == "/?login=failed"
    assert "test-user" not in response.headers["location"]
    assert "private-test-password" not in response.headers["location"]


def test_login_form_uses_post_and_versioned_assets():
    static_root = Path(admin.__file__).with_name("static")
    html = (static_root / "index.html").read_text(encoding="utf-8")
    js = (static_root / "app.js").read_text(encoding="utf-8")
    assert 'id="login-form" class="login-card" method="post" action="/admin-api/login"' in html
    assert '/assets/app.js?v=2.7.5' in html
    assert "URLSearchParams(window.location.search).get('login')" in js


def test_admin_navigation_uses_query_all_for_repeated_elements():
    static_root = Path(admin.__file__).with_name("static")
    html = (static_root / "index.html").read_text(encoding="utf-8")
    js = (static_root / "app.js").read_text(encoding="utf-8")

    assert "function activateNav(page){$$('.nav-item').forEach" in js
    assert "$$('.admin-only').forEach" in js
    assert "$$('.admin-only',root).forEach" in js
    assert "$$('.jump',root).forEach" in js
    assert "function activateNav(page){$('.nav-item').forEach" not in js
    assert "function showApp(user){App.user=user;$('#login-screen').classList.add('hidden');$('#app-shell').classList.remove('hidden');$('#user-name').textContent=user.username;$('#user-role').textContent=user.role==='admin'?'Administrator':user.role;$('#user-avatar').textContent=(user.username||'A')[0].toUpperCase();$('.admin-only').forEach" not in js
    assert '/assets/app.js?v=2.7.5' in html



def test_teammate_support_diagnostics_passes_persisted_team_stability_to_estimator(monkeypatch):
    """The pooled diagnostic must provide JSONB and team IDs to the estimator."""
    missingness = {
        "total_rows": 60,
        "missing_focal_identity_rows": 0,
        "missing_teammate_identity_rows": 0,
        "missing_league_rows": 0,
        "missing_competition_rows": 0,
        "missing_transition_season_rows": 0,
        "invalid_treatment_rows": 0,
        "invalid_outcome_rows": 0,
        "missing_baseline_bb_rating_rows": 0,
        "missing_minutes_pre_rows": 0,
        "missing_usage_pre_rows": 0,
        "missing_age_pre_rows": 0,
        "missing_team_strength_pre_rows": 0,
        "complete_case_rows": 60,
    }
    aggregate = {
        "teammate_global_id": "TEAMMATE-X",
        "league_key": "EL",
        "competition": "RS",
        "transition_seasons": 5,
        "first_transition_season": 2021,
        "last_transition_season": 2025,
        "panel_rows": 60,
        "unique_focal_players": 60,
        "missing_focal_identity_rows": 0,
        "duplicate_focal_rows": 0,
        "focal_team_stable_rows": 60,
        "focal_team_changed_rows": 0,
        "focal_team_stability_unknown_rows": 0,
        "eligible_rows": 60,
        "treated": 20,
        "control": 40,
        "excluded_complete_case_rows": 0,
        "excluded_focal_team_changed_rows": 0,
        "excluded_focal_team_stability_unknown_rows": 0,
        "invalid_treatment_rows": 0,
        "missing_baseline_bb_rating_rows": 0,
        "missing_minutes_pre_rows": 0,
        "missing_usage_pre_rows": 0,
        "missing_age_pre_rows": 0,
        "missing_team_strength_pre_rows": 0,
        "invalid_outcome_rows": 0,
        "last_refresh": "2026-10-30T12:31:47+01:00",
    }
    persisted_detail = {
        "global_id": "FOCAL-1",
        "teammate_global_id": "TEAMMATE-X",
        "league_key": "EL",
        "competition": "RS",
        "transition_season": 2025,
        "treatment": 1,
        "outcome": 70.0,
        "baseline_bb_rating": 65.0,
        "minutes_pre": 24.0,
        "usage_pre": 0.21,
        "age_pre": 27.0,
        "team_strength_pre": 1.5,
        "pretrend_delta_bb_rating": 1.2,
        "pretrend_placebo_delta_bb_rating": -0.4,
        "details": {"focal_team_changed": False},
        "team_pre_id": 101,
        "team_post_id": 101,
        "role_pre": "F",
    }

    class FakeResult:
        def __init__(self, *, scalar=None, one=None, all_rows=None):
            self._scalar = scalar
            self._one = one
            self._all_rows = all_rows or []

        def scalar_one(self):
            return self._scalar

        def mappings(self):
            return self

        def one(self):
            return self._one

        def all(self):
            return self._all_rows

    class FakeConnection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, statement, _params=None):
            sql = str(statement)
            if "SELECT COUNT(*) FROM" in sql:
                return FakeResult(scalar=60)
            if "AS total_rows" in sql:
                return FakeResult(one=missingness)
            if "team_strength_pre_diagnostic" in sql:
                return FakeResult(all_rows=[])
            if "COUNT(DISTINCT transition_season)" in sql:
                # Raw support must match the estimator's stay-on-same-team cohort.
                assert "details ->> 'focal_team_changed'" in sql
                assert "focal_team_changed IS FALSE" in sql
                assert "team_pre_id" in sql and "team_post_id" in sql
                return FakeResult(all_rows=[aggregate])
            if "WITH selected(teammate_global_id, league_key, competition)" in sql:
                # Guard the actual SQL projection, not only the estimator stub.
                assert "p.pretrend_delta_bb_rating" in sql
                assert "p.pretrend_placebo_delta_bb_rating" in sql
                assert "p.details" in sql
                assert "p.team_pre_id" in sql
                assert "p.team_post_id" in sql
                return FakeResult(all_rows=[persisted_detail])
            raise AssertionError(f"Unexpected diagnostics SQL: {sql[:240]}")

    class FakeEngine:
        def connect(self):
            return FakeConnection()

        def dispose(self):
            pass

    received = {}

    def fake_estimator(panel, *, teammate_global_id):
        received["columns"] = set(panel.columns)
        received["row"] = panel.iloc[0].to_dict()
        received["teammate_global_id"] = teammate_global_id
        return {
            "available": False,
            "reason": "synthetic_test_marker",
            "diagnostics": {"focal_team_stability_unknown_rows": 0},
        }

    monkeypatch.setattr(admin, "profile_url", lambda _profile: "postgresql+psycopg://test")
    monkeypatch.setattr(admin, "get_engine", lambda _url: FakeEngine())
    monkeypatch.setattr(admin, "estimate_teammate_exposure_att", fake_estimator)

    result = admin._build_teammate_support_diagnostics("production")

    assert {"details", "team_pre_id", "team_post_id"}.issubset(received["columns"])
    assert received["row"]["pretrend_delta_bb_rating"] == 1.2
    assert received["row"]["pretrend_placebo_delta_bb_rating"] == -0.4
    assert received["row"]["details"] == {"focal_team_changed": False}
    assert received["row"]["team_pre_id"] == 101
    assert received["row"]["team_post_id"] == 101
    assert received["teammate_global_id"] == "TEAMMATE-X"
    assert result["summary"]["groups_diagnostics_evaluated"] == 1
    assert result["summary"]["status_counts"] == {"synthetic_test_marker": 1}
    assert result["summary"]["focal_team_stability"] == {
        "stable_rows": 60,
        "changed_rows": 0,
        "unknown_rows": 0,
        "complete_case_rows_excluded_changed": 0,
        "complete_case_rows_excluded_unknown": 0,
    }
