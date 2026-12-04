"""FastAPI backend for the custom AI_Model operations console.

The admin service intentionally stays separate from the public inference API.
It serves a same-origin static UI plus authenticated JSON endpoints on port 8501.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, datetime, time as datetime_time, timedelta, timezone
from zoneinfo import ZoneInfo
import json
import math
import logging
import os
import re
import shutil
from pathlib import Path
import secrets
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request as URLRequest, urlopen
from urllib.parse import parse_qs
import uuid

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import text

from basketball_ai.auth.auth import (
    ADMIN_CREDENTIALS_FILE,
    AUDIT_LOG_FILE,
    _audit,
    change_password,
    check_credentials,
    create_session_token,
    ensure_default_admin,
    revoke_session_token,
    revoke_user_sessions,
    validate_session_token,
)
from basketball_ai.data.connection_profiles import load_profiles, profile_url, save_profile
from basketball_ai.data.loader import _to_int
from basketball_ai.data.postgres_loader import _source_object_diagnostics
from basketball_ai.data.postgres_loader import get_engine, load_all_data
from basketball_ai.data.training_snapshots import (
    create_training_snapshot,
    list_training_snapshots,
    load_training_snapshot,
)
from basketball_ai.utils.competitions import normalize_competition
from basketball_ai.utils.seasons import _numeric_seasons
from basketball_ai.admin_web.model_lifecycle import (
    cleanup_incomplete_candidates,
    inspect_model,
    promote_model,
    rollback_model,
)
from basketball_ai.bb_rating.engine import BBRatingEngine
from basketball_ai.scenarios.chat_scenario_engine import ChatScenarioEngine
from basketball_ai.scenarios.causal_attribution import estimate_teammate_exposure_att
from basketball_ai.scenarios.scouting_config import (
    ScoutingConfig,
    ScoutingConfigConflict,
    ScoutingConfigStore,
    apply_suggestion,
    specs_for_ui,
)

logger = logging.getLogger(__name__)
MODEL_ROOT = Path(os.getenv("MODEL_DIR", "models_saved"))
STATIC_ROOT = Path(__file__).with_name("static")
API_BASE_URL = os.getenv("ADMIN_API_BASE_URL", "http://api:8000").rstrip("/")
SESSION_COOKIE = "hm_ai_admin_session"
CSRF_COOKIE = "hm_ai_admin_csrf"
COOKIE_SECURE = os.getenv("ADMIN_COOKIE_SECURE", "true").strip().lower() not in {"0", "false", "no"}
COOKIE_TTL_DAYS = int(os.getenv("SESSION_COOKIE_TTL_DAYS", "7"))
SEASON_LIFECYCLE_FILE = Path(os.getenv("SEASON_LIFECYCLE_FILE", "/app/config/season_lifecycle.json"))

_SCHEMA_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass
class AdminState:
    data: dict[str, Any] | None = None
    active_profile: str | None = field(default_factory=lambda: os.getenv("DATABASE_PROFILE") or None)
    summary: dict[str, Any] = field(default_factory=dict)
    snapshot: dict[str, Any] | None = None
    bb_rating_prediction_job: dict[str, Any] = field(default_factory=lambda: {"status": "idle", "stage": "Ready", "progress": 0, "message": "No BB Prediction Model run in progress.", "error": None, "started_at": None, "finished_at": None, "output": None})
    bb_rating_prediction_job_executor: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(max_workers=1, thread_name_prefix="ai-admin-bb-rating-prediction"))
    scouting_calibration_job: dict[str, Any] = field(default_factory=lambda: {"status": "idle", "stage": "Ready", "progress": 0, "message": "Nessuna calibrazione scouting in corso.", "error": None, "started_at": None, "finished_at": None, "request": None, "report": None})
    scouting_executor: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(max_workers=1, thread_name_prefix="ai-admin-scouting"))
    bb_rating: dict[str, Any] = field(
        default_factory=lambda: {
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
    )
    lock: threading.RLock = field(default_factory=threading.RLock)
    cancel_events: dict[str, threading.Event] = field(default_factory=dict)
    executor: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(max_workers=1, thread_name_prefix="ai-admin-training"))
    bb_rating_executor: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(max_workers=1, thread_name_prefix="ai-admin-bb-rating"))
    future_performance: dict[str, Any] = field(
        default_factory=lambda: {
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
    )
    future_performance_executor: ThreadPoolExecutor = field(
        default_factory=lambda: ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="ai-admin-future-performance",
        )
    )
    causal_model_job: dict[str, Any] = field(
        default_factory=lambda: {
            "status": "idle",
            "stage": "Ready",
            "progress": 0,
            "message": "Nessun training del Causal Attribution Model eseguito.",
            "error": None,
            "started_at": None,
            "finished_at": None,
            "cancel_requested": False,
            "output": None,
        }
    )
    causal_model_executor: ThreadPoolExecutor = field(
        default_factory=lambda: ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="ai-admin-causal-model",
        )
    )


STATE = AdminState()

CAUSAL_REFRESH_LOCK = threading.RLock()
CAUSAL_REFRESH_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ai-admin-causal-refresh")
CAUSAL_REFRESH_CANCEL_EVENT = threading.Event()
CAUSAL_SUPPORT_REPORTS: dict[str, bytes] = {}
CAUSAL_SUPPORT_DIAGNOSTICS_ACTIVE = False
CAUSAL_SUPPORT_DIAGNOSTIC_GROUP_LIMIT = 50

CAUSAL_REFRESH_JOB: dict[str, Any] = {
    "status": "idle",
    "kind": None,
    "stage": "Ready",
    "progress": 0,
    "message": "Nessun refresh causale eseguito.",
    "results": [],
    "summary": None,
    "error": None,
    "cancel_requested": False,
    "started_at": None,
    "finished_at": None,
}


DATA_ONBOARDING_LOCK = threading.RLock()
DATA_ONBOARDING_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ai-admin-data-onboarding")
DATA_ONBOARDING_CANCEL_EVENT = threading.Event()
DATA_ONBOARDING_JOB: dict[str, Any] = {
    "status": "idle", "stage": "Pronto", "progress": 0,
    "message": "Nessun aggiornamento completo eseguito.", "seasons": [],
    "rebuild_source_contract": False, "active_cancel_key": None,
    "results": [], "error": None, "started_at": None, "finished_at": None,
}

app = FastAPI(title="AI Model Control Center", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/assets", StaticFiles(directory=str(STATIC_ROOT)), name="assets")


class LoginPayload(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=512)


class ProfilePayload(BaseModel):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    host: str = Field(min_length=1, max_length=255)
    port: int = Field(default=5432, ge=1, le=65535)
    database: str = Field(min_length=1, max_length=128)
    user: str = Field(min_length=1, max_length=128)
    password: str = Field(default="", max_length=1024)
    source_schema: str = Field(default="AI_Source", min_length=1, max_length=128)
    ai_schema: str = Field(default="AI", min_length=1, max_length=128)


class ConfirmPayload(BaseModel):
    confirm: bool = False
    candidate_id: str | None = Field(default=None, min_length=1, max_length=128)


class PasswordPayload(BaseModel):
    old_password: str = Field(min_length=1, max_length=512)
    new_password: str = Field(min_length=1, max_length=512)


class SeasonLifecyclePayload(BaseModel):
    season: int = Field(ge=2000, le=2100)
    status: str = Field(pattern="^(in_progress|complete|locked)$")

class DiagnosticPayload(BaseModel):
    model: str = Field(pattern="^(bb_rating_prediction|bb_rating|future_performance|metric_rating)$")
    player_global_id: str = Field(min_length=1, max_length=128)
    team_global_id: str = Field(default="", max_length=128)
    league: str = Field(default="ITA1", min_length=1, max_length=64)
    season: int = Field(default=2025, ge=2000, le=2100)
    competition: str = Field(default="RS", min_length=1, max_length=32)
    metrics: list[str] = Field(default_factory=list, max_length=30)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _season_lifecycle() -> dict[str, dict[str, str]]:
    try:
        raw = json.loads(SEASON_LIFECYCLE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _save_season_lifecycle(value: dict[str, dict[str, str]]) -> None:
    SEASON_LIFECYCLE_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = SEASON_LIFECYCLE_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    if os.name != "nt":
        temporary.chmod(0o600)
    temporary.replace(SEASON_LIFECYCLE_FILE)
    if os.name != "nt":
        SEASON_LIFECYCLE_FILE.chmod(0o600)


def _lifecycle_rows(seasons: list[int]) -> list[dict[str, Any]]:
    values = _season_lifecycle()
    return [
        {"season": season, "status": values.get(str(season), {}).get("status", "unclassified")}
        for season in sorted(seasons, reverse=True)
    ]


def _training_seasons(seasons: list[int]) -> tuple[list[int], list[int], list[int]]:
    """Return complete seasons for training, current seasons to exclude, and blocking seasons."""
    lifecycle = {row["season"]: row["status"] for row in _lifecycle_rows(seasons)}
    training_seasons = sorted(
        season for season in seasons if lifecycle.get(season) == "complete"
    )
    excluded_in_progress = sorted(
        season for season in seasons if lifecycle.get(season) == "in_progress"
    )
    blocking = sorted(
        season
        for season in seasons
        if lifecycle.get(season) not in {"complete", "in_progress"}
    )
    return training_seasons, excluded_in_progress, blocking


def _future_performance_training_seasons(
    seasons: list[int],
) -> tuple[list[int], list[int], list[int]]:
    """Select eligible Future Performance target years from observed season data.

    Future Performance learns only consecutive t -> t+1 pairs within each player,
    league and competition. At the dataset level, a year can be a target only
    when the immediately preceding year is also observed. This excludes the
    earliest season, which can supply source features but cannot be a target.

    Older observed seasons labelled in_progress by a stale lifecycle file, or
    left unclassified because the lifecycle registry was introduced later, are
    historical once a later season is present and remain eligible for pair
    construction. The latest observed season is excluded as a target when it is
    in_progress or unclassified. Explicit locked seasons and invalid lifecycle
    values remain blocking; those are deliberate controls and must not be
    bypassed.
    """
    observed = sorted({int(season) for season in seasons})
    if not observed:
        return [], [], []

    observed_set = set(observed)
    candidate_targets = {season for season in observed if season - 1 in observed_set}
    values = _season_lifecycle()
    latest_observed = observed[-1]
    lifecycle = {
        season: str(values.get(str(season), {}).get("status", "unclassified")).strip().lower()
        for season in observed
    }

    training_target_seasons: list[int] = []
    excluded_latest: list[int] = []
    blocking: list[int] = []

    for season in observed:
        status = lifecycle[season]
        if status == "locked":
            blocking.append(season)
        elif status == "complete":
            if season in candidate_targets:
                training_target_seasons.append(season)
        elif status in {"in_progress", "unclassified"}:
            if season < latest_observed:
                if season in candidate_targets:
                    # A later observed year proves this is no longer the active
                    # frontier; exact training pairs are still checked within
                    # each player/league/competition by _build_pairs.
                    training_target_seasons.append(season)
            elif season in candidate_targets:
                excluded_latest.append(season)
        else:
            blocking.append(season)

    return training_target_seasons, excluded_latest, blocking

def _filter_training_data(data: dict[str, Any]) -> dict[str, Any]:
    """Exclude in-progress seasons from model fitting/backtesting while preserving them in snapshots."""
    seasons = _seasons(data)
    training_seasons, _, _ = _training_seasons(seasons)
    allowed = set(training_seasons)
    filtered = dict(data)
    for key, frame in data.items():
        if not isinstance(frame, pd.DataFrame) or "season" not in frame.columns:
            continue
        years = pd.to_numeric(
            frame["season"].astype(str).str.split("-").str[0],
            errors="coerce",
        )
        filtered[key] = frame.loc[years.isin(allowed)].copy()
    return filtered


def _seasons(data: dict[str, Any] | None) -> list[int]:
    if not data or "player_stats" not in data or data["player_stats"].empty:
        return []
    values: set[int] = set()
    for value in data["player_stats"]["season"].dropna():
        try:
            values.add(int(str(value).split("-")[0]))
        except (TypeError, ValueError):
            continue
    return sorted(values)


def _competitions(data: dict[str, Any] | None) -> list[str]:
    if not data or "player_stats" not in data or "competition" not in data["player_stats"].columns:
        return []
    return sorted(
        {
            str(value).strip().upper()
            for value in data["player_stats"]["competition"].dropna()
            if str(value).strip()
        }
    )


def _summary(data: dict[str, Any] | None) -> dict[str, Any]:
    if data is None:
        return {}
    seasons = _seasons(data)
    competitions = _competitions(data)
    return {
        "players": len(data.get("players", pd.DataFrame())),
        "player_rows": len(data.get("player_stats", pd.DataFrame())),
        "team_rows": len(data.get("team_season_stats", pd.DataFrame())),
        "competitions": competitions,
        "seasons": seasons,
        "season_min": min(seasons) if seasons else None,
        "season_max": max(seasons) if seasons else None,
        "source_contract": data.get("source_contract", "competition-v2:canonical"),
    }


def _safe_error(exc: Exception) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    try:
        profiles = load_profiles().values()
    except Exception:
        profiles = []
    for profile in profiles:
        password = str(profile.get("password", ""))
        if password:
            message = message.replace(password, "********")
    return message[:1200]


def _database_connect_failure_detail(
    exc: Exception,
    profile: dict[str, Any] | None,
    profile_name: str | None = None,
) -> str:
    """Explain PostgreSQL database CONNECT denials without exposing credentials."""
    raw = str(exc).strip()
    if "permission denied for database" not in raw.lower():
        return _safe_error(exc)

    configured = profile or {}
    database = str(configured.get("database") or "database selezionato").strip()
    role = str(configured.get("user") or "").strip()
    profile_label = f" (profilo '{profile_name}')" if profile_name else ""

    def quote_ident(value: str) -> str:
        return '"' + str(value).replace('"', '""') + '"'

    grant = (
        f"GRANT CONNECT ON DATABASE {quote_ident(database)} TO {quote_ident(role)};"
        if role else
        f"GRANT CONNECT ON DATABASE {quote_ident(database)} TO <ruolo_del_profilo>;"
    )
    return (
        f"PostgreSQL ha negato CONNECT sul database '{database}' al ruolo "
        f"'{role or 'non identificato'}'{profile_label}. "
        "Il problema è a livello database, non sui grant delle singole tabelle. "
        "Un superuser PostgreSQL o il proprietario del database deve eseguire, "
        f"connesso a un database amministrativo: {grant} "
        "Poi ripeti il controllo del profilo. Non concedere privilegi da superuser al ruolo applicativo. "
        f"Dettaglio PostgreSQL: {_safe_error(exc)}"
    )[:1800]


def _user_from_request(request: Request) -> dict[str, str]:
    token = request.cookies.get(SESSION_COOKIE, "")
    valid = validate_session_token(token)
    if not valid:
        raise HTTPException(status_code=401, detail="Authentication required")
    username, role = valid
    return {"username": username, "role": role, "token": token}


def _operator(user: dict[str, str] = Depends(_user_from_request)) -> dict[str, str]:
    if user["role"] not in {"admin", "analyst"}:
        raise HTTPException(status_code=403, detail="Operator role required")
    return user


def _admin(user: dict[str, str] = Depends(_user_from_request)) -> dict[str, str]:
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Administrator role required")
    return user


def _admin_csrf(
    request: Request,
    x_csrf_token: str = Header(default=""),
    user: dict[str, str] = Depends(_admin),
) -> dict[str, str]:
    cookie = request.cookies.get(CSRF_COOKIE, "")
    if not cookie or not x_csrf_token or not secrets.compare_digest(cookie, x_csrf_token):
        raise HTTPException(status_code=403, detail="Invalid CSRF token")
    return user


def _csrf(
    request: Request,
    x_csrf_token: str = Header(default=""),
    user: dict[str, str] = Depends(_operator),
) -> dict[str, str]:
    cookie = request.cookies.get(CSRF_COOKIE, "")
    if not cookie or not x_csrf_token or not secrets.compare_digest(cookie, x_csrf_token):
        raise HTTPException(status_code=403, detail="Invalid CSRF token")
    return user


def _audit_rows(limit: int = 200) -> list[dict[str, Any]]:
    if not AUDIT_LOG_FILE.exists():
        return []
    try:
        lines = AUDIT_LOG_FILE.read_text(encoding="utf-8").splitlines()[-limit:]
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for line in reversed(lines):
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
        except json.JSONDecodeError:
            continue
    return rows


def _set_bb_rating(**updates: Any) -> None:
    with STATE.lock:
        STATE.bb_rating.update(updates)


def _set_future_performance(**updates: Any) -> None:
    with STATE.lock:
        STATE.future_performance.update(updates)


def _set_causal_model_job(**updates: Any) -> None:
    with STATE.lock:
        STATE.causal_model_job.update(updates)


class TrainingCancelled(RuntimeError):
    """Raised when an operator requests cancellation at a safe checkpoint."""


_JOB_STATE_ATTRIBUTES = {
    "bb-rating": "bb_rating",
    "future-performance": "future_performance",
    "bb-rating-prediction": "bb_rating_prediction_job",
    "causal-attribution": "causal_model_job",
}


def _new_cancel_event(job_name: str) -> threading.Event:
    if job_name not in _JOB_STATE_ATTRIBUTES:
        raise ValueError(f"Unsupported cancellable job: {job_name}")
    event = threading.Event()
    with STATE.lock:
        STATE.cancel_events[job_name] = event
    return event


def _check_cancelled(event: threading.Event | None) -> None:
    if event is not None and event.is_set():
        raise TrainingCancelled("Cancellation requested by operator")


def _mark_job_cancelled(job_name: str, event: threading.Event) -> None:
    with STATE.lock:
        job = getattr(STATE, _JOB_STATE_ATTRIBUTES[job_name])
        job.update(
            status="cancelled",
            stage="Cancelled",
            progress=100,
            message="Training interrupted by operator; production was not changed.",
            error=None,
            cancel_requested=False,
            finished_at=_utcnow(),
        )
    event.clear()


def _future_performance_path() -> Path:
    return MODEL_ROOT / "future_performance"


def _bb_rating_paths() -> dict[str, Path]:
    root = MODEL_ROOT / "bb_rating_calibration"
    uncertainty = root / "bb_rating_uncertainty.json"
    if not uncertainty.exists():
        uncertainty = MODEL_ROOT / "bb_rating_uncertainty.json"
    return {
        "root": root,
        "report": root / "bb_rating_calibration.json",
        "markdown": root / "bb_rating_calibration.md",
        "uncertainty": uncertainty,
    }


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _file_modified_at(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    except OSError:
        return None


def _bb_rating_status() -> dict[str, Any]:
    paths = _bb_rating_paths()
    report_path = paths["report"]
    uncertainty_path = paths["uncertainty"]
    report = _read_json(report_path) if report_path.exists() else None
    uncertainty = _read_json(uncertainty_path) if uncertainty_path.exists() else None
    # A missing or malformed optional uncertainty artifact must not crash
    # health/status endpoints; report the release as incomplete instead.
    report = report if isinstance(report, dict) else {}
    uncertainty = uncertainty if isinstance(uncertainty, dict) else {}
    fitted = report.get("uncertainty_calibration") or {}
    dataset = report.get("dataset") or {}
    validation = report.get("validation_signals") or {}
    support = fitted.get("support") or {}
    ready = bool(
        bool(report)
        and bool(uncertainty)
        and report.get("calibration_version")
        and report.get("bb_rating_version")
        and uncertainty.get("status")
    )
    with STATE.lock:
        job = dict(STATE.bb_rating)
        active_profile = STATE.active_profile
    return {
        "ready": ready,
        "status": "ready" if ready else ("artifact_missing" if not report and not uncertainty else "incomplete"),
        "calibration_version": report.get("calibration_version") if report else None,
        "bb_rating_version": report.get("bb_rating_version") if report else None,
        "dataset": {
            "rows": dataset.get("rows"),
            "players": dataset.get("players"),
            "leagues": dataset.get("leagues") or [],
            "seasons": dataset.get("seasons") or [],
            "season_min": dataset.get("season_min"),
            "season_max": dataset.get("season_max"),
            "competitions": dataset.get("competitions") or [],
            "source_contract": dataset.get("source_contract"),
        },
        "configuration": (report or {}).get("configuration") or {},
        "validation": {
            "score_available_rate": validation.get("score_available_rate"),
            "primary_context_share": validation.get("primary_context_share"),
            "limited_context_share": validation.get("limited_context_share"),
            "explainable_metric_count": validation.get("explainable_metric_count"),
        },
        "uncertainty": {
            "status": fitted.get("status") or uncertainty.get("status"),
            "training_target_seasons": fitted.get("training_target_seasons") or uncertainty.get("training_target_seasons") or [],
            "excluded_target_seasons": fitted.get("excluded_target_seasons") or uncertainty.get("excluded_target_seasons") or [],
            "training_rows": fitted.get("training_rows") or uncertainty.get("training_rows"),
            "support": support,
            "selected_structure": ((report or {}).get("uncertainty_validation") or {}).get("selected_structure") or {},
            "oos_models": ((report or {}).get("uncertainty_validation") or {}).get("models") or [],
            "fallback_order": ["league+exposure", "league", "exposure", "global"],
        },
        "files": {
            "report": str(report_path) if report_path.exists() else None,
            "markdown": str(paths["markdown"]) if paths["markdown"].exists() else None,
            "uncertainty": str(uncertainty_path) if uncertainty_path.exists() else None,
            "report_modified_at": _file_modified_at(report_path) if report_path.exists() else None,
            "uncertainty_modified_at": _file_modified_at(uncertainty_path) if uncertainty_path.exists() else None,
        },
        "active_profile": active_profile,
        "job": job,
    }


def _future_performance_status() -> dict[str, Any]:
    root = _future_performance_path()
    metadata_path = root / "metadata.json"
    metadata = _read_json(metadata_path) if metadata_path.exists() else None
    models = metadata.get("model_files") if isinstance(metadata, dict) else {}
    artifacts_ok = bool(
        isinstance(metadata, dict)
        and metadata.get("status") == "fitted"
        and models
        and all((root / str(relative)).is_file() for relative in models.values())
    )
    backtest = (metadata or {}).get("backtest") or {}
    target_metrics = (metadata or {}).get("target_metrics") or {}
    uncertainty = (metadata or {}).get("uncertainty_by_target") or {}
    with STATE.lock:
        job = dict(STATE.future_performance)
        active_profile = STATE.active_profile
    return {
        "ready": artifacts_ok,
        "status": "ready" if artifacts_ok else ("artifact_missing" if not metadata else "incomplete"),
        "future_performance_version": (metadata or {}).get("future_performance_version"),
        "feature_version": (metadata or {}).get("feature_version"),
        "dataset": {
            "n_pairs": (metadata or {}).get("n_pairs"),
            "n_players": (metadata or {}).get("n_players"),
            "leagues": (metadata or {}).get("leagues") or [],
            "competitions": (metadata or {}).get("competitions") or [],
            "training_target_seasons": (metadata or {}).get("training_target_seasons") or [],
        },
        "targets": {
            key: {
                **(target_metrics.get(key) or {}),
                "uncertainty": uncertainty.get(key) or {},
            }
            for key in target_metrics
        },
        "validation": {
            "status": backtest.get("status"),
            "method": backtest.get("method"),
            "target_seasons": backtest.get("target_seasons") or [],
            "folds": backtest.get("folds") or [],
            "summary": backtest.get("summary") or {},
        },
        "files": {
            "root": str(root),
            "metadata": str(metadata_path) if metadata_path.exists() else None,
            "metadata_modified_at": _file_modified_at(metadata_path) if metadata_path.exists() else None,
        },
        "active_profile": active_profile,
        "job": job,
    }


def _future_performance_worker(active_profile: str | None, actor: str, cancel_event: threading.Event | None = None) -> None:
    from basketball_ai.future_performance import PlayerFuturePerformanceModel

    candidate_dir: Path | None = None
    try:
        _check_cancelled(cancel_event)
        if not active_profile:
            raise RuntimeError("Seleziona prima un profilo PostgreSQL")
        profile = load_profiles().get(active_profile)
        if not profile:
            raise RuntimeError(f"Profilo PostgreSQL '{active_profile}' non disponibile")

        _set_future_performance(
            status="running",
            stage="Loading training data",
            progress=8,
            message=f"Caricamento dati Future Performance dal profilo {active_profile}…",
            error=None,
            started_at=_utcnow(),
            finished_at=None,
        )
        _audit("future_performance_training_started", actor, active_profile)

        data = load_all_data(
            profile_url(active_profile),
            str(profile.get("source_schema", "AI_Source")),
            purpose="training",
        )
        _check_cancelled(cancel_event)
        stats = data.get("player_stats")
        if not isinstance(stats, pd.DataFrame) or stats.empty:
            raise RuntimeError("Nessun dato player_stats disponibile per Future Performance")

        observed_seasons = _seasons(data)
        training_target_seasons, excluded_latest, blocking = (
            _future_performance_training_seasons(observed_seasons)
        )
        if blocking:
            raise RuntimeError(
                "Dataset contiene stagioni bloccate o con stato lifecycle non valido: "
                + ", ".join(map(str, blocking))
            )
        if len(training_target_seasons) < 5:
            raise RuntimeError(
                "Servono almeno cinque stagioni target idonee per Future Performance. "
                f"Stagioni osservate: {observed_seasons}; "
                f"stagioni target idonee: {training_target_seasons}; "
                f"ultima stagione osservata esclusa: {excluded_latest}."
            )

        _set_future_performance(
            stage="Walk-forward + fitting",
            progress=25,
            message=(
                "Costruzione delle coppie t→t+1, validazione expanding OOS e fit multivariato…"
                + (
                    f" (stagione/i più recente/i {excluded_latest} esclusa/e come target)"
                    if excluded_latest
                    else ""
                )
            ),
        )
        _check_cancelled(cancel_event)
        model = PlayerFuturePerformanceModel()
        metadata = model.fit(
            data,
            target_seasons=training_target_seasons,
            backtest=True,
            cancel_check=lambda: _check_cancelled(cancel_event),
        )
        _check_cancelled(cancel_event)

        _set_future_performance(
            stage="Saving candidate artifact",
            progress=88,
            message="Scrittura candidate Future Performance; production resta invariato…",
            future_performance_version=metadata.get("future_performance_version"),
            feature_version=metadata.get("feature_version"),
        )
        candidate_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
        root = MODEL_ROOT / "candidates" / "future-performance" / candidate_id
        candidate_dir = root
        root.mkdir(parents=True, exist_ok=False)
        _check_cancelled(cancel_event)
        paths = model.save(root)
        _check_cancelled(cancel_event)
        details = {
            "future_performance_version": metadata.get("future_performance_version"),
            "feature_version": metadata.get("feature_version"),
            "n_pairs": metadata.get("n_pairs"),
            "n_players": metadata.get("n_players"),
            "target_seasons": training_target_seasons,
            "excluded_latest_observed_seasons": excluded_latest,
        }
        _audit(
            "future_performance_training_completed",
            actor,
            active_profile,
            json.dumps(details, ensure_ascii=False),
        )
        _set_future_performance(
            status="complete",
            stage="Model ready",
            progress=100,
            message="Future Performance candidate pronto e validabile. Production non è stata modificata.",
            error=None,
            finished_at=_utcnow(),
            future_performance_version=metadata.get("future_performance_version"),
            feature_version=metadata.get("feature_version"),
            output=paths,
        )
    except TrainingCancelled:
        if candidate_dir is not None:
            shutil.rmtree(candidate_dir, ignore_errors=True)
        _audit("future_performance_training_cancelled", actor, active_profile or "", "Cancelled by operator")
        if cancel_event is not None:
            _mark_job_cancelled("future-performance", cancel_event)
        else:
            _set_future_performance(status="cancelled", stage="Cancelled", progress=100, message="Training cancelled; production unchanged.", finished_at=_utcnow())
    except Exception as exc:  # pragma: no cover
        error = _safe_error(exc)
        _audit("future_performance_training_failed", actor, active_profile or "", error)
        _set_future_performance(
            status="failed",
            stage="Failed",
            progress=100,
            message="Future Performance training failed.",
            error=error,
            finished_at=_utcnow(),
        )


def _bb_rating_worker(active_profile: str | None, actor: str, cancel_event: threading.Event | None = None) -> None:
    from basketball_ai.bb_rating.calibration import (
        BBRatingCalibrationConfig,
        build_calibration_report,
        write_calibration_report,
    )

    candidate_dir: Path | None = None
    try:
        _check_cancelled(cancel_event)
        if not active_profile:
            raise RuntimeError("Seleziona prima un profilo PostgreSQL")
        profile = load_profiles().get(active_profile)
        if not profile:
            raise RuntimeError(f"Profilo PostgreSQL '{active_profile}' non disponibile")
        _set_bb_rating(
            status="running",
            stage="Loading analysis data",
            progress=10,
            message=f"Caricamento dati BB-Rating dal profilo {active_profile}…",
            error=None,
            started_at=_utcnow(),
            finished_at=None,
        )
        _audit("bb_rating_calibration_started", actor, active_profile)
        data = load_all_data(
            profile_url(active_profile),
            str(profile.get("source_schema", "AI_Source")),
            purpose="analysis",
        )
        _check_cancelled(cancel_event)
        stats = data.get("player_stats")
        if not isinstance(stats, pd.DataFrame) or stats.empty:
            raise RuntimeError("Nessun dato player_stats disponibile per la calibrazione BB-Rating")
        _set_bb_rating(
            stage="Building calibration report",
            progress=42,
            message="Calcolo percentili, validazione OOS e struttura uncertainty…",
        )
        _check_cancelled(cancel_event)
        report = build_calibration_report(data, config=BBRatingCalibrationConfig())
        _check_cancelled(cancel_event)
        _set_bb_rating(
            stage="Writing serving artifact",
            progress=82,
            message="Scrittura report e artifact di serving…",
            calibration_version=report.get("calibration_version"),
            bb_rating_version=report.get("bb_rating_version"),
        )
        candidate_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
        output_dir = MODEL_ROOT / "candidates" / "bb-rating" / candidate_id
        candidate_dir = output_dir
        output_dir.mkdir(parents=True, exist_ok=False)
        _check_cancelled(cancel_event)
        paths = write_calibration_report(report, str(output_dir))
        _check_cancelled(cancel_event)
        details = {
            "calibration_version": report.get("calibration_version"),
            "bb_rating_version": report.get("bb_rating_version"),
            "rows": (report.get("dataset") or {}).get("rows"),
            "uncertainty_status": (report.get("uncertainty_calibration") or {}).get("status"),
        }
        _audit("bb_rating_calibration_completed", actor, active_profile, json.dumps(details, ensure_ascii=False))
        _set_bb_rating(
            status="complete",
            stage="Calibration ready",
            progress=100,
            message="BB-Rating calibration candidate pronto; production resta invariata fino alla promozione.",
            error=None,
            finished_at=_utcnow(),
            calibration_version=report.get("calibration_version"),
            bb_rating_version=report.get("bb_rating_version"),
            output=paths,
        )
    except TrainingCancelled:
        if candidate_dir is not None:
            shutil.rmtree(candidate_dir, ignore_errors=True)
        _audit("bb_rating_calibration_cancelled", actor, active_profile or "", "Cancelled by operator")
        if cancel_event is not None:
            _mark_job_cancelled("bb-rating", cancel_event)
        else:
            _set_bb_rating(status="cancelled", stage="Cancelled", progress=100, message="Calibration cancelled; production unchanged.", finished_at=_utcnow())
    except Exception as exc:  # pragma: no cover
        error = _safe_error(exc)
        _audit("bb_rating_calibration_failed", actor, active_profile or "", error)
        _set_bb_rating(
            status="failed",
            stage="Failed",
            progress=100,
            message="BB-Rating calibration failed.",
            error=error,
            finished_at=_utcnow(),
        )


def _bb_rating_prediction_job_worker(active_profile: str | None, actor: str, cancel_event: threading.Event | None = None) -> None:
    from basketball_ai.admin_web.model_lifecycle import validate_artifact
    from basketball_ai.bb_rating.future_prediction import BBRatingFuturePredictionModel
    from basketball_ai.data.postgres_loader import load_all_data

    candidate_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    output_dir = MODEL_ROOT / "candidates" / "bb-rating-prediction" / candidate_id
    try:
        _check_cancelled(cancel_event)
        if not active_profile:
            raise RuntimeError("Seleziona prima un profilo PostgreSQL")
        os.environ["DATABASE_PROFILE"] = active_profile
        with STATE.lock:
            STATE.bb_rating_prediction_job.update(status="running", stage="Loading canonical history", progress=8, message="Caricamento dello storico canonico completo per il BB Prediction Model…", error=None, started_at=_utcnow(), finished_at=None, output=None)
        _audit("bb_rating_prediction_training_started", actor, active_profile)
        data = load_all_data(purpose="analysis")
        _check_cancelled(cancel_event)
        with STATE.lock:
            STATE.bb_rating_prediction_job.update(stage="Walk-forward BB-Rating prediction", progress=25, message="Calcolo dei target BB-Rating ufficiali, degli scenari e della validazione walk-forward temporale…")
        model = BBRatingFuturePredictionModel(min_oof_samples=500)
        metadata = model.fit(data, include_latest_target_season=False)
        metadata["database_profile"] = active_profile
        snapshot_manifest = data.get("training_snapshot_manifest")
        metadata["training_snapshot_id"] = snapshot_manifest.get("snapshot_id") if isinstance(snapshot_manifest, dict) else None
        model.metadata.update(metadata)
        _check_cancelled(cancel_event)
        if not metadata.get("promotion_gate_passed", False):
            # The release gate evaluates the final serving policy, including safe
            # contextual fallbacks. Calibrated-only MAE is reported separately.
            mae = metadata.get(
                "oof_mae_after_scenario_fallback",
                metadata.get("oof_mae_after_calibration"),
            )
            mae_calibrated_model = metadata.get("oof_mae_after_calibration")
            baseline_mae = metadata.get("oof_baseline_mae")
            target_seasons = metadata.get("walk_forward_target_seasons") or []
            fold_count = int(metadata.get("walk_forward_fold_count") or len(target_seasons))
            regressions = metadata.get("segment_regressions") or []
            oof_support = metadata.get("oof_support") or {}
            unique_oof_players = oof_support.get("unique_players")
            minimum_oof_players = int(metadata.get("minimum_oof_unique_players") or 40)
            gate_failures: list[str] = []
            if fold_count < int(metadata.get("minimum_walk_forward_target_seasons") or 3):
                gate_failures.append(
                    f"Solo {fold_count} stagioni OOF; ne servono almeno "
                    f"{int(metadata.get('minimum_walk_forward_target_seasons') or 3)}"
                )
            if unique_oof_players is None:
                gate_failures.append("Conteggio dei giocatori OOF distinti assente")
            elif int(unique_oof_players) < minimum_oof_players:
                gate_failures.append(
                    f"Solo {int(unique_oof_players)} giocatori OOF distinti; ne servono almeno {minimum_oof_players}"
                )
            if int(metadata.get("duplicate_target_context_pairs") or 0) != 0:
                gate_failures.append("Sono presenti coppie duplicate per contesto target")
            if mae is None or baseline_mae is None:
                gate_failures.append("Metriche MAE modello/baseline non disponibili")
            elif float(mae) >= float(baseline_mae):
                gate_failures.append(
                    f"MAE modello {float(mae):.3f} non migliore del baseline "
                    f"{float(baseline_mae):.3f}"
                )
            if regressions:
                gate_failures.append(
                    f"{len(regressions)} gruppi supportati oltre la soglia di regressione"
                )
            if not gate_failures:
                gate_failures.append("Gate di promozione non superato; verificare il report completo")

            top_regressions = sorted(
                regressions,
                key=lambda row: float(row.get("mae") or 0) - float(row.get("baseline_mae") or 0),
                reverse=True,
            )[:10]
            failure_message = "Candidate non salvato. " + "; ".join(gate_failures) + "."
            diagnostics = {
                "candidate_id": candidate_id,
                "promotion_gate_passed": False,
                "gate_failures": gate_failures,
                "oof_samples": metadata.get("oof_samples"),
                "training_support": metadata.get("training_support") or {},
                "oof_support": oof_support,
                "calibration_support": metadata.get("calibration_support") or {},
                "duplicate_target_context_pairs": metadata.get("duplicate_target_context_pairs"),
                "unresolved_team_identity_rows": metadata.get("unresolved_team_identity_rows"),
                "mae": mae,
                "mae_calibrated_model": mae_calibrated_model,
                "mae_after_scenario_fallback": mae,
                "baseline_mae": baseline_mae,
                "rmse": metadata.get("oof_rmse_after_calibration"),
                "target_seasons": metadata.get("target_seasons") or [],
                "walk_forward_target_seasons": target_seasons,
                "walk_forward_fold_count": fold_count,
                "segment_regression_count": len(regressions),
                "segment_regressions": top_regressions,
                "under_supported_segment_count": len(metadata.get("under_supported_segments") or []),
                "scenario_metrics": metadata.get("scenario_metrics") or {},
            }
            _audit(
                "bb_rating_prediction_gate_failed",
                actor,
                active_profile,
                json.dumps(diagnostics, ensure_ascii=False, default=str),
            )
            with STATE.lock:
                STATE.bb_rating_prediction_job.update(
                    status="failed",
                    stage="Validation gates failed",
                    progress=100,
                    message="Walk-forward completato, ma i gate di qualità non sono stati superati.",
                    error=failure_message,
                    candidate_id=None,
                    output=diagnostics,
                    cancel_requested=False,
                    finished_at=_utcnow(),
                )
            return
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        artifact = model.save(output_dir)
        _check_cancelled(cancel_event)
        validation = validate_artifact("bb-rating-prediction", output_dir)
        _check_cancelled(cancel_event)
        if not validation.get("valid"):
            raise RuntimeError(validation.get("reason", "BB Prediction Model artifact validation failed"))
        metrics = metadata.get("overall_metrics") or metadata.get("metrics") or {}
        details = {
            "candidate_id": candidate_id,
            "oof_samples": metadata.get("oof_samples"),
            "training_support": metadata.get("training_support") or {},
            "oof_support": metadata.get("oof_support") or {},
            "calibration_support": metadata.get("calibration_support") or {},
            "duplicate_target_context_pairs": metadata.get("duplicate_target_context_pairs"),
            "unresolved_team_identity_rows": metadata.get("unresolved_team_identity_rows"),
            "mae": metadata.get(
                "oof_mae_after_scenario_fallback",
                metrics.get("mae", metadata.get("oof_mae_after_calibration")),
            ),
            "mae_calibrated_model": metadata.get("oof_mae_after_calibration"),
            "mae_after_scenario_fallback": metadata.get("oof_mae_after_scenario_fallback"),
            "rmse": metadata.get("oof_rmse_after_calibration", metrics.get("rmse")),
            "baseline_mae": metadata.get("oof_baseline_mae", metrics.get("baseline_mae")),
            "scenario_metrics": metadata.get("scenario_metrics") or {},
            "target_seasons": metadata.get("target_seasons") or [],
        }
        _audit("bb_rating_prediction_candidate_ready", actor, active_profile, json.dumps(details, ensure_ascii=False, default=str))
        with STATE.lock:
            STATE.bb_rating_prediction_job.update(status="complete", stage="Candidate validated", progress=100, message="BB Prediction Model validato come candidate. La produzione non è stata modificata.", error=None, finished_at=_utcnow(), candidate_id=candidate_id, output={**details, "path": str(output_dir), "validation": validation, "artifact": artifact})
    except TrainingCancelled:
        shutil.rmtree(output_dir, ignore_errors=True)
        _audit("bb_rating_prediction_training_cancelled", actor, active_profile or "", "Cancelled by operator")
        if cancel_event is not None:
            _mark_job_cancelled("bb-rating-prediction", cancel_event)
        else:
            with STATE.lock:
                STATE.bb_rating_prediction_job.update(status="cancelled", stage="Cancelled", progress=100, message="Training annullato; produzione invariata.", error=None, finished_at=_utcnow())
    except Exception as exc:
        error = _safe_error(exc)
        expected_artifact = output_dir / "bb_rating_future_model.joblib"
        if not expected_artifact.is_file():
            shutil.rmtree(output_dir, ignore_errors=True)
        _audit("bb_rating_prediction_training_failed", actor, active_profile or "", json.dumps({"candidate_id": candidate_id, "error": error}, ensure_ascii=False))
        with STATE.lock:
            STATE.bb_rating_prediction_job.update(status="failed", stage="Failed", progress=100, message="Training BB Prediction Model fallito; produzione invariata.", error=error, candidate_id=None, output=None, cancel_requested=False, finished_at=_utcnow())



def _api_request(path: str, payload: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
    api_key = os.environ.get("API_KEY", "").strip()
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    request = URLRequest(f"{API_BASE_URL}{path}", data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    started = datetime.now(timezone.utc)
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                body = {"raw": raw[:5000]}
            elapsed_ms = (datetime.now(timezone.utc) - started).total_seconds() * 1000
            return {"ok": 200 <= response.status < 300, "status": response.status, "latency_ms": round(elapsed_ms, 1), "body": body}
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"raw": raw[:5000]}
        elapsed_ms = (datetime.now(timezone.utc) - started).total_seconds() * 1000
        return {"ok": False, "status": exc.code, "latency_ms": round(elapsed_ms, 1), "body": body}
    except (URLError, TimeoutError, OSError) as exc:
        elapsed_ms = (datetime.now(timezone.utc) - started).total_seconds() * 1000
        return {"ok": False, "status": None, "latency_ms": round(elapsed_ms, 1), "body": None, "error": str(exc)[:500]}

def _diagnostic_request(payload: DiagnosticPayload) -> tuple[str, dict[str, Any]]:
    base = {"player_global_id": payload.player_global_id.strip(), "league": payload.league.strip().upper(), "season": payload.season}
    if payload.model == "bb_rating_prediction":
        return "/api/v2/bb-rating-prediction/player", {
            "player_global_id": payload.player_global_id.strip(),
            "source_season": payload.season,
            "source_league": payload.league.strip().upper(),
            "source_competition": payload.competition.strip().upper(),
            "target_league": payload.league.strip().upper(),
            "target_competition": payload.competition.strip().upper(),
        }
    if payload.model == "bb_rating":
        return "/api/v2/bb-rating/player", {**base, "phase": payload.competition.strip().upper(), "include_history": True, "history_limit": 8}
    if payload.model == "future_performance":
        return "/api/v2/future-performance/player", {**base, "competition": payload.competition.strip().upper()}
    metrics = [str(value).strip().upper() for value in payload.metrics if str(value).strip()]
    if not metrics:
        metrics = ["RAPTOR", "LEBRON", "VORP"]
    return "/api/v2/metric-rating/player-snapshot", {**base, "phase": payload.competition.strip().upper(), "metrics": metrics}

def _diagnostic_assertions(model: str, result: dict[str, Any]) -> list[dict[str, Any]]:
    body = result.get("body") if isinstance(result.get("body"), dict) else {}
    checks = [{"label": "HTTP 2xx", "ok": bool(result.get("ok"))}]
    if model == "bb_rating":
        checks += [
            {"label": "BB-Rating 1–100", "ok": isinstance(body.get("bb_rating"), (int, float)) and 1 <= float(body["bb_rating"]) <= 100},
            {"label": "History presente", "ok": isinstance(body.get("history"), list)},
            {"label": "Uncertainty presente", "ok": isinstance(body.get("uncertainty"), dict)},
        ]
    elif model == "future_performance":
        checks += [
            {"label": "Targets presenti", "ok": isinstance(body.get("targets"), dict) and bool(body.get("targets"))},
            {"label": "Versione modello presente", "ok": bool(body.get("future_performance_version"))},
        ]
    elif model == "bb_rating_prediction":
        prediction = body.get("prediction") if isinstance(body.get("prediction"), dict) else {}
        score = prediction.get("predicted_bb_rating")
        low = prediction.get("confidence_low_100")
        high = prediction.get("confidence_high_100")
        interval_ok = isinstance(low, (int, float)) and isinstance(high, (int, float)) and 1 <= float(low) <= float(high) <= 100
        checks += [
            {"label": "BB-Rating previsto 1–100", "ok": isinstance(score, (int, float)) and 1 <= float(score) <= 100},
            {"label": "Intervallo di incertezza 1–100", "ok": interval_ok},
            {"label": "Scenario dichiarato", "ok": bool(prediction.get("scenario"))},
        ]
    else:
        checks.append({"label": "Snapshot metriche presente", "ok": isinstance(body.get("metrics"), (dict, list)) or isinstance(body.get("ratings"), (dict, list))})
    return checks

def _run_diagnostic(payload: DiagnosticPayload, actor: str) -> dict[str, Any]:
    path, request_payload = _diagnostic_request(payload)
    result = _api_request(path, request_payload)
    checks = _diagnostic_assertions(payload.model, result)
    overall = bool(result.get("ok")) and all(bool(check["ok"]) for check in checks)
    _audit("api_diagnostic_test", actor, payload.model)
    return {"model": payload.model, "endpoint": path, "request": request_payload, "result": result, "checks": checks, "overall_ok": overall}


def _probe(path: str, headers: dict[str, str] | None = None) -> dict[str, Any]:
    try:
        request_headers = {"Accept": "application/json", **(headers or {})}
        req = URLRequest(f"{API_BASE_URL}{path}", headers=request_headers)
        with urlopen(req, timeout=2.0) as response:
            body = response.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError:
                parsed = {"raw": body[:300]}
            return {"ok": 200 <= response.status < 300, "status": response.status, "body": parsed}
    except Exception as exc:
        return {"ok": False, "status": None, "body": None, "error": str(exc)[:300]}


def _probe_internal_health() -> dict[str, Any]:
    """Fetch detailed runtime state using the Admin-to-API service credential."""
    api_key = os.environ.get("API_KEY", "").strip()
    if not api_key:
        return {
            "ok": False,
            "status": None,
            "body": None,
            "error": "API_KEY is not configured in the Admin container",
        }
    return _probe(
        "/internal/health/details",
        headers={"X-API-Key": api_key},
    )


def _restart_inference_api(timeout_seconds: float = 90.0) -> dict[str, Any]:
    """Request a controlled API-container restart and wait for readiness."""
    api_key = os.environ.get("API_KEY", "").strip()
    if not api_key:
        return {"ok": False, "error": "API_KEY is not configured; automatic API restart is unavailable"}
    request = URLRequest(
        f"{API_BASE_URL}/internal/restart",
        data=b"{}",
        headers={"Accept": "application/json", "Content-Type": "application/json", "X-API-Key": api_key},
        method="POST",
    )
    try:
        with urlopen(request, timeout=8.0) as response:
            body = json.loads(response.read().decode("utf-8", errors="replace") or "{}")
            if response.status != 202 or not body.get("accepted"):
                return {"ok": False, "error": "Inference API did not accept the restart request", "status": response.status}
    except Exception as exc:
        return {"ok": False, "error": f"Could not request API restart: {str(exc)[:300]}"}

    # Avoid mistaking the still-running old process for a successful restart.
    time.sleep(2.0)
    deadline = time.monotonic() + max(5.0, timeout_seconds)
    last_probe: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last_probe = _probe("/health/ready")
        if last_probe.get("ok"):
            return {"ok": True, "status": "ready", "health": last_probe.get("body")}
        time.sleep(1.0)
    return {
        "ok": False,
        "error": "Inference API did not become ready after the restart request",
        "last_health": last_probe,
    }


def _scenario_entity_rows(entity: str, query: str, limit: int = 12) -> list[dict[str, Any]]:
    """Search canonical entities with DB lookup and optional loaded-data enrichment.

    PostgreSQL/AI_Source is authoritative for the base player/team identity.
    Loaded control-center data is strictly additive enrichment and must never be
    required for the lookup to succeed.
    """
    with STATE.lock:
        profile_name = STATE.active_profile
        loaded = STATE.data

    max_rows = max(1, min(int(limit), 20))
    search = str(query or "").strip()
    rows: list[dict[str, Any]] = []

    if profile_name:
        profile = load_profiles().get(profile_name)
        if profile:
            schema = str(profile.get("source_schema", "AI_Source"))
            if not _SCHEMA_RE.fullmatch(schema):
                raise RuntimeError("Invalid PostgreSQL source schema")
            table = "Players" if entity == "player" else "Teams"

            # Keep the authoritative lookup limited to columns guaranteed by the
            # canonical AI_Source contract. Fields such as current_league_key,
            # current_team_id, short_name and league_key are enrichment-only.
            columns = (
                "id, global_id, name, position"
                if entity == "player"
                else "id, global_id, name, league_id"
            )
            if search:
                if entity == "player":
                    search_where = (
                        "lower(coalesce(name, '')) LIKE lower(:query) "
                        "OR lower(coalesce(CAST(global_id AS text), '')) LIKE lower(:query)"
                    )
                else:
                    search_where = (
                        "lower(coalesce(name, '')) LIKE lower(:query) "
                        "OR lower(coalesce(CAST(global_id AS text), '')) LIKE lower(:query)"
                    )
                statement = text(
                    f'SELECT {columns} FROM "{schema}"."{table}" '
                    f"WHERE {search_where} "
                    "ORDER BY CASE WHEN lower(coalesce(name, '')) = lower(:exact) THEN 0 "
                    "WHEN lower(coalesce(name, '')) LIKE lower(:prefix) THEN 1 ELSE 2 END, "
                    f"name NULLS LAST LIMIT {max_rows}"
                )
                params = {
                    "query": f"%{search}%",
                    "exact": search,
                    "prefix": f"{search}%",
                }
            else:
                statement = text(
                    f'SELECT {columns} FROM "{schema}"."{table}" '
                    "ORDER BY name NULLS LAST LIMIT :limit"
                )
                params = {"limit": max_rows}

            try:
                with get_engine(profile_url(profile_name)).connect() as connection:
                    rows = [dict(row) for row in connection.execute(statement, params).mappings().all()]
            except Exception as exc:
                engine = get_engine(profile_url(profile_name))
                try:
                    diagnostics = _source_object_diagnostics(engine, schema, [table])
                finally:
                    engine.dispose()
                current_user = diagnostics.get("current_user", "unknown")
                object_info = diagnostics.get("objects", {}).get(table, {})
                detail = (
                    f'Scenario entity lookup failed for "{schema}"."{table}" '
                    f'as PostgreSQL user "{current_user}": {str(exc).strip() or exc.__class__.__name__}; '
                    f'object_exists={bool(object_info.get("exists"))}; '
                    f'select_allowed={bool(object_info.get("select"))}'
                )
                raise RuntimeError(detail) from exc

    if not rows and isinstance(loaded, dict):
        table_key = "players" if entity == "player" else "teams"
        frame = loaded.get(table_key)
        if isinstance(frame, pd.DataFrame) and not frame.empty and "id" in frame.columns:
            work = frame.copy()

            def contains(column: str) -> pd.Series:
                if column not in work.columns:
                    return pd.Series(False, index=work.index)
                return work[column].fillna("").astype(str).str.contains(
                    search, case=False, regex=False, na=False
                )

            if search:
                match = contains("name") | contains("global_id")
                if entity == "team":
                    match = match | contains("short_name")
                work = work.loc[match].copy()

                def rank(value: Any) -> int:
                    value = str(value or "").strip().lower()
                    needle = search.lower()
                    if value == needle:
                        return 0
                    if value.startswith(needle):
                        return 1
                    return 2

                work["_search_rank"] = (
                    work["name"].map(rank) if "name" in work.columns else 2
                )
                work = work.sort_values(
                    ["_search_rank", "name"],
                    ascending=[True, True],
                    na_position="last",
                    kind="stable",
                )
            elif "name" in work.columns:
                work = work.sort_values("name", na_position="last", kind="stable")
            rows = work.head(max_rows).to_dict("records")

    if not rows:
        return []

    def value_text(source_row: Any, key: str) -> str:
        value = source_row.get(key)
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return ""
        return str(value).strip()

    team_global_by_id: dict[str, str] = {}
    team_name_by_id: dict[str, str] = {}
    if entity == "player" and isinstance(loaded, dict):
        teams_frame = loaded.get("teams")
        if isinstance(teams_frame, pd.DataFrame) and {"id", "global_id"}.issubset(teams_frame.columns):
            for team_row in teams_frame.to_dict("records"):
                raw_team_id = value_text(team_row, "id")
                numeric_team_id = _to_int(team_row.get("id")) if raw_team_id else None
                team_id = str(numeric_team_id) if numeric_team_id is not None else raw_team_id
                global_value = value_text(team_row, "global_id")
                name_value = value_text(team_row, "name")
                if team_id and global_value:
                    team_global_by_id[team_id] = global_value
                if team_id and name_value:
                    team_name_by_id[team_id] = name_value

    records: list[dict[str, Any]] = []
    loaded_entity_by_id: dict[str, dict[str, Any]] = {}
    loaded_entity_by_global_id: dict[str, dict[str, Any]] = {}
    loaded_entities_by_name: dict[str, list[dict[str, Any]]] = {}
    if isinstance(loaded, dict):
        entity_frame = loaded.get("players" if entity == "player" else "teams")
        if isinstance(entity_frame, pd.DataFrame) and "id" in entity_frame.columns:
            loaded_records = entity_frame.to_dict("records")
            loaded_entity_by_id = {
                value_text(item, "id"): item
                for item in loaded_records
                if value_text(item, "id")
            }
            loaded_entity_by_global_id = {
                value_text(item, "global_id"): item
                for item in loaded_records
                if value_text(item, "global_id")
            }
            for item in loaded_records:
                exact_name = " ".join(value_text(item, "name").casefold().split())
                if exact_name:
                    loaded_entities_by_name.setdefault(exact_name, []).append(item)
    # Name-only enrichment is permitted only for a unique exact-name match;
    # ambiguous names never borrow current-team metadata from another player.
    loaded_entity_by_unique_name = {
        name: matches[0]
        for name, matches in loaded_entities_by_name.items()
        if len(matches) == 1
    }
    for row in rows:
        # Canonical GlobalId is strongest, internal ID is a compatibility fallback,
        # and unique exact-name matching enriches metadata only (never identity).
        by_global_id = loaded_entity_by_global_id.get(value_text(row, "global_id"), {})
        by_internal_id = loaded_entity_by_id.get(value_text(row, "id"), {})
        exact_name = " ".join(value_text(row, "name").casefold().split())
        by_unique_name = loaded_entity_by_unique_name.get(exact_name, {})
        loaded_entity = by_global_id or by_internal_id or by_unique_name
        row = {**loaded_entity, **row}
        # SQL source contracts may expose these enrichment-only fields as NULL;
        # preserve trustworthy in-memory values instead of overwriting them.
        for metadata_key in ("current_team_id", "current_league_key", "short_name"):
            if not value_text(row, metadata_key) and value_text(loaded_entity, metadata_key):
                row[metadata_key] = loaded_entity[metadata_key]
        internal_id = value_text(row, "id")
        if not internal_id:
            continue
        global_id = value_text(row, "global_id")
        name = value_text(row, "name") or global_id or internal_id
        if entity == "player":
            subtitle_values = (value_text(row, "position"),)
        else:
            # Team autocomplete keeps the short-name label from the loaded
            # canonical snapshot while the full name remains the display name.
            subtitle_values = (value_text(row, "short_name"),)
        subtitle = " · ".join(value for value in subtitle_values if value and value != name)

        league_keys: list[str] = []
        contexts: list[dict[str, Any]] = []
        try:
            if isinstance(loaded, dict):
                if entity == "player":
                    stats_frame = loaded.get("player_stats")
                    required = {"player_id", "league_key", "season", "competition"}
                    if isinstance(stats_frame, pd.DataFrame) and required.issubset(stats_frame.columns):
                        target_id = _to_int(internal_id)
                        context_rows = stats_frame[
                            stats_frame["player_id"].map(_to_int) == target_id
                        ].copy()
                        if not context_rows.empty:
                            context_rows["_season_year"] = _numeric_seasons(context_rows)
                            context_rows = context_rows.dropna(subset=["_season_year"]).sort_values(
                                ["league_key", "_season_year", "competition"],
                                ascending=[True, False, True],
                                kind="stable",
                            )
                            for league_key, group in context_rows.groupby(
                                context_rows["league_key"].astype(str).str.strip().str.upper(),
                                sort=True,
                            ):
                                if not league_key:
                                    continue
                                latest = group.iloc[0]
                                team_id_text = value_text(latest, "team_id")
                                contexts.append(
                                    {
                                        "league_key": league_key,
                                        "season": int(latest["_season_year"]),
                                        "competition": value_text(latest, "competition").upper(),
                                        "team_global_id": team_global_by_id.get(team_id_text, ""),
                                        "team_name": team_name_by_id.get(team_id_text, ""),
                                    }
                                )
                            league_keys = [item["league_key"] for item in contexts]
                else:
                    team_history = loaded.get("team_season_stats")
                    required = {"global_id", "league_key", "season", "competition"}
                    if isinstance(team_history, pd.DataFrame) and required.issubset(team_history.columns):
                        context_rows = team_history[
                            team_history["global_id"].astype(str).str.strip() == global_id
                        ].copy()
                        if not context_rows.empty:
                            context_rows["_season_year"] = _numeric_seasons(context_rows)
                            context_rows = context_rows.dropna(subset=["_season_year"]).sort_values(
                                ["league_key", "_season_year"],
                                ascending=[True, False],
                                kind="stable",
                            )
                            for league_key, group in context_rows.groupby(
                                context_rows["league_key"].astype(str).str.strip().str.upper(),
                                sort=True,
                            ):
                                if not league_key:
                                    continue
                                latest = group.iloc[0]
                                contexts.append(
                                    {
                                        "league_key": league_key,
                                        "season": int(latest["_season_year"]),
                                        "competition": value_text(latest, "competition").upper(),
                                    }
                                )
                            league_keys = [item["league_key"] for item in contexts]
        except (KeyError, TypeError, ValueError, OverflowError):
            # Autocomplete must never fail because optional context enrichment is malformed.
            league_keys = []
            contexts = []

        current_league_key = ""
        current_team_global_id = ""
        current_team_name = ""
        if entity == "player":
            # Loaded player metadata is an authoritative current-context hint;
            # historical competition stats may not include the current season's
            # team relation (or may not carry team_id at all).
            metadata_league_key = value_text(row, "current_league_key").upper()
            raw_metadata_team_id = value_text(row, "current_team_id")
            numeric_metadata_team_id = _to_int(row.get("current_team_id")) if raw_metadata_team_id else None
            metadata_team_id = (
                str(numeric_metadata_team_id)
                if numeric_metadata_team_id is not None
                else raw_metadata_team_id
            )
            if contexts:
                latest_context = max(
                    contexts,
                    key=lambda item: (item.get("season", 0), item.get("league_key", "")),
                )
                current_league_key = metadata_league_key or str(latest_context.get("league_key") or "")
                current_team_global_id = str(latest_context.get("team_global_id") or "")
                current_team_name = str(latest_context.get("team_name") or "")
            else:
                current_league_key = metadata_league_key
            current_team_global_id = current_team_global_id or team_global_by_id.get(metadata_team_id, "")
            current_team_name = current_team_name or team_name_by_id.get(metadata_team_id, "")
            if current_league_key and current_league_key not in league_keys:
                league_keys.append(current_league_key)

        records.append(
            {
                "selection_id": internal_id,
                "global_id": global_id,
                "name": name,
                "subtitle": subtitle,
                "league_key": current_league_key if entity == "player" else "",
                "current_team_global_id": current_team_global_id,
                "current_team_name": current_team_name,
                "league_keys": league_keys,
                "contexts": contexts,
                "identity_status": "canonical" if global_id else "unreconciled",
            }
        )
    return records

def _resolve_scenario_selections(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate opaque admin selections to canonical global IDs server-side."""
    resolved = dict(payload)
    with STATE.lock:
        profile_name = STATE.active_profile
        loaded = STATE.data
    if not profile_name:
        if not isinstance(loaded, dict):
            raise RuntimeError("Seleziona e carica prima un profilo database")
        # Resolve selections against the already-loaded canonical snapshot.
        # This is a controlled fallback, not fuzzy matching: only exact internal
        # IDs with non-empty GlobalIds are accepted.
        for entity, selection_key, global_key, table_key in (
            ("player", "player_selection_ids", "player_global_ids", "players"),
            ("team", "team_selection_ids", "team_global_ids", "teams"),
        ):
            selections = [
                str(value).strip()
                for value in resolved.pop(selection_key, [])
                if str(value).strip()
            ]
            if not selections:
                continue
            frame = loaded.get(table_key)
            if not isinstance(frame, pd.DataFrame) or not {"id", "global_id"}.issubset(frame.columns):
                raise RuntimeError(f"Dataset {entity} non disponibile per risolvere la selezione")
            lookup = {
                str(row["id"]).strip(): str(row["global_id"]).strip()
                for row in frame.to_dict("records")
                if row.get("id") is not None and str(row.get("global_id") or "").strip()
            }
            missing = [value for value in selections if value not in lookup]
            if missing:
                raise RuntimeError(
                    f"{entity} selezionato non ha un GlobalId riconciliato: {missing[0]}"
                )
            resolved[global_key] = [lookup[value] for value in selections]
        return resolved
    profile = load_profiles().get(profile_name)
    if not profile:
        raise RuntimeError("Profilo database attivo non disponibile")
    schema = str(profile.get("source_schema", "AI_Source"))
    if not _SCHEMA_RE.fullmatch(schema):
        raise RuntimeError("Invalid PostgreSQL source schema")
    with get_engine(profile_url(profile_name)).connect() as connection:
        for entity, selection_key, global_key, table in (
            ("player", "player_selection_ids", "player_global_ids", "Players"),
            ("team", "team_selection_ids", "team_global_ids", "Teams"),
        ):
            selections = [str(value).strip() for value in resolved.pop(selection_key, []) if str(value).strip()]
            if not selections:
                continue
            placeholders, params = [], {}
            for index, value in enumerate(selections):
                key = f"id_{index}"
                placeholders.append(f":{key}")
                params[key] = value
            rows = connection.execute(
                text(
                    f'SELECT id, global_id FROM "{schema}"."{table}" '
                    f'WHERE id::text IN ({", ".join(placeholders)})'
                ),
                params,
            ).mappings().all()
            by_id = {
                str(row["id"]): str(row["global_id"])
                for row in rows
                if row.get("global_id") not in (None, "")
            }
            missing = [value for value in selections if value not in by_id]
            if missing:
                raise RuntimeError(
                    f"{entity} selezionato non ha ancora un GlobalId riconciliato: {missing[0]}"
                )
            resolved[global_key] = [by_id[value] for value in selections]
    return resolved

def _evaluate_scenario(payload: dict[str, Any]) -> dict[str, Any]:
    """Forward an authenticated admin request to the API scenario engine."""
    api_key = os.environ.get("API_KEY", "").strip()
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key
    request = URLRequest(
        f"{API_BASE_URL}/api/v2/scenarios/evaluate",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=45.0) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(body).get("detail", body)
        except json.JSONDecodeError:
            detail = body
        raise RuntimeError(f"Scenario API: {detail}") from exc
    except URLError as exc:
        raise RuntimeError("Scenario API non raggiungibile") from exc


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
    )
    if (
        request.url.path == "/"
        or request.url.path.startswith("/admin-api/")
        or request.url.path.startswith("/assets/")
    ):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.on_event("startup")
def startup() -> None:
    ensure_default_admin()


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def index() -> HTMLResponse:
    html = (STATIC_ROOT / "index.html").read_text(encoding="utf-8")
    marker = '<script src="/assets/future_performance_ui.js?v=2.5.1" defer></script>'
    if marker not in html:
        html = html.replace("</body>", marker + "\n</body>")
    return HTMLResponse(
        content=html,
        headers={"Cache-Control": "no-store"},
    )


def _login_response(payload: LoginPayload, *, browser_form: bool = False) -> Response:
    """Validate credentials and issue the session; native form posts get a clean redirect."""
    ok, user = check_credentials(payload.username, payload.password)
    if not ok:
        if browser_form:
            # Never reflect form fields into the URL, including on failure.
            return RedirectResponse(url="/?login=failed", status_code=303)
        raise HTTPException(status_code=401, detail="Credenziali non valide")
    username = payload.username.strip().lower()
    role = str(user.get("role", "viewer"))
    token = create_session_token(username, role, ttl_days=COOKIE_TTL_DAYS)
    csrf = secrets.token_urlsafe(32)
    if browser_form:
        response: Response = RedirectResponse(url="/", status_code=303)
    else:
        response = JSONResponse({"authenticated": True, "user": {"username": username, "role": role}})
    max_age = COOKIE_TTL_DAYS * 86400
    response.set_cookie(SESSION_COOKIE, token, max_age=max_age, httponly=True, secure=COOKIE_SECURE, samesite="strict", path="/")
    response.set_cookie(CSRF_COOKIE, csrf, max_age=max_age, httponly=False, secure=COOKIE_SECURE, samesite="strict", path="/")
    return response


def login(payload: LoginPayload) -> Response:
    """JSON-login implementation retained for internal callers and API tests."""
    return _login_response(payload)


@app.post("/admin-api/login")
async def login_endpoint(request: Request) -> Response:
    """Accept JSON from the app and URL-encoded POST only as a safe no-JS fallback."""
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type == "application/json":
        try:
            raw_payload = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Payload login non valido") from exc
        try:
            payload = LoginPayload.model_validate(raw_payload)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail="Payload login non valido") from exc
        return _login_response(payload)

    if content_type == "application/x-www-form-urlencoded":
        raw_form = await request.body()
        fields = parse_qs(raw_form.decode("utf-8", errors="replace"), keep_blank_values=True)
        try:
            payload = LoginPayload(
                username=fields.get("username", [""])[0],
                password=fields.get("password", [""])[0],
            )
        except ValidationError:
            return RedirectResponse(url="/?login=failed", status_code=303)
        return _login_response(payload, browser_form=True)

    raise HTTPException(status_code=415, detail="Content-Type login non supportato")


@app.get("/admin-api/session")
def session(user: dict[str, str] = Depends(_user_from_request)) -> dict[str, Any]:
    return {"authenticated": True, "user": {"username": user["username"], "role": user["role"]}}


@app.post("/admin-api/logout")
def logout(request: Request, user: dict[str, str] = Depends(_user_from_request)) -> Response:
    revoke_session_token(user["token"])
    response = JSONResponse({"ok": True})
    response.delete_cookie(SESSION_COOKIE, path="/")
    response.delete_cookie(CSRF_COOKIE, path="/")
    return response


def _api_bb_prediction_ready() -> bool:
    """Check only the direct BB Prediction release through private runtime diagnostics."""
    response = _probe_internal_health()
    body = response.get("body") if isinstance(response.get("body"), dict) else {}
    return bool(response.get("ok") and body.get("bb_rating_future_prediction_loaded"))


@app.get("/admin-api/overview")
async def overview(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    del user
    with STATE.lock:
        data_loaded = STATE.data is not None
        summary = dict(STATE.summary)
        active_profile = STATE.active_profile
    api_live = await asyncio.to_thread(_probe, "/health/live")
    readiness = [
        {
            "component": "PostgreSQL source",
            "status": "ok" if data_loaded else "warning",
            "label": "OK" if data_loaded else "Da verificare",
            "detail": active_profile or "Seleziona e carica un profilo",
            "action": "data",
        },
        {
            "component": "Competition context",
            "status": "ok" if data_loaded and summary.get("team_rows", 0) > 0 else "warning",
            "label": "OK" if data_loaded and summary.get("team_rows", 0) > 0 else "Da verificare",
            "detail": '"AI_Source"."PlayerCompetitionStats" + "TeamCompetitionStats"',
            "action": "data",
        },
        {
            "component": "BB Prediction Model",
            "status": "ok" if _api_bb_prediction_ready() else "warning",
            "label": "Ready" if _api_bb_prediction_ready() else "Candidate da validare/promuovere",
            "detail": "Previsione diretta del BB-Rating ufficiale 1–100",
            "action": "model-releases",
        },
        {
            "component": "Player Future Performance",
            "status": "ok" if _future_performance_status().get("ready") else "warning",
            "label": "Ready" if _future_performance_status().get("ready") else "Model da generare",
            "detail": (
                f"v{_future_performance_status().get('future_performance_version') or '—'} · "
                f"{(_future_performance_status().get('dataset') or {}).get('n_pairs') or 0} training pairs"
            ),
            "action": "future-performance",
        },
        {
            "component": "BB-Rating",
            "status": "ok" if _bb_rating_status().get("ready") else "warning",
            "label": "Ready" if _bb_rating_status().get("ready") else "Artifact da verificare",
            "detail": (
                f"v{_bb_rating_status().get('bb_rating_version') or '—'} · "
                f"calibration {_bb_rating_status().get('calibration_version') or '—'}"
            ),
            "action": "bb-rating",
        },
    ]
    return {
        "utc": _utcnow(),
        "database": active_profile or "Not selected",
        "data_loaded": data_loaded,
        "summary": summary,
        "bb_rating": _bb_rating_status(),
        "future_performance": _future_performance_status(),
        "readiness": readiness,
        "api": {"online": bool(api_live.get("ok")), "version": "V2", "detail": api_live},
    }


@app.get("/admin-api/profiles")
def profiles(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    del user
    values = load_profiles()
    masked = {
        name: {key: ("••••••••" if key == "password" else value) for key, value in profile.items()}
        for name, profile in values.items()
    }
    with STATE.lock:
        active = STATE.active_profile
    return {"profiles": masked, "active": active}


@app.post("/admin-api/profiles")
def save_database_profile(payload: ProfilePayload, user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    _ensure_no_data_onboarding_job()
    existing = load_profiles().get(payload.name, {})
    password = payload.password or str(existing.get("password", ""))
    if not password:
        raise HTTPException(status_code=400, detail="Password PostgreSQL richiesta")
    save_profile(
        payload.name,
        {
            "host": payload.host,
            "port": payload.port,
            "database": payload.database,
            "user": payload.user,
            "password": password,
            "source_schema": payload.source_schema,
            "ai_schema": payload.ai_schema,
        },
    )
    return {"ok": True, "profile": payload.name, "actor": user["username"]}


@app.post("/admin-api/profiles/{name}/test")
async def test_database_profile(name: str, user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    del user
    if name not in load_profiles():
        raise HTTPException(status_code=404, detail="Profilo non trovato")

    def test() -> None:
        with get_engine(profile_url(name)).connect() as connection:
            connection.exec_driver_sql("SELECT 1")

    try:
        await asyncio.to_thread(test)
        return {"ok": True, "message": "Connessione PostgreSQL riuscita"}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=_safe_error(exc)) from exc


@app.post("/admin-api/profiles/{name}/load")
async def load_database_profile(name: str, user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    _ensure_no_data_onboarding_job()
    del user
    profiles_map = load_profiles()
    profile = profiles_map.get(name)
    if profile is None:
        raise HTTPException(status_code=404, detail="Profilo non trovato")
    try:
        # The admin load step prepares the core forecasting dataset.  Simulation
        # feeds contain possession-level data and can be orders of magnitude
        # larger; they are deliberately loaded only by consumers that need them.
        loaded = await asyncio.to_thread(
            load_all_data,
            profile_url(name),
            profile.get("source_schema", "AI_Source"),
            include_optional=False,
            purpose="training",
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=_safe_error(exc)) from exc
    summary = _summary(loaded)
    snapshot = await asyncio.to_thread(
        create_training_snapshot,
        loaded,
        profile=name,
    )
    with STATE.lock:
        STATE.data = loaded
        STATE.active_profile = name
        STATE.summary = summary
        STATE.snapshot = snapshot
    return {"ok": True, "profile": name, "summary": summary, "snapshot": snapshot}


@app.post("/admin-api/auto-load")
async def auto_load_database(user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    """Refresh core data and prepare a reproducible snapshot when the BO is opened."""
    _ensure_no_data_onboarding_job()
    profiles_map = load_profiles()
    with STATE.lock:
        active = STATE.active_profile

    configured = os.getenv("DATABASE_PROFILE", "").strip()
    if active not in profiles_map:
        active = configured if configured in profiles_map else None
    if active is None and len(profiles_map) == 1:
        active = next(iter(profiles_map))

    if active is None:
        if not profiles_map:
            message = "Nessun profilo PostgreSQL configurato. Crea un profilo in Dati e snapshot."
        else:
            message = (
                "Sono presenti più profili PostgreSQL e nessuno è selezionato. "
                "Imposta DATABASE_PROFILE oppure seleziona un profilo univoco."
            )
        return {"ok": False, "loaded": False, "message": message, "profiles_available": sorted(profiles_map)}

    result = await load_database_profile(active, user)
    return {
        **result,
        "loaded": True,
        "message": f"Dati aggiornati automaticamente dal database PostgreSQL '{active}'.",
    }


@app.get("/admin-api/snapshots")
def snapshots(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    del user
    with STATE.lock:
        active = dict(STATE.snapshot) if STATE.snapshot else None
    return {"active": active, "snapshots": list_training_snapshots()}


@app.get("/admin-api/season-lifecycle")
def season_lifecycle(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    del user
    with STATE.lock:
        seasons = list(STATE.summary.get("seasons", []))
    return {"seasons": _lifecycle_rows(seasons)}


@app.post("/admin-api/season-lifecycle")
def update_season_lifecycle(
    payload: SeasonLifecyclePayload, user: dict[str, str] = Depends(_csrf)
) -> dict[str, Any]:
    values = _season_lifecycle()
    values[str(payload.season)] = {"status": payload.status, "updated_at": _utcnow(), "updated_by": user["username"]}
    _save_season_lifecycle(values)
    return {"ok": True, "season": payload.season, "status": payload.status}


@app.post("/admin-api/snapshots/{snapshot_id}/activate")
async def activate_snapshot(
    snapshot_id: str, user: dict[str, str] = Depends(_csrf)
) -> dict[str, Any]:
    del user
    try:
        loaded = await asyncio.to_thread(load_training_snapshot, snapshot_id)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=_safe_error(exc)) from exc
    summary = _summary(loaded)
    manifest = next(
        (item for item in list_training_snapshots() if item.get("snapshot_id") == snapshot_id),
        {"snapshot_id": snapshot_id},
    )
    with STATE.lock:
        STATE.data = loaded
        STATE.active_profile = str(manifest.get("profile") or STATE.active_profile or "snapshot")
        STATE.summary = summary
        STATE.snapshot = manifest
    return {"ok": True, "profile": STATE.active_profile, "summary": summary, "snapshot": manifest}


@app.post("/admin-api/jobs/{job_name}/cancel")
def cancel_training_job(
    job_name: str,
    user: dict[str, str] = Depends(_csrf),
) -> dict[str, Any]:
    _ensure_no_data_onboarding_job()
    del user
    attribute = _JOB_STATE_ATTRIBUTES.get(job_name)
    if attribute is None:
        raise HTTPException(status_code=404, detail="Unknown training job")
    with STATE.lock:
        job = getattr(STATE, attribute)
        if job.get("status") not in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="No active training job to cancel")
        event = STATE.cancel_events.get(job_name)
        if event is None:
            raise HTTPException(status_code=409, detail="Cancellation is not available for this job instance")
        event.set()
        job.update(
            cancel_requested=True,
            message="Cancellation requested; waiting for the current computation to reach a safe checkpoint.",
        )
    return {
        "ok": True,
        "job": job_name,
        "status": "cancellation_requested",
        "message": "Interruzione richiesta; il job si fermerà al prossimo checkpoint sicuro.",
    }


@app.get("/admin-api/scenario-entities")
def scenario_entities(
    entity: str = "player",
    q: str = "",
    limit: int = 12,
    user: dict[str, str] = Depends(_operator),
) -> dict[str, Any]:
    del user
    entity = entity.strip().lower()
    if entity not in {"player", "team"}:
        raise HTTPException(status_code=400, detail="entity must be player or team")
    try:
        items = _scenario_entity_rows(entity, q, limit)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=_safe_error(exc)) from exc
    return {"entity": entity, "items": items}


@app.post("/admin-api/scenarios/evaluate")
async def evaluate_scenario(payload: dict[str, Any], user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    """Expose the production scenario engine in the authenticated admin UI."""
    del user
    try:
        resolved_payload = _resolve_scenario_selections(payload)
        return await asyncio.to_thread(_evaluate_scenario, resolved_payload)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=_safe_error(exc)) from exc


def _cleanup_idle_incomplete_model_candidates() -> dict[str, list[str]]:
    with STATE.lock:
        jobs = {
            "bb-rating-prediction": STATE.bb_rating_prediction_job.get("status"),
            "bb-rating": STATE.bb_rating.get("status"),
            "future-performance": STATE.future_performance.get("status"),
            "causal-attribution": STATE.causal_model_job.get("status"),
        }
    removed: dict[str, list[str]] = {}
    for model, status in jobs.items():
        if status in {"queued", "running"}:
            continue
        stale = cleanup_incomplete_candidates(MODEL_ROOT, model)
        if stale:
            removed[model] = stale
            _audit(
                "incomplete_model_candidates_removed",
                "system",
                model,
                json.dumps({"candidate_ids": stale}, ensure_ascii=False),
            )
    return removed


@app.get("/admin-api/bb-rating-prediction")
def bb_rating_prediction_status(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    del user
    _cleanup_idle_incomplete_model_candidates()
    with STATE.lock:
        job = dict(STATE.bb_rating_prediction_job)
    return {"job": job, "release": inspect_model(MODEL_ROOT, "bb-rating-prediction"), "minimum_oof_samples": 500, "target_scale": "official_bb_rating_1_100"}


@app.post("/admin-api/bb-rating-prediction/train")
def start_bb_rating_prediction(user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    _ensure_no_data_onboarding_job()
    actor = user["username"]
    with STATE.lock:
        job, active_profile = dict(STATE.bb_rating_prediction_job), STATE.active_profile
    if job.get("status") in {"running", "queued"}:
        raise HTTPException(status_code=409, detail="BB Prediction Model training already running")
    if not active_profile:
        raise HTTPException(status_code=400, detail="Seleziona prima un profilo PostgreSQL")
    with STATE.lock:
        STATE.bb_rating_prediction_job.update(
            status="queued",
            stage="Queued",
            progress=0,
            message="BB Prediction Model training queued.",
            error=None,
            cancel_requested=False,
            candidate_id=None,
            output=None,
            started_at=_utcnow(),
            finished_at=None,
        )
    cancel_event = _new_cancel_event("bb-rating-prediction")
    STATE.bb_rating_prediction_job_executor.submit(_bb_rating_prediction_job_worker, active_profile, actor, cancel_event)
    with STATE.lock:
        current = dict(STATE.bb_rating_prediction_job)
    return {"ok": True, "profile": active_profile, "job": current}


# ---------------------------------------------------------------------------
# Scouting configuration (administrator only)
# ---------------------------------------------------------------------------

def _scouting_store() -> ScoutingConfigStore:
    return ScoutingConfigStore(MODEL_ROOT)


def _scouting_catalog() -> dict[str, Any]:
    """Leagues and competitions of the loaded dataset, to build override scopes."""
    with STATE.lock:
        data = STATE.data
    if not isinstance(data, dict) or data.get("player_stats") is None:
        return {"leagues": [], "competitions": [], "data_loaded": False}
    stats = data["player_stats"]
    league_dict = data.get("league_dict", {}) or {}
    league_ids = sorted({int(v) for v in stats["league_id"].dropna().unique()}) if "league_id" in stats.columns else []
    leagues = []
    for lid in league_ids:
        row = league_dict.get(lid, {}) or {}
        key = str(row.get("league_key", row.get("code", row.get("name", lid)))).strip().upper()
        leagues.append({"league_key": key, "name": str(row.get("name", key))})
    competitions = sorted({str(v).strip().upper() for v in stats["competition"].dropna().unique()}) if "competition" in stats.columns else []
    return {"leagues": leagues, "competitions": competitions, "data_loaded": True}


def _scouting_overview() -> dict[str, Any]:
    store = _scouting_store()
    config = store.load()
    with STATE.lock:
        job = {k: v for k, v in STATE.scouting_calibration_job.items() if k != "report"}
        report = STATE.scouting_calibration_job.get("report")
    return {
        "specs": specs_for_ui(),
        "config": config.to_dict(),
        "status": config.status,
        "history": store.history(),
        "catalog": _scouting_catalog(),
        "job": job,
        "report": report,
    }


class ScoutingConfigPayload(BaseModel):
    global_values: dict[str, Any] = Field(default_factory=dict, alias="global")
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)
    note: str = Field(default="", max_length=300)
    base_version: int | None = None

    model_config = {"populate_by_name": True}


class ScoutingRollbackPayload(BaseModel):
    version: int = Field(ge=1)


class ScoutingCalibratePayload(BaseModel):
    league_key: str | None = Field(default=None, max_length=32, pattern=r"^[A-Za-z0-9_]*$")
    competition: str = Field(default="RS", min_length=1, max_length=16, pattern=r"^[A-Za-z0-9_]+$")
    min_season: int = Field(ge=2000, le=2100)
    max_season: int = Field(ge=2000, le=2100)
    max_players_per_league: int = Field(default=150, ge=30, le=500)


class ScoutingApplyPayload(BaseModel):
    scope: str = Field(min_length=1, max_length=70, pattern=r"^[A-Za-z0-9_:]+$")
    note: str = Field(default="", max_length=300)
    base_version: int | None = None


class ScoutingPreviewPayload(BaseModel):
    league_key: str | None = Field(default=None, max_length=32, pattern=r"^[A-Za-z0-9_]*$")
    season: int = Field(ge=2000, le=2100)
    competition: str = Field(default="RS", min_length=1, max_length=16, pattern=r"^[A-Za-z0-9_]+$")
    archetype: str | None = Field(default=None, max_length=64)
    nationality: str | None = Field(default=None, max_length=32)
    max_age: int | None = Field(default=None, ge=15, le=50)
    top_n: int = Field(default=8, ge=1, le=20)
    global_values: dict[str, Any] = Field(default_factory=dict, alias="global")
    overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}


def _scouting_error(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=409 if isinstance(exc, ScoutingConfigConflict) else 400, detail=str(exc))


@app.get("/admin-api/scouting/config")
def scouting_config_status(user: dict[str, str] = Depends(_admin)) -> dict[str, Any]:
    del user
    return _scouting_overview()


@app.put("/admin-api/scouting/config")
def scouting_config_save(payload: ScoutingConfigPayload, user: dict[str, str] = Depends(_admin_csrf)) -> dict[str, Any]:
    try:
        config = _scouting_store().save(
            payload.global_values, payload.overrides, actor=user["username"], note=payload.note,
            base_version=payload.base_version,
        )
    except ValueError as exc:
        raise _scouting_error(exc) from exc
    _audit("scouting_config_saved", user["username"], "scouting", json.dumps(
        {"version": config.version, "scopes": sorted(config.overrides), "note": config.note}, ensure_ascii=False))
    return _scouting_overview()


@app.post("/admin-api/scouting/config/rollback")
def scouting_config_rollback(payload: ScoutingRollbackPayload, user: dict[str, str] = Depends(_admin_csrf)) -> dict[str, Any]:
    try:
        config = _scouting_store().rollback(payload.version, actor=user["username"])
    except ValueError as exc:
        raise _scouting_error(exc) from exc
    _audit("scouting_config_rolled_back", user["username"], "scouting", json.dumps(
        {"restored_version": payload.version, "new_version": config.version}))
    return _scouting_overview()


def _scouting_data_or_error() -> dict[str, Any]:
    with STATE.lock:
        data = STATE.data
    if not isinstance(data, dict) or data.get("player_stats") is None:
        raise HTTPException(status_code=409, detail="Carica prima i dati canonici da PostgreSQL")
    return data


def _scouting_league_ids(data: dict[str, Any], league_key: str | None) -> list[int] | None:
    if not league_key:
        return None
    wanted = league_key.strip().upper()
    ids = []
    for key, row in (data.get("league_dict", {}) or {}).items():
        value = str(row.get("league_key", row.get("code", row.get("name", key)))).strip().upper()
        if value == wanted:
            ids.append(int(key))
    if not ids:
        raise HTTPException(status_code=400, detail=f"Lega non presente nel dataset caricato: {league_key}")
    return ids


def _scouting_calibration_worker(data: dict[str, Any], request: dict[str, Any], actor: str) -> None:
    from basketball_ai.scenarios.scouting_calibration import calibrate_scouting

    try:
        with STATE.lock:
            STATE.scouting_calibration_job.update(
                status="running", stage="Backtest sulla stagione successiva", progress=20,
                message="Calcolo del BB-Rating osservato e confronto con la stagione successiva…",
                error=None, started_at=_utcnow(), finished_at=None, report=None,
            )
        rating = BBRatingEngine(data["player_stats"], data.get("players"), data.get("leagues"))
        engine = ChatScenarioEngine(None, data, bb_rating_engine=rating)
        report = calibrate_scouting(
            engine, competition=request["competition"],
            seasons=list(range(request["min_season"], request["max_season"] + 1)),
            leagues=request["league_ids"], max_players_per_league=request["max_players_per_league"],
        )
        report["league_key"] = request["league_key"]
        with STATE.lock:
            STATE.scouting_calibration_job.update(
                status="completed", stage="Completata", progress=100, finished_at=_utcnow(), report=report,
                message=f"{report['samples']} giocatori valutati." if report.get("samples") else "Nessun campione utilizzabile.",
            )
        _audit("scouting_calibration_completed", actor, "scouting", json.dumps(
            {"samples": report.get("samples"), "status": report.get("status")}))
    except Exception as exc:  # the job result is the error message; never crash the executor
        logger.exception("scouting calibration failed")
        with STATE.lock:
            STATE.scouting_calibration_job.update(
                status="failed", stage="Errore", progress=100, finished_at=_utcnow(), error=_safe_error(exc),
                message="Calibrazione scouting non riuscita.",
            )


@app.post("/admin-api/scouting/calibrate")
def scouting_calibrate(payload: ScoutingCalibratePayload, user: dict[str, str] = Depends(_admin_csrf)) -> dict[str, Any]:
    if payload.max_season < payload.min_season:
        raise HTTPException(status_code=400, detail="La stagione finale deve essere uguale o successiva alla iniziale")
    data = _scouting_data_or_error()
    league_ids = _scouting_league_ids(data, payload.league_key)
    with STATE.lock:
        if STATE.scouting_calibration_job.get("status") in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="Una calibrazione scouting è già in corso")
        request = {
            "league_key": (payload.league_key or "").upper() or None, "league_ids": league_ids,
            "competition": normalize_competition(payload.competition), "min_season": payload.min_season,
            "max_season": payload.max_season, "max_players_per_league": payload.max_players_per_league,
        }
        STATE.scouting_calibration_job.update(
            status="queued", stage="In coda", progress=5, message="Calibrazione scouting in coda.", error=None,
            started_at=_utcnow(), finished_at=None, report=None,
            request={k: v for k, v in request.items() if k != "league_ids"},
        )
    _audit("scouting_calibration_started", user["username"], "scouting", json.dumps(
        {k: v for k, v in request.items() if k != "league_ids"}))
    STATE.scouting_executor.submit(_scouting_calibration_worker, data, request, user["username"])
    return _scouting_overview()


@app.get("/admin-api/scouting/calibrate")
def scouting_calibration_status(user: dict[str, str] = Depends(_admin)) -> dict[str, Any]:
    del user
    with STATE.lock:
        return dict(STATE.scouting_calibration_job)


@app.post("/admin-api/scouting/calibrate/apply")
def scouting_calibration_apply(payload: ScoutingApplyPayload, user: dict[str, str] = Depends(_admin_csrf)) -> dict[str, Any]:
    with STATE.lock:
        job = dict(STATE.scouting_calibration_job)
    report = job.get("report") if job.get("status") == "completed" else None
    if not report:
        raise HTTPException(status_code=409, detail="Nessun report di calibrazione completato da applicare")
    try:
        config = apply_suggestion(
            _scouting_store(), report.get("suggested") or {}, payload.scope, actor=user["username"],
            note=payload.note or f"Calibrazione {report.get('competition')} ({report.get('samples')} campioni)",
            base_version=payload.base_version,
        )
    except ValueError as exc:
        raise _scouting_error(exc) from exc
    _audit("scouting_calibration_applied", user["username"], "scouting", json.dumps(
        {"scope": payload.scope, "version": config.version, "suggested": report.get("suggested")}))
    return _scouting_overview()


def _scouting_preview(data: dict[str, Any], payload: ScoutingPreviewPayload) -> dict[str, Any]:
    config = ScoutingConfig.build(payload.global_values, payload.overrides, version=-1)
    rating = BBRatingEngine(data["player_stats"], data.get("players"), data.get("leagues"))
    engine = ChatScenarioEngine(None, data, bb_rating_engine=rating, scouting_config=config)
    league_ids = _scouting_league_ids(data, payload.league_key)
    parameters: dict[str, Any] = {}
    if payload.archetype:
        parameters["archetype"] = payload.archetype
    if payload.nationality:
        parameters["nationality"] = payload.nationality
    if payload.max_age:
        parameters["max_age"] = payload.max_age
    if not league_ids:
        parameters["all_leagues"] = True
    spec = {
        "scenario": "player_scouting", "season": payload.season,
        "competition": normalize_competition(payload.competition), "top_n": payload.top_n, "parameters": parameters,
    }
    league_id = league_ids[0] if league_ids else None
    result = engine.evaluate(spec, [], [], league_id, None)
    rows = []
    for row in result["result"].get("candidates", []):
        report = row.get("scouting_report", {})
        rows.append({
            "player": row.get("player"), "league": row.get("league"), "age": row.get("age"),
            "position": row.get("position"), "ranking_score": row.get("ranking_score"),
            "bb_rating": row.get("bb_rating"), "tier": report.get("tier"),
            "comparables": [c["player"] for c in report.get("comparables", [])],
            "flags": report.get("reliability_flags", []), "summary": report.get("summary", []),
        })
    return {"candidates": rows, "support": result.get("support", {}), "limitations": result.get("limitations", [])}


@app.post("/admin-api/scouting/preview")
async def scouting_preview(payload: ScoutingPreviewPayload, user: dict[str, str] = Depends(_admin_csrf)) -> dict[str, Any]:
    """Run a scouting search with *unsaved* parameters, using the dataset loaded in the admin."""
    del user
    data = _scouting_data_or_error()
    try:
        return await asyncio.to_thread(_scouting_preview, data, payload)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=_safe_error(exc)) from exc



class CausalPanelRefreshPayload(BaseModel):
    kind: str = Field(pattern="^(team_switch|teammate_exposure|roster_context)$")
    league: str = Field(min_length=2, max_length=32, pattern=r"^[A-Za-z0-9_]+$")
    competition: str = Field(default="RS", min_length=1, max_length=16, pattern=r"^[A-Za-z0-9_]+$")
    through_season: int = Field(ge=2000, le=2100)
    teammate_global_id: str | None = Field(default=None, min_length=1, max_length=128)


@app.post("/admin-api/causal-panels/refresh")
def refresh_causal_panel(payload: CausalPanelRefreshPayload, user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    """Explicitly refresh a causal evidence panel; never triggered by chat."""
    with STATE.lock:
        candidate_active = STATE.causal_model_job.get("status") in {"queued", "running"}
    if candidate_active:
        raise HTTPException(status_code=409, detail="Il refresh delle coorti è già gestito dalla validazione della candidate.")
    with CAUSAL_REFRESH_LOCK:
        if CAUSAL_SUPPORT_DIAGNOSTICS_ACTIVE:
            raise HTTPException(status_code=409, detail="La diagnostica dei pannelli causali è in esecuzione.")
    actor = user["username"]
    with STATE.lock:
        data = STATE.data
        active_profile = STATE.active_profile
    if not active_profile:
        raise HTTPException(status_code=400, detail="Seleziona prima un profilo PostgreSQL")
    if not isinstance(data, dict) or data.get("player_stats") is None:
        raise HTTPException(status_code=409, detail="Carica prima i dati canonici da PostgreSQL")
    if payload.kind == "teammate_exposure" and not payload.teammate_global_id:
        raise HTTPException(status_code=400, detail="teammate_global_id è obbligatorio per teammate exposure")
    league_dict = data.get("league_dict", {}) or {}
    league_id = next(
        (int(key) for key, value in league_dict.items()
         if str(value.get("league_key", value.get("code", ""))).strip().upper() == payload.league.upper()),
        None,
    )
    if league_id is None:
        raise HTTPException(status_code=400, detail=f"Lega non presente nel dataset caricato: {payload.league}")
    try:
        bb_engine = BBRatingEngine(data["player_stats"], data.get("players"), data.get("leagues"))
        scenario_engine = ChatScenarioEngine(None, data, bb_rating_engine=bb_engine)
        database_engine = get_engine(profile_url(active_profile))
        if payload.kind == "team_switch":
            result = scenario_engine.refresh_team_switch_causal_panel(
                database_engine, source_league=league_id, competition=payload.competition,
                through_season=payload.through_season,
            )
        elif payload.kind == "teammate_exposure":
            result = scenario_engine.refresh_teammate_exposure_causal_panel(
                database_engine, source_league=league_id, competition=payload.competition,
                through_season=payload.through_season, teammate_global_id=payload.teammate_global_id,
            )
        else:
            result = scenario_engine.refresh_roster_context_causal_panel(
                database_engine, source_league=league_id, competition=payload.competition,
                through_season=payload.through_season,
            )
        status = str(result.get("status", "unavailable"))
        _audit(actor, "causal_panel_refresh", payload.kind, json.dumps({
            "league": payload.league, "competition": payload.competition,
            "through_season": payload.through_season, "result": result,
        }, default=str))
        return {"ok": status in {"complete", "written", "refreshed"}, "kind": payload.kind,
                "league": payload.league.upper(), "competition": payload.competition.upper(),
                "through_season": payload.through_season, **result}
    except HTTPException:
        raise
    except Exception as exc:
        _audit(actor, "causal_panel_refresh_failed", payload.kind, str(exc))
        raise HTTPException(status_code=500, detail=f"Refresh pannello causale fallito: {exc}") from exc



def _teammate_support_gate_status(row: dict[str, Any]) -> str:
    """Apply raw sample/integrity gates before fitting a per-teammate estimator."""
    if int(row.get("missing_focal_identity_rows", 0) or 0) > 0 or int(row.get("duplicate_focal_rows", 0) or 0) > 0:
        return "identity_integrity_failed"
    eligible = int(row.get("eligible_rows", 0) or 0)
    treated = int(row.get("treated", 0) or 0)
    control = int(row.get("control", 0) or 0)
    if eligible < 60 or treated < 20 or control < 20:
        return "insufficient_treated_control_support"
    return "raw_support_passed_pending_diagnostics"


def _build_teammate_support_diagnostics(active_profile: str) -> dict[str, Any]:
    """Audit teammate support pooled across transitions per teammate × league × competition.

    Per-season teams are smaller than the existing treated/control gates by design.
    The pooled fit still uses transition season as a pre-specified covariate and relies
    on one transition per focal global identity. The aggregation runs in PostgreSQL
    to avoid loading millions of panel rows into the admin process. No effect estimate
    is exposed by this diagnostic report.
    """
    engine = get_engine(profile_url(active_profile))
    try:
        with engine.connect() as connection:
            persisted_rows = int(connection.execute(text(
                'SELECT COUNT(*) FROM "AI_Source"."SimulationCausalPanel" '
                "WHERE source_type = 'teammate_exposure'"
            )).scalar_one())
            missingness_row = dict(connection.execute(text(
                '''
                SELECT
                    COUNT(*) AS total_rows,
                    COUNT(*) FILTER (WHERE NULLIF(BTRIM(CAST(global_id AS text)), '') IS NULL)
                        AS missing_focal_identity_rows,
                    COUNT(*) FILTER (WHERE NULLIF(BTRIM(CAST(teammate_global_id AS text)), '') IS NULL)
                        AS missing_teammate_identity_rows,
                    COUNT(*) FILTER (WHERE NULLIF(BTRIM(CAST(league_key AS text)), '') IS NULL)
                        AS missing_league_rows,
                    COUNT(*) FILTER (WHERE NULLIF(BTRIM(CAST(competition AS text)), '') IS NULL)
                        AS missing_competition_rows,
                    COUNT(*) FILTER (WHERE transition_season IS NULL)
                        AS missing_transition_season_rows,
                    COUNT(*) FILTER (WHERE treatment IS NULL OR BTRIM(CAST(treatment AS text)) NOT IN ('0', '1'))
                        AS invalid_treatment_rows,
                    COUNT(*) FILTER (WHERE next_outcome IS NULL OR NOT (next_outcome BETWEEN 1 AND 100))
                        AS invalid_outcome_rows,
                    COUNT(*) FILTER (WHERE baseline_bb_rating IS NULL)
                        AS missing_baseline_bb_rating_rows,
                    COUNT(*) FILTER (WHERE minutes_pre IS NULL)
                        AS missing_minutes_pre_rows,
                    COUNT(*) FILTER (WHERE usage_pre IS NULL)
                        AS missing_usage_pre_rows,
                    COUNT(*) FILTER (WHERE age_pre IS NULL)
                        AS missing_age_pre_rows,
                    COUNT(*) FILTER (WHERE team_strength_pre IS NULL)
                        AS missing_team_strength_pre_rows,
                    COUNT(*) FILTER (
                        WHERE NULLIF(BTRIM(CAST(global_id AS text)), '') IS NOT NULL
                          AND treatment IS NOT NULL
                          AND BTRIM(CAST(treatment AS text)) IN ('0', '1')
                          AND next_outcome BETWEEN 1 AND 100
                          AND baseline_bb_rating IS NOT NULL
                          AND minutes_pre IS NOT NULL
                          AND usage_pre IS NOT NULL
                          AND age_pre IS NOT NULL
                          AND team_strength_pre IS NOT NULL
                          AND transition_season IS NOT NULL
                    ) AS complete_case_rows
                FROM "AI_Source"."SimulationCausalPanel"
                WHERE source_type = 'teammate_exposure'
                '''
            )).mappings().one())
            team_strength_missing_reasons = [
                dict(row) for row in connection.execute(text(
                    '''
                    SELECT
                        COALESCE(
                            NULLIF(details->'team_strength_pre_diagnostic'->>'reason', ''),
                            'diagnostic_missing_refresh_required'
                        ) AS reason,
                        COALESCE(
                            NULLIF(details->'team_strength_pre_diagnostic'->>'match_method', ''),
                            'unknown'
                        ) AS match_method,
                        COUNT(*) AS rows,
                        MIN(NULLIF(details->'team_strength_pre_diagnostic'->>'baseline_year', '')::integer)
                            AS baseline_year_min,
                        MAX(NULLIF(details->'team_strength_pre_diagnostic'->>'baseline_year', '')::integer)
                            AS baseline_year_max,
                        MIN(NULLIF(details->'team_strength_pre_diagnostic'->>'matched_source_min_year', '')::integer)
                            AS earliest_matched_source_year,
                        MAX(NULLIF(details->'team_strength_pre_diagnostic'->>'matched_source_max_year', '')::integer)
                            AS latest_matched_source_year,
                        COUNT(*) FILTER (
                            WHERE COALESCE(NULLIF(
                                details->'team_strength_pre_diagnostic'->>'identity_matched_source_rows', ''
                            )::integer, 0) > 0
                        ) AS rows_with_identity_match,
                        COUNT(*) FILTER (
                            WHERE COALESCE(NULLIF(
                                details->'team_strength_pre_diagnostic'->>'identity_matched_source_rows', ''
                            )::integer, 0) > 0
                              AND COALESCE(NULLIF(
                                details->'team_strength_pre_diagnostic'->>'source_rows_after_baseline', ''
                            )::integer, 0) > 0
                              AND COALESCE(NULLIF(
                                details->'team_strength_pre_diagnostic'->>'source_rows_after_baseline', ''
                            )::integer, 0) = COALESCE(NULLIF(
                                details->'team_strength_pre_diagnostic'->>'identity_matched_source_rows', ''
                            )::integer, 0)
                        ) AS rows_with_only_post_baseline_sources,
                        COUNT(*) FILTER (
                            WHERE COALESCE(NULLIF(
                                details->'team_strength_pre_diagnostic'->>'source_rows_without_valid_year', ''
                            )::integer, 0) > 0
                        ) AS rows_with_unparseable_source_season
                    FROM "AI_Source"."SimulationCausalPanel"
                    WHERE source_type = 'teammate_exposure'
                      AND team_strength_pre IS NULL
                    GROUP BY 1, 2
                    ORDER BY COUNT(*) DESC, reason, match_method
                    '''
                )).mappings().all()
            ]
            aggregate_sql = text(
                '''
                WITH panel AS (
                    SELECT
                        NULLIF(BTRIM(CAST(global_id AS text)), '') AS global_id,
                        NULLIF(BTRIM(CAST(teammate_global_id AS text)), '') AS teammate_global_id,
                        UPPER(NULLIF(BTRIM(CAST(league_key AS text)), '')) AS league_key,
                        UPPER(NULLIF(BTRIM(CAST(competition AS text)), '')) AS competition,
                        transition_season,
                        CASE
                            WHEN BTRIM(CAST(treatment AS text)) IN ('0', '1')
                            THEN CAST(treatment AS integer)
                            ELSE NULL
                        END AS treatment,
                        next_outcome AS outcome,
                        baseline_bb_rating,
                        minutes_pre,
                        usage_pre,
                        age_pre,
                        team_strength_pre,
                        details,
                        team_pre_id,
                        team_post_id,
                        refreshed_at
                    FROM "AI_Source"."SimulationCausalPanel"
                    WHERE source_type = 'teammate_exposure'
                ),
                team_stability AS (
                    SELECT *,
                        CASE
                            WHEN LOWER(BTRIM(CAST(details ->> 'focal_team_changed' AS text)))
                                IN ('true', '1', 'yes', 'y') THEN TRUE
                            WHEN LOWER(BTRIM(CAST(details ->> 'focal_team_changed' AS text)))
                                IN ('false', '0', 'no', 'n') THEN FALSE
                            WHEN team_pre_id IS NOT NULL
                                AND team_post_id IS NOT NULL
                                AND BTRIM(CAST(team_pre_id AS text)) = BTRIM(CAST(team_post_id AS text))
                                THEN FALSE
                            ELSE NULL
                        END AS focal_team_changed
                    FROM panel
                ),
                classified AS (
                    SELECT *,
                        COALESCE(
                            global_id IS NOT NULL
                            AND treatment IN (0, 1)
                            AND outcome BETWEEN 1 AND 100
                            AND baseline_bb_rating IS NOT NULL
                            AND minutes_pre IS NOT NULL
                            AND usage_pre IS NOT NULL
                            AND age_pre IS NOT NULL
                            AND team_strength_pre IS NOT NULL
                            AND transition_season IS NOT NULL,
                            FALSE
                        ) AS complete_case,
                        COALESCE(
                            global_id IS NOT NULL
                            AND treatment IN (0, 1)
                            AND outcome BETWEEN 1 AND 100
                            AND baseline_bb_rating IS NOT NULL
                            AND minutes_pre IS NOT NULL
                            AND usage_pre IS NOT NULL
                            AND age_pre IS NOT NULL
                            AND team_strength_pre IS NOT NULL
                            AND transition_season IS NOT NULL
                            AND focal_team_changed IS FALSE,
                            FALSE
                        ) AS model_row
                    FROM team_stability
                )
                SELECT
                    teammate_global_id,
                    league_key,
                    competition,
                    COUNT(DISTINCT transition_season) AS transition_seasons,
                    MIN(transition_season) AS first_transition_season,
                    MAX(transition_season) AS last_transition_season,
                    COUNT(*) AS panel_rows,
                    COUNT(DISTINCT global_id) AS unique_focal_players,
                    COUNT(*) FILTER (WHERE global_id IS NULL) AS missing_focal_identity_rows,
                    COUNT(*) FILTER (WHERE global_id IS NOT NULL)
                        - COUNT(DISTINCT global_id) AS duplicate_focal_rows,
                    COUNT(*) FILTER (WHERE focal_team_changed IS FALSE) AS focal_team_stable_rows,
                    COUNT(*) FILTER (WHERE focal_team_changed IS TRUE) AS focal_team_changed_rows,
                    COUNT(*) FILTER (WHERE focal_team_changed IS NULL) AS focal_team_stability_unknown_rows,
                    COUNT(*) FILTER (WHERE model_row) AS eligible_rows,
                    COUNT(*) FILTER (WHERE model_row AND treatment = 1) AS treated,
                    COUNT(*) FILTER (WHERE model_row AND treatment = 0) AS control,
                    COUNT(*) FILTER (WHERE NOT complete_case) AS excluded_complete_case_rows,
                    COUNT(*) FILTER (
                        WHERE complete_case AND focal_team_changed IS TRUE
                    ) AS excluded_focal_team_changed_rows,
                    COUNT(*) FILTER (
                        WHERE complete_case AND focal_team_changed IS NULL
                    ) AS excluded_focal_team_stability_unknown_rows,
                    COUNT(*) FILTER (WHERE treatment IS NULL OR treatment NOT IN (0, 1)) AS invalid_treatment_rows,
                    COUNT(*) FILTER (WHERE baseline_bb_rating IS NULL) AS missing_baseline_bb_rating_rows,
                    COUNT(*) FILTER (WHERE minutes_pre IS NULL) AS missing_minutes_pre_rows,
                    COUNT(*) FILTER (WHERE usage_pre IS NULL) AS missing_usage_pre_rows,
                    COUNT(*) FILTER (WHERE age_pre IS NULL) AS missing_age_pre_rows,
                    COUNT(*) FILTER (WHERE team_strength_pre IS NULL) AS missing_team_strength_pre_rows,
                    COUNT(*) FILTER (WHERE outcome IS NULL OR NOT (outcome BETWEEN 1 AND 100)) AS invalid_outcome_rows,
                    MAX(refreshed_at) AS last_refresh
                FROM classified
                WHERE teammate_global_id IS NOT NULL
                    AND league_key IS NOT NULL
                    AND competition IS NOT NULL
                    AND transition_season IS NOT NULL
                GROUP BY teammate_global_id, league_key, competition
                ORDER BY
                    COUNT(*) FILTER (WHERE model_row AND treatment = 1) DESC,
                    COUNT(*) FILTER (WHERE model_row AND treatment = 0) DESC,
                    teammate_global_id, league_key, competition
                '''
            )
            aggregate_rows = [
                dict(row) for row in connection.execute(aggregate_sql).mappings().all()
            ]
            columns = [
                "teammate_global_id", "league_key", "competition",
                "transition_seasons", "first_transition_season", "last_transition_season",
                "panel_rows", "unique_focal_players", "missing_focal_identity_rows",
                "duplicate_focal_rows", "focal_team_stable_rows", "focal_team_changed_rows",
                "focal_team_stability_unknown_rows", "eligible_rows", "treated", "control",
                "excluded_complete_case_rows", "excluded_focal_team_changed_rows",
                "excluded_focal_team_stability_unknown_rows", "invalid_treatment_rows",
                "missing_baseline_bb_rating_rows", "missing_minutes_pre_rows",
                "missing_usage_pre_rows", "missing_age_pre_rows",
                "missing_team_strength_pre_rows", "invalid_outcome_rows", "last_refresh",
                "status", "diagnostics_evaluated", "diagnostics_reason",
                "propensity_overlap_share", "max_abs_smd_after", "max_abs_smd_covariate",
                "smd_before_by_covariate", "smd_common_support_unweighted_by_covariate",
                "smd_after_weighted_by_covariate",
                "overlap_rows_kept", "overlap_treated_kept", "overlap_control_kept",
                "overlap_treated_share", "overlap_control_share", "control_effective_sample_size",
                "treated_ps_below_lower", "treated_ps_above_upper",
                "control_ps_below_lower", "control_ps_above_upper",
                "propensity_treated_p05", "propensity_treated_p50", "propensity_treated_p95",
                "propensity_control_p05", "propensity_control_p50", "propensity_control_p95",
                "overlap_failure_reasons",
            ]
            if not aggregate_rows:
                empty_csv = pd.DataFrame(columns=columns).to_csv(index=False).encode("utf-8-sig")
                return {
                    "summary": {
                        "panel_rows": persisted_rows,
                        "groups_total": 0,
                        "groups_raw_support_passed": 0,
                        "groups_diagnostics_evaluated": 0,
                        "groups_not_evaluated_due_limit": 0,
                        "groups_with_statistical_gates_passed": 0,
                        "status_counts": {},
                        "unclassified_panel_rows": persisted_rows,
                        "interpretation": (
                            "Nessun gruppo con identità, lega, competizione e stagione valide. "
                            "Non è disponibile una stima causale."
                        ),
                        "best_supported_groups": [],
                    },
                    "csv_bytes": empty_csv,
                }

            report = pd.DataFrame(aggregate_rows)
            for column in (
                "panel_rows", "unique_focal_players", "missing_focal_identity_rows",
                "duplicate_focal_rows", "focal_team_stable_rows", "focal_team_changed_rows",
                "focal_team_stability_unknown_rows", "eligible_rows", "treated", "control",
                "excluded_complete_case_rows", "excluded_focal_team_changed_rows",
                "excluded_focal_team_stability_unknown_rows", "invalid_treatment_rows",
                "missing_baseline_bb_rating_rows", "missing_minutes_pre_rows",
                "missing_usage_pre_rows", "missing_age_pre_rows",
                "missing_team_strength_pre_rows", "invalid_outcome_rows",
            ):
                report[column] = pd.to_numeric(report[column], errors="coerce").fillna(0).astype(int)
            for column in ("transition_seasons", "first_transition_season", "last_transition_season"):
                report[column] = pd.to_numeric(report[column], errors="coerce").fillna(0).astype(int)
            report["diagnostics_evaluated"] = False
            report["diagnostics_reason"] = ""
            report["propensity_overlap_share"] = pd.NA
            report["max_abs_smd_after"] = pd.NA
            report["max_abs_smd_covariate"] = ""
            for column in (
                "smd_before_by_covariate", "smd_common_support_unweighted_by_covariate",
                "smd_after_weighted_by_covariate",
            ):
                report[column] = ""
            for column in (
                "overlap_rows_kept", "overlap_treated_kept", "overlap_control_kept",
                "overlap_treated_share", "overlap_control_share", "control_effective_sample_size",
                "treated_ps_below_lower", "treated_ps_above_upper",
                "control_ps_below_lower", "control_ps_above_upper",
                "propensity_treated_p05", "propensity_treated_p50", "propensity_treated_p95",
                "propensity_control_p05", "propensity_control_p50", "propensity_control_p95",
            ):
                report[column] = pd.NA
            report["overlap_failure_reasons"] = ""
            report["status"] = report.apply(
                lambda row: _teammate_support_gate_status(row.to_dict()), axis=1
            )

            raw_candidates = report.index[
                report["status"] == "raw_support_passed_pending_diagnostics"
            ].tolist()
            diagnostic_indices = raw_candidates[:CAUSAL_SUPPORT_DIAGNOSTIC_GROUP_LIMIT]
            if diagnostic_indices:
                selected = report.loc[diagnostic_indices, [
                    "teammate_global_id", "league_key", "competition"
                ]].to_dict("records")
                value_rows: list[str] = []
                params: dict[str, Any] = {}
                for index, key in enumerate(selected):
                    value_rows.append(
                        f"(:teammate_{index}, :league_{index}, :competition_{index})"
                    )
                    params[f"teammate_{index}"] = str(key["teammate_global_id"])
                    params[f"league_{index}"] = str(key["league_key"])
                    params[f"competition_{index}"] = str(key["competition"])
                detail_sql = text(
                    '''
                    WITH selected(teammate_global_id, league_key, competition) AS (
                        VALUES ''' + ", ".join(value_rows) + '''
                    )
                    SELECT
                        NULLIF(BTRIM(CAST(p.global_id AS text)), '') AS global_id,
                        NULLIF(BTRIM(CAST(p.teammate_global_id AS text)), '') AS teammate_global_id,
                        UPPER(BTRIM(CAST(p.league_key AS text))) AS league_key,
                        UPPER(BTRIM(CAST(p.competition AS text))) AS competition,
                        p.transition_season,
                        CASE
                            WHEN BTRIM(CAST(p.treatment AS text)) IN ('0', '1')
                            THEN CAST(p.treatment AS integer)
                            ELSE NULL
                        END AS treatment,
                        p.next_outcome AS outcome,
                        p.baseline_bb_rating,
                        p.minutes_pre,
                        p.usage_pre,
                        p.age_pre,
                        p.team_strength_pre,
                        p.pretrend_delta_bb_rating,
                        p.pretrend_placebo_delta_bb_rating,
                        p.details,
                        p.team_pre_id,
                        p.team_post_id,
                        p.role_pre
                    FROM "AI_Source"."SimulationCausalPanel" p
                    JOIN selected s
                      ON NULLIF(BTRIM(CAST(p.teammate_global_id AS text)), '') = s.teammate_global_id
                     AND UPPER(BTRIM(CAST(p.league_key AS text))) = s.league_key
                     AND UPPER(BTRIM(CAST(p.competition AS text))) = s.competition
                    WHERE p.source_type = 'teammate_exposure'
                    '''
                )
                detail_rows = [
                    dict(row) for row in connection.execute(detail_sql, params).mappings().all()
                ]
                details = pd.DataFrame(detail_rows)
                if not details.empty:
                    detail_keys = ["teammate_global_id", "league_key", "competition"]
                    for index in diagnostic_indices:
                        key = report.loc[index]
                        mask = pd.Series(True, index=details.index)
                        for column in detail_keys:
                            mask &= details[column].astype(str) == str(key[column])
                        group = details.loc[mask].copy()
                        result = estimate_teammate_exposure_att(
                            group, teammate_global_id=str(key["teammate_global_id"])
                        )
                        diagnostics = result.get("diagnostics") if isinstance(result.get("diagnostics"), dict) else {}
                        if result.get("available"):
                            status = "statistical_gates_passed_observational_only"
                        else:
                            status = str(result.get("reason") or "estimator_unavailable")
                        report.at[index, "status"] = status
                        report.at[index, "diagnostics_evaluated"] = True
                        overlap = diagnostics.get("propensity_overlap_share")
                        max_smd = diagnostics.get("max_abs_smd_after")
                        if overlap is not None:
                            report.at[index, "propensity_overlap_share"] = float(overlap)
                        if max_smd is not None:
                            report.at[index, "max_abs_smd_after"] = float(max_smd)
                        max_smd_covariate = diagnostics.get("max_abs_smd_covariate")
                        if max_smd_covariate:
                            report.at[index, "max_abs_smd_covariate"] = str(max_smd_covariate)
                        for diagnostic_key, report_key in (
                            ("standardized_mean_difference_before", "smd_before_by_covariate"),
                            ("standardized_mean_difference_common_support_unweighted", "smd_common_support_unweighted_by_covariate"),
                            ("standardized_mean_difference_after", "smd_after_weighted_by_covariate"),
                        ):
                            values = diagnostics.get(diagnostic_key)
                            if isinstance(values, dict):
                                safe_values = {}
                                for covariate, value in values.items():
                                    try:
                                        numeric = float(value)
                                        safe_values[str(covariate)] = numeric if math.isfinite(numeric) else None
                                    except (TypeError, ValueError):
                                        safe_values[str(covariate)] = None
                                report.at[index, report_key] = json.dumps(
                                    safe_values, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                                )

                        if diagnostics.get("control_effective_sample_size") is not None:
                            report.at[index, "control_effective_sample_size"] = float(
                                diagnostics["control_effective_sample_size"]
                            )
                        overlap_detail = diagnostics.get("propensity_overlap")
                        if isinstance(overlap_detail, dict):
                            report.at[index, "overlap_rows_kept"] = overlap_detail.get("rows_in_overlap", pd.NA)
                            report.at[index, "overlap_treated_kept"] = overlap_detail.get("treated_in_overlap", pd.NA)
                            report.at[index, "overlap_control_kept"] = overlap_detail.get("control_in_overlap", pd.NA)
                            reasons = overlap_detail.get("failure_reasons") or []
                            report.at[index, "overlap_failure_reasons"] = ";".join(str(item) for item in reasons)
                            treated_ps = overlap_detail.get("treated") or {}
                            control_ps = overlap_detail.get("control") or {}
                            report.at[index, "overlap_treated_share"] = treated_ps.get("within_overlap_share", pd.NA)
                            report.at[index, "overlap_control_share"] = control_ps.get("within_overlap_share", pd.NA)
                            report.at[index, "treated_ps_below_lower"] = treated_ps.get("below_lower", pd.NA)
                            report.at[index, "treated_ps_above_upper"] = treated_ps.get("above_upper", pd.NA)
                            report.at[index, "control_ps_below_lower"] = control_ps.get("below_lower", pd.NA)
                            report.at[index, "control_ps_above_upper"] = control_ps.get("above_upper", pd.NA)
                            for arm_name, arm_diagnostics in (("treated", treated_ps), ("control", control_ps)):
                                quantiles = arm_diagnostics.get("quantiles") or {}
                                for quantile in ("p05", "p50", "p95"):
                                    report.at[index, f"propensity_{arm_name}_{quantile}"] = quantiles.get(quantile, pd.NA)
                            reason_text = ";".join(str(item) for item in reasons)
                        else:
                            reason_text = ""
                        report.at[index, "diagnostics_reason"] = (
                            "" if result.get("available") else (reason_text or status)
                        )

            for index in raw_candidates[CAUSAL_SUPPORT_DIAGNOSTIC_GROUP_LIMIT:]:
                report.at[index, "status"] = "not_evaluated_diagnostic_limit"
                report.at[index, "diagnostics_reason"] = "raw_support_passed_but_diagnostic_limit_reached"

            report["diagnostics_evaluated"] = report["diagnostics_evaluated"].astype(bool)
            report["last_refresh"] = report["last_refresh"].map(
                lambda value: value.isoformat() if hasattr(value, "isoformat") else str(value or "")
            )
            status_counts = {
                str(key): int(value)
                for key, value in report["status"].value_counts(dropna=False).items()
            }
            overlap_failure_reason_counts: dict[str, int] = {}
            for raw_reasons in report["overlap_failure_reasons"].fillna("").astype(str):
                for reason in filter(None, (item.strip() for item in raw_reasons.split(";"))):
                    overlap_failure_reason_counts[reason] = overlap_failure_reason_counts.get(reason, 0) + 1
            raw_support_passed = len(raw_candidates)
            evaluated = min(raw_support_passed, CAUSAL_SUPPORT_DIAGNOSTIC_GROUP_LIMIT)
            gates_passed = int((report["status"] == "statistical_gates_passed_observational_only").sum())
            grouped_rows = int(report["panel_rows"].sum())
            excluded_rows = max(0, persisted_rows - grouped_rows)
            best = report.sort_values(
                ["treated", "eligible_rows", "control"],
                ascending=[False, False, False],
                kind="stable",
            ).head(12)
            best_groups = []
            for row in best.to_dict("records"):
                item = {
                    key: (None if pd.isna(value) else value)
                    for key, value in row.items()
                    if key in {
                        "teammate_global_id", "league_key", "competition",
                        "transition_seasons", "first_transition_season", "last_transition_season",
                        "panel_rows", "eligible_rows", "treated", "control", "status",
                        "diagnostics_evaluated", "propensity_overlap_share", "max_abs_smd_after",
                        "max_abs_smd_covariate", "smd_before_by_covariate",
                        "smd_common_support_unweighted_by_covariate", "smd_after_weighted_by_covariate",
                        "diagnostics_reason", "overlap_rows_kept", "overlap_treated_kept",
                        "overlap_control_kept", "overlap_treated_share", "overlap_control_share",
                        "control_effective_sample_size",
                        "treated_ps_below_lower", "treated_ps_above_upper",
                        "control_ps_below_lower", "control_ps_above_upper",
                        "propensity_treated_p05", "propensity_treated_p50", "propensity_treated_p95",
                        "propensity_control_p05", "propensity_control_p50", "propensity_control_p95",
                        "overlap_failure_reasons",
                    }
                }
                best_groups.append(item)
            latest_refresh = report.loc[report["last_refresh"].astype(str).str.strip().ne(""), "last_refresh"]
            report_csv = report[columns].to_csv(index=False).encode("utf-8-sig")
            return {
                "summary": {
                    "panel_rows": persisted_rows,
                    "grouped_panel_rows": grouped_rows,
                    "unclassified_panel_rows": excluded_rows,
                    "groups_total": int(len(report)),
                    "groups_with_identity_integrity_issues": int(
                        report["status"].eq("identity_integrity_failed").sum()
                    ),
                    "groups_raw_support_passed": raw_support_passed,
                    "groups_diagnostics_evaluated": evaluated,
                    "groups_not_evaluated_due_limit": max(0, raw_support_passed - evaluated),
                    "groups_with_statistical_gates_passed": gates_passed,
                    "diagnostic_group_limit": CAUSAL_SUPPORT_DIAGNOSTIC_GROUP_LIMIT,
                    "status_counts": status_counts,
                    "overlap_failure_reason_counts": overlap_failure_reason_counts,
                    "total_eligible_complete_case_rows": int(report["eligible_rows"].sum()),
                    "total_excluded_complete_case_rows": int(report["excluded_complete_case_rows"].sum()),
                    "focal_team_stability": {
                        "stable_rows": int(report["focal_team_stable_rows"].sum()),
                        "changed_rows": int(report["focal_team_changed_rows"].sum()),
                        "unknown_rows": int(report["focal_team_stability_unknown_rows"].sum()),
                        "complete_case_rows_excluded_changed": int(
                            report["excluded_focal_team_changed_rows"].sum()
                        ),
                        "complete_case_rows_excluded_unknown": int(
                            report["excluded_focal_team_stability_unknown_rows"].sum()
                        ),
                    },
                    "team_strength_missing_reasons": [
                        {
                            "reason": str(row.get("reason") or "unknown"),
                            "match_method": str(row.get("match_method") or "unknown"),
                            "rows": int(row.get("rows", 0) or 0),
                            "baseline_year_min": (
                                int(row["baseline_year_min"])
                                if row.get("baseline_year_min") is not None else None
                            ),
                            "baseline_year_max": (
                                int(row["baseline_year_max"])
                                if row.get("baseline_year_max") is not None else None
                            ),
                            "earliest_matched_source_year": (
                                int(row["earliest_matched_source_year"])
                                if row.get("earliest_matched_source_year") is not None else None
                            ),
                            "latest_matched_source_year": (
                                int(row["latest_matched_source_year"])
                                if row.get("latest_matched_source_year") is not None else None
                            ),
                            "rows_with_identity_match": int(row.get("rows_with_identity_match", 0) or 0),
                            "rows_with_only_post_baseline_sources": int(
                                row.get("rows_with_only_post_baseline_sources", 0) or 0
                            ),
                            "rows_with_unparseable_source_season": int(
                                row.get("rows_with_unparseable_source_season", 0) or 0
                            ),
                            "percent_of_missing": round(
                                100.0 * int(row.get("rows", 0) or 0)
                                / max(int(missingness_row.get("missing_team_strength_pre_rows", 0) or 0), 1),
                                2,
                            ),
                        }
                        for row in team_strength_missing_reasons
                    ],
                    "missingness_by_field": {
                        field: {
                            "rows": int(missingness_row.get(field, 0) or 0),
                            "percent": round(
                                100.0 * int(missingness_row.get(field, 0) or 0)
                                / max(int(missingness_row.get("total_rows", 0) or 0), 1),
                                2,
                            ),
                        }
                        for field in (
                            "missing_focal_identity_rows", "missing_teammate_identity_rows",
                            "missing_league_rows", "missing_competition_rows",
                            "missing_transition_season_rows", "invalid_treatment_rows",
                            "invalid_outcome_rows", "missing_baseline_bb_rating_rows",
                            "missing_minutes_pre_rows", "missing_usage_pre_rows",
                            "missing_age_pre_rows", "missing_team_strength_pre_rows",
                        )
                    },
                    "last_refresh": str(latest_refresh.max()) if not latest_refresh.empty else None,
                    "interpretation": (
                        "Il superamento dei gate statistici resta evidenza osservazionale: "
                        "non dimostra un effetto causale. causal_team_effect resta partial fino a "
                        "validazione temporale, placebo, sensibilità e confondimento non osservato."
                    ),
                    "best_supported_groups": best_groups,
                },
                "csv_bytes": report_csv,
            }
    finally:
        engine.dispose()


@app.post("/admin-api/causal-panels/teammate-support-diagnostics")
def run_teammate_support_diagnostics(
    user: dict[str, str] = Depends(_csrf),
) -> dict[str, Any]:
    """Audit teammate support by named identity and exact league/competition/season."""
    _ensure_no_data_onboarding_job()
    with STATE.lock:
        candidate_active = STATE.causal_model_job.get("status") in {"queued", "running"}
    if candidate_active:
        raise HTTPException(status_code=409, detail="Il supporto dei nuovi compagni viene già valutato nella validazione della candidate.")
    global CAUSAL_SUPPORT_DIAGNOSTICS_ACTIVE
    with CAUSAL_REFRESH_LOCK:
        if CAUSAL_REFRESH_JOB.get("status") in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="Attendi la fine del refresh causale prima della diagnostica.")
        if CAUSAL_SUPPORT_DIAGNOSTICS_ACTIVE:
            raise HTTPException(status_code=409, detail="Una diagnostica teammate exposure è già in esecuzione.")
        CAUSAL_SUPPORT_DIAGNOSTICS_ACTIVE = True
    with STATE.lock:
        active_profile = STATE.active_profile
    if not active_profile:
        with CAUSAL_REFRESH_LOCK:
            CAUSAL_SUPPORT_DIAGNOSTICS_ACTIVE = False
        raise HTTPException(status_code=400, detail="Seleziona prima un profilo PostgreSQL")
    try:
        diagnostic = _build_teammate_support_diagnostics(active_profile)
        summary = diagnostic.get("summary") or {}
        report_id = uuid.uuid4().hex[:12]
        report_bytes = diagnostic.get("csv_bytes", b"")
        if isinstance(report_bytes, str):
            report_bytes = report_bytes.encode("utf-8-sig")
        if not isinstance(report_bytes, bytes):
            raise RuntimeError("Il report CSV diagnostico non è valido")
        # Keep only the latest report so repeated diagnostics cannot fill admin memory.
        CAUSAL_SUPPORT_REPORTS.clear()
        CAUSAL_SUPPORT_REPORTS[report_id] = report_bytes
        _audit(
            user["username"], "teammate_exposure_support_diagnostics", active_profile,
            json.dumps(summary, ensure_ascii=False, default=str),
        )
        return {
            "ok": True,
            "report_id": report_id,
            "download_url": f"/admin-api/causal-panels/teammate-support-diagnostics/{report_id}.csv",
            "summary": summary,
        }
    except HTTPException:
        raise
    except Exception as exc:
        _audit(user["username"], "teammate_exposure_support_diagnostics_failed", active_profile, _safe_error(exc))
        raise HTTPException(status_code=500, detail=f"Diagnostica teammate exposure fallita: {_safe_error(exc)}") from exc
    finally:
        with CAUSAL_REFRESH_LOCK:
            CAUSAL_SUPPORT_DIAGNOSTICS_ACTIVE = False


@app.get("/admin-api/causal-panels/teammate-support-diagnostics/{report_id}.csv")
def download_teammate_support_diagnostics_csv(
    report_id: str, user: dict[str, str] = Depends(_operator)
) -> Response:
    """Download the latest authenticated teammate support report."""
    del user
    if not re.fullmatch(r"[0-9a-f]{12}", report_id):
        raise HTTPException(status_code=404, detail="Report diagnostico non trovato")
    report_bytes = CAUSAL_SUPPORT_REPORTS.get(report_id)
    if report_bytes is None:
        raise HTTPException(status_code=404, detail="Report diagnostico non più disponibile; riesegui la diagnostica")
    return Response(
        content=report_bytes,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="teammate_exposure_support_{report_id}.csv"'},
    )



class CausalPanelBulkRefreshPayload(BaseModel):
    kind: str = Field(pattern="^(team_switch|teammate_exposure|roster_context)$")


def _causal_refresh_contexts(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Enumerate currently available league/competition pairs at their latest completed season."""
    stats = data.get("player_stats")
    required = {"league_id", "league_key", "competition", "season"}
    if not isinstance(stats, pd.DataFrame) or stats.empty or not required.issubset(stats.columns):
        raise RuntimeError("Il dataset canonico non contiene lega, stagione e competizione.")
    frame = stats[list(required)].copy()
    frame["league_id"] = frame["league_id"].map(_to_int)
    frame["league_key"] = frame["league_key"].fillna("").astype(str).str.strip().str.upper()
    frame["competition"] = frame["competition"].fillna("").astype(str).str.strip().str.upper()
    frame["_year"] = pd.to_numeric(
        frame["season"].astype(str).str.split("-").str[0], errors="coerce"
    )
    frame = frame[
        frame["league_id"].notna()
        & frame["league_key"].ne("")
        & frame["competition"].ne("")
        & frame["_year"].notna()
    ].copy()
    if frame.empty:
        raise RuntimeError("Nessun contesto lega/competizione disponibile nel dataset.")

    global_seasons = _seasons(data)
    latest_observed = max(global_seasons) if global_seasons else None
    lifecycle = _season_lifecycle()
    contexts: list[dict[str, Any]] = []
    for (league_id, league_key, competition), rows in frame.groupby(
        ["league_id", "league_key", "competition"], sort=True
    ):
        seasons = sorted({int(value) for value in rows["_year"].tolist()})
        if len(seasons) < 2:
            continue
        completed = []
        for season in seasons:
            status = str(lifecycle.get(str(season), {}).get("status", "unclassified")).strip().lower()
            if status == "complete":
                completed.append(season)
            elif status in {"in_progress", "unclassified"} and latest_observed is not None and season < latest_observed:
                # A newer observed season proves this context year is historical,
                # even when a legacy lifecycle registry has not been backfilled.
                completed.append(season)
        if not completed:
            continue
        contexts.append({
            "league_id": int(league_id),
            "league": league_key,
            "competition": competition,
            "through_season": max(completed),
        })
    return contexts


def _refresh_causal_panels_before_candidate(
    data: dict[str, Any],
    active_profile: str,
    actor: str,
    cancel_event: threading.Event | None,
) -> dict[str, Any]:
    """Refresh persisted causal serving panels before temporal candidate validation.

    Team-switch and named-teammate panels are required by the promoted protocol.
    Roster-context panels are refreshed as an experimental extension; their
    failures are reported but do not block the two released estimands.
    """
    contexts = _causal_refresh_contexts(data)
    if not contexts:
        raise RuntimeError(
            "Nessun contesto lega/competizione con stagioni completate disponibile per il refresh causale."
        )

    panel_specs = (
        ("team_switch", "coorti cambio squadra", "team_switch"),
        ("teammate_exposure", "coorti nuovi compagni", "teammate_exposure"),
        ("roster_context", "coorti qualità roster e complementarità sperimentali", "roster_context_experimental"),
    )
    summary: dict[str, Any] = {
        "contexts_total": len(contexts),
        "operations_total": len(contexts) * len(panel_specs),
        "team_switch": {
            "contexts_refreshed": 0, "contexts_without_cohort": 0,
            "contexts_failed": 0, "rows_written": 0,
        },
        "teammate_exposure": {
            "contexts_refreshed": 0, "contexts_without_cohort": 0,
            "contexts_failed": 0, "rows_written": 0,
        },
        "roster_context_experimental": {
            "contexts_refreshed": 0, "contexts_without_cohort": 0,
            "contexts_failed": 0, "rows_written": 0,
        },
        "issues": [],
        "core_refresh_ok": True,
    }

    database_engine = None
    try:
        _check_cancelled(cancel_event)
        bb_engine = BBRatingEngine(
            data["player_stats"], data.get("players"), data.get("leagues")
        )
        scenario_engine = ChatScenarioEngine(
            None, data, bb_rating_engine=bb_engine
        )
        database_engine = get_engine(profile_url(active_profile))
        with database_engine.connect():
            pass
        _audit(
            actor,
            "causal_candidate_panel_refresh_started",
            active_profile,
            json.dumps({"contexts": len(contexts), "panel_types": [row[0] for row in panel_specs]}),
        )

        completed = 0
        operations_total = max(1, len(contexts) * len(panel_specs))
        for context_index, context in enumerate(contexts, start=1):
            for kind, label, summary_key in panel_specs:
                _check_cancelled(cancel_event)
                try:
                    if kind == "team_switch":
                        result = scenario_engine.refresh_team_switch_causal_panel(
                            database_engine,
                            source_league=context["league_id"],
                            competition=context["competition"],
                            through_season=context["through_season"],
                        )
                    elif kind == "teammate_exposure":
                        result = scenario_engine.refresh_teammate_exposure_causal_panel(
                            database_engine,
                            source_league=context["league_id"],
                            competition=context["competition"],
                            through_season=context["through_season"],
                            teammate_global_id=None,
                        )
                    else:
                        result = scenario_engine.refresh_roster_context_causal_panel(
                            database_engine,
                            source_league=context["league_id"],
                            competition=context["competition"],
                            through_season=context["through_season"],
                        )
                    status = str(result.get("status", "unavailable"))
                    rows_written = max(0, int(result.get("rows", 0) or 0))
                    reason = str(result.get("reason") or "")
                except Exception as exc:
                    status = "failed"
                    rows_written = 0
                    reason = _safe_error(exc)

                bucket = summary[summary_key]
                bucket["rows_written"] += rows_written
                if status in {"complete", "written", "refreshed"}:
                    bucket["contexts_refreshed"] += 1
                elif status in {"failed", "error"}:
                    bucket["contexts_failed"] += 1
                    summary["issues"].append({
                        "kind": kind,
                        "league": context["league"],
                        "competition": context["competition"],
                        "through_season": context["through_season"],
                        "status": status,
                        "reason": reason[:300],
                    })
                else:
                    # No eligible transitions is a valid empty refresh. The
                    # panel builder removes stale rows where the design requires it.
                    bucket["contexts_without_cohort"] += 1
                    if reason and len(summary["issues"]) < 30:
                        summary["issues"].append({
                            "kind": kind,
                            "league": context["league"],
                            "competition": context["competition"],
                            "through_season": context["through_season"],
                            "status": status,
                            "reason": reason[:300],
                        })

                completed += 1
                percent = 7 + int(18 * completed / operations_total)
                message = (
                    f"{label}: {context['league']}/{context['competition']} "
                    f"({context['through_season']}) · contesto {context_index}/{len(contexts)}"
                )
                _set_causal_model_job(
                    status="running",
                    stage="Aggiornamento automatico delle coorti",
                    progress=min(25, percent),
                    message=message,
                )

        for key in ("team_switch", "teammate_exposure"):
            if summary[key]["contexts_failed"] > 0:
                summary["core_refresh_ok"] = False
        summary["roster_refresh_warning"] = bool(
            summary["roster_context_experimental"]["contexts_failed"]
        )
        _audit(
            actor,
            "causal_candidate_panel_refresh_completed",
            active_profile,
            json.dumps(summary, ensure_ascii=False, default=str),
        )
        return summary
    finally:
        if database_engine is not None:
            try:
                database_engine.dispose()
            except Exception:
                pass


def _run_causal_panel_refresh_all(kind: str, actor: str, active_profile: str, data: dict[str, Any]) -> None:
    started = _utcnow()
    with CAUSAL_REFRESH_LOCK:
        CAUSAL_REFRESH_JOB.update(
            status="running", kind=kind, stage="Enumerazione contesti", progress=1,
            message="Individuazione automatica di tutte le leghe e competizioni con stagioni completate…",
            results=[], summary=None, error=None, started_at=started, finished_at=None,
        )
    database_engine = None
    try:
        if CAUSAL_REFRESH_CANCEL_EVENT.is_set():
            with CAUSAL_REFRESH_LOCK:
                CAUSAL_REFRESH_JOB.update(
                    status="cancelled", stage="Interrotto dall'operatore", progress=0,
                    message="Refresh annullato prima dell'avvio dei contesti.",
                    cancel_requested=False, finished_at=_utcnow(),
                    summary={"contexts_total": 0, "contexts_processed": 0,
                             "contexts_refreshed": 0, "contexts_skipped": 0,
                             "contexts_failed": 0, "rows_written": 0},
                )
            _audit(actor, "causal_panel_refresh_all_cancelled", kind, "Cancelled before first context")
            return
        contexts = _causal_refresh_contexts(data)
        if not contexts:
            raise RuntimeError("Non ci sono contesti con almeno due stagioni e una stagione completata.")
        bb_engine = BBRatingEngine(data["player_stats"], data.get("players"), data.get("leagues"))
        scenario_engine = ChatScenarioEngine(None, data, bb_rating_engine=bb_engine)
        database_engine = get_engine(profile_url(active_profile))
        results: list[dict[str, Any]] = []
        exceptions = 0
        refreshed = 0
        skipped = 0
        total_rows = 0
        with CAUSAL_REFRESH_LOCK:
            CAUSAL_REFRESH_JOB.update(
                stage="Refresh in corso", progress=2,
                message=f"Contesti individuati: {len(contexts)}. Avvio refresh automatico.",
            )
        _audit(actor, "causal_panel_refresh_all_started", kind, json.dumps({"contexts": len(contexts)}))

        interrupted = False
        for index, context in enumerate(contexts, start=1):
            if CAUSAL_REFRESH_CANCEL_EVENT.is_set():
                interrupted = True
                break
            try:
                if kind == "team_switch":
                    result = scenario_engine.refresh_team_switch_causal_panel(
                        database_engine,
                        source_league=context["league_id"],
                        competition=context["competition"],
                        through_season=context["through_season"],
                    )
                elif kind == "teammate_exposure":
                    result = scenario_engine.refresh_teammate_exposure_causal_panel(
                        database_engine,
                        source_league=context["league_id"],
                        competition=context["competition"],
                        through_season=context["through_season"],
                        teammate_global_id=None,
                    )
                else:
                    result = scenario_engine.refresh_roster_context_causal_panel(
                        database_engine,
                        source_league=context["league_id"],
                        competition=context["competition"],
                        through_season=context["through_season"],
                    )
                status = str(result.get("status", "unavailable"))
                rows_written = int(result.get("rows", 0) or 0)
                total_rows += rows_written
                if status in {"complete", "written", "refreshed"}:
                    refreshed += 1
                elif status in {"failed", "error"}:
                    # Persistence failures (including PostgreSQL privileges) must
                    # not be reported as an empty/unavailable cohort.
                    exceptions += 1
                else:
                    skipped += 1
                entry = {
                    "league": context["league"],
                    "competition": context["competition"],
                    "through_season": context["through_season"],
                    "status": status,
                    "rows": rows_written,
                    "reason": result.get("reason"),
                }
            except Exception as exc:
                exceptions += 1
                entry = {
                    "league": context["league"],
                    "competition": context["competition"],
                    "through_season": context["through_season"],
                    "status": "failed",
                    "rows": 0,
                    "reason": _safe_error(exc),
                }
            results.append(entry)
            with CAUSAL_REFRESH_LOCK:
                CAUSAL_REFRESH_JOB.update(
                    progress=min(99, 2 + int(index / len(contexts) * 97)),
                    stage=f"Contesto {index}/{len(contexts)}",
                    message=f"{index}/{len(contexts)} contesti elaborati · {refreshed} aggiornati · {skipped} senza coorte utilizzabile · {exceptions} errori.",
                    results=results[-250:],
                    summary={
                        "contexts_total": len(contexts),
                        "contexts_refreshed": refreshed,
                        "contexts_skipped": skipped,
                        "contexts_failed": exceptions,
                        "rows_written": total_rows,
                    },
                )

        interrupted = interrupted or CAUSAL_REFRESH_CANCEL_EVENT.is_set()
        summary = {
            "contexts_total": len(contexts),
            "contexts_processed": len(results),
            "contexts_refreshed": refreshed,
            "contexts_skipped": skipped,
            "contexts_failed": exceptions,
            "rows_written": total_rows,
        }
        final_status = (
            "cancelled" if interrupted else
            "failed" if exceptions == len(contexts) else
            "partial" if exceptions else "complete"
        )
        final_progress = (
            min(99, 2 + int(len(results) / len(contexts) * 97))
            if interrupted else 100
        )
        if interrupted:
            final_stage = "Interrotto dall'operatore"
            final_message = (
                f"Refresh interrotto dopo {len(results)} di {len(contexts)} contesti; "
                f"{refreshed} aggiornati, {skipped} senza coorte utilizzabile, "
                f"{exceptions} errori; {total_rows} righe scritte."
            )
        else:
            final_stage = "Completato" if final_status == "complete" else "Terminato con anomalie"
            final_message = (
                f"Refresh concluso: {refreshed} contesti aggiornati, {skipped} senza coorte utilizzabile, "
                f"{exceptions} errori; {total_rows} righe scritte."
            )
        with CAUSAL_REFRESH_LOCK:
            CAUSAL_REFRESH_JOB.update(
                status=final_status, stage=final_stage,
                progress=final_progress, message=final_message,
                summary=summary, cancel_requested=False, finished_at=_utcnow(),
            )
        audit_action = (
            "causal_panel_refresh_all_cancelled" if interrupted
            else "causal_panel_refresh_all_finished"
        )
        _audit(actor, audit_action, kind, json.dumps(summary))
    except Exception as exc:
        error = _safe_error(exc)
        with CAUSAL_REFRESH_LOCK:
            CAUSAL_REFRESH_JOB.update(
                status="failed", stage="Errore", message="Refresh causale non completato.",
                error=error, finished_at=_utcnow(),
            )
        _audit(actor, "causal_panel_refresh_all_failed", kind, error)
    finally:
        if database_engine is not None:
            try:
                database_engine.dispose()
            except Exception:
                pass


@app.post("/admin-api/causal-panels/refresh-all")
def start_causal_panel_refresh_all(
    payload: CausalPanelBulkRefreshPayload, user: dict[str, str] = Depends(_csrf)
) -> dict[str, Any]:
    _ensure_no_data_onboarding_job()
    with STATE.lock:
        candidate_active = STATE.causal_model_job.get("status") in {"queued", "running"}
    if candidate_active:
        raise HTTPException(status_code=409, detail="Il refresh delle coorti è già gestito dalla validazione della candidate.")
    with STATE.lock:
        data = STATE.data
        active_profile = STATE.active_profile
    if not active_profile:
        raise HTTPException(status_code=400, detail="Seleziona prima un profilo PostgreSQL")
    if not isinstance(data, dict) or not isinstance(data.get("player_stats"), pd.DataFrame) or data["player_stats"].empty:
        raise HTTPException(status_code=409, detail="Carica prima i dati canonici da PostgreSQL")
    with CAUSAL_REFRESH_LOCK:
        if CAUSAL_SUPPORT_DIAGNOSTICS_ACTIVE:
            raise HTTPException(status_code=409, detail="La diagnostica dei pannelli causali è in esecuzione.")
        if CAUSAL_REFRESH_JOB.get("status") in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="Un refresh causale globale è già in esecuzione.")
        CAUSAL_REFRESH_CANCEL_EVENT.clear()
        CAUSAL_REFRESH_JOB.update(
            status="queued", kind=payload.kind, stage="In coda", progress=0,
            message="Refresh globale accodato.", results=[], summary=None, error=None,
            cancel_requested=False, started_at=_utcnow(), finished_at=None,
        )
        CAUSAL_REFRESH_EXECUTOR.submit(
            _run_causal_panel_refresh_all, payload.kind, user["username"], active_profile, data
        )
        snapshot = json.loads(json.dumps(CAUSAL_REFRESH_JOB, default=str))
    return {"ok": True, "job": snapshot}


@app.get("/admin-api/causal-panels/refresh-all")
def get_causal_panel_refresh_all(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    del user
    with CAUSAL_REFRESH_LOCK:
        return json.loads(json.dumps(CAUSAL_REFRESH_JOB, default=str))


@app.post("/admin-api/causal-panels/refresh-all/cancel")
def cancel_causal_panel_refresh_all(user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    _ensure_no_data_onboarding_job()
    with CAUSAL_REFRESH_LOCK:
        if CAUSAL_REFRESH_JOB.get("status") not in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="Nessun refresh causale attivo da interrompere.")
        if not CAUSAL_REFRESH_CANCEL_EVENT.is_set():
            CAUSAL_REFRESH_CANCEL_EVENT.set()
            CAUSAL_REFRESH_JOB.update(
                cancel_requested=True,
                message=(
                    "Interruzione richiesta: il refresh terminerà il contesto attualmente in corso "
                    "e poi si fermerà al prossimo checkpoint sicuro."
                ),
            )
        snapshot = json.loads(json.dumps(CAUSAL_REFRESH_JOB, default=str))
    _audit(
        user["username"], "causal_panel_refresh_all_cancel_requested",
        str(snapshot.get("kind") or ""), json.dumps({"status": snapshot.get("status")}),
    )
    return {
        "ok": True,
        "status": "cancellation_requested",
        "message": "Interruzione richiesta; il contesto attualmente in corso verrà concluso prima di fermarsi.",
        "job": snapshot,
    }


def _causal_model_training_worker(
    active_profile: str | None,
    actor: str,
    cancel_event: threading.Event | None = None,
) -> None:
    candidate_dir: Path | None = None
    profile: dict[str, Any] | None = None
    panel_refresh_summary: dict[str, Any] | None = None
    try:
        _check_cancelled(cancel_event)
        if not active_profile:
            raise RuntimeError("Seleziona prima un profilo PostgreSQL")
        profile = load_profiles().get(active_profile)
        if not profile:
            raise RuntimeError(f"Profilo PostgreSQL '{active_profile}' non disponibile")

        _set_causal_model_job(
            status="running",
            stage="Caricamento dati canonici",
            progress=5,
            message=f"Caricamento dati per Causal Attribution Model dal profilo {active_profile}…",
            error=None,
            started_at=_utcnow(),
            finished_at=None,
            cancel_requested=False,
        )
        _audit("causal_model_training_started", actor, active_profile)
        data = load_all_data(
            profile_url(active_profile),
            str(profile.get("source_schema", "AI_Source")),
            purpose="training",
        )
        _check_cancelled(cancel_event)
        observed_seasons = _seasons(data)
        _, excluded_latest, blocking_seasons = _future_performance_training_seasons(observed_seasons)
        if blocking_seasons:
            raise RuntimeError(
                "Il ciclo di vita stagionale contiene stagioni bloccate o non valide: "
                + ", ".join(map(str, blocking_seasons))
                + ". Correggi il registro prima della validazione causale."
            )
        if excluded_latest:
            data = dict(data)
            data["causal_excluded_seasons"] = list(excluded_latest)
            excluded = set(excluded_latest)
            for key in ("player_stats", "team_season_stats"):
                frame = data.get(key)
                if isinstance(frame, pd.DataFrame) and "season" in frame.columns:
                    frame = frame.copy()

                    def _causal_season_year(value: Any) -> int | None:
                        try:
                            if value is None or pd.isna(value):
                                return None
                            return int(str(value).split("-")[0])
                        except (TypeError, ValueError, OverflowError):
                            return None

                    frame["_causal_season_year"] = frame["season"].map(_causal_season_year)
                    data[key] = frame[
                        ~frame["_causal_season_year"].isin(excluded)
                    ].drop(columns=["_causal_season_year"]).reset_index(drop=True)
        if not isinstance(data.get("player_stats"), pd.DataFrame) or data["player_stats"].empty:
            raise RuntimeError("Nessuna stagione storica idonea dopo i controlli sul ciclo di vita")

        # Refresh the persisted inference panels first. The validator below
        # separately rebuilds expanding historical folds in memory; those folds
        # must remain cutoff-specific and must never be replaced by serving rows.
        panel_refresh_summary = _refresh_causal_panels_before_candidate(
            data, active_profile, actor, cancel_event
        )
        if not panel_refresh_summary.get("core_refresh_ok", False):
            failed = []
            for key, label in (
                ("team_switch", "cambio squadra"),
                ("teammate_exposure", "nuovi compagni"),
            ):
                count = int((panel_refresh_summary.get(key) or {}).get("contexts_failed", 0))
                if count:
                    failed.append(f"{label}: {count} contesti")
            raise RuntimeError(
                "Refresh delle coorti principali non completato ("
                + "; ".join(failed)
                + "). La candidate non è stata creata per evitare di validare dati di serving non aggiornati."
            )

        _set_causal_model_job(
            status="running",
            stage="Validazione coorti walk-forward",
            progress=27,
            message="Coorti di serving aggiornate. Avvio della validazione storica separata per squadra e compagni…",
        )

        def report_progress(value: int, message: str) -> None:
            mapped_progress = 27 + int(max(0, min(100, value)) * 0.68)
            stage = (
                "Creazione candidate"
                if "creazione candidate" in message.lower()
                else "Validazione coorti walk-forward"
            )
            _set_causal_model_job(
                stage=stage,
                progress=min(98, mapped_progress),
                message=message,
            )

        from basketball_ai.causal_model.training import train_causal_attribution_candidate

        result = train_causal_attribution_candidate(
            data,
            MODEL_ROOT,
            progress=report_progress,
            cancel_check=lambda: _check_cancelled(cancel_event),
        )
        artifact = result.get("artifact") or {}
        validation = result.get("validation") or {}
        gate_failures = list(result.get("gate_failures") or validation.get("gate_failures") or [])
        candidate_created = bool(result.get("candidate_created", True))
        if (
            not candidate_created
            or not bool(artifact.get("promotion_gate_passed"))
            or gate_failures
        ):
            # Validation is a hard gate: no candidate directory, training
            # artifact or promotion path is exposed after a failed cohort check.
            summary = {
                "candidate_created": False,
                "promotion_gate_passed": False,
                "model_version": artifact.get("model_version"),
                "validation": validation,
                "gate_failures": gate_failures,
                "panel_refresh": panel_refresh_summary,
            }
            _audit(
                "causal_model_candidate_not_created_validation_failed",
                actor,
                active_profile,
                json.dumps(summary, ensure_ascii=False, default=str),
            )
            _set_causal_model_job(
                status="validation_failed",
                stage="Validazione coorti non superata",
                progress=100,
                message=(
                    "Candidate NON creata: almeno un controllo obbligatorio di supporto, "
                    "copertura temporale o sensibilità delle coorti non è stato superato."
                ),
                error=None,
                finished_at=_utcnow(),
                cancel_requested=False,
                output=summary,
            )
            return

        candidate_dir = Path(result["candidate_dir"])
        summary = {
            "candidate_id": result["candidate_id"],
            "promotion_gate_passed": artifact.get("promotion_gate_passed"),
            "model_version": artifact.get("model_version"),
            "validation": result.get("validation", {}),
            "gate_failures": (result.get("validation") or {}).get("gate_failures", []),
            "panel_refresh": panel_refresh_summary,
        }
        _audit(
            "causal_model_training_completed",
            actor,
            active_profile,
            json.dumps(summary, ensure_ascii=False, default=str),
        )
        _set_causal_model_job(
            status="complete",
            stage="Candidate pronto per validazione/promozione",
            progress=100,
            message=(
                "Coorti di serving aggiornate e candidate creata. Promozione consentita "
                "solo se i gate temporali, di supporto e di sensibilità risultano superati."
                + (
                    " Attenzione: il refresh roster sperimentale ha riportato anomalie; "
                    "non influisce sui gate del modello principale."
                    if panel_refresh_summary.get("roster_refresh_warning") else ""
                )
            ),
            error=None,
            finished_at=_utcnow(),
            cancel_requested=False,
            output=summary,
        )
    except TrainingCancelled:
        if candidate_dir is not None:
            shutil.rmtree(candidate_dir, ignore_errors=True)
        _audit("causal_model_training_cancelled", actor, active_profile or "", "Cancelled by operator")
        if cancel_event is not None:
            _mark_job_cancelled("causal-attribution", cancel_event)
    except Exception as exc:
        error = _database_connect_failure_detail(exc, profile, active_profile)
        _audit(
            "causal_model_training_failed",
            actor,
            active_profile or "",
            error[:1000],
        )
        _set_causal_model_job(
            status="failed",
            stage="Errore training",
            progress=100,
            message="Il training/validazione del Causal Attribution Model non è riuscito.",
            error=error[:1000],
            finished_at=_utcnow(),
            cancel_requested=False,
            output={"panel_refresh": panel_refresh_summary} if panel_refresh_summary is not None else None,
        )


@app.get("/admin-api/model-releases")
def model_releases(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    del user
    _cleanup_idle_incomplete_model_candidates()
    with STATE.lock:
        causal_job = dict(STATE.causal_model_job)
    return {
        "models": {
            model: inspect_model(MODEL_ROOT, model)
            for model in ("bb-rating", "future-performance", "bb-rating-prediction", "causal-attribution")
        },
        "causal_model_job": causal_job,
        "automatic_api_restart_configured": bool(os.environ.get("API_KEY", "").strip()),
        "note": "Promotions and rollbacks request an API restart automatically and wait for readiness; training only creates a candidate.",
    }


@app.post("/admin-api/causal-model/train")
def start_causal_model_training(user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    _ensure_no_data_onboarding_job()
    actor = user["username"]
    with CAUSAL_REFRESH_LOCK:
        if CAUSAL_SUPPORT_DIAGNOSTICS_ACTIVE:
            raise HTTPException(status_code=409, detail="La diagnostica dei pannelli causali è in esecuzione.")
        if CAUSAL_REFRESH_JOB.get("status") in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="Un refresh causale separato è già in esecuzione.")
    with STATE.lock:
        job = dict(STATE.causal_model_job)
        active_profile = STATE.active_profile
    if job.get("status") in {"running", "queued"}:
        raise HTTPException(status_code=409, detail="Causal Attribution Model training is already running")
    if not active_profile:
        raise HTTPException(status_code=400, detail="Seleziona prima un profilo PostgreSQL")
    _set_causal_model_job(
        status="queued",
        stage="In coda",
        progress=0,
        message="Training/validazione temporale del Causal Attribution Model accodati.",
        error=None,
        started_at=_utcnow(),
        finished_at=None,
        cancel_requested=False,
        output=None,
    )
    cancel_event = _new_cancel_event("causal-attribution")
    STATE.causal_model_executor.submit(
        _causal_model_training_worker,
        active_profile,
        actor,
        cancel_event,
    )
    with STATE.lock:
        current = dict(STATE.causal_model_job)
    return {"ok": True, "profile": active_profile, "job": current}


@app.post("/admin-api/causal-model/cancel")
def cancel_causal_model_training(user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    _ensure_no_data_onboarding_job()
    with STATE.lock:
        job = dict(STATE.causal_model_job)
        event = STATE.cancel_events.get("causal-attribution")
    if job.get("status") not in {"queued", "running"} or event is None:
        raise HTTPException(status_code=409, detail="Nessun training causale attivo")
    event.set()
    _set_causal_model_job(
        cancel_requested=True,
        message="Interruzione richiesta: il training si fermerà al prossimo checkpoint sicuro.",
    )
    _audit("causal_model_training_cancel_requested", user["username"], "causal-attribution")
    with STATE.lock:
        current = dict(STATE.causal_model_job)
    return {"ok": True, "job": current}


class DataOnboardingPayload(BaseModel):
    seasons: list[int] = Field(min_length=1, max_length=20)
    rebuild_source_contract: bool = False


def _set_data_onboarding(**updates: Any) -> None:
    with DATA_ONBOARDING_LOCK:
        DATA_ONBOARDING_JOB.update(updates)


def _record_data_onboarding_step(
    step: str, status: str, message: str, details: dict[str, Any] | None = None
) -> None:
    entry: dict[str, Any] = {"step": step, "status": status, "message": message, "at": _utcnow()}
    if details:
        entry["details"] = details
    with DATA_ONBOARDING_LOCK:
        DATA_ONBOARDING_JOB["results"] = (list(DATA_ONBOARDING_JOB.get("results") or []) + [entry])[-100:]


def _check_data_onboarding_cancelled() -> None:
    if DATA_ONBOARDING_CANCEL_EVENT.is_set():
        raise TrainingCancelled("Aggiornamento completo interrotto dall'operatore.")


def _ensure_no_data_onboarding_job() -> None:
    with DATA_ONBOARDING_LOCK:
        active = DATA_ONBOARDING_JOB.get("status") in {"queued", "running"}
    if active:
        raise HTTPException(
            status_code=409,
            detail="È in corso l'aggiornamento completo di lega/stagione. Attendi la fine o interrompilo prima di avviare un'altra operazione.",
        )


def _apply_onboarding_sql_contract(engine: Any, filename: str) -> None:
    """Apply a trusted repository-owned contract using the selected DB profile."""
    if filename not in {"ai_source_full.sql", "ai_scenario_serving.sql"}:
        raise ValueError("Contratto SQL non autorizzato.")
    sql_path = Path(__file__).resolve().parents[2] / "basketball_ai" / "data" / filename
    if not sql_path.is_file():
        raise RuntimeError(f"File SQL richiesto non trovato nell'immagine admin: {filename}")
    script = sql_path.read_text(encoding="utf-8")
    if not script.strip():
        raise RuntimeError(f"Il file SQL è vuoto: {filename}")
    raw_connection = engine.raw_connection()
    cursor = None
    driver_connection = getattr(raw_connection, "driver_connection", raw_connection)
    original_autocommit = driver_connection.autocommit
    try:
        # The scripts contain multiple SQL statements and explicit BEGIN/COMMIT.
        driver_connection.autocommit = True
        cursor = raw_connection.cursor()
        cursor.execute(script, prepare=False)
    except Exception:
        try:
            raw_connection.rollback()
        except Exception:
            pass
        raise
    finally:
        if cursor is not None:
            cursor.close()
        # Restore the pooled connection setting before returning it to SQLAlchemy.
        try:
            driver_connection.autocommit = original_autocommit
        except Exception:
            try:
                raw_connection.invalidate()
            except Exception:
                pass
        raw_connection.close()



def _onboarding_run_model_step(
    *,
    label: str,
    progress: int,
    cancel_key: str,
    state_attribute: str,
    worker: Any,
    active_profile: str,
    actor: str,
) -> bool:
    _check_data_onboarding_cancelled()
    event = _new_cancel_event(cancel_key)
    with STATE.lock:
        getattr(STATE, state_attribute).update(
            status="queued",
            stage="In coda",
            progress=0,
            message=f"{label}: job accodato dal flusso completo.",
            error=None,
            cancel_requested=False,
            started_at=_utcnow(),
            finished_at=None,
        )
    _set_data_onboarding(
        stage=label,
        progress=progress,
        message=f"{label}: avvio del job previsto.",
        active_cancel_key=cancel_key,
    )
    if DATA_ONBOARDING_CANCEL_EVENT.is_set():
        event.set()

    worker_errors: list[BaseException] = []

    def _run_worker() -> None:
        try:
            worker(active_profile, actor, event)
        except BaseException as exc:
            worker_errors.append(exc)

    worker_thread = threading.Thread(
        target=_run_worker,
        name=f"data-onboarding-{cancel_key}",
        daemon=True,
    )
    worker_thread.start()
    progress_span = {
        "bb-rating": 10,
        "bb-rating-prediction": 10,
        "future-performance": 10,
        "causal-attribution": 10,
    }.get(cancel_key, 8)
    while worker_thread.is_alive():
        worker_thread.join(timeout=1.0)
        if DATA_ONBOARDING_CANCEL_EVENT.is_set():
            event.set()
        with STATE.lock:
            current = dict(getattr(STATE, state_attribute))
        inner_progress = max(0, min(100, int(current.get("progress") or 0)))
        scaled_progress = min(98, progress + int(progress_span * inner_progress / 100))
        stage = str(current.get("stage") or label)
        message = str(current.get("error") or current.get("message") or label)
        _set_data_onboarding(
            progress=max(progress, scaled_progress),
            stage=label,
            message=f"{label} · {stage}: {message}",
        )
    _set_data_onboarding(active_cancel_key=None)
    if worker_errors:
        raise worker_errors[0]
    with STATE.lock:
        result = dict(getattr(STATE, state_attribute))
    status = str(result.get("status", "failed"))
    output = result.get("output") or {}
    detail = {
        "job_status": status,
        "stage": result.get("stage"),
        "error": result.get("error"),
        "candidate_id": result.get("candidate_id") or output.get("candidate_id"),
        "model_version": output.get("model_version") or result.get("bb_rating_version") or result.get("future_performance_version"),
        "promotion_gate_passed": output.get("promotion_gate_passed"),
    }
    _record_data_onboarding_step(label, status, str(result.get("error") or result.get("message") or label), detail)
    _check_data_onboarding_cancelled()
    return status == "complete"


def _run_data_onboarding(
    seasons: list[int],
    rebuild_source_contract: bool,
    active_profile: str,
    actor: str,
) -> None:
    engine = None
    profile: dict[str, Any] | None = None
    warnings: list[str] = []
    training_failures: list[str] = []
    try:
        _set_data_onboarding(
            status="running",
            stage="Verifica profilo e sorgenti",
            progress=1,
            message=f"Avvio sul profilo PostgreSQL {active_profile}; stagioni: {', '.join(map(str, seasons))}.",
            active_cancel_key=None,
            error=None,
            started_at=DATA_ONBOARDING_JOB.get("started_at") or _utcnow(),
        )
        _check_data_onboarding_cancelled()
        profile = load_profiles().get(active_profile)
        if not profile:
            raise RuntimeError(f"Profilo PostgreSQL '{active_profile}' non disponibile")
        engine = get_engine(profile_url(active_profile))
        _set_data_onboarding(
            stage="Verifica accesso database",
            progress=2,
            message=f"Verifica del privilegio CONNECT per il ruolo {profile.get('user', 'configurato')} su {profile.get('database', 'database selezionato')}…",
        )
        # SQLAlchemy creates engines lazily. Force the connection now so a
        # CONNECT denial is reported before any refresh or candidate training.
        with engine.connect():
            pass
        _record_data_onboarding_step(
            "Connessione PostgreSQL",
            "complete",
            f"Connessione riuscita al database {profile.get('database')} con il ruolo {profile.get('user')}.",
            {"database": profile.get("database"), "role": profile.get("user")},
        )

        if rebuild_source_contract:
            for filename, progress, label in (
                ("ai_source_full.sql", 3, "Ricostruzione sorgenti canoniche"),
                ("ai_scenario_serving.sql", 7, "Aggiornamento contratti Simulation/Training"),
            ):
                _check_data_onboarding_cancelled()
                _set_data_onboarding(stage=label, progress=progress, message=f"Esecuzione controllata di {filename}…")
                _apply_onboarding_sql_contract(engine, filename)
                _record_data_onboarding_step(filename, "complete", f"{filename} applicato.")
        else:
            _record_data_onboarding_step(
                "Contratti SQL", "skipped",
                "Contratti non ricostruiti: modalità aggiornamento stagione con sorgenti canoniche già aggiornate.",
            )

        for index, season in enumerate(seasons, start=1):
            _check_data_onboarding_cancelled()
            progress = 10 + int((index - 1) / len(seasons) * 20)
            _set_data_onboarding(
                stage=f"Refresh dati stagione {season}",
                progress=progress,
                message=f"Refresh di Simulation, Training e Scenario per tutti i contesti canonici della stagione {season}…",
            )
            with engine.begin() as connection:
                connection.execute(
                    text('CALL "AI_Source"."RefreshContextSeasonal"(:season)'),
                    {"season": season},
                )
                state_rows = connection.execute(
                    text(
                        'SELECT "LeagueKey", "Season", "Status", "PbpRows", "PbpEventRows", '
                        '"LineupRows", "ShotProfileRows", "PlayTypeRows", "Details" '
                        'FROM "AI_Source"."SimulationSourceRefreshState" '
                        'WHERE "Season" = :season ORDER BY "LeagueKey"'
                    ),
                    {"season": season},
                ).mappings().all()
            source_states = [
                {
                    "league": row.get("LeagueKey"),
                    "season": row.get("Season"),
                    "status": row.get("Status"),
                    "pbp_rows": row.get("PbpRows"),
                    "pbp_event_rows": row.get("PbpEventRows"),
                    "lineup_rows": row.get("LineupRows"),
                    "shot_profile_rows": row.get("ShotProfileRows"),
                    "play_type_rows": row.get("PlayTypeRows"),
                    "details": str(row.get("Details") or "")[:600],
                }
                for row in state_rows
            ]
            partial_sources = [
                f"{row.get('league')}={row.get('status')}"
                for row in source_states
                if str(row.get("status") or "").lower() == "partial"
            ]
            unavailable_sources = [
                f"{row.get('league')}={row.get('status')}"
                for row in source_states
                if str(row.get("status") or "").lower() == "unavailable"
            ]
            no_source_states = not source_states
            message = f"Refresh SQL completato per {season}; contesti registrati: {len(source_states)}."
            if partial_sources:
                message += (
                    f" Feed opzionali parziali in {len(partial_sources)} contesti; "
                    "controlla Details se servono PBP, quintetti o dati tattici."
                )
            if unavailable_sources or no_source_states:
                issue_list = unavailable_sources[:12] or ["nessun contesto registrato in SimulationSourceRefreshState"]
                warning = f"Stagione {season}: feed Simulation non disponibili ({', '.join(issue_list)})."
                warnings.append(warning)
                message += " " + warning
            refresh_status = (
                "unavailable" if unavailable_sources or no_source_states
                else "partial" if partial_sources
                else "complete"
            )
            _record_data_onboarding_step(
                f"RefreshContextSeasonal({season})",
                refresh_status,
                message,
                {"contexts": len(source_states), "source_states": source_states[:100]},
            )
            _check_data_onboarding_cancelled()

        _set_data_onboarding(
            stage="Ricaricamento dati canonici",
            progress=32,
            message="Ricaricamento dal database delle statistiche aggiornate per la diagnostica causale e il training…",
        )
        fresh_data = load_all_data(
            profile_url(active_profile),
            str(profile.get("source_schema", "AI_Source")),
            purpose="analysis",
        )
        if not isinstance(fresh_data.get("player_stats"), pd.DataFrame) or fresh_data["player_stats"].empty:
            raise RuntimeError("Il refresh è terminato, ma PlayerCompetitionStats non restituisce dati utilizzabili.")
        with STATE.lock:
            STATE.data = fresh_data
            STATE.summary = _summary(fresh_data)
            STATE.active_profile = active_profile
        _record_data_onboarding_step(
            "Ricarica dati canonici",
            "complete",
            f"Ricaricati {len(fresh_data.get('player_stats', pd.DataFrame()))} record giocatore e {len(fresh_data.get('team_season_stats', pd.DataFrame()))} record squadra.",
            {"summary": _summary(fresh_data)},
        )
        _check_data_onboarding_cancelled()

        with engine.connect() as connection:
            metric_rating_store_present = bool(
                connection.execute(
                    text('SELECT to_regclass(\'"AI"."MetricDistribution"\') IS NOT NULL')
                ).scalar()
            )
        if metric_rating_store_present:
            metric_warning = (
                "AI.MetricDistribution esiste, ma le distribuzioni Metric Rating (RAPTOR/LEBRON/VORP) "
                "non sono state ricalcolate: il backfill repository attuale è basato su CSV/POC e "
                "la sorgente canonica ha ancora la limitazione NULL→0 per alcuni valori metrici. "
                "Serve il backfill DB production-safe separato prima di servire la nuova distribuzione."
            )
            warnings.append(metric_warning)
            _record_data_onboarding_step(
                "Metric Rating distributions",
                "skipped",
                metric_warning,
                {"store_present": True, "refreshed": False},
            )
        else:
            _record_data_onboarding_step(
                "Metric Rating distributions",
                "skipped",
                "Store AI.MetricDistribution non presente: Metric Rating Engine non risulta installato nel profilo selezionato.",
                {"store_present": False, "refreshed": False},
            )


        model_steps = [
            ("BB-Rating calibration", 53, "bb-rating", "bb_rating", _bb_rating_worker),
            ("BB Prediction Model (1–100)", 64, "bb-rating-prediction", "bb_rating_prediction_job", _bb_rating_prediction_job_worker),
            ("Future Performance", 75, "future-performance", "future_performance", _future_performance_worker),
        ]
        for label, progress, cancel_key, state_attribute, worker in model_steps:
            _check_data_onboarding_cancelled()
            _set_data_onboarding(message=f"Creazione candidate: {label}. I modelli in produzione non vengono modificati.")
            if not _onboarding_run_model_step(
                label=label, progress=progress, cancel_key=cancel_key,
                state_attribute=state_attribute, worker=worker,
                active_profile=active_profile, actor=actor,
            ):
                training_failures.append(label)

        _check_data_onboarding_cancelled()
        if not _onboarding_run_model_step(
            label="Causal Attribution Model", progress=87,
            cancel_key="causal-attribution", state_attribute="causal_model_job",
            worker=_causal_model_training_worker, active_profile=active_profile, actor=actor,
        ):
            training_failures.append("Causal Attribution Model")
        _check_data_onboarding_cancelled()
        if warnings or training_failures:
            final_status = "partial"
            final_message = (
                "Aggiornamento dati terminato con avvisi. "
                + (f"Problemi modelli: {', '.join(training_failures)}. " if training_failures else "")
                + (f"Avvisi dati: {' | '.join(warnings[:6])}" if warnings else "")
                + " Le candidate create non sono state promosse."
            )
        else:
            final_status = "complete"
            final_message = "Refresh database, coorti causali e training delle candidate completati. Nessuna release è stata promossa automaticamente."
        _set_data_onboarding(
            status=final_status,
            stage="Completato" if final_status == "complete" else "Completato con avvisi",
            progress=100,
            message=final_message,
            active_cancel_key=None,
            warnings=warnings,
            training_failures=training_failures,
            cancel_requested=False,
            finished_at=_utcnow(),
        )
        _audit(
            "league_season_onboarding_completed" if final_status == "complete" else "league_season_onboarding_partial",
            actor,
            active_profile,
            json.dumps({"seasons": seasons, "warnings": warnings, "training_failures": training_failures}, ensure_ascii=False),
        )
    except TrainingCancelled:
        _set_data_onboarding(
            status="cancelled",
            stage="Interrotto dall'operatore",
            progress=int(DATA_ONBOARDING_JOB.get("progress") or 0),
            message="Aggiornamento interrotto in un punto sicuro. Le operazioni già concluse restano applicate; nessun candidate è stato promosso.",
            active_cancel_key=None,
            cancel_requested=False,
            finished_at=_utcnow(),
        )
        _audit("league_season_onboarding_cancelled", actor, active_profile, json.dumps({"seasons": seasons}))
    except Exception as exc:
        error = _database_connect_failure_detail(exc, profile, active_profile)
        _set_data_onboarding(
            status="failed",
            stage="Errore",
            progress=int(DATA_ONBOARDING_JOB.get("progress") or 0),
            message="Aggiornamento interrotto per un errore. Consulta i dettagli dell'ultimo passaggio.",
            error=error,
            active_cancel_key=None,
            cancel_requested=False,
            finished_at=_utcnow(),
        )
        _record_data_onboarding_step("Errore", "failed", error)
        _audit("league_season_onboarding_failed", actor, active_profile, error)
    finally:
        _set_data_onboarding(active_cancel_key=None)
        if engine is not None:
            try:
                engine.dispose()
            except Exception:
                pass
        DATA_ONBOARDING_CANCEL_EVENT.clear()




@app.post("/admin-api/data-onboarding/start")
def start_data_onboarding(
    payload: DataOnboardingPayload,
    user: dict[str, str] = Depends(_csrf),
) -> dict[str, Any]:
    seasons = sorted(set(payload.seasons))
    if len(seasons) != len(payload.seasons):
        raise HTTPException(status_code=422, detail="Inserisci ogni stagione una sola volta.")
    if any(season < 2000 or season > 2100 for season in seasons):
        raise HTTPException(status_code=422, detail="Le stagioni devono essere comprese tra 2000 e 2100.")
    if payload.rebuild_source_contract and user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Solo un amministratore può ricostruire i contratti SQL del database.")
    with STATE.lock:
        active_profile = STATE.active_profile
        existing_jobs = {
            "BB-Rating": STATE.bb_rating,
            "Future Performance": STATE.future_performance,
            "BB Prediction Model": STATE.bb_rating_prediction_job,
            "Causal Attribution Model": STATE.causal_model_job,
        }
        busy = [label for label, job in existing_jobs.items() if job.get("status") in {"queued", "running"}]
    with CAUSAL_REFRESH_LOCK:
        if CAUSAL_REFRESH_JOB.get("status") in {"queued", "running"}:
            busy.append("refresh causale")
        if CAUSAL_SUPPORT_DIAGNOSTICS_ACTIVE:
            busy.append("diagnostica causale")
    if busy:
        raise HTTPException(status_code=409, detail="Operazione già in corso: " + ", ".join(busy))
    if not active_profile:
        raise HTTPException(status_code=400, detail="Seleziona prima un profilo PostgreSQL.")
    with DATA_ONBOARDING_LOCK:
        if DATA_ONBOARDING_JOB.get("status") in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="Aggiornamento completo già in corso.")
        DATA_ONBOARDING_CANCEL_EVENT.clear()
        DATA_ONBOARDING_JOB.update(
            status="queued",
            stage="In coda",
            progress=0,
            message="Aggiornamento completo accodato.",
            seasons=seasons,
            rebuild_source_contract=payload.rebuild_source_contract,
            active_cancel_key=None,
            results=[],
            warnings=[],
            training_failures=[],
            cancel_requested=False,
            error=None,
            started_at=_utcnow(),
            finished_at=None,
        )
        DATA_ONBOARDING_EXECUTOR.submit(
            _run_data_onboarding,
            seasons,
            payload.rebuild_source_contract,
            active_profile,
            user["username"],
        )
        snapshot = json.loads(json.dumps(DATA_ONBOARDING_JOB, default=str))
    _audit(
        "league_season_onboarding_started",
        user["username"],
        active_profile,
        json.dumps({"seasons": seasons, "rebuild_source_contract": payload.rebuild_source_contract}),
    )
    return {"ok": True, "profile": active_profile, "job": snapshot}


@app.get("/admin-api/data-onboarding")
def get_data_onboarding(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    del user
    with DATA_ONBOARDING_LOCK:
        return json.loads(json.dumps(DATA_ONBOARDING_JOB, default=str))


@app.post("/admin-api/data-onboarding/cancel")
def cancel_data_onboarding(user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    with DATA_ONBOARDING_LOCK:
        if DATA_ONBOARDING_JOB.get("status") not in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="Nessun aggiornamento completo attivo.")
        DATA_ONBOARDING_CANCEL_EVENT.set()
        active_key = DATA_ONBOARDING_JOB.get("active_cancel_key")
        DATA_ONBOARDING_JOB["cancel_requested"] = True
        DATA_ONBOARDING_JOB["message"] = "Interruzione richiesta; verrà applicata al prossimo checkpoint sicuro."
    if active_key == "causal-panels":
        CAUSAL_REFRESH_CANCEL_EVENT.set()
    elif active_key:
        with STATE.lock:
            event = STATE.cancel_events.get(str(active_key))
        if event is not None:
            event.set()
    _audit("league_season_onboarding_cancel_requested", user["username"], active_key or "between-steps")
    with DATA_ONBOARDING_LOCK:
        snapshot = json.loads(json.dumps(DATA_ONBOARDING_JOB, default=str))
    return {"ok": True, "job": snapshot}



@app.post("/admin-api/model-releases/{model}/promote")
def promote_auxiliary_model(model: str, payload: ConfirmPayload, user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    _ensure_no_data_onboarding_job()
    if not payload.confirm:
        raise HTTPException(status_code=400, detail="Conferma richiesta")
    try:
        result = promote_model(MODEL_ROOT, model, payload.candidate_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    restart = _restart_inference_api()
    result["api_restart"] = restart
    result["restart_required"] = not restart.get("ok")
    _audit("model_release_promoted", user["username"], model, json.dumps(result, ensure_ascii=False))
    return result


@app.post("/admin-api/model-releases/{model}/rollback")
def rollback_auxiliary_model(model: str, payload: ConfirmPayload, user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    _ensure_no_data_onboarding_job()
    if not payload.confirm:
        raise HTTPException(status_code=400, detail="Conferma richiesta")
    try:
        result = rollback_model(MODEL_ROOT, model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    restart = _restart_inference_api()
    result["api_restart"] = restart
    result["restart_required"] = not restart.get("ok")
    _audit("model_release_rollback", user["username"], model, json.dumps(result, ensure_ascii=False))
    return result


@app.get("/admin-api/bb-rating")
def bb_rating_status(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    del user
    return _bb_rating_status()


@app.post("/admin-api/bb-rating/calibrate")
def start_bb_rating_calibration(user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    _ensure_no_data_onboarding_job()
    actor = user["username"]
    with STATE.lock:
        job = dict(STATE.bb_rating)
        active_profile = STATE.active_profile
    if job.get("status") in {"running", "queued"}:
        raise HTTPException(status_code=409, detail="BB-Rating calibration already running")
    if not active_profile:
        raise HTTPException(status_code=400, detail="Seleziona prima un profilo PostgreSQL")
    with STATE.lock:
        STATE.bb_rating.update(
            status="queued",
            stage="Queued",
            progress=0,
            message="BB-Rating calibration queued.",
            error=None,
            cancel_requested=False,
            started_at=_utcnow(),
            finished_at=None,
        )
    cancel_event = _new_cancel_event("bb-rating")
    STATE.bb_rating_executor.submit(_bb_rating_worker, active_profile, actor, cancel_event)
    with STATE.lock:
        current = dict(STATE.bb_rating)
    return {"ok": True, "profile": active_profile, "job": current}


@app.get("/admin-api/future-performance")
def future_performance_status(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    del user
    return _future_performance_status()


@app.post("/admin-api/future-performance/train")
def start_future_performance_training(
    user: dict[str, str] = Depends(_csrf),
) -> dict[str, Any]:
    _ensure_no_data_onboarding_job()
    actor = user["username"]
    with STATE.lock:
        job = dict(STATE.future_performance)
        active_profile = STATE.active_profile
    if job.get("status") in {"running", "queued"}:
        raise HTTPException(status_code=409, detail="Future Performance training already running")
    if not active_profile:
        raise HTTPException(status_code=400, detail="Seleziona prima un profilo PostgreSQL")
    _set_future_performance(
        status="queued",
        stage="Queued",
        progress=0,
        message="Future Performance training queued.",
        error=None,
        started_at=_utcnow(),
        finished_at=None,
        cancel_requested=False,
        actor=actor,
    )
    cancel_event = _new_cancel_event("future-performance")
    STATE.future_performance_executor.submit(
        _future_performance_worker,
        active_profile,
        actor,
        cancel_event,
    )
    with STATE.lock:
        current = dict(STATE.future_performance)
    return {"ok": True, "profile": active_profile, "job": current}


@app.post("/admin-api/diagnostics/test")
def diagnostics_test(payload: DiagnosticPayload, user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    return _run_diagnostic(payload, user["username"])

@app.post("/admin-api/diagnostics/health-check")
async def diagnostics_health_check(user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    actor = user["username"]
    results = await asyncio.gather(
        asyncio.to_thread(_probe, "/health/live"),
        asyncio.to_thread(_probe, "/health/ready"),
        asyncio.to_thread(_probe, "/health"),
    )
    checks = [{"label": label, "endpoint": endpoint, "result": result, "overall_ok": bool(result.get("ok"))}
              for label, endpoint, result in (
                  ("Inference live", "GET /health/live", results[0]),
                  ("Inference ready", "GET /health/ready", results[1]),
                  ("Inference health", "GET /health", results[2]),
              )]
    _audit("api_health_check", actor, "health")
    return {"overall_ok": all(item["overall_ok"] for item in checks), "checks": checks}

@app.get("/admin-api/api-health")
async def api_health(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    del user
    live, ready, bb = await asyncio.gather(
        asyncio.to_thread(_probe, "/health/live"),
        asyncio.to_thread(_probe, "/health/ready"),
        asyncio.to_thread(_probe_internal_health),
    )
    bb_body = bb.get("body") if isinstance(bb.get("body"), dict) else {}
    diagnostics_available = bool(bb.get("ok"))
    status = _bb_rating_status() or {}
    future_status = _future_performance_status() or {}
    return {
        "base_url": API_BASE_URL,
        "live": live,
        "ready": ready,
        "diagnostics_available": diagnostics_available,
        "bb_rating": {
            "api": bb,
            "diagnostics_available": diagnostics_available,
            "loaded": bb_body.get("bb_rating_loaded"),
            "uncertainty_loaded": bb_body.get("bb_rating_uncertainty_loaded"),
            "calibration_version": status.get("calibration_version"),
            "bb_rating_version": status.get("bb_rating_version"),
            "runtime_calibration_version": bb_body.get("bb_rating_calibration_version"),
            "runtime_bb_rating_version": bb_body.get("bb_rating_uncertainty_version") or bb_body.get("bb_rating_version"),
        },
        "future_performance": {
            "api": bb,
            "diagnostics_available": diagnostics_available,
            "loaded": bb_body.get("future_performance_loaded"),
            "version": bb_body.get("future_performance_version"),
            "feature_version": bb_body.get("future_performance_feature_version"),
            "artifact_version": future_status.get("future_performance_version"),
        },
        "bb_rating_prediction": {
            "diagnostics_available": diagnostics_available,
            "loaded": bb_body.get("bb_rating_future_prediction_loaded"),
            "version": bb_body.get("bb_rating_future_prediction_version"),
            "target_scale": "1-100",
        },
        "endpoints": [
            "GET /health/live",
            "GET /health/ready",
            "GET /health",
            "POST /api/v2/bb-rating/player",
            "POST /api/v2/bb-rating-prediction/player",
            "POST /api/v2/future-performance/player",
            "POST /api/v2/scenarios/evaluate",
        ],
    }


@app.get("/admin-api/audit")
def audit(limit: int = 100, user: dict[str, str] = Depends(_admin)) -> dict[str, Any]:
    del user
    return {"entries": _audit_rows(max(1, min(limit, 500)))}


@app.get("/admin-api/settings")
def settings(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    return {
        "user": {"username": user["username"], "role": user["role"]},
        "runtime": {
            "model_root": str(MODEL_ROOT),
            "api_base_url": API_BASE_URL,
            "database_profile": STATE.active_profile,
            "cookie_secure": COOKIE_SECURE,
            "admin_credentials_file": str(ADMIN_CREDENTIALS_FILE),
        },
    }


@app.post("/admin-api/settings/password")
def update_password(payload: PasswordPayload, request: Request, user: dict[str, str] = Depends(_csrf)) -> Response:
    try:
        changed = change_password(user["username"], payload.old_password, payload.new_password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not changed:
        raise HTTPException(status_code=400, detail="Password attuale non valida")
    revoke_user_sessions(user["username"])
    response = JSONResponse({"ok": True, "reauthenticate": True})
    response.delete_cookie(SESSION_COOKIE, path="/")
    response.delete_cookie(CSRF_COOKIE, path="/")
    return response



class ScheduleJobPayload(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    task_key: str = Field(pattern="^(refresh_context_seasonal|refresh_simulation_sources|refresh_scenario_serving|refresh_training_serving|bb_prediction_training|bb_rating_calibration|future_performance_training)$")
    interval_minutes: int = Field(ge=60, le=525600)
    schedule_mode: str = Field(default="interval", pattern="^(interval|daily)$")
    daily_time: datetime_time | None = None
    start_date: date | None = None
    end_date: date | None = None
    enabled: bool = True
    parameters: dict[str, Any] = Field(default_factory=dict)


SCHEDULED_TASKS = {
    "refresh_context_seasonal": {"required": {"season"}, "allowed": {"season"}},
    "refresh_simulation_sources": {"required": {"season"}, "allowed": {"season", "league", "leagues"}},
    # Competition is accepted only for older persisted jobs. New jobs refresh
    # every competition found in the selected leagues.
    "refresh_scenario_serving": {"required": {"season"}, "allowed": {"season", "league", "leagues", "competition"}},
    "refresh_training_serving": {"required": {"season"}, "allowed": {"season", "league", "leagues", "competition"}},
    "bb_prediction_training": {"required": set(), "allowed": set()},
    "bb_rating_calibration": {"required": set(), "allowed": set()},
    "future_performance_training": {"required": set(), "allowed": set()},
}


def _validate_schedule_parameters(task_key: str, parameters: dict[str, Any]) -> dict[str, Any]:
    spec = SCHEDULED_TASKS[task_key]
    if set(parameters) - spec["allowed"]:
        raise HTTPException(status_code=400, detail="Parametri non previsti per il job selezionato")
    missing = spec["required"] - set(parameters)
    if missing:
        raise HTTPException(status_code=400, detail="Parametri mancanti: " + ", ".join(sorted(missing)))
    if task_key in {"refresh_simulation_sources", "refresh_scenario_serving", "refresh_training_serving"}:
        if not parameters.get("league") and not parameters.get("leagues"):
            raise HTTPException(status_code=400, detail="Seleziona Tutte le leghe oppure almeno una lega.")
        if parameters.get("league") and parameters.get("leagues"):
            raise HTTPException(status_code=400, detail="Usa la selezione legacy 'league' oppure 'leagues', non entrambe.")
    if "season" in parameters:
        try:
            season = int(parameters["season"])
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="Stagione non valida")
        if not 2000 <= season <= 2100:
            raise HTTPException(status_code=400, detail="Stagione non valida")
        parameters["season"] = season
    if "league" in parameters:
        parameters["league"] = str(parameters["league"]).strip().upper()
        if not re.fullmatch(r"[A-Za-z0-9_]{2,32}", parameters["league"]):
            raise HTTPException(status_code=400, detail="Codice lega non valido")
    if "leagues" in parameters:
        raw_leagues = parameters["leagues"]
        if not isinstance(raw_leagues, list) or not raw_leagues or len(raw_leagues) > 100:
            raise HTTPException(status_code=400, detail="La selezione delle leghe non è valida.")
        leagues = list(dict.fromkeys(str(value).strip().upper() for value in raw_leagues if str(value).strip()))
        if not leagues:
            raise HTTPException(status_code=400, detail="Seleziona Tutte le leghe oppure almeno una lega.")
        if "ALL" in leagues and leagues != ["ALL"]:
            raise HTTPException(status_code=400, detail="'ALL' non può essere combinato con singole leghe.")
        if any(not re.fullmatch(r"[A-Za-z0-9_]{2,32}", value) and value != "ALL" for value in leagues):
            raise HTTPException(status_code=400, detail="Codice lega non valido.")
        parameters["leagues"] = leagues
    if "competition" in parameters:
        parameters["competition"] = str(parameters["competition"]).strip().upper()
        if not re.fullmatch(r"[A-Za-z0-9_]{1,16}", parameters["competition"]):
            raise HTTPException(status_code=400, detail="Competizione non valida")
    return parameters


def _available_source_contexts(engine) -> list[tuple[str, str]]:
    """Current league/competition catalogue from canonical rows, not a static list."""
    with engine.connect() as connection:
        rows = connection.execute(text("""
            SELECT DISTINCT upper(btrim(league_key)) AS league_key,
                            upper(btrim(competition)) AS competition
              FROM "AI_Source"."PlayerCompetitionStats"
             WHERE league_key IS NOT NULL AND btrim(league_key) <> ''
               AND competition IS NOT NULL AND btrim(competition) <> ''
             ORDER BY 1, 2
        """)).mappings().all()
    return [(str(row["league_key"]), str(row["competition"])) for row in rows]


def _scheduled_league_codes(parameters: dict[str, Any], engine) -> list[str]:
    contexts = _available_source_contexts(engine)
    available = sorted({league for league, _ in contexts})
    raw = parameters.get("leagues")
    if isinstance(raw, list):
        selected = available if "ALL" in [str(value).upper() for value in raw] else [
            str(value).strip().upper() for value in raw
        ]
    elif parameters.get("league"):
        selected = [str(parameters["league"]).strip().upper()]
    else:
        selected = available
    missing = sorted(set(selected) - set(available))
    if missing:
        raise RuntimeError("Leghe non presenti nei dati canonici: " + ", ".join(missing))
    return selected


def _check_scheduler_database_contract(engine) -> None:
    """Check scheduler/canonical access without running DDL as the app role."""
    with engine.connect() as connection:
        connection.execute(text('''
            SELECT league_key, competition
              FROM "AI_Source"."PlayerCompetitionStats"
             LIMIT 0
        '''))
        connection.execute(text('''
            SELECT job_id, name, task_key, parameters, interval_minutes,
                   schedule_mode, daily_time, timezone_name, start_date, end_date,
                   enabled, next_run_at, last_run_at, last_status, last_error,
                   created_by, created_at, updated_at
              FROM "AI_Source"."AIModelScheduledJob"
             LIMIT 0
        '''))
        connection.execute(text('''
            SELECT run_id, job_id, task_key, parameters, status,
                   started_at, finished_at, result, error
              FROM "AI_Source"."AIModelJobRun"
             LIMIT 0
        '''))


def _coerce_schedule_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _coerce_schedule_time(value: Any) -> datetime_time | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime_time):
        return value.replace(tzinfo=None)
    return datetime_time.fromisoformat(str(value))


def _next_scheduled_run(
    now: datetime,
    schedule_mode: str,
    interval_minutes: int,
    daily_time: Any = None,
    start_date: Any = None,
    end_date: Any = None,
    timezone_name: str = "Europe/Rome",
) -> datetime | None:
    """Return the next UTC run time, honoring local clock time and optional inclusive dates."""
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now_utc = now.astimezone(timezone.utc)
    zone = ZoneInfo(timezone_name or "Europe/Rome")
    local_now = now_utc.astimezone(zone)
    starts = _coerce_schedule_date(start_date)
    ends = _coerce_schedule_date(end_date)
    if starts and ends and ends < starts:
        raise ValueError("La data fine deve essere uguale o successiva alla data inizio.")
    if ends and ends < local_now.date():
        return None

    if schedule_mode == "daily":
        clock = _coerce_schedule_time(daily_time)
        if clock is None:
            raise ValueError("Seleziona l'orario giornaliero.")
        run_date = max(local_now.date(), starts or local_now.date())
        local_candidate = datetime.combine(run_date, clock).replace(tzinfo=zone)
        if local_candidate <= local_now:
            run_date += timedelta(days=1)
            local_candidate = datetime.combine(run_date, clock).replace(tzinfo=zone)
    elif schedule_mode == "interval":
        local_candidate = (now_utc + timedelta(minutes=int(interval_minutes))).astimezone(zone)
        if starts and local_candidate.date() < starts:
            local_candidate = datetime.combine(starts, datetime_time.min).replace(tzinfo=zone)
    else:
        raise ValueError("Modalità di pianificazione non valida.")

    if ends and local_candidate.date() > ends:
        return None
    return local_candidate.astimezone(timezone.utc)


def _scheduler_engine():
    with STATE.lock:
        profile = STATE.active_profile
    if not profile:
        raise HTTPException(
            status_code=503,
            detail="Nessun profilo PostgreSQL selezionato. Seleziona e carica un profilo dalla pagina Data Sources.",
        )
    try:
        engine = get_engine(profile_url(profile))
        _check_scheduler_database_contract(engine)
        return engine
    except HTTPException:
        raise
    except Exception as exc:
        detail = (
            "Scheduler PostgreSQL non pronto. Verifica la connessione e i permessi di lettura "
            "su \"AI_Source\".\"PlayerCompetitionStats\" e sulle tabelle dello scheduler. "
            "Applica la migrazione e i grant eseguendo "
            "basketball_ai/data/ai_scenario_serving.sql con il proprietario del database "
            "(normalmente hm_admin). Il ruolo runtime deve poter leggere le due tabelle "
            "scheduler e scrivere solo su \"AI_Source\".\"AIModelScheduledJob\" e "
            "\"AI_Source\".\"AIModelJobRun\". Dettaglio PostgreSQL: "
            f"{_safe_error(exc)}"
        )
        raise HTTPException(status_code=503, detail=detail) from exc


def _execute_scheduled_task(task_key: str, parameters: dict[str, Any], actor: str) -> tuple[str, dict[str, Any]]:
    with DATA_ONBOARDING_LOCK:
        onboarding_active = DATA_ONBOARDING_JOB.get("status") in {"queued", "running"}
    if onboarding_active:
        raise RuntimeError("Aggiornamento completo di lega/stagione in corso; esecuzione pianificata rifiutata per evitare sovrapposizioni.")
    if task_key in {"bb_prediction_training", "bb_rating_calibration", "future_performance_training"}:
        endpoint = {
            "bb_prediction_training": start_bb_rating_prediction,
            "bb_rating_calibration": start_bb_rating_calibration,
            "future_performance_training": start_future_performance_training,
        }[task_key]
        response = endpoint({"username": actor, "role": "admin", "token": "scheduler"})
        return "submitted", {"message": response.get("message", "Job di training inviato"), "job": response.get("job", {})}

    engine = _scheduler_engine()
    if task_key == "refresh_context_seasonal":
        with engine.begin() as connection:
            connection.execute(
                text('CALL "AI_Source"."RefreshContextSeasonal"(:season)'),
                {"season": int(parameters["season"])},
            )
        return "complete", {"message": "Procedura SQL completata", "task_key": task_key, "parameters": parameters}

    leagues = _scheduled_league_codes(parameters, engine)
    if not leagues:
        raise RuntimeError("Nessuna lega disponibile nei dati canonici.")
    season = int(parameters["season"])
    operations: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    if task_key == "refresh_simulation_sources":
        contexts = [(league, None) for league in leagues]
    elif task_key in {"refresh_scenario_serving", "refresh_training_serving"}:
        if parameters.get("competition"):
            requested_competition = str(parameters["competition"]).upper()
            available = set(_available_source_contexts(engine))
            contexts = [
                (league, requested_competition)
                for league in leagues
                if (league, requested_competition) in available
            ]
        else:
            available = _available_source_contexts(engine)
            selected_leagues = set(leagues)
            contexts = [(league, competition) for league, competition in available if league in selected_leagues]
    else:
        raise RuntimeError(f"Operazione schedulata sconosciuta: {task_key}")

    if not contexts:
        raise RuntimeError("Nessuna combinazione lega/competizione disponibile per la pianificazione.")

    for league, competition in contexts:
        try:
            with engine.begin() as connection:
                if task_key == "refresh_simulation_sources":
                    connection.execute(
                        text('CALL "AI_Source"."RefreshSimulationSources"(:league, :season)'),
                        {"league": league, "season": season},
                    )
                elif task_key == "refresh_scenario_serving":
                    connection.execute(
                        text('CALL "AI_Source"."RefreshScenarioServing"(:league, :season, :competition)'),
                        {"league": league, "season": season, "competition": str(competition).upper()},
                    )
                else:
                    connection.execute(
                        text('CALL "AI_Source"."RefreshTrainingServing"(:league, :season, :competition)'),
                        {"league": league, "season": season, "competition": str(competition).upper()},
                    )
            operations.append({"league": league, "competition": competition, "status": "complete"})
        except Exception as exc:
            failures.append({"league": league, "competition": str(competition or ""), "error": _safe_error(exc)})

    result = {
        "message": f"Elaborate {len(operations)} combinazioni; errori: {len(failures)}.",
        "task_key": task_key,
        "season": season,
        "leagues": leagues,
        "competitions": sorted({competition for _, competition in contexts if competition}),
        "contexts_total": len(contexts),
        "contexts_completed": len(operations),
        "contexts_failed": len(failures),
        "operations": operations[-250:],
        "failures": failures[-100:],
    }
    if failures:
        # AIModelJobRun constrains status to running/complete/submitted/failed.
        # Keep the detailed partial counts in result JSON without writing an
        # unsupported status that would break the scheduler transaction.
        result["completion_state"] = "partial" if operations else "failed"
        return "failed", result
    result["completion_state"] = "complete"
    return "complete", result


def _run_due_scheduled_job() -> bool:
    try:
        engine = _scheduler_engine()
        with engine.begin() as connection:
            connection.execute(text('''
                UPDATE "AI_Source"."AIModelScheduledJob"
                   SET enabled = false, last_status = 'expired',
                       last_error = 'Data fine della pianificazione trascorsa', updated_at = now()
                 WHERE enabled AND end_date IS NOT NULL
                   AND (now() AT TIME ZONE COALESCE(timezone_name, 'Europe/Rome'))::date > end_date
            '''))
            row = connection.execute(text('''
                SELECT job_id, name, task_key, parameters, interval_minutes, created_by,
                       schedule_mode, daily_time, timezone_name, start_date, end_date
                  FROM "AI_Source"."AIModelScheduledJob"
                 WHERE enabled AND next_run_at <= now()
                   AND (start_date IS NULL OR (now() AT TIME ZONE COALESCE(timezone_name, 'Europe/Rome'))::date >= start_date)
                   AND (end_date IS NULL OR (now() AT TIME ZONE COALESCE(timezone_name, 'Europe/Rome'))::date <= end_date)
                 ORDER BY next_run_at, job_id
                 FOR UPDATE SKIP LOCKED LIMIT 1
            ''')).mappings().first()
            if not row:
                return False
            params = row["parameters"] if isinstance(row["parameters"], dict) else json.loads(row["parameters"] or "{}")
            run_id = connection.execute(text('''
                INSERT INTO "AI_Source"."AIModelJobRun"(job_id, task_key, parameters, status)
                VALUES (:job_id, :task_key, CAST(:parameters AS jsonb), 'running')
                RETURNING run_id
            '''), {"job_id": row["job_id"], "task_key": row["task_key"], "parameters": json.dumps(params)}).scalar_one()
            next_run_at = _next_scheduled_run(
                datetime.now(timezone.utc),
                str(row.get("schedule_mode") or "interval"),
                int(row["interval_minutes"]),
                row.get("daily_time"),
                row.get("start_date"),
                row.get("end_date"),
                str(row.get("timezone_name") or "Europe/Rome"),
            )
            connection.execute(text('''
                UPDATE "AI_Source"."AIModelScheduledJob"
                   SET next_run_at = COALESCE(:next_run_at, next_run_at),
                       enabled = CASE WHEN :has_next_run THEN enabled ELSE false END,
                       last_run_at = now(), last_status = 'running', last_error = NULL, updated_at = now()
                 WHERE job_id = :job_id
            '''), {
                "job_id": row["job_id"],
                "next_run_at": next_run_at,
                "has_next_run": next_run_at is not None,
            })
        try:
            status, result = _execute_scheduled_task(str(row["task_key"]), params, str(row["created_by"] or "scheduler"))
            error = None
        except Exception as exc:
            status, result, error = "failed", {}, _safe_error(exc)
        with engine.begin() as connection:
            connection.execute(text('''
                UPDATE "AI_Source"."AIModelJobRun"
                   SET status=:status, finished_at=now(), result=CAST(:result AS jsonb), error=:error
                 WHERE run_id=:run_id
            '''), {"status": status, "result": json.dumps(result, default=str), "error": error, "run_id": run_id})
            connection.execute(text('''
                UPDATE "AI_Source"."AIModelScheduledJob"
                   SET last_status=:status, last_error=:error, updated_at=now()
                 WHERE job_id=:job_id
            '''), {"status": status, "error": error, "job_id": row["job_id"]})
        return True
    except Exception:
        # Missing migration, unavailable DB, or transient connection failure:
        # retry on the next poll without breaking admin API startup.
        return False


def _scheduler_loop() -> None:
    while True:
        try:
            _run_due_scheduled_job()
        except Exception:
            pass
        time.sleep(15)


@app.on_event("startup")
def _start_scheduler_worker() -> None:
    if not getattr(STATE, "_scheduler_thread_started", False):
        STATE._scheduler_thread_started = True
        threading.Thread(target=_scheduler_loop, name="ai-model-scheduler", daemon=True).start()


@app.get("/admin-api/scheduler/options")
def scheduler_options(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    del user
    engine = _scheduler_engine()
    contexts = _available_source_contexts(engine)
    by_league: dict[str, list[str]] = {}
    for league, competition in contexts:
        by_league.setdefault(league, []).append(competition)
    return {
        "leagues": sorted(by_league),
        "competitions": {league: sorted(set(values)) for league, values in by_league.items()},
    }


@app.get("/admin-api/scheduler/jobs")
def list_scheduled_jobs(user: dict[str, str] = Depends(_operator)) -> dict[str, Any]:
    del user
    engine = _scheduler_engine()
    with engine.connect() as connection:
        jobs = connection.execute(text('SELECT * FROM "AI_Source"."AIModelScheduledJob" ORDER BY job_id')).mappings().all()
        runs = connection.execute(text('SELECT * FROM "AI_Source"."AIModelJobRun" ORDER BY started_at DESC LIMIT 100')).mappings().all()

    def serialise(row):
        return {key: (value.isoformat() if hasattr(value, "isoformat") else value) for key, value in dict(row).items()}
    return {"jobs": [serialise(row) for row in jobs], "runs": [serialise(row) for row in runs], "tasks": sorted(SCHEDULED_TASKS)}


@app.post("/admin-api/scheduler/jobs")
def create_scheduled_job(payload: ScheduleJobPayload, user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    parameters = _validate_schedule_parameters(payload.task_key, payload.parameters)
    if payload.start_date and payload.end_date and payload.end_date < payload.start_date:
        raise HTTPException(status_code=400, detail="La data fine deve essere uguale o successiva alla data inizio.")
    if payload.schedule_mode == "daily" and payload.daily_time is None:
        raise HTTPException(status_code=400, detail="Seleziona l'orario giornaliero.")
    schedule_timezone = "Europe/Rome"
    interval_minutes = 1440 if payload.schedule_mode == "daily" else payload.interval_minutes
    try:
        next_run_at = _next_scheduled_run(
            datetime.now(timezone.utc), payload.schedule_mode, interval_minutes,
            payload.daily_time, payload.start_date, payload.end_date, schedule_timezone,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if next_run_at is None:
        raise HTTPException(status_code=400, detail="Non ci sono esecuzioni possibili nell'intervallo di date selezionato.")
    engine = _scheduler_engine()
    with engine.begin() as connection:
        row = connection.execute(text('''
            INSERT INTO "AI_Source"."AIModelScheduledJob"
                (name, task_key, parameters, interval_minutes, schedule_mode, daily_time,
                 timezone_name, start_date, end_date, enabled, next_run_at, created_by)
            VALUES (:name, :task_key, CAST(:parameters AS jsonb), :interval_minutes, :schedule_mode,
                    :daily_time, :timezone_name, :start_date, :end_date, :enabled, :next_run_at, :created_by)
            RETURNING job_id, name, task_key, parameters, interval_minutes, schedule_mode, daily_time,
                      timezone_name, start_date, end_date, enabled, next_run_at
        '''), {
            "name": payload.name, "task_key": payload.task_key, "parameters": json.dumps(parameters),
            "interval_minutes": interval_minutes, "schedule_mode": payload.schedule_mode,
            "daily_time": payload.daily_time if payload.schedule_mode == "daily" else None,
            "timezone_name": schedule_timezone, "start_date": payload.start_date, "end_date": payload.end_date,
            "enabled": payload.enabled, "next_run_at": next_run_at, "created_by": user["username"],
        }).mappings().one()
    _audit(user["username"], "schedule_created", str(row["job_id"]), json.dumps(dict(row), default=str))
    return {"ok": True, "job": {key: (value.isoformat() if hasattr(value, "isoformat") else value) for key, value in dict(row).items()}}


@app.post("/admin-api/scheduler/jobs/{job_id}/toggle")
def toggle_scheduled_job(job_id: int, user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    engine = _scheduler_engine()
    with engine.begin() as connection:
        current = connection.execute(text('''
            SELECT * FROM "AI_Source"."AIModelScheduledJob"
             WHERE job_id = :job_id
             FOR UPDATE
        '''), {"job_id": job_id}).mappings().first()
        if not current:
            raise HTTPException(status_code=404, detail="Pianificazione non trovata")
        enable = not bool(current["enabled"])
        if enable:
            try:
                next_run_at = _next_scheduled_run(
                    datetime.now(timezone.utc), str(current.get("schedule_mode") or "interval"),
                    int(current["interval_minutes"]), current.get("daily_time"),
                    current.get("start_date"), current.get("end_date"),
                    str(current.get("timezone_name") or "Europe/Rome"),
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if next_run_at is None:
                raise HTTPException(status_code=400, detail="La pianificazione è scaduta o non ha altre esecuzioni possibili.")
            row = connection.execute(text('''
                UPDATE "AI_Source"."AIModelScheduledJob"
                   SET enabled = true, next_run_at = :next_run_at, last_error = NULL, updated_at = now()
                 WHERE job_id = :job_id
                 RETURNING job_id, enabled
            '''), {"job_id": job_id, "next_run_at": next_run_at}).mappings().one()
        else:
            row = connection.execute(text('''
                UPDATE "AI_Source"."AIModelScheduledJob"
                   SET enabled = false, updated_at = now()
                 WHERE job_id = :job_id
                 RETURNING job_id, enabled
            '''), {"job_id": job_id}).mappings().one()
    _audit(user["username"], "schedule_toggled", str(job_id), str(row["enabled"]))
    return {"ok": True, "job_id": job_id, "enabled": row["enabled"]}


@app.delete("/admin-api/scheduler/jobs/{job_id}")
def delete_scheduled_job(job_id: int, user: dict[str, str] = Depends(_csrf)) -> dict[str, Any]:
    engine = _scheduler_engine()
    with engine.begin() as connection:
        result = connection.execute(text('DELETE FROM "AI_Source"."AIModelScheduledJob" WHERE job_id=:job_id'), {"job_id": job_id})
    if not result.rowcount:
        raise HTTPException(status_code=404, detail="Pianificazione non trovata")
    _audit(user["username"], "schedule_deleted", str(job_id), "")
    return {"ok": True, "job_id": job_id}
