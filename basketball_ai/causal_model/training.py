"""Training/temporal validation for the versioned causal-attribution protocol.

The released artifact versions an estimator specification; nuisance models are
fitted within each comparable league/competition cohort at inference time.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from basketball_ai.bb_rating.engine import BBRatingEngine
from basketball_ai.utils.competitions import normalize_competition
from basketball_ai.utils.seasons import season_year
from basketball_ai.scenarios.chat_scenario_engine import ChatScenarioEngine
from basketball_ai.scenarios.causal_attribution import (
    classify_exit_transitions,
    estimate_team_switch_att,
    estimate_teammate_exposure_att,
    estimate_roster_dose_response,
    estimate_teammate_exit_att,
    roster_change_thresholds,
    summarise_dose_response,
)
from .protocol import FEATURE_VERSION, MODEL_ARTIFACT_NAME, MODEL_VERSION, default_model_spec


def _frame_fingerprint(frame: Any, columns: tuple[str, ...]) -> dict[str, Any]:
    """Order-independent SHA-256 of the selected columns of a frame."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return {"rows": 0, "sha256": None, "columns": []}
    used = [column for column in columns if column in frame.columns]
    if not used:
        return {"rows": int(len(frame)), "sha256": None, "columns": []}
    subset = frame[used].copy()
    for column in used:
        subset[column] = subset[column].astype(str)
    subset = subset.sort_values(used, kind="mergesort").reset_index(drop=True)
    row_hashes = pd.util.hash_pandas_object(subset, index=False).to_numpy().tobytes()
    return {
        "rows": int(len(frame)),
        "sha256": hashlib.sha256(row_hashes).hexdigest(),
        "columns": used,
    }


def input_data_provenance(data: dict[str, Any]) -> dict[str, Any]:
    """Fingerprint the canonical inputs a causal candidate was validated on.

    Lets an operator verify that a promoted release was validated on the same
    data as a later refresh, or detect that the data changed underneath it.
    """
    manifest = data.get("training_snapshot_manifest") or {}
    return {
        "training_snapshot_id": manifest.get("snapshot_id"),
        "training_snapshot_sha256": manifest.get("sha256"),
        "player_stats": _frame_fingerprint(
            data.get("player_stats"),
            ("global_id", "player_id", "league_id", "season", "competition", "team_id", "games_played", "minutes_per_game", "rating"),
        ),
        "team_season_stats": _frame_fingerprint(
            data.get("team_season_stats"),
            ("global_id", "team_id", "league_id", "season", "competition"),
        ),
        "players": _frame_fingerprint(data.get("players"), ("id", "global_id")),
    }


#: BB-Rating components that embed team context (RAPTOR/VORP are plus-minus
#: based, NET_RTG_DIFF is on/off). Dropping them gives a box-score-leaning
#: outcome used only as a robustness diagnostic.
TEAM_CONTEXT_OUTCOME_METRICS = ("RAPTOR", "RAPTOR_DEF", "VORP", "NET_RTG_DIFF")


def _check(cancel_check: Callable[[], None] | None) -> None:
    if cancel_check:
        cancel_check()


def _sensitivity_status(
    nominal: dict[str, Any] | None,
    variants: list[dict[str, Any]],
    c_values: list[float],
    spread_limit: float,
) -> tuple[str, float | None]:
    """Separate an unavailable sensitivity check from a measured instability."""
    if not nominal or not nominal.get("available"):
        return "not_evaluable", None
    effects = [
        float(item["effect_bb_rating_points"])
        for item in variants
        if item.get("available") and item.get("effect_bb_rating_points") is not None
    ]
    if len(effects) != len(c_values):
        return "not_evaluable", None
    spread = max(effects) - min(effects)
    return ("passed" if spread <= spread_limit else "failed"), round(spread, 4)


def _diagnostic_reason_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        reason = str(row.get("nominal_reason") or "").strip()
        if reason:
            counts[reason] = counts.get(reason, 0) + 1
    return dict(sorted(counts.items()))


# HOME/AWAY are descriptive splits of Regular Season performance and TOT is the
# aggregate over competitions: they contain the same players, teams and
# transitions as RS. Counting them as independent validation cohorts would
# inflate the evidence required by the promotion gates.
DESCRIPTIVE_SPLIT_COMPETITIONS = frozenset({"HOME", "AWAY", "TOT"})


def _panel_support_diagnostics(panel: pd.DataFrame) -> dict[str, Any]:
    """Raw support of a cohort panel, so unsupported cohorts are explainable."""
    if not isinstance(panel, pd.DataFrame) or panel.empty:
        return {"rows": 0, "treated": 0, "control": 0}
    treatment = pd.to_numeric(panel.get("treatment"), errors="coerce") if "treatment" in panel else None
    diagnostics: dict[str, Any] = {
        "rows": int(len(panel)),
        "treated": int(treatment.eq(1).sum()) if treatment is not None else None,
        "control": int(treatment.eq(0).sum()) if treatment is not None else None,
        "unique_players": int(panel["global_id"].nunique()) if "global_id" in panel else None,
    }
    for column, label in (("team_pre_id", "team_pre_clusters"), ("team_post_id", "team_post_clusters")):
        if column in panel:
            diagnostics[label] = int(panel[column].dropna().nunique())
    return diagnostics


def _builder_diagnostic_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum numeric builder diagnostics and count early-exit stages across cohorts."""
    totals: dict[str, Any] = {}
    stages: dict[str, int] = {}
    for row in rows:
        diagnostics = row.get("builder_diagnostics") or {}
        for key, value in diagnostics.items():
            if key == "early_exit_stage":
                stages[str(value)] = stages.get(str(value), 0) + 1
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[key] = totals.get(key, 0) + value
    if stages:
        totals["early_exit_stages"] = dict(sorted(stages.items()))
    return totals


def _overall_sensitivity_status(rows: list[dict[str, Any]]) -> str:
    """Aggregate only true sensitivity evaluations; supported but unevaluable cohorts block."""
    nominal_rows = [row for row in rows if row.get("nominal_available")]
    if not nominal_rows:
        return "not_evaluable"
    statuses = [row.get("sensitivity_status", "not_evaluable") for row in nominal_rows]
    if "failed" in statuses:
        return "failed"
    if any(status != "passed" for status in statuses):
        return "not_evaluable"
    return "passed"


def _prepare_team_context_decline_panel(panel: pd.DataFrame) -> pd.DataFrame:
    """Build the pre-registered same-team decline ATT panel from canonical history."""
    required = {
        "global_id", "team_changed", "team_context_change_before_outcome",
        "context_baseline_bb_rating", "context_outcome", "context_minutes_pre",
        "context_usage_pre", "context_age_pre", "context_team_strength_pre",
        "context_role_pre", "context_team_pre_id", "context_team_post_id",
        "context_pretrend_placebo_delta_bb_rating", "transition_season",
    }
    if not isinstance(panel, pd.DataFrame) or panel.empty or not required.issubset(panel.columns):
        return pd.DataFrame()
    frame = panel.copy()
    delta = pd.to_numeric(frame["team_context_change_before_outcome"], errors="coerce")
    stays_with_team = frame["team_changed"].map(
        lambda value: value is False
        or str(value).strip().casefold() in {"false", "0", "no"}
    )
    stays_with_team = stays_with_team & frame["context_team_pre_id"].notna() & frame["context_team_post_id"].notna()
    same_context_team = (
        frame["context_team_pre_id"].astype(str).str.strip().str.casefold()
        == frame["context_team_post_id"].astype(str).str.strip().str.casefold()
    )
    eligible = (
        stays_with_team & same_context_team & delta.notna()
        & ((delta <= -0.10) | (delta >= -0.05))
    )
    frame = frame.loc[eligible].copy()
    if frame.empty:
        return frame
    delta = pd.to_numeric(frame["team_context_change_before_outcome"], errors="coerce")
    frame["treatment"] = delta.le(-0.10).astype(int)
    frame["baseline_bb_rating"] = pd.to_numeric(
        frame["context_baseline_bb_rating"], errors="coerce"
    )
    frame["outcome"] = pd.to_numeric(frame["context_outcome"], errors="coerce")
    frame["minutes_pre"] = pd.to_numeric(frame["context_minutes_pre"], errors="coerce")
    frame["usage_pre"] = pd.to_numeric(frame["context_usage_pre"], errors="coerce")
    frame["age_pre"] = pd.to_numeric(frame["context_age_pre"], errors="coerce")
    frame["team_strength_pre"] = pd.to_numeric(
        frame["context_team_strength_pre"], errors="coerce"
    )
    frame["role_pre"] = frame["context_role_pre"].fillna("unknown").astype(str)
    frame["team_pre_id"] = frame["context_team_pre_id"]
    frame["team_post_id"] = frame["context_team_post_id"]
    frame["pretrend_placebo_delta_bb_rating"] = pd.to_numeric(
        frame["context_pretrend_placebo_delta_bb_rating"], errors="coerce"
    )
    frame = frame.drop_duplicates(["global_id", "transition_season"], keep="last")
    return frame


def _validate_team_context_decline(
    engine: ChatScenarioEngine,
    contexts: list[dict[str, Any]],
    years_by_context: dict[tuple[Any, str], list[int]],
    model_spec: dict[str, Any],
    c_values: list[float],
    spread_limit: float,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Walk-forward validation for same-team relative-context declines."""
    transitions_by_year: dict[int, dict[str, Any]] = {}
    context_results: list[dict[str, Any]] = []
    observed_transition_seasons: set[int] = set()
    nested = model_spec["team_context_decline"]
    context_model_spec = {**model_spec, **nested}

    for context in contexts:
        _check(cancel_check)
        league_id = context["league_id"]
        competition = normalize_competition(context["competition"])
        for cutoff in years_by_context.get((league_id, competition), []):
            _check(cancel_check)
            source_panel = engine._build_team_switch_causal_panel(
                league_id, competition, cutoff, expanded_support=True
            )
            if not isinstance(source_panel, pd.DataFrame) or source_panel.empty:
                continue
            source_panel = source_panel[
                pd.to_numeric(source_panel["transition_season"], errors="coerce")
                <= int(cutoff)
            ].copy()
            cohort = _prepare_team_context_decline_panel(source_panel)
            if cohort.empty:
                continue
            observed_transition_seasons.update(
                int(value) for value in pd.to_numeric(
                    cohort["transition_season"], errors="coerce"
                ).dropna().tolist()
            )
            treated = int(cohort["treatment"].eq(1).sum())
            control = int(cohort["treatment"].eq(0).sum())
            if (
                len(cohort) < int(model_spec["gates"]["minimum_total_rows"])
                or min(treated, control) < int(model_spec["gates"]["minimum_per_arm"])
            ):
                continue
            variants: list[dict[str, Any]] = []
            nominal = None
            for c_value in c_values:
                _check(cancel_check)
                result = estimate_team_switch_att(
                    cohort,
                    require_pretrend_validation=True,
                    propensity_c=float(c_value),
                    treatment_label="team_context_decline",
                    model_spec=context_model_spec,
                )
                variants.append({
                    "propensity_c": float(c_value),
                    "available": bool(result.get("available")),
                    "effect_bb_rating_points": result.get("effect_bb_rating_points"),
                    "reason": result.get("reason"),
                    "rows": (result.get("diagnostics") or {}).get("rows", len(cohort)),
                    "treated": (result.get("diagnostics") or {}).get("treated", treated),
                    "control": (result.get("diagnostics") or {}).get("control", control),
                    "diagnostics": result.get("diagnostics") or {},
                })
                if float(c_value) == float(model_spec["hyperparameters"]["propensity_c"]):
                    nominal = result
            if nominal is None:
                continue
            sensitivity_status, sensitivity_spread = _sensitivity_status(
                nominal, variants, c_values, spread_limit
            )
            row = {
                "league_id": int(league_id),
                "league_key": str(context.get("league_key") or league_id),
                "competition": competition,
                "validation_cutoff_season": int(cutoff),
                "observed_transition_seasons": sorted({
                    int(value) for value in pd.to_numeric(
                        cohort["transition_season"], errors="coerce"
                    ).dropna().tolist()
                }),
                "panel_rows": int(len(cohort)),
                "raw_treated": treated,
                "raw_control": control,
                "builder_diagnostics": _panel_support_diagnostics(cohort),
                "nominal_available": bool(nominal.get("available")),
                "nominal_effect_bb_rating_points": nominal.get("effect_bb_rating_points"),
                "nominal_ci_95": nominal.get("confidence_interval_95"),
                "nominal_reason": nominal.get("reason"),
                "sensitivity_passed": sensitivity_status == "passed",
                "sensitivity_status": sensitivity_status,
                "sensitivity_effect_spread_bb_rating_points": sensitivity_spread,
                "variants": variants,
            }
            context_results.append(row)
            fold = transitions_by_year.setdefault(int(cutoff), {
                "transition_season": int(cutoff),
                "contexts_evaluated": 0,
                "contexts_with_supported_estimate": 0,
                "contexts_passing_sensitivity": 0,
            })
            fold["contexts_evaluated"] += 1
            if nominal.get("available"):
                fold["contexts_with_supported_estimate"] += 1
            if sensitivity_status == "passed":
                fold["contexts_passing_sensitivity"] += 1

    temporal_folds = len(transitions_by_year)
    distinct_seasons = len(observed_transition_seasons)
    passed_folds = sum(
        1 for fold in transitions_by_year.values()
        if fold["contexts_passing_sensitivity"] > 0
    )
    validated_cohorts = len({
        (row["league_id"], row["competition"], row["validation_cutoff_season"])
        for row in context_results
        if row["nominal_available"] and row["sensitivity_passed"]
    })
    sensitivity_status = _overall_sensitivity_status(context_results)
    return {
        "method": "walk_forward_same_team_context_decline_temporal_validation",
        "temporal_folds": int(temporal_folds),
        "validation_cutoffs": int(temporal_folds),
        "distinct_transition_seasons": int(distinct_seasons),
        "observed_transition_seasons": sorted(observed_transition_seasons),
        "passed_folds": int(passed_folds),
        "validated_context_decline_cohorts": int(validated_cohorts),
        "propensity_specification_sensitivity_passed": sensitivity_status == "passed",
        "propensity_specification_sensitivity_status": sensitivity_status,
        "maximum_allowed_effect_spread_bb_rating_points": float(spread_limit),
        "sensitivity_c_values": list(c_values),
        "transition_seasons": list(transitions_by_year.values()),
        "context_results": context_results,
    }


def _validate_teammate_exit_exposure(
    engine: ChatScenarioEngine,
    contexts: list[dict[str, Any]],
    years_by_context: dict[tuple[Any, str], list[int]],
    model_spec: dict[str, Any],
    c_values: list[float],
    spread_limit: float,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Walk-forward validation of isolated exits using the dedicated exit panel."""
    transitions_by_year: dict[int, dict[str, Any]] = {}
    context_results: list[dict[str, Any]] = []
    observed_transition_seasons: set[int] = set()

    def add_diagnostic_row(
        context: dict[str, Any],
        cutoff: int,
        reason: str,
        *,
        panel_rows: int = 0,
        raw_treated: int = 0,
        raw_control: int = 0,
        builder_diagnostics: dict[str, Any] | None = None,
    ) -> None:
        context_results.append({
            "league_id": int(context["league_id"]),
            "league_key": str(context.get("league_key") or context["league_id"]),
            "competition": normalize_competition(context["competition"]),
            "validation_cutoff_season": int(cutoff),
            "panel_rows": int(panel_rows),
            "raw_treated": int(raw_treated),
            "raw_control": int(raw_control),
            "nominal_available": False,
            "nominal_effect_bb_rating_points": None,
            "nominal_ci_95": None,
            "nominal_reason": reason,
            "sensitivity_passed": False,
            "sensitivity_status": "not_evaluable",
            "sensitivity_effect_spread_bb_rating_points": None,
            "variants": [],
            "builder_diagnostics": builder_diagnostics or {},
        })

    dose_response_by_context: dict[tuple[int, str], dict[str, Any]] = {}
    for context in contexts:
        _check(cancel_check)
        league_id = context["league_id"]
        competition = normalize_competition(context["competition"])
        for cutoff in years_by_context.get((league_id, competition), []):
            _check(cancel_check)
            builder = getattr(engine, "_build_teammate_exit_causal_panel", None)
            if not callable(builder):
                add_diagnostic_row(context, cutoff, "dedicated_teammate_exit_panel_builder_unavailable")
                continue
            panel = builder(league_id, competition, cutoff, expanded_support=True)
            builder_diagnostics = (
                dict(getattr(panel, "attrs", {}).get("diagnostics", {}))
                if isinstance(panel, pd.DataFrame) else {}
            )
            if not isinstance(panel, pd.DataFrame) or panel.empty:
                add_diagnostic_row(
                    context, cutoff, "no_clean_teammate_exit_or_stable_roster_transitions",
                    builder_diagnostics=builder_diagnostics,
                )
                continue

            required = {
                "global_id", "transition_season", "roster_departed_teammates",
                "roster_new_teammates", "focal_team_changed", "baseline_bb_rating",
                "outcome", "roster_quality_pre", "roster_complementarity_pre",
            }
            missing = sorted(required - set(panel.columns))
            if missing:
                add_diagnostic_row(
                    context, cutoff,
                    "teammate_exit_panel_missing_columns:" + ",".join(missing),
                    panel_rows=len(panel),
                    builder_diagnostics=builder_diagnostics,
                )
                continue

            panel = panel[
                pd.to_numeric(panel["transition_season"], errors="coerce") <= int(cutoff)
            ].copy()
            if panel.empty:
                add_diagnostic_row(
                    context, cutoff, "no_teammate_exit_rows_before_validation_cutoff",
                    builder_diagnostics=builder_diagnostics,
                )
                continue

            if "exit_dose" in panel.columns and "arrival_dose" in panel.columns:
                dose_panel = panel[panel["focal_team_changed"].map(
                    lambda value: value is False
                    or str(value).strip().casefold() in {"false", "0", "no"}
                )]
                dose_key = (int(league_id), competition)
                dose_response_by_context[dose_key] = {
                    "league_id": int(league_id),
                    "league_key": str(context.get("league_key") or league_id),
                    "competition": competition,
                    "validation_cutoff_season": int(cutoff),
                    "exit_dose": estimate_roster_dose_response(
                        dose_panel, dose="exit_dose", other_dose="arrival_dose"),
                    "arrival_dose": estimate_roster_dose_response(
                        dose_panel, dose="arrival_dose", other_dose="exit_dose"),
                }

            departures = pd.to_numeric(panel["roster_departed_teammates"], errors="coerce")
            arrivals = pd.to_numeric(panel["roster_new_teammates"], errors="coerce")
            stable_team = panel["focal_team_changed"].map(
                lambda value: value is False
                or str(value).strip().casefold() in {"false", "0", "no"}
            )
            eligible, exit_treatment, _mixed = classify_exit_transitions(
                departures, arrivals, stable_team,
                roster_change_thresholds(model_spec, "teammate_exit_exposure"),
            )
            builder_diagnostics = {
                **builder_diagnostics,
                "panel_rows_after_cutoff": int(len(panel)),
                "stable_team_rows": int(stable_team.sum()),
                "eligible_exit_or_low_churn_rows": int(eligible.sum()),
            }
            cohort = panel.loc[eligible].copy()
            if cohort.empty:
                add_diagnostic_row(
                    context, cutoff, "no_clean_teammate_exit_or_stable_roster_transitions",
                    panel_rows=len(panel),
                    builder_diagnostics=builder_diagnostics,
                )
                continue

            cohort = cohort.drop_duplicates(["global_id", "transition_season"], keep="last")
            observed_transition_seasons.update(
                int(value) for value in pd.to_numeric(
                    cohort["transition_season"], errors="coerce"
                ).dropna().tolist()
            )
            cohort["treatment"] = exit_treatment.loc[cohort.index].astype(int)
            raw_treated = int(cohort["treatment"].eq(1).sum())
            raw_control = int(cohort["treatment"].eq(0).sum())
            fold = transitions_by_year.setdefault(int(cutoff), {
                "transition_season": int(cutoff),
                "contexts_evaluated": 0,
                "contexts_with_supported_estimate": 0,
                "contexts_passing_sensitivity": 0,
                "contexts_meeting_raw_support": 0,
            })
            fold["contexts_evaluated"] += 1

            if (
                len(cohort) < int(model_spec["gates"]["minimum_total_rows"])
                or min(raw_treated, raw_control) < int(model_spec["gates"]["minimum_per_arm"])
            ):
                add_diagnostic_row(
                    context, cutoff, "insufficient_raw_treatment_arm_support",
                    panel_rows=len(cohort),
                    raw_treated=raw_treated,
                    raw_control=raw_control,
                    builder_diagnostics=builder_diagnostics,
                )
                continue
            fold["contexts_meeting_raw_support"] += 1

            variants: list[dict[str, Any]] = []
            nominal = None
            for c_value in c_values:
                _check(cancel_check)
                result = estimate_teammate_exit_att(
                    cohort,
                    propensity_c=float(c_value),
                    model_spec=model_spec,
                )
                variants.append({
                    "propensity_c": float(c_value),
                    "available": bool(result.get("available")),
                    "effect_bb_rating_points": result.get("effect_bb_rating_points"),
                    "reason": result.get("reason"),
                    "rows": (result.get("diagnostics") or {}).get("rows", len(cohort)),
                    "treated": (result.get("diagnostics") or {}).get("treated", raw_treated),
                    "control": (result.get("diagnostics") or {}).get("control", raw_control),
                    "diagnostics": result.get("diagnostics") or {},
                })
                if float(c_value) == float(model_spec["hyperparameters"]["propensity_c"]):
                    nominal = result
            if nominal is None:
                add_diagnostic_row(
                    context, cutoff, "nominal_propensity_specification_not_run",
                    panel_rows=len(cohort),
                    raw_treated=raw_treated,
                    raw_control=raw_control,
                    builder_diagnostics=builder_diagnostics,
                )
                continue

            sensitivity_status, sensitivity_spread = _sensitivity_status(
                nominal, variants, c_values, spread_limit
            )
            row = {
                "league_id": int(league_id),
                "league_key": str(context.get("league_key") or league_id),
                "competition": competition,
                "validation_cutoff_season": int(cutoff),
                "observed_transition_seasons": sorted({
                    int(value) for value in pd.to_numeric(
                        cohort["transition_season"], errors="coerce"
                    ).dropna().tolist()
                }),
                "exposure_unit": "unique_focal_player_transition_exit_only",
                "panel_rows": int(len(cohort)),
                "raw_treated": raw_treated,
                "raw_control": raw_control,
                "nominal_available": bool(nominal.get("available")),
                "nominal_effect_bb_rating_points": nominal.get("effect_bb_rating_points"),
                "nominal_ci_95": nominal.get("confidence_interval_95"),
                "nominal_reason": nominal.get("reason"),
                "sensitivity_passed": sensitivity_status == "passed",
                "sensitivity_status": sensitivity_status,
                "sensitivity_effect_spread_bb_rating_points": sensitivity_spread,
                "builder_diagnostics": builder_diagnostics,
                "variants": variants,
            }
            context_results.append(row)
            if nominal.get("available"):
                fold["contexts_with_supported_estimate"] += 1
            if sensitivity_status == "passed":
                fold["contexts_passing_sensitivity"] += 1

    temporal_folds = len(transitions_by_year)
    distinct_seasons = len(observed_transition_seasons)
    passed_folds = sum(
        1 for fold in transitions_by_year.values()
        if fold["contexts_passing_sensitivity"] > 0
    )
    validated_cohorts = len({
        (row["league_id"], row["competition"], row["validation_cutoff_season"])
        for row in context_results
        if row["nominal_available"] and row["sensitivity_passed"]
    })
    sensitivity_status = _overall_sensitivity_status(context_results)
    reason_counts: dict[str, int] = {}
    for row in context_results:
        reason = str(row.get("nominal_reason") or "").strip()
        if reason:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    return {
        "method": "walk_forward_dedicated_pooled_teammate_exit_temporal_validation",
        "temporal_folds": int(temporal_folds),
        "validation_cutoffs": int(temporal_folds),
        "distinct_transition_seasons": int(distinct_seasons),
        "observed_transition_seasons": sorted(observed_transition_seasons),
        "passed_folds": int(passed_folds),
        "validated_context_exit_cohorts": int(validated_cohorts),
        "propensity_specification_sensitivity_passed": sensitivity_status == "passed",
        "propensity_specification_sensitivity_status": sensitivity_status,
        "maximum_allowed_effect_spread_bb_rating_points": float(spread_limit),
        "sensitivity_c_values": list(c_values),
        "transition_seasons": list(transitions_by_year.values()),
        "context_results": context_results,
        "diagnostic_reason_counts": dict(sorted(reason_counts.items())),
        "builder_diagnostic_totals": _builder_diagnostic_totals(context_results),
        "dose_response": _dose_response_report(dose_response_by_context, context_results),
    }


def _dose_response_report(
    by_context: dict[tuple[int, str], dict[str, Any]], context_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Informational continuous-exposure report; never feeds the promotion gates."""
    contexts = sorted(by_context.values(), key=lambda r: (str(r["league_key"]), r["competition"]))
    binary = {
        (int(r["league_id"]), r["competition"]): r.get("nominal_effect_bb_rating_points")
        for r in context_results
        if r.get("nominal_available")
    }
    for row in contexts:
        exit_est = row["exit_dose"]
        reference = binary.get((row["league_id"], row["competition"]))
        if exit_est.get("available") and reference is not None:
            # Departures lower the outcome when the dose effect and ATT share a sign.
            row["sign_matches_binary_exit_att"] = bool(
                float(exit_est["effect_per_0_10_dose_bb_rating_points"]) * float(reference) >= 0
            )
    return {
        "role": "informational_not_a_gate",
        "dose_definition": (
            "sum over rotation players who left (exit) or joined (arrival) of "
            "minutes share of the rotation x BB-Rating(t-1)/100"
        ),
        "outcome": "BB-Rating(t+1) minus BB-Rating(t-1) of the stable-team focal player",
        "contexts": contexts,
        "summary_exit": summarise_dose_response([c["exit_dose"] for c in contexts]),
        "summary_arrival": summarise_dose_response([c["arrival_dose"] for c in contexts]),
    }


def train_causal_attribution_candidate(
    data: dict[str, Any],
    model_root: str | Path,
    *,
    progress: Callable[[int, str], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Validate a fixed causal protocol across historical, context-specific cohorts."""
    stats = data.get("player_stats")
    if not isinstance(stats, pd.DataFrame) or stats.empty:
        raise RuntimeError("No canonical player_stats data are available")
    if not {"league_id", "competition", "season"}.issubset(stats.columns):
        raise RuntimeError("Canonical player_stats lacks league, competition or season")

    years = sorted({
        int(season_year(value))
        for value in stats["season"].dropna()
        if int(season_year(value)) < int(pd.Timestamp.utcnow().year)
    })
    if len(years) < 7:
        raise RuntimeError("At least seven historical seasons are required to validate the causal protocol")
    context_columns = ["league_id", "competition"]
    if "league_key" in stats.columns:
        context_columns.append("league_key")
    contexts = (
        stats[context_columns]
        .dropna(subset=["league_id", "competition"])
        .drop_duplicates(["league_id", "competition"], keep="last")
        .sort_values(["league_id", "competition"])
        .to_dict("records")
    )
    excluded_descriptive_splits = sorted({
        f"{context.get('league_key') or context['league_id']}:{normalize_competition(context['competition'])}"
        for context in contexts
        if normalize_competition(context["competition"]) in DESCRIPTIVE_SPLIT_COMPETITIONS
    })
    contexts = [
        context for context in contexts
        if normalize_competition(context["competition"]) not in DESCRIPTIVE_SPLIT_COMPETITIONS
    ]
    if not contexts:
        raise RuntimeError("No league/competition contexts are available")

    model_spec = default_model_spec()
    c_values = list(model_spec["validation_policy"]["propensity_sensitivity_c_values"])
    spread_limit = float(model_spec["validation_policy"]["maximum_propensity_specification_effect_spread_bb_rating_points"])
    rating = BBRatingEngine(stats, data.get("players"), data.get("leagues"))
    engine = ChatScenarioEngine(None, data, bb_rating_engine=rating)

    # One fold is a transition season; contexts are never pooled across leagues
    # or competitions. Sensitivity is computed only within the same cohort.
    transitions_by_year: dict[int, dict[str, Any]] = {}
    context_results: list[dict[str, Any]] = []
    observed_team_transition_seasons: set[int] = set()
    teammate_transitions_by_year: dict[int, dict[str, Any]] = {}
    teammate_context_results: list[dict[str, Any]] = []
    observed_teammate_transition_seasons: set[int] = set()
    years_by_context = {
        (
            context["league_id"],
            normalize_competition(context["competition"]),
        ): sorted({
            int(season_year(value))
            for value in stats.loc[
                (stats["league_id"] == context["league_id"])
                & (stats["competition"].map(normalize_competition)
                   == normalize_competition(context["competition"])),
                "season",
            ].dropna()
            if int(season_year(value)) < int(pd.Timestamp.utcnow().year)
        })
        for context in contexts
    }

    total = max(1, len(contexts) * len(years))
    completed = 0

    for context_index, context in enumerate(contexts):
        _check(cancel_check)
        league_id = context["league_id"]
        competition = normalize_competition(context["competition"])
        context_stats = stats[
            (stats["league_id"] == league_id)
            & (stats["competition"].map(normalize_competition) == competition)
        ]
        context_years = sorted({
            int(season_year(value))
            for value in context_stats["season"].dropna()
            if int(season_year(value)) < int(pd.Timestamp.utcnow().year)
        })
        for transition_year in context_years:
            _check(cancel_check)
            completed += 1
            if progress:
                progress(min(78, int(8 + 70 * completed / total)),
                         f"Validazione storica {transition_year} · contesto {context_index + 1}/{len(contexts)}")
            # The chat builder uses the canonical BB-Rating engine and its own
            # temporal/team-history eligibility rules. Never persist these folds.
            panel = engine._build_team_switch_causal_panel(
                league_id, competition, transition_year, expanded_support=True
            )
            if not isinstance(panel, pd.DataFrame) or panel.empty or "transition_season" not in panel:
                continue
            # Validate the same expanding historical risk set used at inference:
            # one latest eligible transition per canonical player, with no outcome
            # later than this cutoff. Restricting this snapshot to only the exact
            # transition season discarded older complete histories and left strict
            # support gates unreachable in many league/competition contexts.
            panel = panel[
                pd.to_numeric(panel["transition_season"], errors="coerce") <= transition_year
            ].copy()
            if panel.empty:
                continue
            observed_team_transition_seasons.update(
                int(value)
                for value in pd.to_numeric(panel["transition_season"], errors="coerce").dropna()
            )

            nominal = None
            variants: list[dict[str, Any]] = []
            for c_value in c_values:
                _check(cancel_check)
                result = estimate_team_switch_att(
                    panel,
                    require_pretrend_validation=True,
                    propensity_c=float(c_value),
                    model_spec=model_spec,
                )
                variants.append({
                    "propensity_c": float(c_value),
                    "available": bool(result.get("available")),
                    "effect_bb_rating_points": result.get("effect_bb_rating_points"),
                    "reason": result.get("reason"),
                    "rows": (result.get("diagnostics") or {}).get("rows", len(panel)),
                    "treated": (result.get("diagnostics") or {}).get("treated"),
                    "control": (result.get("diagnostics") or {}).get("control"),
                    "diagnostics": result.get("diagnostics") or {},
                })
                if float(c_value) == float(model_spec["hyperparameters"]["propensity_c"]):
                    nominal = result

            if nominal is None:
                continue
            sensitivity_status, sensitivity_spread = _sensitivity_status(
                nominal, variants, c_values, spread_limit
            )
            all_variants_pass = sensitivity_status == "passed"
            row = {
                "league_id": int(league_id),
                "league_key": (
                    str(context_stats["league_key"].dropna().iloc[0])
                    if "league_key" in context_stats and not context_stats["league_key"].dropna().empty
                    else str(league_id)
                ),
                "competition": competition,
                # This is the validation cutoff; rows in the expanding panel
                # can represent earlier eligible transition seasons as well.
                "validation_cutoff_season": int(transition_year),
                "transition_season": int(transition_year),  # backward-compatible report field
                "observed_transition_seasons": sorted({
                    int(value) for value in pd.to_numeric(
                        panel["transition_season"], errors="coerce"
                    ).dropna().tolist()
                }),
                "panel_rows": int(len(panel)),
                "builder_diagnostics": _panel_support_diagnostics(panel),
                "nominal_available": bool(nominal.get("available")),
                "nominal_effect_bb_rating_points": nominal.get("effect_bb_rating_points"),
                "nominal_ci_95": nominal.get("confidence_interval_95"),
                "nominal_reason": nominal.get("reason"),
                "sensitivity_passed": bool(all_variants_pass),
                "sensitivity_status": sensitivity_status,
                "sensitivity_effect_spread_bb_rating_points": sensitivity_spread,
                "variants": variants,
            }
            context_results.append(row)
            fold = transitions_by_year.setdefault(int(transition_year), {
                "transition_season": int(transition_year),
                "contexts_evaluated": 0,
                "contexts_with_supported_estimate": 0,
                "contexts_passing_sensitivity": 0,
            })
            fold["contexts_evaluated"] += 1
            if nominal.get("available"):
                fold["contexts_with_supported_estimate"] += 1
            if all_variants_pass:
                fold["contexts_passing_sensitivity"] += 1

    # Robustness diagnostic (not a gate): re-estimate the nominal team-switch ATT
    # at each context's latest cutoff with a BB-Rating outcome that drops the
    # team-context-dependent components, to show how much of the effect could
    # be contamination of the outcome by team context.
    outcome_sensitivity: list[dict[str, Any]] = []
    latest_by_context: dict[tuple[Any, str], dict[str, Any]] = {}
    for row in context_results:
        key = (row["league_id"], row["competition"])
        if key not in latest_by_context or row["validation_cutoff_season"] > latest_by_context[key]["validation_cutoff_season"]:
            latest_by_context[key] = row
    depurated_engine = ChatScenarioEngine(
        None, data, bb_rating_engine=rating,
        outcome_exclude_metrics=TEAM_CONTEXT_OUTCOME_METRICS,
    )
    for (league_id, competition), nominal_row in sorted(latest_by_context.items(), key=lambda item: str(item[0])):
        _check(cancel_check)
        if not nominal_row.get("nominal_available"):
            continue
        cutoff = int(nominal_row["validation_cutoff_season"])
        try:
            panel = depurated_engine._build_team_switch_causal_panel(
                league_id, competition, cutoff, expanded_support=True
            )
            if not isinstance(panel, pd.DataFrame) or panel.empty or "transition_season" not in panel:
                raise ValueError("empty_depurated_panel")
            panel = panel[pd.to_numeric(panel["transition_season"], errors="coerce") <= cutoff].copy()
            result = estimate_team_switch_att(
                panel,
                require_pretrend_validation=True,
                propensity_c=float(model_spec["hyperparameters"]["propensity_c"]),
                model_spec=model_spec,
            )
        except Exception as exc:  # diagnostic only: never block validation
            outcome_sensitivity.append({
                "league_id": int(league_id), "competition": competition,
                "validation_cutoff_season": cutoff, "available": False,
                "reason": f"depurated_outcome_failed:{str(exc)[:120]}",
            })
            continue
        full_effect = nominal_row.get("nominal_effect_bb_rating_points")
        depurated_effect = result.get("effect_bb_rating_points")
        outcome_sensitivity.append({
            "league_id": int(league_id),
            "league_key": nominal_row.get("league_key"),
            "competition": competition,
            "validation_cutoff_season": cutoff,
            "available": bool(result.get("available")),
            "reason": result.get("reason"),
            "full_outcome_effect_bb_rating_points": full_effect,
            "depurated_outcome_effect_bb_rating_points": depurated_effect,
            "same_sign": (
                bool(full_effect * depurated_effect > 0)
                if full_effect is not None and depurated_effect is not None else None
            ),
            "excluded_metrics": list(TEAM_CONTEXT_OUTCOME_METRICS),
        })

    # Validate teammate exposure independently. Each named teammate is a
    # distinct treatment definition; never collapse different teammate IDs into
    # one treatment group, and never count one focal player more than once in a
    # teammate-specific cohort.
    teammate_total = max(1, len(contexts) * len(years))
    teammate_completed = 0
    for context_index, context in enumerate(contexts):
        _check(cancel_check)
        league_id = context["league_id"]
        competition = normalize_competition(context["competition"])
        context_stats = stats[
            (stats["league_id"] == league_id)
            & (stats["competition"].map(normalize_competition) == competition)
        ]
        context_years = sorted({
            int(season_year(value))
            for value in context_stats["season"].dropna()
            if int(season_year(value)) < int(pd.Timestamp.utcnow().year)
        })
        for transition_year in context_years:
            _check(cancel_check)
            teammate_completed += 1
            if progress:
                progress(
                    min(94, int(79 + 15 * teammate_completed / teammate_total)),
                    f"Validazione compagni {transition_year} · contesto {context_index + 1}/{len(contexts)}",
                )
            # Use the builder's latest eligible transition per focal player
            # as of this historical cutoff. A named-teammate arrival usually
            # affects fewer than 20 players in a single season, so the guarded
            # teammate ATT intentionally pools distinct focal players across
            # the available completed transitions up to the cutoff; each fold
            # is rebuilt with no outcomes later than its cutoff.
            panel = engine._build_teammate_exposure_causal_panel(
                league_id, competition, transition_year, None
            )
            if not isinstance(panel, pd.DataFrame) or panel.empty:
                continue
            panel = panel[
                pd.to_numeric(panel["transition_season"], errors="coerce") <= transition_year
            ].copy()
            if panel.empty:
                continue
            observed_teammate_transition_seasons.update(
                int(value)
                for value in pd.to_numeric(panel["transition_season"], errors="coerce").dropna()
            )
            if "teammate_global_id" not in panel.columns:
                continue
            # The primary companion mechanism is pooled at focal-player
            # transition level, not split into one underpowered cohort per
            # teammate identity. The estimator collapses duplicate focal rows
            # and assigns treatment when at least one new teammate arrives.
            teammate_id = "__POOLED_ROSTER_EXPOSURE__"
            cohort = panel.copy()
            # Treatment is the number of distinct new teammates per focal
            # player/transition, compared against the pre-registered churn
            # thresholds (material arrivals vs low-churn stayers).
            arrival_thresholds = roster_change_thresholds(model_spec, "teammate_exposure")
            arrival_counts = (
                cohort.assign(
                    treatment=pd.to_numeric(cohort["treatment"], errors="coerce")
                )
                .groupby(["global_id", "transition_season"], dropna=False)["treatment"]
                .sum()
            )
            focal_treatment = arrival_counts[
                (arrival_counts >= arrival_thresholds["treated_min"])
                | (arrival_counts <= arrival_thresholds["control_max"])
            ]
            raw_treated = int((focal_treatment >= arrival_thresholds["treated_min"]).sum())
            raw_control = int((focal_treatment <= arrival_thresholds["control_max"]).sum())
            teammate_fold = teammate_transitions_by_year.setdefault(int(transition_year), {
                "transition_season": int(transition_year),
                "contexts_evaluated": 0,
                "contexts_with_supported_estimate": 0,
                "contexts_passing_sensitivity": 0,
                "contexts_meeting_raw_support": 0,
            })
            teammate_fold["contexts_evaluated"] += 1
            if (
                len(focal_treatment) < int(model_spec["gates"]["minimum_total_rows"])
                or min(raw_treated, raw_control) < int(model_spec["gates"]["minimum_per_arm"])
            ):
                teammate_context_results.append({
                    "league_id": int(league_id),
                    "league_key": str(context.get("league_key") or league_id),
                    "competition": competition,
                    "validation_cutoff_season": int(transition_year),
                    "teammate_global_id": "__POOLED_ROSTER_EXPOSURE__",
                    "exposure_unit": "unique_focal_player_transition_any_new_teammate",
                    "panel_rows": int(len(focal_treatment)),
                    "raw_treated": raw_treated,
                    "raw_control": raw_control,
                    "nominal_available": False,
                    "nominal_effect_bb_rating_points": None,
                    "nominal_ci_95": None,
                    "nominal_reason": "insufficient_raw_treatment_arm_support",
                    "sensitivity_passed": False,
                    "sensitivity_status": "not_evaluable",
                    "sensitivity_effect_spread_bb_rating_points": None,
                    "variants": [],
                })
                continue
            teammate_fold["contexts_meeting_raw_support"] += 1
            variants: list[dict[str, Any]] = []
            nominal = None
            for c_value in c_values:
                _check(cancel_check)
                result = estimate_teammate_exposure_att(
                    cohort,
                    teammate_global_id=None,
                    require_pretrend_validation=True,
                    propensity_c=float(c_value),
                    model_spec=model_spec,
                )
                variants.append({
                    "propensity_c": float(c_value),
                    "available": bool(result.get("available")),
                    "effect_bb_rating_points": result.get("effect_bb_rating_points"),
                    "reason": result.get("reason"),
                    "rows": (result.get("diagnostics") or {}).get("rows", len(cohort)),
                    "treated": (result.get("diagnostics") or {}).get("treated", raw_treated),
                    "control": (result.get("diagnostics") or {}).get("control", raw_control),
                    "diagnostics": result.get("diagnostics") or {},
                })
                if float(c_value) == float(model_spec["hyperparameters"]["propensity_c"]):
                    nominal = result
            if nominal is None:
                continue
            sensitivity_status, sensitivity_spread = _sensitivity_status(
                nominal, variants, c_values, spread_limit
            )
            sensitivity_ok = sensitivity_status == "passed"
            row = {
                "league_id": int(league_id),
                "league_key": (
                    str(context_stats["league_key"].dropna().iloc[0])
                    if "league_key" in context_stats and not context_stats["league_key"].dropna().empty
                    else str(league_id)
                ),
                "competition": competition,
                "validation_cutoff_season": int(transition_year),
                "observed_transition_seasons": sorted({
                    int(value) for value in pd.to_numeric(
                        cohort["transition_season"], errors="coerce"
                    ).dropna().tolist()
                }),
                "teammate_global_id": teammate_id,
                "exposure_unit": "unique_focal_player_transition_any_new_teammate",
                "panel_rows": int(len(cohort)),
                "raw_treated": raw_treated,
                "raw_control": raw_control,
                "nominal_available": bool(nominal.get("available")),
                "nominal_effect_bb_rating_points": nominal.get("effect_bb_rating_points"),
                "nominal_ci_95": nominal.get("confidence_interval_95"),
                "nominal_reason": nominal.get("reason"),
                "sensitivity_passed": bool(sensitivity_ok),
                "sensitivity_status": sensitivity_status,
                "sensitivity_effect_spread_bb_rating_points": sensitivity_spread,
                "variants": variants,
            }
            teammate_context_results.append(row)
            if nominal.get("available"):
                teammate_fold["contexts_with_supported_estimate"] += 1
            if sensitivity_ok:
                teammate_fold["contexts_passing_sensitivity"] += 1

    temporal_folds = len(transitions_by_year)
    distinct_transition_seasons = len(observed_team_transition_seasons)
    passed_folds = sum(
        1 for fold in transitions_by_year.values()
        if fold["contexts_passing_sensitivity"] > 0
    )
    validated_cohorts = sum(
        1 for row in context_results
        if row["nominal_available"] and row["sensitivity_passed"]
    )
    sensitivity_status = _overall_sensitivity_status(context_results)
    sensitivity_passed = sensitivity_status == "passed"
    teammate_temporal_folds = len(teammate_transitions_by_year)
    distinct_teammate_transition_seasons = len(observed_teammate_transition_seasons)
    teammate_passed_folds = sum(
        1 for fold in teammate_transitions_by_year.values()
        if fold["contexts_passing_sensitivity"] > 0
    )
    teammate_validated_cohorts = len({
        (row["league_id"], row["competition"], row["validation_cutoff_season"])
        for row in teammate_context_results
        if row["nominal_available"] and row["sensitivity_passed"]
    })
    teammate_sensitivity_status = _overall_sensitivity_status(teammate_context_results)
    teammate_sensitivity_passed = teammate_sensitivity_status == "passed"
    policy = model_spec["validation_policy"]
    failures: list[str] = []
    if temporal_folds < int(policy["minimum_temporal_folds"]):
        failures.append("insufficient_temporal_folds")
    if distinct_transition_seasons < int(policy["minimum_distinct_transition_seasons"]):
        failures.append("insufficient_distinct_transition_seasons")
    if validated_cohorts < int(policy["minimum_distinct_context_season_cohorts"]):
        failures.append("insufficient_validated_context_season_cohorts")
    if passed_folds < int(policy["minimum_passed_folds"]):
        failures.append("insufficient_passing_transition_seasons")
    if sensitivity_status == "failed":
        failures.append("team_switch_propensity_specification_sensitivity_failed")
    elif sensitivity_status == "not_evaluable":
        failures.append("team_switch_propensity_specification_sensitivity_not_evaluable")
    if teammate_temporal_folds < int(policy["minimum_temporal_folds"]):
        failures.append("insufficient_teammate_temporal_folds")
    if distinct_teammate_transition_seasons < int(policy["minimum_distinct_transition_seasons"]):
        failures.append("insufficient_distinct_teammate_transition_seasons")
    if teammate_validated_cohorts < int(policy["minimum_distinct_context_teammate_cohorts"]):
        failures.append("insufficient_validated_context_teammate_cohorts")
    if teammate_passed_folds < int(policy["minimum_passed_folds"]):
        failures.append("insufficient_passing_teammate_transition_seasons")
    if teammate_sensitivity_status == "failed":
        failures.append("teammate_propensity_specification_sensitivity_failed")
    elif teammate_sensitivity_status == "not_evaluable":
        failures.append("teammate_propensity_specification_sensitivity_not_evaluable")

    context_validation = _validate_team_context_decline(
        engine,
        contexts,
        years_by_context,
        model_spec,
        c_values,
        spread_limit,
        cancel_check=cancel_check,
    )
    context_policy = model_spec["validation_policy"]
    context_failures: list[str] = []
    if context_validation["temporal_folds"] < int(context_policy["minimum_temporal_folds"]):
        context_failures.append("insufficient_team_context_decline_temporal_folds")
    if context_validation["distinct_transition_seasons"] < int(context_policy["minimum_distinct_transition_seasons"]):
        context_failures.append("insufficient_team_context_decline_transition_seasons")
    if context_validation["validated_context_decline_cohorts"] < int(context_policy["minimum_distinct_context_team_decline_cohorts"]):
        context_failures.append("insufficient_validated_team_context_decline_cohorts")
    if context_validation["passed_folds"] < int(context_policy["minimum_passed_folds"]):
        context_failures.append("insufficient_passing_team_context_decline_transition_seasons")
    if context_validation["propensity_specification_sensitivity_status"] == "failed":
        context_failures.append("team_context_decline_propensity_specification_sensitivity_failed")
    elif context_validation["propensity_specification_sensitivity_status"] == "not_evaluable":
        context_failures.append("team_context_decline_propensity_specification_sensitivity_not_evaluable")
    failures.extend(context_failures)

    exit_validation = _validate_teammate_exit_exposure(
        engine,
        contexts,
        years_by_context,
        model_spec,
        c_values,
        spread_limit,
        cancel_check=cancel_check,
    )
    exit_policy = model_spec["validation_policy"]
    exit_failures: list[str] = []
    if exit_validation["temporal_folds"] < int(exit_policy["minimum_temporal_folds"]):
        exit_failures.append("insufficient_teammate_exit_temporal_folds")
    if exit_validation["distinct_transition_seasons"] < int(exit_policy["minimum_distinct_transition_seasons"]):
        exit_failures.append("insufficient_distinct_teammate_exit_transition_seasons")
    if exit_validation["validated_context_exit_cohorts"] < int(exit_policy["minimum_distinct_context_roster_exit_cohorts"]):
        exit_failures.append("insufficient_validated_teammate_exit_context_cohorts")
    if exit_validation["passed_folds"] < int(exit_policy["minimum_passed_folds"]):
        exit_failures.append("insufficient_passing_teammate_exit_transition_seasons")
    if exit_validation["propensity_specification_sensitivity_status"] == "failed":
        exit_failures.append("teammate_exit_propensity_specification_sensitivity_failed")
    elif exit_validation["propensity_specification_sensitivity_status"] == "not_evaluable":
        exit_failures.append("teammate_exit_propensity_specification_sensitivity_not_evaluable")
    failures.extend(exit_failures)

    _check(cancel_check)
    now = datetime.now(timezone.utc)
    _check(cancel_check)
    if progress:
        progress(94, "Imbuto dei dati per lega e competizione")
    data_funnel = []
    funnel_builder = getattr(engine, "_causal_data_funnel", None)
    for context in contexts if callable(funnel_builder) else []:
        _check(cancel_check)
        context_competition = normalize_competition(context["competition"])
        context_years = years_by_context.get((context["league_id"], context_competition)) or []
        if not context_years:
            continue
        try:
            funnel = funnel_builder(context["league_id"], context_competition, max(context_years))
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            funnel = {"league_key": str(context.get("league_key") or context["league_id"]),
                      "competition": context_competition, "error": str(exc)[:160], "stages": []}
        data_funnel.append(funnel)

    validation = {
        "data_funnel": data_funnel,
        "roster_dose_response": exit_validation.get("dose_response"),
        "method": "historical_transition_cohort_temporal_validation",
        "temporal_folds": int(temporal_folds),
        "validation_cutoffs": int(temporal_folds),
        "distinct_transition_seasons": int(distinct_transition_seasons),
        "observed_transition_seasons": sorted(observed_team_transition_seasons),
        "passed_folds": int(passed_folds),
        "validated_context_season_cohorts": int(validated_cohorts),
        "propensity_specification_sensitivity_passed": bool(sensitivity_passed),
        "propensity_specification_sensitivity_status": sensitivity_status,
        "maximum_allowed_effect_spread_bb_rating_points": spread_limit,
        "sensitivity_c_values": c_values,
        "transition_seasons": list(transitions_by_year.values()),
        "context_results": context_results,
        "diagnostic_reason_counts": _diagnostic_reason_counts(context_results),
        "gate_failures": failures,
        "team_context_decline": {
            **context_validation,
            "diagnostic_reason_counts": _diagnostic_reason_counts(
                context_validation.get("context_results", [])
            ),
            "gate_failures": context_failures,
        },
        "outcome_context_sensitivity": {
            "role": "diagnostic_not_a_gate",
            "excluded_metrics": list(TEAM_CONTEXT_OUTCOME_METRICS),
            "contexts": outcome_sensitivity,
            "contexts_same_sign": sum(1 for item in outcome_sensitivity if item.get("same_sign") is True),
            "contexts_opposite_sign": sum(1 for item in outcome_sensitivity if item.get("same_sign") is False),
        },
        "cohort_design": {
            "team_switch_and_context_panels": "expanded_all_eligible_transitions_two_stable_pre_seasons",
            "teammate_exposure_thresholds": roster_change_thresholds(model_spec, "teammate_exposure"),
            "teammate_exit_thresholds": roster_change_thresholds(model_spec, "teammate_exit_exposure"),
            "excluded_descriptive_split_contexts": excluded_descriptive_splits,
            "descriptive_split_rule": "HOME_AWAY_and_TOT_overlap_RS_and_are_not_independent_validation_cohorts",
        },
        "individual_trajectory": {
            "method": "observed_canonical_bb_rating_change",
            "status": "reference_only_not_causal",
            "causal_claim_allowed": False,
        },
        "joint_transition": {
            "method": "team_switch_att_as_joint_team_roster_transition_package",
            "shares_team_switch_validation": True,
            "temporal_folds": int(temporal_folds),
            "validated_context_cohorts": int(validated_cohorts),
            "propensity_specification_sensitivity_status": sensitivity_status,
            "causal_claim_allowed": True,
            "additive_to_team_or_roster_effects": False,
        },
        "lineup_complementarity": {
            "method": "runtime_game_lineup_pair_interaction_with_game_cluster_bootstrap",
            "source_rows": int(len(data.get("lineup_game_stints", pd.DataFrame())))
            if isinstance(data.get("lineup_game_stints"), pd.DataFrame) else 0,
            "status": (
                "source_available_runtime_support_gates_required"
                if isinstance(data.get("lineup_game_stints"), pd.DataFrame)
                and not data.get("lineup_game_stints").empty
                else "source_unavailable"
            ),
            "causal_claim_allowed": False,
        },
        "teammate_exit_exposure": {
            **exit_validation,
            "diagnostic_reason_counts": exit_validation.get("diagnostic_reason_counts", {}),
            "gate_failures": exit_failures,
        },
        "teammate_exposure": {
            "method": "pooled_focal_player_roster_exposure_temporal_validation",
            "temporal_folds": int(teammate_temporal_folds),
            "validation_cutoffs": int(teammate_temporal_folds),
            "distinct_transition_seasons": int(distinct_teammate_transition_seasons),
            "observed_transition_seasons": sorted(observed_teammate_transition_seasons),
            "passed_folds": int(teammate_passed_folds),
            "validated_context_teammate_cohorts": int(teammate_validated_cohorts),
            "propensity_specification_sensitivity_passed": bool(teammate_sensitivity_passed),
            "propensity_specification_sensitivity_status": teammate_sensitivity_status,
            "maximum_allowed_effect_spread_bb_rating_points": spread_limit,
            "sensitivity_c_values": c_values,
            "transition_seasons": list(teammate_transitions_by_year.values()),
            "context_results": teammate_context_results,
            "diagnostic_reason_counts": _diagnostic_reason_counts(teammate_context_results),
            "gate_failures": [
                failure for failure in failures if "teammate" in failure
            ],
        },
    }
    artifact = {
        "model": MODEL_ARTIFACT_NAME,
        "model_version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION,
        "generated_at": now.isoformat(),
        "data_cutoff": max(years),
        "excluded_seasons_by_lifecycle": list(data.get("causal_excluded_seasons", [])),
        "input_data": input_data_provenance(data),
        "source_contract": data.get("source_contract", "canonical_unknown"),
        "spec": model_spec,
        "training_method": "versioned_five_component_causal_protocol_temporal_validation",
        "promotion_gate_passed": not failures,
        "validation": validation,
        "context_results": context_results,
        "teammate_context_results": teammate_context_results,
        "notes": [
            "The artifact versions both team-switch and pooled new-teammate exposure estimands; it does not store universal player or team coefficients.",
            "Nuisance models are fitted within comparable league/competition/transition contexts. Teammate exposure is pooled at unique focal-player/transition level; named-teammate estimates are secondary.",
            "A passing release does not remove the observational no-unmeasured-confounding assumption.",
            "Team-switch and pooled new-arrival ATT must pass the temporal and propensity-sensitivity release gates.",
            "Pooled teammate departures are evaluated separately using exit-only transitions with no simultaneous arrivals and must pass their own temporal, overlap, balance, placebo and propensity-sensitivity gates.",
            "The team-switch ATT is the joint team/roster transition package; it is not added to same-team context or roster ATT estimates.",
            "Individual trajectory is an observed reference with a modelled counterfactual where supported, not a named-player causal residual.",
            "Lineup complementarity is a separately gated observational interaction on team Net Rating, never an individual BB-Rating causal effect.",
            "The current in-progress season is excluded from candidate validation.",
        ],
    }
    _check(cancel_check)
    # Every independently identifiable causal ATT mechanism must pass before a
    # candidate is created. The lineup interaction remains a separate
    # observational evidence layer and is never promoted as an individual causal effect.
    if failures:
        if progress:
            progress(100, "Validazione coorti non superata · candidate NON creata")
        return {
            "candidate_created": False,
            "candidate_id": None,
            "candidate_dir": None,
            "artifact": artifact,
            "validation": validation,
            "gate_failures": list(failures),
        }

    _check(cancel_check)
    if progress:
        progress(98, "Gate superati · creazione candidate")
    candidate_id = now.strftime("%Y%m%dT%H%M%SZ") + "-causal-" + uuid.uuid4().hex[:8]
    candidate_dir = Path(model_root) / "candidates" / "causal-attribution" / candidate_id
    candidate_dir.mkdir(parents=True, exist_ok=False)
    path = candidate_dir / "metadata.json"
    path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if progress:
        progress(100, "Candidate causale creato · tutti i gate obbligatori superati")
    return {
        "candidate_created": True,
        "candidate_id": candidate_id,
        "candidate_dir": str(candidate_dir),
        "artifact": artifact,
        "validation": validation,
        "gate_failures": [],
    }
