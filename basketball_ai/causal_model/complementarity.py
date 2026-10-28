"""Lineup-level teammate complementarity evidence.

The source lineup feed is season-aggregated, not game-randomized. This module
estimates an additive-adjusted pair interaction in team Net Rating for evidence
triage; it deliberately does not label the coefficient as a causal individual
BB-Rating effect or provide invalid game-cluster confidence intervals.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


_DEFAULT_GATES = {
    "minimum_total_lineups": 20,
    "minimum_lineup_rows_per_cell": 3,
    "minimum_possessions_per_cell": 100.0,
    "lineup_player_count": 5,
}


def _player_ids(value: Any) -> frozenset[int]:
    if isinstance(value, (list, tuple, set, frozenset)):
        values = value
    elif value is None:
        return frozenset()
    elif isinstance(value, float) and math.isnan(value):
        return frozenset()
    else:
        raw = str(value).strip().strip("[](){}")
        values = raw.split(",") if raw else []
    result: set[int] = set()
    for value in values:
        try:
            number = float(str(value).strip())
            if math.isfinite(number) and number.is_integer():
                result.add(int(number))
        except (TypeError, ValueError, OverflowError):
            continue
    return frozenset(result)


def _unavailable(
    reason: str,
    *,
    focal_player_id: int,
    teammate_player_id: int,
    rows: int = 0,
    gates: dict[str, Any] | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": "insufficient_evidence",
        "available": False,
        "estimand": "additive_adjusted_focal_teammate_lineup_interaction",
        "focal_player_id": int(focal_player_id),
        "teammate_player_id": int(teammate_player_id),
        "effect_net_rating_points_per_100_possessions": None,
        "raw_four_cell_interaction": None,
        "confidence_interval_95": None,
        "p_value": None,
        "causal_identification": "not_established",
        "inference_available": False,
        "outcome": "team_lineup_net_rating",
        "is_individual_bb_rating_effect": False,
        "is_causal": False,
        "reason": reason,
        "rows_received": int(rows),
        "gates": dict(gates or _DEFAULT_GATES),
        "diagnostics": dict(diagnostics or {}),
    }


def estimate_lineup_complementarity(
    panel: pd.DataFrame,
    *,
    focal_player_id: int,
    teammate_player_id: int,
    minimum_total_lineups: int | None = None,
    minimum_lineup_rows_per_cell: int | None = None,
    minimum_possessions_per_cell: float | None = None,
    ridge_alpha: float | None = None,
    model_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate a regularized player-pair interaction above additive lineup effects.

    The four support cells are (focal, teammate) = (1,1), (1,0), (0,1), (0,0).
    Team-season fixed effects and player indicators absorb observed context and
    additive player contribution proxies. The pair coefficient is the estimated
    extra interaction on team Net Rating beyond this additive baseline.

    This is observational evidence only: season-aggregated stints do not expose
    game IDs or possession-level treatment assignment, so no causal CI/p-value is
    reported and it must never be added to individual BB-Rating ATT estimates.
    """
    try:
        focal_id = int(focal_player_id)
        teammate_id = int(teammate_player_id)
    except (TypeError, ValueError, OverflowError):
        return _unavailable(
            "canonical_numeric_player_ids_required",
            focal_player_id=0,
            teammate_player_id=0,
        )

    active_version = "unavailable"
    release_status = "unavailable"
    try:
        if model_spec is None:
            from basketball_ai.causal_model.protocol import load_active_model
            active = load_active_model()
            root_spec = active["spec"]
            active_version = str(active["model_version"])
            release_status = str(active["release_status"])
        else:
            root_spec = model_spec
            active_version = str(model_spec.get("model_version", "candidate-validation"))
            release_status = str(model_spec.get("release_status", "candidate_validation"))
        complementarity_spec = root_spec.get("lineup_complementarity")
        if not isinstance(complementarity_spec, dict):
            raise ValueError("Versioned lineup-complementarity protocol is missing")
        configured_gates = complementarity_spec.get("gates") or {}
        configured_hyper = complementarity_spec.get("hyperparameters") or {}
        configured_feature_version = str(complementarity_spec.get("feature_version", ""))
        if configured_feature_version != "lineup-pair-interaction-v1":
            raise ValueError("Unsupported lineup-complementarity feature version")
        minimum_total_lineups = int(
            configured_gates["minimum_total_lineups"]
            if minimum_total_lineups is None else minimum_total_lineups
        )
        minimum_lineup_rows_per_cell = int(
            configured_gates["minimum_lineup_rows_per_cell"]
            if minimum_lineup_rows_per_cell is None else minimum_lineup_rows_per_cell
        )
        minimum_possessions_per_cell = float(
            configured_gates["minimum_possessions_per_cell"]
            if minimum_possessions_per_cell is None else minimum_possessions_per_cell
        )
        ridge_alpha = float(
            configured_hyper["ridge_alpha"] if ridge_alpha is None else ridge_alpha
        )
        if (
            minimum_total_lineups < 1
            or minimum_lineup_rows_per_cell < 1
            or minimum_possessions_per_cell <= 0
            or ridge_alpha <= 0
        ):
            raise ValueError("Invalid lineup-complementarity gates or regularization")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        return _unavailable(
            "causal_attribution_protocol_unavailable:" + str(exc)[:180],
            focal_player_id=focal_id,
            teammate_player_id=teammate_id,
        )

    if focal_id == teammate_id:
        return _unavailable(
            "focal_and_teammate_must_be_different_players",
            focal_player_id=focal_id,
            teammate_player_id=teammate_id,
        )
    gates = {
        "minimum_total_lineups": int(minimum_total_lineups),
        "minimum_lineup_rows_per_cell": int(minimum_lineup_rows_per_cell),
        "minimum_possessions_per_cell": float(minimum_possessions_per_cell),
        "lineup_player_count": 5,
    }
    required = {"player_ids", "team_id", "season", "competition", "possessions", "net_rtg"}
    if not isinstance(panel, pd.DataFrame) or panel.empty:
        return _unavailable(
            "lineup_panel_empty",
            focal_player_id=focal_id,
            teammate_player_id=teammate_id,
            gates=gates,
        )
    missing = sorted(required - set(panel.columns))
    if missing:
        return _unavailable(
            "lineup_panel_missing_columns:" + ",".join(missing),
            focal_player_id=focal_id,
            teammate_player_id=teammate_id,
            rows=len(panel),
            gates=gates,
        )

    frame = panel.copy()
    frame["_lineup_ids"] = frame["player_ids"].map(_player_ids)
    frame["_year"] = pd.to_numeric(frame["season"], errors="coerce")
    frame["_team"] = frame["team_id"].astype("string").str.strip()
    frame["_competition"] = frame["competition"].fillna("").astype(str).str.strip().str.upper()
    frame["_league"] = (
        frame["league_key"].fillna("").astype(str).str.strip().str.upper()
        if "league_key" in frame.columns
        else ""
    )
    frame["_possessions"] = pd.to_numeric(frame["possessions"], errors="coerce")
    frame["_net_rtg"] = pd.to_numeric(frame["net_rtg"], errors="coerce")
    if "opponent_team_id" in frame.columns:
        frame["_opponent"] = frame["opponent_team_id"].astype("string").fillna("").str.strip()
    else:
        frame["_opponent"] = ""

    frame = frame[
        frame["_lineup_ids"].map(len).eq(5)
        & frame["_year"].notna()
        & frame["_team"].notna()
        & frame["_team"].ne("")
        & frame["_competition"].ne("")
        & frame["_possessions"].gt(0)
        & frame["_net_rtg"].map(lambda value: math.isfinite(float(value)) if pd.notna(value) else False)
    ].copy()
    if frame.empty:
        return _unavailable(
            "no_valid_five_player_lineups",
            focal_player_id=focal_id,
            teammate_player_id=teammate_id,
            rows=len(panel),
            gates=gates,
        )

    frame["_context"] = (
        frame["_league"] + "|" + frame["_competition"] + "|"
        + frame["_year"].astype(int).astype(str) + "|" + frame["_team"].astype(str)
    )
    # Aggregate duplicate lineup/context rows first; otherwise duplicate serving
    # paths could falsely inflate the apparent support for a pair.
    group_keys = [
        "_context", "_league", "_competition", "_year", "_team", "_opponent", "_lineup_ids"
    ]
    aggregated_rows = []
    for key, group in frame.groupby(group_keys, dropna=False, sort=False):
        possessions = float(group["_possessions"].sum())
        if possessions <= 0:
            continue
        aggregated_rows.append({
            **dict(zip(group_keys, key if isinstance(key, tuple) else (key,))),
            "_possessions": possessions,
            "_net_rtg": float(np.average(group["_net_rtg"], weights=group["_possessions"])),
        })
    frame = pd.DataFrame(aggregated_rows)
    if frame.empty:
        return _unavailable(
            "no_valid_aggregated_lineups",
            focal_player_id=focal_id,
            teammate_player_id=teammate_id,
            rows=len(panel),
            gates=gates,
        )

    frame["_focal"] = frame["_lineup_ids"].map(lambda ids: focal_id in ids).astype(int)
    frame["_teammate"] = frame["_lineup_ids"].map(lambda ids: teammate_id in ids).astype(int)
    frame["_pair"] = (frame["_focal"].eq(1) & frame["_teammate"].eq(1)).astype(int)
    frame["_cell"] = frame["_focal"].astype(str) + frame["_teammate"].astype(str)
    cell_summary: dict[str, dict[str, Any]] = {}
    for cell in ("11", "10", "01", "00"):
        group = frame[frame["_cell"] == cell]
        cell_summary[cell] = {
            "lineup_rows": int(len(group)),
            "possessions": round(float(group["_possessions"].sum()), 2),
            "net_rating": (
                round(float(np.average(group["_net_rtg"], weights=group["_possessions"])), 4)
                if not group.empty and float(group["_possessions"].sum()) > 0
                else None
            ),
        }

    fail: list[str] = []
    if len(frame) < int(minimum_total_lineups):
        fail.append("minimum_total_lineups_not_met")
    for cell, summary in cell_summary.items():
        if int(summary["lineup_rows"]) < int(minimum_lineup_rows_per_cell):
            fail.append(f"cell_{cell}_lineup_support_not_met")
        if float(summary["possessions"]) < float(minimum_possessions_per_cell):
            fail.append(f"cell_{cell}_possession_support_not_met")
    contexts = int(frame["_context"].nunique())
    if fail:
        return _unavailable(
            "lineup_complementarity_support_gates_failed",
            focal_player_id=focal_id,
            teammate_player_id=teammate_id,
            rows=len(panel),
            gates=gates,
            diagnostics={
                "valid_unique_lineups": int(len(frame)),
                "team_season_contexts": contexts,
                "cells": cell_summary,
                "gate_failures": fail,
            },
        )

    # Binary player-membership indicators model additive player contributions.
    # Team-season fixed effects prevent cross-team/season baseline shifts from
    # becoming pair complementarity. Opponent indicators are included when
    # opponent-specific rows exist in the source.
    all_player_ids = sorted({
        int(player_id)
        for ids in frame["_lineup_ids"].tolist()
        for player_id in ids
    })
    player_features = pd.DataFrame(
        {
            f"player_{player_id}": frame["_lineup_ids"].map(
                lambda ids, player_id=player_id: float(player_id in ids)
            )
            for player_id in all_player_ids
        },
        index=frame.index,
        dtype=float,
    )
    context_features = pd.get_dummies(frame["_context"], prefix="team_season", dtype=float)
    opponent_values = frame["_opponent"].replace("", "unknown")
    opponent_features = (
        pd.get_dummies(opponent_values, prefix="opponent", dtype=float)
        if opponent_values.nunique() > 1
        else pd.DataFrame(index=frame.index)
    )
    features = pd.concat(
        [
            context_features.reset_index(drop=True),
            opponent_features.reset_index(drop=True),
            player_features.reset_index(drop=True),
            frame["_pair"].astype(float).reset_index(drop=True).rename("pair_interaction"),
        ],
        axis=1,
    )
    target_column = "pair_interaction"
    y = frame["_net_rtg"].to_numpy(dtype=float)
    possession_weights = frame["_possessions"].to_numpy(dtype=float)
    median_possessions = float(np.median(possession_weights))
    sample_weights = np.clip(possession_weights / max(median_possessions, 1.0), 0.25, 4.0)
    model = Ridge(alpha=float(ridge_alpha), fit_intercept=True)
    try:
        model.fit(features, y, sample_weight=sample_weights)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return _unavailable(
            "lineup_interaction_model_fit_failed:" + str(exc)[:160],
            focal_player_id=focal_id,
            teammate_player_id=teammate_id,
            rows=len(panel),
            gates=gates,
            diagnostics={"valid_unique_lineups": int(len(frame)), "team_season_contexts": contexts},
        )

    coefficient_index = list(features.columns).index(target_column)
    adjusted_effect = float(model.coef_[coefficient_index])
    raw_interaction = (
        float(cell_summary["11"]["net_rating"])
        - float(cell_summary["10"]["net_rating"])
        - float(cell_summary["01"]["net_rating"])
        + float(cell_summary["00"]["net_rating"])
    )
    supported_contexts = sorted({
        {
            "league_key": str(row["_league"]),
            "competition": str(row["_competition"]),
            "season": int(row["_year"]),
            "team_id": str(row["_team"]),
        }["league_key"] + "|" + str(row["_competition"]) + "|"
        + str(int(row["_year"])) + "|" + str(row["_team"])
        for _, row in frame.iterrows()
        if row["_pair"] == 1
    })
    return {
        "status": "exploratory_adjusted_interaction",
        "available": True,
        "estimand": "additive_adjusted_focal_teammate_lineup_interaction",
        "causal_model": {
            "name": "BBallstat Causal Attribution Model",
            "version": active_version,
            "release_status": release_status,
            "complementarity_feature_version": configured_feature_version,
            "estimator": complementarity_spec.get("estimator"),
        },
        "focal_player_id": focal_id,
        "teammate_player_id": teammate_id,
        "effect_net_rating_points_per_100_possessions": round(adjusted_effect, 4),
        "raw_four_cell_interaction": round(raw_interaction, 4),
        "confidence_interval_95": None,
        "p_value": None,
        "causal_identification": "not_established_season_aggregated_lineup_observations",
        "inference_available": False,
        "outcome": "team_lineup_net_rating",
        "is_individual_bb_rating_effect": False,
        "is_causal": False,
        "interpretation": (
            "Valore positivo: i quintetti con entrambi i giocatori rendono meglio di quanto "
            "spiegherebbe la somma regolarizzata degli effetti additivi dei giocatori e del contesto. "
            "È evidenza osservazionale sul rendimento del quintetto, non un effetto causale individuale."
            if adjusted_effect > 0 else
            "Valore negativo: i quintetti con entrambi i giocatori rendono peggio di quanto "
            "spiegherebbe la somma regolarizzata degli effetti additivi dei giocatori e del contesto. "
            "È evidenza osservazionale sul rendimento del quintetto, non un effetto causale individuale."
            if adjusted_effect < 0 else
            "Non emerge un'interazione additiva distinta nel campione osservato; non equivale a prova di assenza di complementarità."
        ),
        "rows_received": int(len(panel)),
        "valid_unique_lineups": int(len(frame)),
        "team_season_contexts": contexts,
        "supported_pair_contexts": supported_contexts,
        "cells": cell_summary,
        "gates": gates,
        "diagnostics": {
            "feature_count": int(features.shape[1]),
            "ridge_alpha": float(ridge_alpha),
            "configured_gates": dict(configured_gates),
            "weighted_outcome_mean": round(float(np.average(y, weights=sample_weights)), 4),
            "unique_lineup_count": int(len(frame)),
            "teammate_cell_lineups": int(cell_summary["11"]["lineup_rows"]),
            "teammate_cell_possessions": float(cell_summary["11"]["possessions"]),
        },
        "limitations": [
            "La sorgente linea-up è aggregata per stagione e non conserva identificativi di partita; non è disponibile un errore standard clusterizzato per partita.",
            "La regolarizzazione e gli indicatori dei giocatori correggono soltanto componenti additive osservate; minuti, avversari, infortuni, tattica e selezione dei quintetti possono confondere l'interazione.",
            "L'outcome è il Net Rating del quintetto, non il BB-Rating individuale 1–100.",
            "Non sommare questo valore a stime ATT di squadra/compagni o interpretarlo come quota causale del cambiamento individuale.",
        ],
    }
