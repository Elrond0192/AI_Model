"""Lineup-level teammate complementarity evidence.

Prefer game-level PBP-derived lineups and cluster-bootstrap the interaction by
game when that source is available. Season-aggregated lineup data remain a
clearly labelled fallback with no inferential interval and no causal claim.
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
    "minimum_distinct_games": 10,
    "minimum_games_per_cell": 3,
    "cluster_bootstrap_replicates": 100,
    "minimum_successful_bootstrap_share": 0.8,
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

    The game-level path reports a cluster-bootstrap interval for the adjusted
    association. It is still observational and not a causal individual BB-Rating
    effect; season-aggregated fallback data produce no interval.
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
        minimum_distinct_games = int(configured_gates["minimum_distinct_games"])
        minimum_games_per_cell = int(configured_gates["minimum_games_per_cell"])
        bootstrap_replicates = int(configured_gates["cluster_bootstrap_replicates"])
        minimum_successful_bootstrap_share = float(
            configured_gates["minimum_successful_bootstrap_share"]
        )
        if (
            minimum_total_lineups < 1
            or minimum_lineup_rows_per_cell < 1
            or minimum_possessions_per_cell <= 0
            or ridge_alpha <= 0
            or minimum_distinct_games < 1
            or minimum_games_per_cell < 1
            or bootstrap_replicates < 1
            or not 0 < minimum_successful_bootstrap_share <= 1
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
        "minimum_distinct_games": int(minimum_distinct_games),
        "minimum_games_per_cell": int(minimum_games_per_cell),
        "cluster_bootstrap_replicates": int(bootstrap_replicates),
        "minimum_successful_bootstrap_share": float(minimum_successful_bootstrap_share),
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
    frame["_game_id"] = (
        frame["game_id"].astype("string").fillna("").str.strip()
        if "game_id" in frame.columns
        else ""
    )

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

    raw_game_ids = frame["_game_id"].astype(str).str.strip()
    has_game_level = (
        "game_id" in panel.columns
        and raw_game_ids.ne("").mean() >= 0.8
        and raw_game_ids.ne("").sum() > 0
    )
    if has_game_level:
        frame = frame[raw_game_ids.ne("")].copy()
        frame["_game_id"] = frame["_game_id"].astype(str).str.strip()
        frame["_game_cluster"] = (
            frame["_league"].astype(str) + "|" + frame["_competition"].astype(str)
            + "|" + frame["_year"].astype(int).astype(str) + "|" + frame["_game_id"]
        )
    else:
        frame["_game_id"] = ""
        frame["_game_cluster"] = ""

    frame["_context"] = (
        frame["_league"] + "|" + frame["_competition"] + "|"
        + frame["_year"].astype(int).astype(str) + "|" + frame["_team"].astype(str)
    )
    # Aggregate duplicate lineup/context rows first; otherwise duplicate serving
    # paths could falsely inflate the apparent support for a pair.
    group_keys = [
        "_context", "_league", "_competition", "_year", "_team", "_opponent",
        "_game_id", "_game_cluster", "_lineup_ids",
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
            "distinct_games": int(group["_game_cluster"].replace("", pd.NA).nunique())
            if has_game_level else None,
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
    distinct_games = int(frame["_game_cluster"].replace("", pd.NA).nunique()) if has_game_level else 0
    games_with_pair_and_comparison = 0
    if has_game_level:
        for _game, _rows in frame.groupby("_game_cluster", sort=False):
            cells = set(_rows["_cell"].astype(str))
            if "11" in cells and len(cells.intersection({"10", "01", "00"})) > 0:
                games_with_pair_and_comparison += 1
        if distinct_games < minimum_distinct_games:
            fail.append("minimum_distinct_games_not_met")
        for cell, summary in cell_summary.items():
            if int(summary["distinct_games"] or 0) < minimum_games_per_cell:
                fail.append(f"cell_{cell}_game_support_not_met")
        if games_with_pair_and_comparison < minimum_games_per_cell:
            fail.append("insufficient_games_with_pair_and_nonpair_lineups")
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

    # The game-level source uses team-game fixed effects, so lineup pairs are
    # compared within the same match/team where possible. Legacy seasonal data
    # retain team-season controls but do not receive a game-cluster interval.
    all_player_ids = sorted({
        int(player_id)
        for ids in frame["_lineup_ids"].tolist()
        for player_id in ids
    })
    frame["_fit_context"] = (
        frame["_context"].astype(str) + "|game:" + frame["_game_cluster"].astype(str)
        if has_game_level else frame["_context"].astype(str)
    )

    def _fit_interaction(sample: pd.DataFrame, context_column: str) -> tuple[float, int]:
        context_features = pd.get_dummies(sample[context_column], prefix="context", dtype=float)
        opponent_values = sample["_opponent"].replace("", "unknown")
        opponent_features = (
            pd.get_dummies(opponent_values, prefix="opponent", dtype=float)
            if not has_game_level and opponent_values.nunique() > 1
            else pd.DataFrame(index=sample.index)
        )
        player_features = pd.DataFrame(
            {
                f"player_{player_id}": sample["_lineup_ids"].map(
                    lambda ids, player_id=player_id: float(player_id in ids)
                )
                for player_id in all_player_ids
            },
            index=sample.index,
            dtype=float,
        )
        features = pd.concat(
            [
                context_features.reset_index(drop=True),
                opponent_features.reset_index(drop=True),
                player_features.reset_index(drop=True),
                sample["_pair"].astype(float).reset_index(drop=True).rename("pair_interaction"),
            ],
            axis=1,
        )
        y_values = sample["_net_rtg"].to_numpy(dtype=float)
        possession_weights = sample["_possessions"].to_numpy(dtype=float)
        median_possessions = float(np.median(possession_weights))
        sample_weights = np.clip(
            possession_weights / max(median_possessions, 1.0), 0.25, 4.0
        )
        model = Ridge(alpha=float(ridge_alpha), fit_intercept=True)
        model.fit(features, y_values, sample_weight=sample_weights)
        coefficient_index = list(features.columns).index("pair_interaction")
        return float(model.coef_[coefficient_index]), int(features.shape[1])

    try:
        adjusted_effect, feature_count = _fit_interaction(frame, "_fit_context")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return _unavailable(
            "lineup_interaction_model_fit_failed:" + str(exc)[:160],
            focal_player_id=focal_id,
            teammate_player_id=teammate_id,
            rows=len(panel),
            gates=gates,
            diagnostics={"valid_unique_lineups": int(len(frame)), "team_season_contexts": contexts},
        )

    bootstrap_effects: list[float] = []
    if has_game_level:
        game_ids = sorted(frame["_game_cluster"].astype(str).unique().tolist())
        random_seed = (focal_id * 1000003 + teammate_id * 9176) % (2**32 - 1)
        rng = np.random.default_rng(random_seed)
        game_groups = {
            game_id: frame[frame["_game_cluster"].astype(str) == game_id].copy()
            for game_id in game_ids
        }
        for bootstrap_index in range(int(bootstrap_replicates)):
            sampled_game_ids = rng.choice(game_ids, size=len(game_ids), replace=True)
            pieces = []
            for draw_index, game_id in enumerate(sampled_game_ids):
                piece = game_groups[str(game_id)].copy()
                # Repeated draws of one game must receive separate fixed-effect
                # levels while staying a single cluster within each draw.
                piece["_bootstrap_context"] = (
                    piece["_context"].astype(str) + "|bootstrap_draw:" + str(draw_index)
                )
                pieces.append(piece)
            bootstrap_panel = pd.concat(pieces, ignore_index=True)
            try:
                value, _ = _fit_interaction(bootstrap_panel, "_bootstrap_context")
                if math.isfinite(value):
                    bootstrap_effects.append(float(value))
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
    bootstrap_required = int(math.ceil(
        int(bootstrap_replicates) * float(minimum_successful_bootstrap_share)
    ))
    has_bootstrap_interval = (
        has_game_level and len(bootstrap_effects) >= bootstrap_required
    )
    confidence_interval = (
        [
            round(float(np.quantile(bootstrap_effects, 0.025)), 4),
            round(float(np.quantile(bootstrap_effects, 0.975)), 4),
        ]
        if has_bootstrap_interval else None
    )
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
        "status": (
            "game_cluster_bootstrapped_adjusted_interaction"
            if has_bootstrap_interval else "exploratory_adjusted_interaction"
        ),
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
        "confidence_interval_95": confidence_interval,
        "p_value": None,
        "causal_identification": (
            "observational_adjusted_interaction_with_game_cluster_bootstrap"
            if has_bootstrap_interval else
            "not_established_season_aggregated_lineup_observations"
        ),
        "inference_available": bool(has_bootstrap_interval),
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
            "feature_count": int(feature_count),
            "ridge_alpha": float(ridge_alpha),
            "configured_gates": dict(configured_gates),
            "game_level_data": bool(has_game_level),
            "distinct_games": int(distinct_games),
            "games_with_pair_and_comparison": int(games_with_pair_and_comparison),
            "bootstrap_requested": int(bootstrap_replicates) if has_game_level else 0,
            "bootstrap_successful": int(len(bootstrap_effects)),
            "bootstrap_success_required": int(bootstrap_required),
            "weighted_outcome_mean": round(
                float(np.average(frame["_net_rtg"], weights=frame["_possessions"])), 4
            ),
            "unique_lineup_count": int(len(frame)),
            "teammate_cell_lineups": int(cell_summary["11"]["lineup_rows"]),
            "teammate_cell_possessions": float(cell_summary["11"]["possessions"]),
        },
        "limitations": [
            (
                "Il bootstrap per partita descrive l'incertezza campionaria dell'interazione osservazionale; "
                "non elimina confondenti non misurati e non dimostra causalità."
                if has_bootstrap_interval else
                "La sorgente linea-up è aggregata per stagione e non conserva identificativi di partita; "
                "non è disponibile un intervallo di incertezza clusterizzato per partita."
            ),
            "La regolarizzazione e gli indicatori dei giocatori correggono soltanto componenti additive osservate; minuti, avversari, infortuni, tattica e selezione dei quintetti possono confondere l'interazione.",
            "L'outcome è il Net Rating del quintetto, non il BB-Rating individuale 1–100.",
            "Non sommare questo valore a stime ATT di squadra/compagni o interpretarlo come quota causale del cambiamento individuale.",
        ],
    }
