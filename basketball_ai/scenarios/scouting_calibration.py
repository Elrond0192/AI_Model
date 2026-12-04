"""Data-driven calibration of the scouting ranking weights and tier cut-offs.

The default scouting blend (40% fit, 40% observed BB-Rating, 20% BB Prediction)
and tier cut-offs (75/65/55) are transparent heuristics. This module learns
better values from history and returns them as a *proposal* (``suggested``);
applying it to the configuration is a separate, explicit step (admin UI): players are scored in season S and the
result is compared with what they actually produced in season S+1.

Only observed data are used. The BB Prediction weight is kept at its default
because historical out-of-sample predictions are not stored; the fit and
observed-BB weights are learned and shrunk toward the defaults when the sample
is small, so a thin history can never produce an extreme blend.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from basketball_ai.data.loader import _to_int
from basketball_ai.scenarios.chat_common import _year
from basketball_ai.utils.competitions import normalize_competition

DEFAULT_RANK_WEIGHTS = {"fit": 0.4, "bb": 0.4, "pred": 0.2}
DEFAULT_TIER_CUTS = (75.0, 65.0, 55.0)
MIN_CALIBRATION_SAMPLES = 200
SHRINKAGE_SAMPLES = 500.0
MIN_TIER_SAMPLES = 300


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 5:
        return None
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    if np.std(rx) == 0 or np.std(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def learn_weights(fit: np.ndarray, bb: np.ndarray, outcome: np.ndarray) -> dict[str, Any]:
    """Non-negative least squares of next-season outcome on standardised components.

    Returns normalised fit/bb weights that sum to ``1 - default pred weight`` and
    are shrunk toward the defaults with ``n / (n + SHRINKAGE_SAMPLES)``.
    """
    n = int(len(outcome))
    default_fit_bb = DEFAULT_RANK_WEIGHTS["fit"] + DEFAULT_RANK_WEIGHTS["bb"]
    default = {
        "fit": DEFAULT_RANK_WEIGHTS["fit"] / default_fit_bb, "bb": DEFAULT_RANK_WEIGHTS["bb"] / default_fit_bb,
    }
    if n < MIN_CALIBRATION_SAMPLES:
        return {"fit": default["fit"], "bb": default["bb"], "samples": n, "shrinkage": 0.0,
                "status": "insufficient_samples"}

    def z(values: np.ndarray) -> np.ndarray:
        std = float(np.std(values))
        return (values - float(np.mean(values))) / std if std > 0 else np.zeros_like(values)

    design = np.column_stack([z(fit), z(bb)])
    coefficients, _ = nnls(design, z(outcome))
    if coefficients.sum() <= 0:
        learned = default
    else:
        learned = {"fit": coefficients[0] / coefficients.sum(), "bb": coefficients[1] / coefficients.sum()}
    shrink = n / (n + SHRINKAGE_SAMPLES)
    blended = {k: shrink * learned[k] + (1.0 - shrink) * default[k] for k in default}
    return {**blended, "samples": n, "shrinkage": round(shrink, 3), "status": "learned",
            "raw_learned": {k: round(float(v), 3) for k, v in learned.items()}}


def tier_cuts_from_scores(scores: np.ndarray) -> tuple[float, float, float] | None:
    """Tier A = top decile of the pool, B = next 20%, C = next 30% (D below)."""
    if len(scores) < MIN_TIER_SAMPLES:
        return None
    a, b, c = (float(np.clip(np.quantile(scores, q), 1.0, 100.0)) for q in (0.90, 0.70, 0.40))
    if not (a > b > c):
        return None
    return (round(a, 1), round(b, 1), round(c, 1))


def _collect_backtest_rows(
    engine: Any, *, competition: str, seasons: list[int], leagues: list[int] | None,
    min_games: int, max_players_per_league: int, seed: int,
) -> pd.DataFrame:
    stats = engine.data.get("player_stats", pd.DataFrame())
    if stats.empty:
        return pd.DataFrame()
    competition = normalize_competition(competition)
    from basketball_ai.scenarios.scouting_report import skill_grades  # local: avoids a circular import

    frame = stats.copy()
    frame["_year"] = frame["season"].map(_year)
    frame["_league"] = frame["league_id"].map(_to_int)
    frame["_comp"] = frame["competition"].map(normalize_competition)
    frame = frame[frame["_comp"] == competition]
    rng = np.random.default_rng(seed)
    meta = engine.data.get("player_dict", {}) or {}
    rows: list[dict[str, Any]] = []
    for season in seasons:
        season_frame = frame[frame["_year"] == season]
        league_ids = sorted(set(season_frame["_league"].dropna()))
        if leagues:
            league_ids = [lid for lid in league_ids if lid in set(leagues)]
        for league_id in league_ids:
            pool = season_frame[season_frame["_league"] == league_id]
            pool = pool[pd.to_numeric(pool.get("games_played"), errors="coerce").fillna(0) >= min_games]
            pool = pool.drop_duplicates("player_id")
            if pool.empty:
                continue
            distributions = engine._scouting_distributions(league_id, competition, season, min_games=min_games)
            if len(pool) > max_players_per_league:
                pool = pool.iloc[rng.choice(len(pool), size=max_players_per_league, replace=False)]
            for record in pool.to_dict("records"):
                global_id = str((meta.get(_to_int(record["player_id"])) or {}).get("global_id") or "").strip()
                if not global_id:
                    continue
                grades = skill_grades(record, distributions)
                if not grades:
                    continue
                fit = 100.0 * float(np.mean([g["percentile"] for g in grades.values()]))
                bb_now = engine._bb_rating_outcome_for_season(global_id, league_id, season, competition)
                bb_next = engine._bb_rating_outcome_for_season(global_id, league_id, season + 1, competition)
                if bb_now is None or bb_next is None:
                    continue
                rows.append({
                    "season": season, "league_id": league_id, "fit": fit, "bb": float(bb_now),
                    "outcome": float(bb_next),
                })
    return pd.DataFrame(rows)


def calibrate_scouting(
    engine: Any, *, competition: str, seasons: list[int], leagues: list[int] | None = None,
    min_games: int = 10, max_players_per_league: int = 150, seed: int = 7,
) -> dict[str, Any]:
    """Backtest the scouting components and return a serialisable calibration.

    ``seasons`` are source seasons: each is scored in S and judged on the
    observed BB-Rating of S+1 (same league and competition), so only players
    who stayed in the league contribute and no future data leaks into S.
    """
    rows = _collect_backtest_rows(
        engine, competition=competition, seasons=sorted(set(seasons)), leagues=leagues,
        min_games=min_games, max_players_per_league=max_players_per_league, seed=seed,
    )
    report: dict[str, Any] = {
        "competition": normalize_competition(competition), "seasons": sorted(set(seasons)),
        "samples": int(len(rows)), "method": "next_season_bb_rating_backtest",
        "pred_weight_note": "BB Prediction weight kept at default: historical out-of-sample predictions are not stored.",
    }
    default_weights = dict(DEFAULT_RANK_WEIGHTS)
    if rows.empty:
        return {**report, "rank_weights": default_weights, "tier_cuts": list(DEFAULT_TIER_CUTS),
                "status": "no_data", "suggested": {}, "component_spearman": {}, "tier_precision": []}
    fit = rows["fit"].to_numpy(dtype=float)
    bb = rows["bb"].to_numpy(dtype=float)
    outcome = rows["outcome"].to_numpy(dtype=float)
    learned = learn_weights(fit, bb, outcome)
    pred = DEFAULT_RANK_WEIGHTS["pred"]
    rank_weights = {"fit": learned["fit"] * (1 - pred), "bb": learned["bb"] * (1 - pred), "pred": pred}
    blended = (rank_weights["fit"] * fit + rank_weights["bb"] * bb) / (rank_weights["fit"] + rank_weights["bb"])
    cuts = tier_cuts_from_scores(blended) or DEFAULT_TIER_CUTS
    cut_status = "calibrated" if cuts != DEFAULT_TIER_CUTS else "default_heuristic"

    success_line = float(np.quantile(outcome, 0.65))
    labels = np.where(blended >= cuts[0], "A_obiettivo", np.where(
        blended >= cuts[1], "B_opzione_forte", np.where(blended >= cuts[2], "C_da_monitorare", "D_profondita")))
    tier_precision = []
    for tier in ("A_obiettivo", "B_opzione_forte", "C_da_monitorare", "D_profondita"):
        mask = labels == tier
        if mask.sum() == 0:
            continue
        tier_precision.append({
            "tier": tier, "players": int(mask.sum()),
            "hit_rate_top_35pct_next_season": round(float(np.mean(outcome[mask] >= success_line)), 3),
            "mean_next_season_bb_rating": round(float(np.mean(outcome[mask])), 1),
        })
    return {
        **report,
        "status": learned["status"] if learned["status"] != "learned" else "calibrated",
        "rank_weights": {k: round(float(v), 4) for k, v in rank_weights.items()},
        "weight_learning": {k: v for k, v in learned.items() if k not in {"fit", "bb"}},
        "tier_cuts": list(cuts), "tier_cuts_status": cut_status,
        "suggested": {
            "rank.fit": round(float(rank_weights["fit"]), 4), "rank.bb": round(float(rank_weights["bb"]), 4),
            "rank.pred": round(float(rank_weights["pred"]), 4),
            "tier.a": float(cuts[0]), "tier.b": float(cuts[1]), "tier.c": float(cuts[2]),
        } if learned["status"] == "learned" else {},
        "component_spearman": {
            "fit_vs_next_bb_rating": spearman(fit, outcome),
            "observed_bb_vs_next_bb_rating": spearman(bb, outcome),
            "blend_vs_next_bb_rating": spearman(blended, outcome),
        },
        "tier_precision": tier_precision,
    }


__all__ = [
    "DEFAULT_RANK_WEIGHTS", "DEFAULT_TIER_CUTS", "calibrate_scouting",
    "learn_weights", "spearman", "tier_cuts_from_scores",
]
