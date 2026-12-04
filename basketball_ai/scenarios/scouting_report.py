"""Scouting report layer: how a professional scout would read the data we have.

Everything here is derived from observed statistics, listed anatomy/age and the
BB-Rating history. Nothing assumes data we do not hold (salaries, injuries,
contracts, availability). Grades follow the 20-80 scouting scale, expressed as
league-relative percentiles of the same season and competition.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

from basketball_ai.data.loader import _to_int
from basketball_ai.scenarios.chat_common import _finite, _year
from basketball_ai.scenarios.scouting_archetypes import ARCHETYPE_METRICS
from basketball_ai.scenarios.scouting_config import ScoutingConfig, ScoutingParams
from basketball_ai.utils.competitions import normalize_competition

#: Skill pillars and the metrics behind them. Negative weights reward low values.
PILLARS: dict[str, dict[str, float]] = {
    "scoring": {"points": 0.40, "ts_pct": 0.35, "usg_pct": 0.25},
    "shooting": {"three_point_pct": 0.40, "three_point_attempts": 0.30, "ft_pct": 0.30},
    "playmaking": {"assists": 0.35, "ast_pct": 0.40, "tov_pct": -0.25},
    "rebounding": {"rebounds": 0.50, "oreb": 0.25, "dreb": 0.25},
    "defense": {"dbpm": 0.35, "steals": 0.25, "blocks": 0.25, "fouls": -0.15},
    "impact": {"bpm": 0.50, "net_rtg_diff": 0.25, "rating": 0.25},
}
PILLAR_LABELS = {
    "scoring": "realizzazione", "shooting": "tiro", "playmaking": "creazione di gioco",
    "rebounding": "rimbalzi", "defense": "difesa", "impact": "impatto",
}

#: Typical listed height (cm) by primary position, used only to say whether a
#: player is small, average or big *for the position*.
POSITION_HEIGHT_CM = {"PG": 188.0, "SG": 195.0, "SF": 202.0, "PF": 207.0, "C": 211.0}
HEIGHT_TOLERANCE_CM = 5.0

MAJOR_FLAGS = {
    "campione_ridotto", "minutaggio_basso", "una_sola_stagione", "possibile_regressione",
}
FLAG_TEXT = {
    "campione_ridotto": "poche partite giocate: le statistiche sono poco stabili",
    "minutaggio_basso": "minutaggio basso: rendimento da verificare su carichi maggiori",
    "una_sola_stagione": "una sola stagione osservata: nessuna conferma nel tempo",
    "possibile_regressione": "stagione molto sopra la sua media storica: rischio di ritorno verso la media",
    "efficienza_bassa_con_alto_usage": "usage alto con efficienza sotto la media: volume non efficiente",
    "eta_non_disponibile": "età non disponibile: non è possibile valutare il potenziale",
}


def grade_20_80(percentile: float | None) -> int | None:
    """Map a 0-1 percentile onto the 20-80 scale, in steps of 5."""
    if percentile is None or not np.isfinite(percentile):
        return None
    raw = 20.0 + 60.0 * float(np.clip(percentile, 0.0, 1.0))
    return int(round(raw / 5.0) * 5)


def percentile_in(sorted_values: np.ndarray, value: Any) -> float | None:
    """Mid-rank percentile of *value* inside a pre-sorted array."""
    number = _finite(value, float("nan"))
    if sorted_values is None or len(sorted_values) == 0 or not np.isfinite(number):
        return None
    left = int(np.searchsorted(sorted_values, number, side="left"))
    right = int(np.searchsorted(sorted_values, number, side="right"))
    return float((left + right) / 2.0 / len(sorted_values))


def skill_grades(record: dict[str, Any], distributions: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    """Grade each pillar from league-relative percentiles; missing metrics are skipped."""
    grades: dict[str, dict[str, Any]] = {}
    for pillar, metrics in PILLARS.items():
        weighted = 0.0
        total = 0.0
        used = 0
        for metric, weight in metrics.items():
            pct = percentile_in(distributions.get(metric), record.get(metric))
            if pct is None:
                continue
            if weight < 0:
                pct = 1.0 - pct
            weighted += pct * abs(weight)
            total += abs(weight)
            used += 1
        if used == 0 or total <= 0:
            continue
        percentile = weighted / total
        grades[pillar] = {
            "grade": grade_20_80(percentile),
            "percentile": round(percentile, 3),
            "metrics_used": used,
            "metrics_defined": len(metrics),
        }
    return grades


def age_stage(age: int | None, cuts: tuple[int, int, int, int] = (21, 24, 29, 33)) -> str | None:
    if age is None:
        return None
    if age <= cuts[0]:
        return "prospect"
    if age <= cuts[1]:
        return "in_sviluppo"
    if age <= cuts[2]:
        return "prime"
    if age <= cuts[3]:
        return "veterano"
    return "fine_carriera"


def physical_profile(position: str | None, height_cm: Any, weight_kg: Any) -> dict[str, Any]:
    tokens = [t.strip() for t in str(position or "").upper().replace("-", "/").split("/") if t.strip()]
    primary = next((t for t in tokens if t in POSITION_HEIGHT_CM), None)
    height = _finite(height_cm, float("nan"))
    weight = _finite(weight_kg, float("nan"))
    profile: dict[str, Any] = {
        "height_cm": round(height, 0) if np.isfinite(height) and height > 0 else None,
        "weight_kg": round(weight, 0) if np.isfinite(weight) and weight > 0 else None,
        "size_for_position": None,
        "height_vs_position_cm": None,
    }
    if primary and profile["height_cm"] is not None:
        diff = float(profile["height_cm"]) - POSITION_HEIGHT_CM[primary]
        profile["height_vs_position_cm"] = round(diff, 0)
        profile["size_for_position"] = (
            "piccolo_per_il_ruolo" if diff < -HEIGHT_TOLERANCE_CM
            else "grande_per_il_ruolo" if diff > HEIGHT_TOLERANCE_CM
            else "nella_media"
        )
    return profile


def trajectory(history: Iterable[tuple[int, float]]) -> dict[str, Any]:
    """Observed BB-Rating trend (points per season) from the available seasons."""
    points = sorted({int(year): float(score) for year, score in history}.items())
    out: dict[str, Any] = {
        "seasons": [{"season": year, "bb_rating": round(score, 1)} for year, score in points],
        "seasons_observed": len(points),
        "slope_per_season": None,
        "last_change": None,
        "label": "non_valutabile",
    }
    if len(points) >= 2:
        years = np.array([p[0] for p in points], dtype=float)
        scores = np.array([p[1] for p in points], dtype=float)
        out["slope_per_season"] = round(float(np.polyfit(years, scores, 1)[0]), 2)
        out["last_change"] = round(float(scores[-1] - scores[-2]), 1)
        slope = out["slope_per_season"]
        out["label"] = "in_crescita" if slope >= 1.5 else "in_calo" if slope <= -1.5 else "stabile"
    return out


def reliability_flags(
    *, games: float, minutes: float, history_scores: list[float],
    age: int | None, usage_percentile: float | None, ts_percentile: float | None,
    min_games: float = 15, min_minutes: float = 15.0, regression_delta: float = 8.0,
    high_usage: float = 0.80, low_efficiency: float = 0.50,
) -> list[str]:
    flags: list[str] = []
    if games < min_games:
        flags.append("campione_ridotto")
    if minutes < min_minutes:
        flags.append("minutaggio_basso")
    if len(history_scores) < 2:
        flags.append("una_sola_stagione")
    else:
        prior = float(np.mean(history_scores[:-1]))
        if history_scores[-1] - prior >= regression_delta:
            flags.append("possibile_regressione")
    if (
        usage_percentile is not None and ts_percentile is not None
        and usage_percentile >= high_usage and ts_percentile < low_efficiency
    ):
        flags.append("efficienza_bassa_con_alto_usage")
    if age is None:
        flags.append("eta_non_disponibile")
    return flags


def recommendation_tier(
    score: float, flags: list[str], cuts: tuple[float, float, float] = (75.0, 65.0, 55.0)
) -> str:
    """Transparent tiering: score bands, one step down if a major flag applies."""
    levels = ["A_obiettivo", "B_opzione_forte", "C_da_monitorare", "D_profondita"]
    index = 0 if score >= cuts[0] else 1 if score >= cuts[1] else 2 if score >= cuts[2] else 3
    if any(flag in MAJOR_FLAGS for flag in flags):
        index = min(index + 1, len(levels) - 1)
    return levels[index]


def projected_role(translated_rating: float | None, rotation: list[float]) -> dict[str, Any]:
    """Where the player would sit in the target team's observed rotation."""
    if translated_rating is None or not rotation:
        return {"status": "non_disponibile", "role": None}
    top = sorted(rotation, reverse=True)[:8]
    rank = 1 + sum(1 for value in top if value > translated_rating)
    role = "starter_level" if rank <= 5 else "rotazione" if rank <= 8 else "profondita"
    return {
        "status": "stimato",
        "role": role,
        "rotation_rank": int(rank),
        "rotation_players_considered": len(top),
        "enters_top_8_rotation": bool(rank <= 8),
    }


def role_range(
    translated: float | None, half_width: float | None, rotation: list[float]
) -> dict[str, Any] | None:
    """Projected role under a pessimistic / expected / optimistic translation."""
    if translated is None or half_width is None or not rotation:
        return None
    return {
        "pessimistico": projected_role(translated - half_width, rotation).get("role"),
        "atteso": projected_role(translated, rotation).get("role"),
        "ottimistico": projected_role(translated + half_width, rotation).get("role"),
    }


def archetype_scores_in(record: dict[str, Any], distributions: dict[str, np.ndarray]) -> dict[str, float]:
    """Archetype strength (0-100) of a stat line against a given league's distributions."""
    scores: dict[str, float] = {}
    for label, metrics in ARCHETYPE_METRICS.items():
        weighted = 0.0
        total = 0.0
        for metric, weight in metrics.items():
            pct = percentile_in(distributions.get(metric), record.get(metric))
            if pct is None:
                continue
            weighted += (1.0 - pct if weight < 0 else pct) * abs(weight)
            total += abs(weight)
        if total > 0:
            scores[label] = 100.0 * weighted / total
    return scores


def similarity_to_pool(
    target: np.ndarray, matrix: np.ndarray, min_common: int = 6
) -> np.ndarray:
    """1 - mean absolute percentile gap over metrics both sides have (NaN if too few)."""
    diff = np.abs(matrix - target[None, :])
    common = np.isfinite(diff).sum(axis=1)
    mean_gap = np.where(common >= min_common, np.nanmean(np.where(np.isfinite(diff), diff, np.nan), axis=1), np.nan)
    return 1.0 - mean_gap


def need_alignment(archetype_scores: dict[str, float], needs: list[dict[str, Any]]) -> float | None:
    """Candidate strength on the archetypes the roster lacks, weighted by need."""
    weighted = 0.0
    total = 0.0
    for need in needs:
        score = archetype_scores.get(str(need.get("archetype")))
        weight = _finite(need.get("need_score"), 0.0)
        if score is None or weight <= 0:
            continue
        weighted += weight * float(score)
        total += weight
    return None if total <= 0 else weighted / total


def summary_it(
    *, name: str, grades: dict[str, dict[str, Any]], stage: str | None, trend: dict[str, Any],
    flags: list[str], tier: str, role: dict[str, Any] | None,
    comparables: list[dict[str, Any]] | None = None,
) -> list[str]:
    lines: list[str] = []
    ranked = sorted(
        ((pillar, data["grade"]) for pillar, data in grades.items() if data.get("grade") is not None),
        key=lambda item: item[1], reverse=True,
    )
    strengths = [f"{PILLAR_LABELS[p]} ({g})" for p, g in ranked if g >= 60][:3]
    weaknesses = [f"{PILLAR_LABELS[p]} ({g})" for p, g in reversed(ranked) if g <= 40][:2]
    if strengths:
        lines.append("Punti di forza: " + ", ".join(strengths) + " (scala 20-80, relativa alla lega).")
    if weaknesses:
        lines.append("Punti deboli: " + ", ".join(weaknesses) + ".")
    if stage:
        label = {
            "prospect": "prospect (≤21 anni)", "in_sviluppo": "in sviluppo (22-24)",
            "prime": "nel pieno della carriera (25-29)", "veterano": "veterano (30-33)",
            "fine_carriera": "a fine carriera (34+)",
        }[stage]
        trend_text = {"in_crescita": "in crescita", "in_calo": "in calo", "stabile": "stabile"}.get(trend.get("label"))
        lines.append(f"Fase: {label}" + (f", rendimento osservato {trend_text}." if trend_text else "."))
    if role and role.get("role"):
        role_text = {
            "starter_level": "da quintetto base", "rotazione": "da rotazione", "profondita": "da fondo rotazione",
        }[role["role"]]
        lines.append(f"Nella squadra target: livello {role_text} (stima su rendimento tradotto).")
    if comparables:
        lines.append("Giocatori simili nella sua lega: " + ", ".join(c["player"] for c in comparables) + ".")
    for flag in flags:
        lines.append("Attenzione: " + FLAG_TEXT[flag] + ".")
    lines.append(f"Valutazione: {tier.replace('_', ' ')}.")
    return lines


class ScoutingReportMixin:
    """Enrich scouting candidates with a scout-style report (used by ChatScenarioEngine)."""

    _SCOUTING_DISTRIBUTION_METRICS = sorted(
        {m for metrics in PILLARS.values() for m in metrics}
        | {m for metrics in ARCHETYPE_METRICS.values() for m in metrics}
    )
    _SIMILARITY_METRICS = sorted({m for metrics in PILLARS.values() for m in metrics})

    def _scouting_params(self, league_id: Any = None, competition: str | None = None) -> ScoutingParams:
        """Configuration for a league/competition: saved config if any, else the defaults.

        ``scouting_config`` may be a ``ScoutingConfig`` (fixed, used for previews and
        tests) or a ``ScoutingConfigStore`` (re-read when the file changes on disk).
        """
        source = self.__dict__.get("scouting_config")
        if source is None:
            config = ScoutingConfig()
        elif isinstance(source, ScoutingConfig):
            config = source
        else:
            config = source.load()
        league_key = self._league_key(league_id) if league_id is not None else None
        return config.resolve(league_key, competition)

    def _scouting_profile_matrix(
        self, league_id: int, competition: str, season: int, min_games: int = 5
    ) -> tuple[pd.DataFrame, np.ndarray, list[str]] | None:
        """Per-player percentile vectors (sign-adjusted) used to find comparable players."""
        cache = self.__dict__.setdefault("_scouting_profile_cache", {})
        key = (_to_int(league_id), normalize_competition(competition), int(season), int(min_games))
        if key in cache:
            return cache[key]
        stats = self.data.get("player_stats", pd.DataFrame())
        result = None
        if isinstance(stats, pd.DataFrame) and not stats.empty and {
            "league_id", "season", "competition", "player_id"
        }.issubset(stats.columns):
            pool = stats[
                (stats["league_id"].map(_to_int) == key[0])
                & (stats["competition"].map(normalize_competition) == key[1])
                & (stats["season"].map(_year) == key[2])
            ]
            if "games_played" in pool.columns:
                pool = pool[pd.to_numeric(pool["games_played"], errors="coerce").fillna(0) >= min_games]
            pool = pool.drop_duplicates("player_id").reset_index(drop=True)
            columns = []
            signs = {m: w for metrics in PILLARS.values() for m, w in metrics.items()}
            usable = [m for m in self._SIMILARITY_METRICS if m in pool.columns]
            if len(pool) >= 10 and usable:
                for metric in usable:
                    values = pd.to_numeric(pool[metric], errors="coerce")
                    pct = values.rank(pct=True, method="average").to_numpy(dtype=float)
                    columns.append(1.0 - pct if signs.get(metric, 1.0) < 0 else pct)
                result = (pool, np.column_stack(columns), usable)
        cache[key] = result
        return result

    def _scouting_comparables(
        self, player_id: Any, league_id: Any, competition: str, season: int, position: str | None,
        k: int = 3, min_games: int = 5,
    ) -> list[dict[str, Any]]:
        """Most similar players in the candidate's own league (same season, percentile profile)."""
        if k <= 0:
            return []
        built = self._scouting_profile_matrix(league_id, competition, season, min_games=min_games)
        if built is None:
            return []
        pool, matrix, usable = built
        pid = _to_int(player_id)
        ids = pool["player_id"].map(_to_int)
        own = np.where(ids.to_numpy() == pid)[0]
        if len(own) == 0:
            return []
        scores = similarity_to_pool(matrix[own[0]], matrix)
        scores[own[0]] = np.nan
        meta = self.data.get("player_dict", {}) or {}
        primary = str(position or "").upper().replace("-", "/").split("/")[0].strip()
        order = [i for i in np.argsort(-np.nan_to_num(scores, nan=-1.0)) if np.isfinite(scores[i])]
        same_position = [
            i for i in order
            if primary and primary in str((meta.get(ids.iloc[i]) or {}).get("position", "")).upper()
        ]
        chosen = (same_position if len(same_position) >= k else order)[:k]
        team_dict = self.data.get("team_dict", {}) or {}
        out = []
        for i in chosen:
            row = pool.iloc[i]
            info = meta.get(ids.iloc[i]) or {}
            out.append({
                "player": str(info.get("name", f"Player {ids.iloc[i]}")),
                "team": str((team_dict.get(_to_int(row.get("team_id"))) or {}).get("name", "")) or None,
                "position": info.get("position"),
                "similarity": round(100.0 * float(scores[i]), 0),
            })
        return out

    def _scouting_distributions(
        self, league_id: int, competition: str, season: int, min_games: int = 5
    ) -> dict[str, np.ndarray]:
        cache = self.__dict__.setdefault("_scouting_dist_cache", {})
        key = (_to_int(league_id), normalize_competition(competition), int(season), int(min_games))
        if key in cache:
            return cache[key]
        stats = self.data.get("player_stats", pd.DataFrame())
        result: dict[str, np.ndarray] = {}
        if isinstance(stats, pd.DataFrame) and not stats.empty and {
            "league_id", "season", "competition", "player_id"
        }.issubset(stats.columns):
            pool = stats[
                (stats["league_id"].map(_to_int) == key[0])
                & (stats["competition"].map(normalize_competition) == key[1])
                & (stats["season"].map(_year) == key[2])
            ]
            if "games_played" in pool.columns:
                pool = pool[pd.to_numeric(pool["games_played"], errors="coerce").fillna(0) >= min_games]
            pool = pool.drop_duplicates("player_id")
            for metric in self._SCOUTING_DISTRIBUTION_METRICS:
                if metric in pool.columns:
                    values = pd.to_numeric(pool[metric], errors="coerce").dropna().to_numpy(dtype=float)
                    if len(values) >= 10:
                        result[metric] = np.sort(values)
        cache[key] = result
        return result

    def _scouting_translation(
        self, candidate_league: int, team_league: int, competition: str, season: int, rating: float,
        params: ScoutingParams | None = None,
    ) -> tuple[float, dict[str, Any]]:
        """Translate a source-league rating into the target league (internal 0-10 scale).

        Samples are same-player season-to-season deltas for moves between the two
        leagues, in both directions (a move the other way counts with the sign
        flipped), shrunk toward the league-quality prior when few. The spread of
        the deltas gives a band used to show the projected role range.
        """
        if _to_int(candidate_league) == _to_int(team_league):
            return rating, {"status": "same_league", "direction": "neutral", "samples": 0}
        forward = self._transfer_samples(candidate_league, team_league, competition, competition, season)
        backward = [-d for d in self._transfer_samples(team_league, candidate_league, competition, competition, season)]
        samples = forward + backward
        params = params or self._scouting_params(team_league, competition)
        prior = self._league_quality_fallback(candidate_league, team_league, step=float(params["translation.tier_step"]))
        if samples:
            values = np.asarray(samples, dtype=float)
            empirical = float(np.median(values))
            shrink = float(params["translation.shrink_samples"])
            weight = len(samples) / (len(samples) + shrink)
            delta = empirical * weight + prior * (1.0 - weight)
            method = "empirical_cross_league_transition"
            if len(samples) >= 4:
                q25, q75 = np.quantile(values, [0.25, 0.75])
                half_width = max(float(q75 - q25) / 2.0, 0.3)
            else:
                half_width = 0.8
        else:
            delta = prior
            method = "league_quality_prior"
            half_width = 1.0
        direction = "downgrade" if delta < -0.15 else "upgrade" if delta > 0.15 else "neutral"
        confidence = "alta" if len(samples) >= 30 else "media" if len(samples) >= 10 else "bassa"
        return float(np.clip(rating + delta, 0.0, 10.0)), {
            "status": "translated", "method": method, "direction": direction, "samples": len(samples),
            "samples_both_directions": {"verso_la_lega_target": len(forward), "dalla_lega_target": len(backward)},
            "confidence": confidence, "_half_width": half_width,
        }

    def _scouting_enrich(
        self,
        candidates: list[dict[str, Any]],
        *,
        competition: str,
        season: int,
        team_id: int | None = None,
        team_league: int | None = None,
        roster_needs: list[dict[str, Any]] | None = None,
    ) -> None:
        """Attach ``scouting_report`` to every candidate row in place and drop private ids."""
        competition = normalize_competition(competition)
        rotation: list[float] = []
        if team_id is not None and team_league is not None:
            rotation = [r for _, r in self._rotation_ratings(team_id, team_league, competition, season)]
        for row in candidates:
            pid = row.pop("_player_id", None)
            league_id = row.pop("_league_id", None)
            if pid is None or league_id is None:
                continue
            meta = (self.data.get("player_dict", {}) or {}).get(_to_int(pid), {}) or {}
            params = self._scouting_params(league_id, competition)
            team_params = self._scouting_params(team_league, competition) if team_league is not None else params
            distributions = self._scouting_distributions(
                league_id, competition, season, min_games=int(params["percentiles.min_games"])
            )
            stats_rows = self._player_rows(pid, league_id, competition, season)
            latest = stats_rows.iloc[-1].to_dict() if not stats_rows.empty else {}
            grades = skill_grades(latest, distributions) if latest else {}

            global_id = str(meta.get("global_id") or "").strip()
            history: list[tuple[int, float]] = []
            if global_id and not stats_rows.empty:
                for year in sorted({int(y) for y in stats_rows["_year"].dropna()})[-4:]:
                    value = self._bb_rating_outcome_for_season(global_id, league_id, year, competition)
                    if value is not None:
                        history.append((year, value))
            trend = trajectory(history)
            age = row.get("age")
            usage_pct = percentile_in(distributions.get("usg_pct"), latest.get("usg_pct")) if latest else None
            ts_pct = percentile_in(distributions.get("ts_pct"), latest.get("ts_pct")) if latest else None
            flags = reliability_flags(
                games=_finite(row.get("games_played"), 0.0), minutes=_finite(row.get("minutes_per_game"), 0.0),
                history_scores=[score for _, score in history], age=age,
                usage_percentile=usage_pct, ts_percentile=ts_pct,
                min_games=params["reliability.min_games"], min_minutes=params["reliability.min_minutes"],
                regression_delta=params["reliability.regression_delta"],
                high_usage=params["reliability.high_usage_percentile"],
                low_efficiency=params["reliability.low_efficiency_percentile"],
            )
            stage = age_stage(age, params.age_cuts)
            upside = None
            if age is not None and age <= params.age_cuts[1] and trend.get("slope_per_season") is not None:
                upside = "alto" if trend["slope_per_season"] >= 1.5 else "medio" if trend["slope_per_season"] >= 0 else "limitato"

            report: dict[str, Any] = {
                "skill_grades_20_80": grades,
                "age_stage": stage,
                "development_upside": upside,
                "physical": physical_profile(row.get("position"), meta.get("height_cm"), meta.get("weight_kg")),
                "trajectory": trend,
                "floor_ceiling": (
                    {
                        "floor_bb_rating": round(min(score for _, score in history[-3:]), 1),
                        "ceiling_bb_rating": round(max(
                            [score for _, score in history[-3:]]
                            + ([row["bb_prediction_next_season"]] if row.get("bb_prediction_next_season") else [])
                        ), 1),
                        "basis": "minimo e massimo delle ultime 3 stagioni osservate e del BB previsto",
                    } if history else None
                ),
                "reliability_flags": flags,
            }

            role = None
            if team_id is not None and team_league is not None:
                rating_now = _finite(latest.get("rating"), float("nan")) if latest else float("nan")
                translated, translation = (
                    self._scouting_translation(league_id, team_league, competition, season, rating_now, team_params)
                    if np.isfinite(rating_now) else (None, {"status": "non_disponibile"})
                )
                role = projected_role(translated, rotation)
                half_width = translation.pop("_half_width", None)
                team_block: dict[str, Any] = {"translation": translation, "projected_role": role}
                band = role_range(translated, half_width, rotation)
                if band is not None:
                    team_block["projected_role_range"] = band
                archetype_scores = {
                    item["archetype"]: float(item["score"]) for item in row.get("archetype_profiles", [])
                }
                alignment_status = "indicativo_senza_complementarita"
                if roster_needs and _to_int(league_id) != _to_int(team_league) and latest:
                    # A candidate from another league is re-graded against the *target*
                    # league's distributions: the roster gap is expressed in that scale.
                    target_distributions = self._scouting_distributions(
                        team_league, competition, season, min_games=int(team_params["percentiles.min_games"])
                    )
                    regraded = archetype_scores_in(latest, target_distributions)
                    if regraded:
                        archetype_scores = regraded
                        alignment_status = "ricalcolato_sulla_lega_della_squadra"
                if roster_needs and row.get("team_fit_score") is None:
                    alignment = need_alignment(archetype_scores, roster_needs)
                    team_block["need_alignment"] = (
                        {"score": round(alignment, 1), "status": alignment_status}
                        if alignment is not None else None
                    )
                alignment_value = (
                    row.get("team_fit_score")
                    if row.get("team_fit_score") is not None
                    else (team_block.get("need_alignment") or {}).get("score")
                )
                base_score = _finite(row.get("ranking_score"), _finite(row.get("fit_score"), 50.0))
                opportunity = team_params.role_opportunity.get((role or {}).get("role"), 50.0)
                weights = team_params.team_weights
                parts = [(weights["ranking"], base_score), (weights["opportunity"], opportunity)]
                if alignment_value is not None:
                    parts.append((weights["alignment"], float(alignment_value)))
                team_block["team_ranking_score"] = round(
                    sum(w * v for w, v in parts) / sum(w for w, _ in parts), 1
                )
                report["for_team"] = team_block
            score_for_tier = (
                report.get("for_team", {}).get("team_ranking_score")
                if "for_team" in report else _finite(row.get("ranking_score"), _finite(row.get("fit_score"), 50.0))
            )
            tier = recommendation_tier(_finite(score_for_tier, 50.0), flags, team_params.tier_cuts)
            report["tier"] = tier
            report["comparables"] = self._scouting_comparables(
                pid, league_id, competition, season, row.get("position"),
                k=int(params["comparables.count"]), min_games=int(params["percentiles.min_games"]),
            )
            report["summary"] = summary_it(
                name=str(row.get("player", "")), grades=grades, stage=stage, trend=trend,
                flags=flags, tier=tier, role=role, comparables=report["comparables"],
            )
            row["scouting_report"] = report
