"""Causal cohort-panel builders and refreshers (team switch, teammate exposure/exit, roster context).

Split out of ``chat_scenario_engine`` so the panel construction lives in one
place; ``ChatScenarioEngine`` inherits it as a mixin.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text


from basketball_ai.utils.competitions import normalize_competition
from basketball_ai.scenarios.causal_attribution import (
    persist_causal_panel,
)
from basketball_ai.scenarios.chat_common import (  # noqa: F401
    _PLAYER_METRICS,
    _TEAM_METRICS,
    _STYLE_BOUNDS,
    _finite,
    _ratio,
    _year,
    _nullable_int,
    _nullable_year,
    _serialise,
    _confidence,
    _bb_rating_contribution_decomposition,
)


#: A teammate counts toward exit/arrival exposure only if part of the rotation:
#: at least this many games and minutes per game, and among the top N by minutes.
TEAMMATE_EXIT_ROTATION_SIZE = 9
TEAMMATE_EXIT_ROTATION_MIN_GAMES = 10
TEAMMATE_EXIT_ROTATION_MIN_MINUTES = 12.0


class CausalPanelBuilderMixin:
    """Causal cohort-panel builders and refreshers used by ChatScenarioEngine."""

    def _causal_data_funnel(self, source_league, competition, through_season: int) -> dict[str, Any]:
        """Where rows are lost before any causal gate: identity, rating, history, teams.

        Counts are player-seasons (``*_rows``) or distinct players/teams, in the
        order a cohort needs them. The numbers explain *why* a league/competition
        cannot reach the support gates, without changing any gate.
        """
        frame = self.data.get("player_stats", pd.DataFrame())
        players_frame = self.data.get("players", pd.DataFrame())
        league_id = _nullable_int(source_league)
        competition_key = normalize_competition(competition)
        funnel: dict[str, Any] = {
            "league_key": str(self._league_key(source_league) or "").strip().upper(),
            "competition": competition_key,
            "through_season": int(through_season),
        }
        stages: list[dict[str, Any]] = []

        def stage(name: str, rows: int | None = None, players: int | None = None, note: str | None = None) -> None:
            item: dict[str, Any] = {"stage": name}
            if rows is not None:
                item["rows"] = int(rows)
            if players is not None:
                item["players"] = int(players)
            if note:
                item["note"] = note
            stages.append(item)

        funnel["stages"] = stages
        required = {"player_id", "season", "league_id", "competition", "team_id"}
        if not isinstance(frame, pd.DataFrame) or frame.empty or not required.issubset(frame.columns):
            stage("player_stats_unavailable", rows=0)
            return funnel
        work = frame[
            (frame["league_id"].map(_nullable_int) == league_id)
            & (frame["competition"].map(normalize_competition) == competition_key)
        ].copy()
        work["_year"] = work["season"].map(_nullable_year)
        work = work[work["_year"].notna() & (work["_year"] <= int(through_season))].copy()
        work["_year"] = work["_year"].astype(int)
        stage("player_season_rows", rows=len(work), players=work["player_id"].nunique())
        if work.empty:
            return funnel

        id_to_global: dict[int, str] = {}
        if isinstance(players_frame, pd.DataFrame) and {"id", "global_id"}.issubset(players_frame.columns):
            for record in players_frame[["id", "global_id"]].to_dict("records"):
                local = _nullable_int(record.get("id"))
                canonical = str(record.get("global_id") or "").strip()
                if local is not None and canonical and canonical.lower() not in {"nan", "none", "null"}:
                    id_to_global[local] = canonical
        work["_global"] = work["player_id"].map(_nullable_int).map(id_to_global)
        if "global_id" in work.columns:
            work["_global"] = work["_global"].fillna(work["global_id"].fillna("").astype(str).str.strip())
        work["_global"] = work["_global"].fillna("").astype(str).str.strip()
        work = work[work["_global"].ne("")]
        stage("with_canonical_identity", rows=len(work), players=work["_global"].nunique())
        work["_team"] = work["team_id"].map(_nullable_int)
        work = work[work["_team"].notna()]
        stage("with_team", rows=len(work), players=work["_global"].nunique())
        if "games_played" in work.columns:
            games = pd.to_numeric(work["games_played"], errors="coerce").fillna(0)
            work = work[games >= 10]
            stage("with_at_least_10_games", rows=len(work), players=work["_global"].nunique())
        work = work.sort_values(["_global", "_year"]).drop_duplicates(["_global", "_year"], keep="last")

        ratings: dict[tuple[str, int], bool] = {}

        def rated(global_id: str, year: int) -> bool:
            key = (global_id, year)
            if key not in ratings:
                try:
                    ratings[key] = self._bb_rating_outcome_for_season(global_id, source_league, year, competition_key) is not None
                except (ValueError, KeyError, TypeError, RuntimeError):
                    ratings[key] = False
            return ratings[key]

        work["_rated"] = [rated(g, y) for g, y in zip(work["_global"], work["_year"])]
        rated_rows = work[work["_rated"]]
        stage("with_usable_bb_rating", rows=len(rated_rows), players=rated_rows["_global"].nunique(),
              note="BB-Rating mancante o di qualità insufficiente esclude la stagione")

        lookup = {(g, y): (t, True) for g, y, t in zip(rated_rows["_global"], rated_rows["_year"], rated_rows["_team"])}
        pair_rows, switch_rows, stay_rows = [], [], []
        triples = quads = 0
        for (g, y), (team, _) in lookup.items():
            nxt = lookup.get((g, y + 1))
            if nxt is None:
                continue
            pair_rows.append((g, y + 1))
            (switch_rows if nxt[0] != team else stay_rows).append((g, y + 1, team, nxt[0]))
            if (g, y - 1) in lookup:
                triples += 1
                if (g, y - 2) in lookup:
                    quads += 1
        stage("rated_in_two_consecutive_seasons", rows=len(pair_rows), players=len({g for g, _ in pair_rows}),
              note="transizioni candidate t-1 → t")
        stage("rated_in_three_consecutive_seasons", rows=triples, note="serve per il placebo pre-trend (t-2 → t-1)")
        stage("rated_in_four_consecutive_seasons", rows=quads, note="serve per la covariata pre-trend (t-3 → t-2)")
        stage("team_switch_transitions", rows=len(switch_rows), players=len({r[0] for r in switch_rows}))
        stage("stable_team_transitions", rows=len(stay_rows), players=len({r[0] for r in stay_rows}))
        funnel["switch_distinct_source_teams"] = len({r[2] for r in switch_rows})
        funnel["switch_distinct_destination_teams"] = len({r[3] for r in switch_rows})
        funnel["switch_transition_seasons"] = sorted({int(r[1]) for r in switch_rows})
        funnel["distinct_teams"] = int(work["_team"].nunique())
        funnel["rated_seasons"] = sorted({int(y) for y in rated_rows["_year"]})
        return funnel

    def _build_team_switch_causal_panel(
        self, source_league, competition, through_season, *,
        include_in_progress_outcome: bool = False,
        expanded_support: bool = True,
    ):
        """Build one latest valid transition per canonical player identity.

        By default (``expanded_support``, shared by serving, persisted refreshes
        and candidate validation) every eligible transition is kept, one row per
        player and transition season, and only the two pre-outcome seasons t-2
        and t-1 must be at the same team; the t-3 season, when present, only
        feeds the pre-trend covariate. ``expanded_support=False`` restores the
        strict one-row-per-player, three-stable-season panel.

        The default is completed-season-only and is used for persisted refreshes.
        An explicit chat-time request may separately evaluate the current season
        as a provisional cohort with two stable pre-outcome seasons; its older
        pretrend covariate is missing when no earlier season exists. That panel
        must not be persisted or mixed with completed-season outcomes. Treatment
        is an observed team switch, not a player-specific causal effect.
        """
        frame = self.data.get("player_stats", pd.DataFrame()).copy()
        empty = pd.DataFrame()
        required = {"player_id", "season", "league_id", "competition", "team_id"}
        if frame.empty or not required.issubset(frame.columns):
            return empty
        frame["_year"] = frame["season"].map(_nullable_year)
        frame["_league_int"] = frame["league_id"].map(_nullable_int)
        frame["_comp"] = frame["competition"].map(normalize_competition)
        frame = frame[frame["_year"].notna() & frame["_league_int"].notna()].copy()
        if frame.empty:
            return empty
        current_calendar_year = int(pd.Timestamp.utcnow().year)
        outcome_cutoff = min(
            int(through_season),
            current_calendar_year if include_in_progress_outcome else current_calendar_year - 1,
        )
        frame = frame[
            (frame["_league_int"] == _nullable_int(source_league))
            & (frame["_comp"] == normalize_competition(competition))
            & (frame["_year"] <= outcome_cutoff)
        ].copy()
        if frame.empty:
            return empty

        players_frame = self.data.get("players", pd.DataFrame())
        if isinstance(players_frame, pd.DataFrame) and {"id", "global_id"}.issubset(players_frame.columns):
            canonical_columns = ["id", "global_id"] + [column for column in ("birth_date", "age", "position") if column in players_frame.columns]
            canonical = players_frame[canonical_columns].copy()
            canonical["id"] = canonical["id"].map(_nullable_int)
            canonical["global_id"] = canonical["global_id"].fillna("").astype(str).str.strip()
            canonical = canonical[(canonical["id"].notna()) & (canonical["global_id"] != "")].drop_duplicates("id", keep="last")
            identity_map = canonical.set_index("id")["global_id"]
            frame["_global_id"] = frame["player_id"].map(_nullable_int).map(identity_map)
            if "global_id" in frame.columns:
                frame["_global_id"] = frame["_global_id"].fillna(frame["global_id"].fillna("").astype(str).str.strip())
            meta_by_id = canonical.set_index("id").to_dict("index")
        elif "global_id" in frame.columns:
            frame["_global_id"] = frame["global_id"].fillna("").astype(str).str.strip()
            meta_by_id = {}
        else:
            return empty
        frame = frame[frame["_global_id"].fillna("").astype(str).str.strip() != ""].copy()
        frame["_team_int"] = frame["team_id"].map(_nullable_int)
        if frame.empty:
            return empty

        def normalize_team_global(value):
            if value is None or pd.isna(value):
                return ""
            normalized = str(value).strip().casefold()
            return "" if normalized in {"", "nan", "none", "null", "<na>"} else normalized

        team_registry = self.data.get("teams", pd.DataFrame())
        team_global_by_local = {}
        if isinstance(team_registry, pd.DataFrame) and {"id", "global_id"}.issubset(team_registry.columns):
            for team_row in team_registry[["id", "global_id"]].to_dict("records"):
                local_id = _nullable_int(team_row.get("id"))
                global_id_value = normalize_team_global(team_row.get("global_id"))
                if local_id is not None and global_id_value:
                    team_global_by_local[local_id] = global_id_value

        direct_team_global = (
            frame["team_global_id"].map(normalize_team_global)
            if "team_global_id" in frame.columns
            else pd.Series("", index=frame.index, dtype=object)
        )
        frame["_team_global_id"] = direct_team_global.where(
            direct_team_global.ne(""),
            frame["_team_int"].map(team_global_by_local).fillna(""),
        )
        frame["_team_key"] = "local:" + frame["_team_int"].astype("Int64").astype(str)
        has_global_team = frame["_team_global_id"].ne("")
        frame.loc[has_global_team, "_team_key"] = (
            "global:" + frame.loc[has_global_team, "_team_global_id"].astype(str)
        )
        frame.loc[frame["_team_int"].isna() & ~has_global_team, "_team_key"] = ""
        frame = frame[frame["_team_key"].astype(str).str.strip().ne("")].copy()
        if frame.empty:
            return empty

        # Collapse legacy/canonical duplicate IDs and multi-row duplicates to one
        # observed player-season, preferring the row with the greatest minutes.
        if "minutes_per_game" in frame.columns:
            frame["_minutes_sort"] = pd.to_numeric(frame["minutes_per_game"], errors="coerce").fillna(-1)
            frame = frame.sort_values(["_global_id", "_year", "_minutes_sort"], kind="stable")
        else:
            frame = frame.sort_values(["_global_id", "_year"], kind="stable")
        frame = frame.drop_duplicates(["_global_id", "_year"], keep="last")

        team_stats = self.data.get("team_season_stats", pd.DataFrame()).copy()
        if team_stats.empty or not {"team_id", "season", "league_id", "competition"}.issubset(team_stats.columns):
            return empty
        team_stats["_year"] = team_stats["season"].map(_nullable_year)
        team_stats["_team_int"] = team_stats["team_id"].map(_nullable_int)
        team_stats["_league_int"] = team_stats["league_id"].map(_nullable_int)
        team_stats["_comp"] = team_stats["competition"].map(normalize_competition)
        team_identity = pd.Series("", index=team_stats.index, dtype=object)
        for identity_column in ("global_id", "team_global_id"):
            if identity_column in team_stats.columns:
                candidate_identity = team_stats[identity_column].map(normalize_team_global)
                team_identity = team_identity.where(team_identity.ne(""), candidate_identity)
        team_stats["_team_global_id"] = team_identity.where(
            team_identity.ne(""),
            team_stats["_team_int"].map(team_global_by_local).fillna(""),
        )
        team_stats["_team_key"] = "local:" + team_stats["_team_int"].astype("Int64").astype(str)
        has_global_team_stats = team_stats["_team_global_id"].ne("")
        team_stats.loc[has_global_team_stats, "_team_key"] = (
            "global:" + team_stats.loc[has_global_team_stats, "_team_global_id"].astype(str)
        )
        team_stats.loc[
            team_stats["_team_int"].isna() & ~has_global_team_stats, "_team_key"
        ] = ""
        team_stats = team_stats[
            team_stats["_year"].notna()
            & team_stats["_league_int"].notna()
            & team_stats["_team_key"].astype(str).str.strip().ne("")
        ].copy()
        if team_stats.empty:
            return empty
        team_stats = team_stats[
            (team_stats["_league_int"] == _nullable_int(source_league))
            & (team_stats["_comp"] == normalize_competition(competition))
            & (team_stats["_year"] <= outcome_cutoff)
        ].copy()

        def team_strength(team_key, year):
            candidates = team_stats[
                (team_stats["_team_key"].astype(str) == str(team_key))
                & (team_stats["_year"] == year)
            ]
            if candidates.empty:
                return np.nan
            team = candidates.iloc[-1]
            net = _finite(team.get("net_rtg"), np.nan)
            if math.isfinite(net):
                return net
            off = _finite(team.get("offensive_rating"), np.nan)
            defense = _finite(team.get("defensive_rating"), np.nan)
            return off - defense if math.isfinite(off) and math.isfinite(defense) else np.nan

        # Reuse the same in-league/team-season context index as the single-player
        # attribution path. The index is relative to peers in each season, not a
        # BB-Rating value and not an independently causal team-strength measure.
        context_metrics = (
            "offensive_rating", "defensive_rating", "assists_per_game",
            "three_point_attempt_rate", "pace",
        )
        context_by_team_year = {}
        for context_year, peers in team_stats.groupby("_year", sort=True):
            for _, team_row in peers.iterrows():
                values = {metric: _finite(team_row.get(metric), np.nan) for metric in context_metrics}
                if all(not math.isfinite(value) for value in values.values()):
                    continue

                def peer_percentile(metric, value):
                    peer_values = pd.to_numeric(peers.get(metric), errors="coerce").dropna()
                    if peer_values.empty or not math.isfinite(value):
                        return 0.5
                    return float((peer_values <= value).mean())

                offense = peer_percentile("offensive_rating", values["offensive_rating"])
                defense = 1.0 - peer_percentile("defensive_rating", values["defensive_rating"])
                creation = peer_percentile("assists_per_game", values["assists_per_game"])
                spacing = peer_percentile("three_point_attempt_rate", values["three_point_attempt_rate"])
                pace_values = pd.to_numeric(peers.get("pace"), errors="coerce").dropna()
                pace_fit = 0.5
                if not pace_values.empty and math.isfinite(values["pace"]):
                    scale = float(pace_values.std(ddof=0)) or 1.0
                    pace_fit = float(np.clip(
                        1.0 - abs(values["pace"] - float(pace_values.median())) / (2.0 * scale),
                        0.0, 1.0,
                    ))
                context_by_team_year[(
                    str(team_row.get("_team_key", "")), int(context_year)
                )] = float(np.clip(
                    offense * 0.30 + defense * 0.30 + creation * 0.15
                    + spacing * 0.15 + pace_fit * 0.10,
                    0.0, 1.0,
                ))

        def team_context(team_key, year):
            return context_by_team_year.get((str(team_key), int(year)), np.nan)

        def player_age(row, player_id, year):
            direct = _finite(row.get("age"), np.nan)
            if math.isfinite(direct) and 15 <= direct <= 60:
                return direct
            meta = meta_by_id.get(_nullable_int(player_id), {}) if isinstance(meta_by_id, dict) else {}
            direct = _finite(meta.get("age"), np.nan) if isinstance(meta, dict) else np.nan
            if math.isfinite(direct) and 15 <= direct <= 60:
                return direct
            birth = meta.get("birth_date") if isinstance(meta, dict) else None
            try:
                birth_year = pd.to_datetime(birth, errors="raise").year
                age = float(year - birth_year)
                return age if 15 <= age <= 60 else np.nan
            except (TypeError, ValueError, OverflowError):
                return np.nan

        records = []
        rating_cache: dict[tuple[str, int], Any] = {}

        def rated(global_id_value, year_value):
            key = (str(global_id_value), int(year_value))
            if key not in rating_cache:
                rating_cache[key] = self._bb_rating_outcome_for_season(
                    str(global_id_value), source_league, int(year_value), competition
                )
            return rating_cache[key]

        for global_id, group in frame.groupby("_global_id", sort=False):
            group = group.sort_values("_year", kind="stable").reset_index(drop=True)
            candidate_pairs = []
            # Strict panel: four consecutive completed seasons t-3,t-2,t-1,t
            # with the team stable through t-1. Expanded validation panel: only
            # t-2,t-1,t must be consecutive with t-2 and t-1 at the same team;
            # t-3 is used for the pre-trend covariate when it exists and is
            # otherwise left missing (the estimator adds a missingness flag).
            # The t-3 -> t-2 BB-Rating delta is the pre-treatment adjustment
            # covariate; the distinct t-2 -> t-1 delta is reserved for the
            # placebo falsification test.
            for idx in range(2 if expanded_support else 3, len(group)):
                pre_before = group.iloc[idx - 2]
                before = group.iloc[idx - 1]
                after = group.iloc[idx]
                earlier = group.iloc[idx - 3] if idx >= 3 else None
                year_pre, year_before, year_after = (
                    int(pre_before["_year"]), int(before["_year"]), int(after["_year"])
                )
                if not (
                    year_before == year_pre + 1 and year_after == year_before + 1
                ):
                    continue
                year_earlier = int(earlier["_year"]) if earlier is not None else None
                if earlier is not None and year_pre != year_earlier + 1:
                    if not expanded_support:
                        continue
                    earlier, year_earlier = None, None
                if earlier is None and not expanded_support:
                    continue
                team_pre = str(pre_before.get("_team_key", "")).strip()
                team_before = str(before.get("_team_key", "")).strip()
                team_after = str(after.get("_team_key", "")).strip()
                team_earlier = (
                    str(earlier.get("_team_key", "")).strip() if earlier is not None else team_pre
                )
                if not all((team_earlier, team_pre, team_before, team_after)):
                    continue
                # Local numeric IDs can change across source tables or seasons.
                # Canonical team identity takes precedence so ID drift is not
                # misclassified as a transfer or a break in the stable-team period.
                if not (team_pre == team_before):
                    continue
                if not expanded_support and not (team_earlier == team_pre == team_before):
                    continue
                candidate_pairs.append((
                    before, after, year_before, year_after, team_before, team_after,
                    year_earlier, year_pre, earlier, pre_before,
                ))

            # Current-season players may have only t-2, t-1 and the current t
            # row in this league. Permit that explicitly requested provisional
            # transition when the team was stable in both pre-outcome seasons.
            # The t-2->t-1 placebo remains observed; t-3->t-2 adjustment is
            # marked missing and uses the estimator's explicit missingness flag.
            # All cohort-support, overlap, balance, cluster and placebo gates
            # remain enforced by estimate_team_switch_att.
            has_current_transition = any(
                int(pair[3]) == current_calendar_year for pair in candidate_pairs
            )
            if include_in_progress_outcome and not has_current_transition and len(group) >= 3:
                pre_before = group.iloc[-3]
                before = group.iloc[-2]
                after = group.iloc[-1]
                year_pre, year_before, year_after = (
                    int(pre_before["_year"]), int(before["_year"]), int(after["_year"])
                )
                team_pre = str(pre_before.get("_team_key", "")).strip()
                team_before = str(before.get("_team_key", "")).strip()
                team_after = str(after.get("_team_key", "")).strip()
                if (
                    year_pre + 1 == year_before
                    and year_before + 1 == year_after == current_calendar_year
                    and team_pre
                    and team_before
                    and team_after
                    and team_pre == team_before
                ):
                    candidate_pairs.append((
                        before, after, year_before, year_after, team_before, team_after,
                        None, year_pre, None, pre_before,
                    ))
            if not candidate_pairs:
                continue
            # Score the latest transition that has canonical BB-Ratings for both
            # baseline and outcome seasons. If the newest transition is unrated
            # (e.g. too few minutes in the outcome season), fall back to the
            # previous eligible one instead of discarding the player. The
            # expanded validation panel keeps every rated transition.
            selected_pairs = []
            for pair in reversed(candidate_pairs):
                pair_before = rated(global_id, pair[2])
                if pair_before is None:
                    continue
                pair_after = rated(global_id, pair[3])
                if pair_after is None:
                    continue
                selected_pairs.append((pair, pair_before, pair_after))
                if not expanded_support:
                    break
            for selected_pair, bb_before, bb_after in selected_pairs:
                (
                    before, after, year_before, year_after, team_before, team_after,
                    year_earlier, year_pre, earlier, pre_before,
                ) = selected_pair
                prior_older_bb = (
                    rated(global_id, year_earlier) if year_earlier is not None else None
                )
                prior_pre_bb = rated(global_id, year_pre)
                pretrend_delta = (
                    float(prior_pre_bb) - float(prior_older_bb)
                    if prior_pre_bb is not None and prior_older_bb is not None else np.nan
                )
                pretrend_placebo_delta = (
                    float(bb_before) - float(prior_pre_bb)
                    if prior_pre_bb is not None else np.nan
                )
                minutes = _finite(before.get("minutes_per_game"), np.nan)
                usage = _ratio(before.get("usg_pct"), np.nan)
                meta = meta_by_id.get(_nullable_int(before.get("player_id")), {}) if isinstance(meta_by_id, dict) else {}
                role_value = next((
                    str(value).strip()
                    for value in (
                        before.get("ruolo_combinato"),
                        before.get("role"),
                        before.get("position"),
                        meta.get("position") if isinstance(meta, dict) else None,
                    )
                    if value is not None and not pd.isna(value) and str(value).strip()
                ), "unknown")
                records.append({
                    "global_id": str(global_id),
                    "league_key": str(self._league_key(source_league) or "").upper(),
                    "competition": normalize_competition(competition),
                    "transition_season": year_after,
                    "treatment": int(team_before != team_after),
                    "outcome": float(bb_after),
                    "baseline_bb_rating": float(bb_before),
                    "games_played_pre": _finite(before.get("games_played"), np.nan),
                    "games_played_outcome": _finite(after.get("games_played"), np.nan),
                    "pretrend_delta_bb_rating": pretrend_delta,
                    "pretrend_placebo_delta_bb_rating": pretrend_placebo_delta,
                    "team_pre_id": team_before,
                    "team_post_id": team_after,
                    "minutes_pre": minutes,
                    "usage_pre": usage,
                    "age_pre": player_age(before, _nullable_int(before.get("player_id")), year_before),
                    "team_strength_pre": team_strength(team_before, year_before),
                    "team_context_pre": team_context(team_before, year_before),
                    "team_context_post": team_context(team_after, year_after),
                    "team_context_delta": (
                        team_context(team_after, year_after) - team_context(team_before, year_before)
                        if math.isfinite(_finite(team_context(team_before, year_before), np.nan))
                        and math.isfinite(_finite(team_context(team_after, year_after), np.nan))
                        else np.nan
                    ),
                    # Context-treatment exposure is measured before the outcome
                    # window: the relative team-context change from t-2 to t-1.
                    "team_context_change_before_outcome": (
                        team_context(team_before, year_before) - team_context(team_pre, year_pre)
                        if math.isfinite(_finite(team_context(team_pre, year_pre), np.nan))
                        and math.isfinite(_finite(team_context(team_before, year_before), np.nan))
                        else np.nan
                    ),
                    "team_changed": bool(team_before != team_after),
                    "context_baseline_season": int(year_pre),
                    "context_outcome_season": int(year_after),
                    "context_baseline_bb_rating": (
                        float(prior_pre_bb) if prior_pre_bb is not None else np.nan
                    ),
                    "context_outcome": float(bb_after),
                    "context_minutes_pre": _finite(pre_before.get("minutes_per_game"), np.nan),
                    "context_usage_pre": _ratio(pre_before.get("usg_pct"), np.nan),
                    "context_age_pre": player_age(pre_before, _nullable_int(pre_before.get("player_id")), year_pre),
                    "context_team_strength_pre": team_strength(team_pre, year_pre),
                    "context_pretrend_placebo_delta_bb_rating": (
                        float(prior_pre_bb) - float(prior_older_bb)
                        if prior_pre_bb is not None and prior_older_bb is not None else np.nan
                    ),
                    "context_team_pre_id": team_pre,
                    "context_team_post_id": team_before,
                    "context_role_pre": next((
                        str(value).strip()
                        for value in (
                            pre_before.get("ruolo_combinato"), pre_before.get("role"),
                            pre_before.get("position"),
                            meta_by_id.get(_nullable_int(pre_before.get("player_id")), {}).get("position"),
                        )
                        if value is not None and not pd.isna(value) and str(value).strip()
                    ), "unknown"),
                    "role_pre": role_value,
                })
        if not records:
            return empty
        panel = pd.DataFrame(records).sort_values(["global_id", "transition_season"], kind="stable")
        panel = panel.drop_duplicates(
            ["global_id", "transition_season"] if expanded_support else "global_id",
            keep="last",
        ).reset_index(drop=True)
        return panel

    def refresh_team_switch_causal_panel(
        self, database_engine, *, source_league, competition: str, through_season: int
    ) -> dict[str, Any]:
        """Refresh persisted team-switch evidence for one league/competition.

        This is an explicit maintenance operation, not a chat side effect. It
        persists only completed transitions with canonical BB-Rating outcomes.
        """
        if self.bb_rating_engine is None:
            return {"status": "not_written", "rows": 0, "reason": "canonical_bb_rating_engine_unavailable"}
        league_key = str(self._league_key(source_league) or "").strip().upper()
        if not league_key:
            return {"status": "not_written", "rows": 0, "reason": "league_context_required"}
        competition_key = normalize_competition(competition)
        panel = self._build_team_switch_causal_panel(
            source_league, competition_key, int(through_season)
        )
        if panel.empty:
            return {"status": "not_written", "rows": 0, "reason": "no_supported_completed_transitions"}
        return persist_causal_panel(
            panel,
            database_engine,
            source_type="team_switch",
            league_key=league_key,
            competition=competition_key,
        )

    def _build_teammate_exposure_causal_panel(
        self, source_league, competition, through_season, teammate_global_id: str | None,
        *, include_in_progress_outcome: bool = False,
    ) -> pd.DataFrame:
        """Build named-teammate cohorts, or all teammates for one context.

        Passing None builds the complete league/competition slice in one pass.
        The batch path reuses each focal player's canonical BB-Rating outcomes
        once instead of rebuilding the same cohort once per teammate.
        """
        frame = self.data.get("player_stats", pd.DataFrame()).copy()
        players_frame = self.data.get("players", pd.DataFrame()).copy()
        team_stats = self.data.get("team_season_stats", pd.DataFrame()).copy()
        if frame.empty or players_frame.empty or team_stats.empty:
            return pd.DataFrame()
        if not {"id", "global_id"}.issubset(players_frame.columns):
            return pd.DataFrame()

        canonical = players_frame[["id", "global_id"] + [
            column for column in ("birth_date", "age", "position") if column in players_frame.columns
        ]].copy()
        canonical["id"] = canonical["id"].map(_nullable_int)
        canonical["global_id"] = canonical["global_id"].fillna("").astype(str).str.strip()
        canonical = canonical[(canonical["id"].notna()) & canonical["global_id"].ne("")].drop_duplicates("id")
        id_to_global = canonical.set_index("id")["global_id"]
        meta_by_id = canonical.set_index("id").to_dict("index")

        frame["_year"] = frame["season"].map(_nullable_year)
        frame["_league_int"] = frame["league_id"].map(_nullable_int)
        frame["_comp"] = frame["competition"].map(normalize_competition)
        frame = frame[frame["_year"].notna() & frame["_league_int"].notna()].copy()
        if frame.empty:
            return pd.DataFrame()
        current_calendar_year = int(pd.Timestamp.utcnow().year)
        latest_eligible_year = (
            current_calendar_year if include_in_progress_outcome else current_calendar_year - 1
        )
        cutoff = min(int(through_season), latest_eligible_year)
        frame = frame[
            (frame["_league_int"] == _nullable_int(source_league))
            & (frame["_comp"] == normalize_competition(competition))
            & (frame["_year"] <= cutoff)
        ].copy()
        frame["_global_id"] = frame["player_id"].map(_nullable_int).map(id_to_global)
        frame["_team_int"] = frame["team_id"].map(_nullable_int)
        frame = frame[frame["_global_id"].fillna("").astype(str).ne("") & frame["_team_int"].notna()]
        frame = frame.sort_values(["_global_id", "_year"], kind="stable").drop_duplicates(
            ["_global_id", "_year"], keep="last"
        )
        if frame.empty:
            return pd.DataFrame()

        requested_teammate_id = None
        if teammate_global_id is not None:
            requested_teammate_id = str(teammate_global_id).strip().casefold()
            if not requested_teammate_id:
                return pd.DataFrame()

        # Resolve the source team's canonical global identity once. In some
        # populated deployments the player-stat and team-stat team_id values
        # are not aligned even though both source rows carry the same global ID.
        teams_frame = self.data.get("teams", pd.DataFrame()).copy()
        team_global_by_id: dict[int, str] = {}
        if not teams_frame.empty and {"id", "global_id"}.issubset(teams_frame.columns):
            team_lookup = teams_frame[["id", "global_id"]].copy()
            team_lookup["id"] = team_lookup["id"].map(_nullable_int)
            team_lookup["global_id"] = team_lookup["global_id"].fillna("").astype(str).str.strip()
            team_lookup = team_lookup[
                team_lookup["id"].notna() & team_lookup["global_id"].ne("")
            ].drop_duplicates("id", keep="last")
            team_global_by_id = {
                int(row["id"]): str(row["global_id"]).casefold()
                for row in team_lookup.to_dict("records")
            }
        frame["_team_global_id"] = frame["_team_int"].map(team_global_by_id)
        if "team_global_id" in frame.columns:
            direct_team_global = frame["team_global_id"].fillna("").astype(str).str.strip()
            frame["_team_global_id"] = direct_team_global.where(
                direct_team_global.ne(""), frame["_team_global_id"]
            ).str.casefold()

        # Use canonical identity when available so aliases/local numeric IDs do
        # not make a continuing relationship look like a newly added teammate.
        frame["_team_key"] = "local:" + frame["_team_int"].astype("Int64").astype(str)
        has_global = frame["_team_global_id"].fillna("").astype(str).str.strip().ne("")
        frame.loc[has_global, "_team_key"] = (
            "global:" + frame.loc[has_global, "_team_global_id"].astype(str).str.strip().str.casefold()
        )
        team_by_global_year = {
            (str(row["_global_id"]), int(row["_year"])): str(row["_team_key"])
            for row in frame.to_dict("records")
            if pd.notna(row.get("_year")) and str(row.get("_team_key", "")).strip()
        }

        team_stats["_year"] = team_stats["season"].map(_nullable_year)
        team_stats["_team_int"] = team_stats["team_id"].map(_nullable_int)
        team_stats["_league_int"] = team_stats["league_id"].map(_nullable_int)
        team_stats["_comp"] = team_stats["competition"].map(normalize_competition)
        if "global_id" in team_stats.columns:
            team_stats["_team_global_id"] = (
                team_stats["global_id"].fillna("").astype(str).str.strip().str.casefold()
            )
        elif "team_global_id" in team_stats.columns:
            team_stats["_team_global_id"] = (
                team_stats["team_global_id"].fillna("").astype(str).str.strip().str.casefold()
            )
        else:
            team_stats["_team_global_id"] = team_stats["_team_int"].map(team_global_by_id)
        team_stats = team_stats[
            team_stats["_year"].notna()
            & team_stats["_league_int"].notna()
            & (team_stats["_team_int"].notna() | team_stats["_team_global_id"].fillna("").ne(""))
        ].copy()
        if team_stats.empty:
            return pd.DataFrame()
        team_stats = team_stats[
            (team_stats["_league_int"] == _nullable_int(source_league))
            & (team_stats["_year"] <= cutoff)
        ]

        def team_strength(team_id, year, team_global_id=None):
            """Return pre-treatment team strength plus an auditable missingness reason."""
            normalized_global = str(team_global_id or "").strip().casefold()
            rows = pd.DataFrame()
            match_method = "none"

            if normalized_global and "_team_global_id" in team_stats.columns:
                rows = team_stats[
                    team_stats["_team_global_id"].fillna("").astype(str).str.casefold()
                    == normalized_global
                ]
                if not rows.empty:
                    match_method = "global_id"

            # Local numeric IDs are only a fallback when canonical lookup finds no rows.
            # This preserves the existing identity preference without silently switching
            # to a potentially unrelated local ID when canonical rows exist elsewhere.
            if rows.empty and team_id is not None:
                rows = team_stats[team_stats["_team_int"] == team_id]
                if not rows.empty:
                    match_method = "team_id"

            def unavailable(reason, **extra):
                diagnostic = {
                    "status": "missing",
                    "reason": reason,
                    "match_method": match_method,
                    "team_global_id_available": bool(normalized_global),
                    "source_rows_matched": int(len(rows)),
                }
                diagnostic.update(extra)
                return np.nan, diagnostic

            if rows.empty:
                return unavailable(
                    "no_team_stats_identity_match" if normalized_global or team_id is not None
                    else "team_identity_unavailable"
                )

            # Preserve identity matches before applying temporal eligibility. A
            # no-pre-treatment-season result can mean this ID exists only in
            # later seasons, which differs from an outright identity mismatch.
            identity_rows = rows.copy()
            matched_source_seasons = sorted({
                int(value) for value in identity_rows["_year"].dropna().tolist()
            })
            baseline_rows = identity_rows[
                identity_rows["_year"].notna() & (identity_rows["_year"] <= year)
            ].copy()
            if baseline_rows.empty:
                source_rows_after_baseline = int(
                    (identity_rows["_year"].notna() & (identity_rows["_year"] > year)).sum()
                )
                return unavailable(
                    "no_pre_treatment_team_season",
                    baseline_year=int(year),
                    source_team_id=team_id,
                    source_team_global_id=normalized_global or None,
                    identity_matched_source_rows=int(len(identity_rows)),
                    matched_source_seasons=matched_source_seasons,
                    matched_source_min_year=min(matched_source_seasons) if matched_source_seasons else None,
                    matched_source_max_year=max(matched_source_seasons) if matched_source_seasons else None,
                    source_rows_after_baseline=source_rows_after_baseline,
                    source_rows_without_valid_year=int(identity_rows["_year"].isna().sum()),
                )
            rows = baseline_rows

            competition_key = normalize_competition(competition)
            preference = list(dict.fromkeys([competition_key, "TOT", "RS"]))
            preferred = rows[rows["_comp"].isin(preference)].copy()
            if preferred.empty:
                return unavailable(
                    "no_compatible_competition_row",
                    available_competitions=sorted(
                        {str(value) for value in rows["_comp"].dropna().tolist()}
                    ),
                )

            source_year = int(preferred["_year"].max())
            if source_year < year - 1:
                return unavailable(
                    "team_context_older_than_one_season",
                    source_year=source_year,
                )

            preferred = preferred[preferred["_year"] == source_year].copy()
            preferred["_comp_priority"] = preferred["_comp"].map(
                {key: index for index, key in enumerate(preference)}
            ).fillna(len(preference))
            row = preferred.sort_values(["_comp_priority"], kind="stable").iloc[0]
            source_competition = str(row.get("_comp", "") or "")
            net = _finite(row.get("net_rtg"), np.nan)
            if math.isfinite(net):
                return net, {
                    "status": "available",
                    "reason": "net_rtg",
                    "match_method": match_method,
                    "source_year": source_year,
                    "source_competition": source_competition,
                }

            off = _finite(row.get("offensive_rating"), np.nan)
            defense = _finite(row.get("defensive_rating"), np.nan)
            if math.isfinite(off) and math.isfinite(defense):
                return off - defense, {
                    "status": "available",
                    "reason": "offensive_minus_defensive_rating",
                    "match_method": match_method,
                    "source_year": source_year,
                    "source_competition": source_competition,
                }

            return unavailable(
                "team_strength_metrics_missing",
                source_year=source_year,
                source_competition=source_competition,
                has_net_rtg=math.isfinite(net),
                has_offensive_rating=math.isfinite(off),
                has_defensive_rating=math.isfinite(defense),
            )

        records = []
        for focal_global_id, group in frame.groupby("_global_id", sort=False):
            focal_global_id = str(focal_global_id)
            group = group.sort_values("_year", kind="stable").reset_index(drop=True)
            pairs = [
                (group.iloc[idx - 1], group.iloc[idx])
                for idx in range(1, len(group))
                if int(group.iloc[idx]["_year"]) == int(group.iloc[idx - 1]["_year"]) + 1
            ]
            if not pairs:
                continue
            # Use the latest adjacent-season pair with a team on the outcome row
            # and canonical BB-Ratings at both ends; an unrated latest season
            # falls back to the previous pair instead of dropping the player.
            selected_pair = None
            for candidate_before, candidate_after in reversed(pairs):
                candidate_team = _nullable_int(candidate_after.get("_team_int"))
                candidate_key = str(candidate_after.get("_team_key", "")).strip()
                if candidate_team is None or not candidate_key:
                    continue
                candidate_baseline = self._bb_rating_outcome_for_season(
                    focal_global_id, source_league, int(candidate_before["_year"]), competition
                )
                if candidate_baseline is None:
                    continue
                candidate_outcome = self._bb_rating_outcome_for_season(
                    focal_global_id, source_league, int(candidate_after["_year"]), competition
                )
                if candidate_outcome is None:
                    continue
                selected_pair = (
                    candidate_before, candidate_after, candidate_team, candidate_key,
                    candidate_baseline, candidate_outcome,
                )
                break
            if selected_pair is None:
                continue
            before, after, team_after, team_after_key, baseline, outcome = selected_pair
            before_year, after_year = int(before["_year"]), int(after["_year"])

            focal_id = _nullable_int(before.get("player_id"))
            meta = meta_by_id.get(focal_id, {})
            age = _finite(before.get("age"), np.nan)
            if not math.isfinite(age):
                age = _finite(meta.get("age"), np.nan)
            if not math.isfinite(age):
                try:
                    age = float(before_year - pd.to_datetime(meta.get("birth_date"), errors="raise").year)
                except (TypeError, ValueError, OverflowError):
                    age = np.nan
            role = next((str(value).strip() for value in (
                before.get("ruolo_combinato"), before.get("role"), before.get("position"), meta.get("position")
            ) if value is not None and not pd.isna(value) and str(value).strip()), "unknown")
            team_strength_pre, team_strength_diagnostic = team_strength(
                _nullable_int(before.get("_team_int")),
                before_year,
                before.get("_team_global_id"),
            )
            prior_bb_rating = self._bb_rating_outcome_for_season(
                focal_global_id, source_league, before_year - 1, competition
            ) if before_year - 1 >= 1900 else None
            older_bb_rating = self._bb_rating_outcome_for_season(
                focal_global_id, source_league, before_year - 2, competition
            ) if before_year - 2 >= 1900 else None
            # Keep the adjustment trend and placebo falsification window distinct:
            # earlier t-3->t-2 trend is covariate; t-2->t-1 is placebo.
            pretrend_delta = (
                float(prior_bb_rating) - float(older_bb_rating)
                if prior_bb_rating is not None and older_bb_rating is not None else np.nan
            )
            pretrend_placebo_delta = (
                float(baseline) - float(prior_bb_rating)
                if prior_bb_rating is not None else np.nan
            )
            common = {
                "global_id": focal_global_id,
                "league_key": str(self._league_key(source_league) or "").upper(),
                "competition": normalize_competition(competition),
                "transition_season": after_year,
                "outcome": float(outcome),
                "games_played_outcome": _finite(after.get("games_played"), np.nan),
                "baseline_bb_rating": float(baseline),
                "pretrend_delta_bb_rating": pretrend_delta,
                "pretrend_placebo_delta_bb_rating": pretrend_placebo_delta,
                "team_pre_id": _nullable_int(before.get("_team_int")),
                "team_post_id": team_after,
                "focal_team_changed": bool(str(before.get("_team_key", "")).strip() != team_after_key),
                "minutes_pre": _finite(before.get("minutes_per_game"), np.nan),
                "usage_pre": _ratio(before.get("usg_pct"), np.nan),
                "age_pre": age,
                "team_strength_pre": team_strength_pre,
                "_team_strength_diagnostic": team_strength_diagnostic,
                "role_pre": role,
            }
            # Controls must be drawn only from players with observations in
            # this transition's outcome season. Including every identity seen in
            # any historical season creates artificial controls for inactive players.
            active_teammate_ids = sorted(
                str(value).strip()
                for value in frame.loc[
                    frame["_year"] == after_year, "_global_id"
                ].dropna().unique().tolist()
                if str(value).strip()
            )
            if requested_teammate_id is not None:
                active_teammate_ids = [
                    value for value in active_teammate_ids
                    if value.casefold() == requested_teammate_id
                ]
            team_before_key = str(before.get("_team_key", "")).strip()
            for named_teammate_id in active_teammate_ids:
                if named_teammate_id.casefold() == focal_global_id.casefold():
                    continue
                teammate_team_before = team_by_global_year.get((named_teammate_id, before_year))
                teammate_team_after = team_by_global_year.get((named_teammate_id, after_year))
                # Exposure status must be observable before the outcome window.
                # If the named player has no team row in the baseline season,
                # this pair cannot establish whether the relationship is new.
                if teammate_team_before is None or teammate_team_after is None:
                    continue
                was_teammate_before = bool(team_before_key) and team_before_key == teammate_team_before
                # Continuing teammate relationships are already exposed at
                # baseline and must not be mislabeled as treatment initiations
                # or mixed into the no-new-exposure control group.
                if was_teammate_before:
                    continue
                records.append({
                    **common,
                    "teammate_global_id": named_teammate_id,
                    "teammate_team_changed": bool(teammate_team_before != teammate_team_after),
                    "treatment": int(team_after_key == teammate_team_after),
                })
        if not records:
            return pd.DataFrame()
        return pd.DataFrame(records).drop_duplicates(
            ["global_id", "transition_season", "teammate_global_id"], keep="last"
        ).reset_index(drop=True)

    def refresh_teammate_exposure_causal_panel(
        self, database_engine, *, source_league, competition: str,
        through_season: int, teammate_global_id: str | None = None,
    ) -> dict[str, Any]:
        """Refresh named-teammate exposure, or all teammate identities for a context."""
        if self.bb_rating_engine is None:
            return {"status": "not_written", "rows": 0, "reason": "canonical_bb_rating_engine_unavailable"}
        league_key = str(self._league_key(source_league) or "").strip().upper()
        if not league_key:
            return {"status": "not_written", "rows": 0, "reason": "league_context_required"}
        competition_key = normalize_competition(competition)
        panel = self._build_teammate_exposure_causal_panel(
            source_league, competition_key, int(through_season), teammate_global_id
        )
        if panel.empty:
            # This refresh is authoritative for the context. Clear previously
            # persisted rows when the corrected treatment definition produces no
            # eligible cohort; leaving old rows would silently mix stale
            # same-team status labels into the new exposure design.
            teammate_filter = (
                " AND teammate_global_id = CAST(:teammate_global_id AS text)"
                if teammate_global_id is not None else ""
            )
            params = {
                "source_type": "teammate_exposure",
                "league_key": league_key,
                "competition": competition_key,
            }
            if teammate_global_id is not None:
                params["teammate_global_id"] = str(teammate_global_id).strip()
            try:
                with database_engine.begin() as connection:
                    deleted = connection.execute(
                        text(
                            'DELETE FROM "AI_Source"."SimulationCausalPanel" '
                            "WHERE source_type = :source_type "
                            "AND league_key = :league_key "
                            "AND competition = :competition"
                            + teammate_filter
                        ),
                        params,
                    )
                return {
                    "status": "refreshed",
                    "rows": 0,
                    "deleted_rows": max(0, int(getattr(deleted, "rowcount", 0) or 0)),
                    "reason": "no_supported_completed_teammate_transitions",
                }
            except Exception as exc:
                return {
                    "status": "failed", "rows": 0,
                    "reason": "empty_teammate_panel_cleanup_failed:" + str(exc)[:200],
                }
        return persist_causal_panel(
            panel, database_engine, source_type="teammate_exposure",
            league_key=league_key, competition=competition_key,
        )




    def _build_teammate_exit_causal_panel(
        self, source_league, competition, through_season, *,
        expanded_support: bool = True,
    ) -> pd.DataFrame:
        """Build isolated teammate-exit cohorts on the four-season causal panel.

        Exit exposure is the roster difference from t-1 to t for a focal player
        who stays with the same canonical team. The focal outcome is BB-Rating
        in t versus the pre-treatment baseline at t-2. This deliberately does
        not reuse the experimental roster-context builder, which requires five
        stable focal-team seasons and measures a different t-1 -> t -> t+1 design.
        """
        empty = pd.DataFrame()

        def _early_empty(stage):
            early = pd.DataFrame()
            early.attrs["diagnostics"] = {"early_exit_stage": stage}
            return early

        base_panel = self._build_team_switch_causal_panel(
            source_league, competition, through_season,
            expanded_support=expanded_support,
        )
        if not isinstance(base_panel, pd.DataFrame) or base_panel.empty:
            return _early_empty("team_switch_base_panel_empty")

        frame = self.data.get("player_stats", pd.DataFrame()).copy()
        players_frame = self.data.get("players", pd.DataFrame()).copy()
        if frame.empty or players_frame.empty:
            return _early_empty("player_stats_or_players_frame_empty")
        required_stats = {"player_id", "season", "league_id", "competition", "team_id"}
        if not required_stats.issubset(frame.columns) or not {"id", "global_id"}.issubset(players_frame.columns):
            return _early_empty("required_player_or_stat_columns_missing")

        league_id = _nullable_int(source_league)
        competition_key = normalize_competition(competition)
        # HOME/AWAY are descriptive splits of Regular Season performance, not
        # independent roster competitions. Keep the focal outcome in the
        # requested split (built above), but reconstruct team membership and
        # baseline teammate quality from the full RS player-season records.
        roster_competition = (
            "RS" if competition_key in {"HOME", "AWAY"} else competition_key
        )
        cutoff = min(int(through_season), int(pd.Timestamp.utcnow().year) - 1)
        frame["_year"] = frame["season"].map(_nullable_year)
        frame["_league_int"] = frame["league_id"].map(_nullable_int)
        frame["_competition"] = frame["competition"].map(normalize_competition)
        frame = frame[
            frame["_year"].notna()
            & (frame["_league_int"] == league_id)
            & (frame["_competition"] == roster_competition)
            & (frame["_year"] <= cutoff)
        ].copy()
        if frame.empty:
            return _early_empty("no_player_stats_in_roster_window")

        canonical = players_frame[["id", "global_id"] + [
            column for column in ("birth_date", "age", "position")
            if column in players_frame.columns
        ]].copy()
        canonical["id"] = canonical["id"].map(_nullable_int)
        canonical["global_id"] = canonical["global_id"].fillna("").astype(str).str.strip()
        canonical = canonical[
            canonical["id"].notna() & canonical["global_id"].ne("")
        ].drop_duplicates("id", keep="last")
        id_to_global = canonical.set_index("id")["global_id"]
        meta_by_global = {
            str(row["global_id"]).strip().casefold(): row
            for row in canonical.to_dict("records")
        }
        frame["_player_local_id"] = frame["player_id"].map(_nullable_int)
        frame["_global_id"] = frame["_player_local_id"].map(id_to_global)
        if "global_id" in frame.columns:
            frame["_global_id"] = frame["_global_id"].fillna(
                frame["global_id"].fillna("").astype(str).str.strip()
            )
        frame["_global_id"] = frame["_global_id"].fillna("").astype(str).str.strip()
        frame["_team_int"] = frame["team_id"].map(_nullable_int)
        frame = frame[frame["_global_id"].ne("") & frame["_team_int"].notna()].copy()
        if frame.empty:
            return _early_empty("no_canonical_player_identity")

        def normalize_team_global(value):
            if value is None or pd.isna(value):
                return ""
            normalized = str(value).strip().casefold()
            return "" if normalized in {"", "nan", "none", "null", "<na>"} else normalized

        teams_frame = self.data.get("teams", pd.DataFrame()).copy()
        team_global_by_local: dict[int, str] = {}
        if not teams_frame.empty and {"id", "global_id"}.issubset(teams_frame.columns):
            for row in teams_frame[["id", "global_id"]].to_dict("records"):
                local_id = _nullable_int(row.get("id"))
                global_id_value = normalize_team_global(row.get("global_id"))
                if local_id is not None and global_id_value:
                    team_global_by_local[local_id] = global_id_value

        direct_team_global = (
            frame["team_global_id"].map(normalize_team_global)
            if "team_global_id" in frame.columns
            else pd.Series("", index=frame.index, dtype=object)
        )
        frame["_team_global_id"] = direct_team_global.where(
            direct_team_global.ne(""),
            frame["_team_int"].map(team_global_by_local).fillna(""),
        )
        frame["_team_key"] = "local:" + frame["_team_int"].astype("Int64").astype(str)
        has_global = frame["_team_global_id"].ne("")
        frame.loc[has_global, "_team_key"] = (
            "global:" + frame.loc[has_global, "_team_global_id"].astype(str)
        )

        if "minutes_per_game" in frame.columns:
            frame["_minutes_sort"] = pd.to_numeric(
                frame["minutes_per_game"], errors="coerce"
            ).fillna(-1.0)
            frame = frame.sort_values(
                ["_global_id", "_year", "_minutes_sort"], kind="stable"
            )
        else:
            frame = frame.sort_values(["_global_id", "_year"], kind="stable")
        frame = frame.drop_duplicates(["_global_id", "_year"], keep="last").copy()
        if frame.empty:
            return _early_empty("no_rows_with_team_identity")

        player_rows_by_global_year = {
            (str(row["_global_id"]), int(row["_year"])): row
            for row in frame.to_dict("records")
        }
        roster_by_team_year: dict[tuple[str, int], set[str]] = {}
        for row in frame[["_global_id", "_year", "_team_key"]].to_dict("records"):
            key = (str(row["_team_key"]), int(row["_year"]))
            roster_by_team_year.setdefault(key, set()).add(str(row["_global_id"]))

        rating_cache: dict[tuple[str, int], int | None] = {}

        def role_bucket(value):
            if value is None or pd.isna(value):
                return None
            raw = str(value).strip().upper()
            if not raw or raw in {"NAN", "NONE", "UNKNOWN", "N/A"}:
                return None
            compact = raw.replace(" ", "").replace("_", "")
            tokens = {
                token for token in compact.replace("-", "/").split("/")
                if token
            }
            if (
                compact in {"C", "5", "CENTER", "CENTRE", "PIVOT"}
                or "CENTER" in compact or "CENTRE" in compact or "PIVOT" in compact
                or tokens.intersection({"C", "5"})
            ):
                return "C"
            if (
                compact in {"PG", "SG", "G", "1", "2", "GUARD", "PLAYMAKER"}
                or "GUARD" in compact or "PLAYMAKER" in compact
                or tokens.intersection({"PG", "SG", "G", "1", "2"})
            ):
                return "G"
            if (
                compact in {"F", "SF", "PF", "3", "4", "FORWARD", "ALA"}
                or "FORWARD" in compact or "ALA" in compact
                or tokens.intersection({"F", "SF", "PF", "3", "4"})
            ):
                return "F"
            return None

        def baseline_roster_metrics(team_key: str, baseline_year: int, focal_id: str):
            member_ids = sorted(
                roster_by_team_year.get((str(team_key), int(baseline_year)), set())
                - {str(focal_id)}
            )
            if not member_ids:
                return None
            scored = []
            for member_id in member_ids:
                cache_key = (str(member_id), int(baseline_year))
                if cache_key not in rating_cache:
                    try:
                        rating_cache[cache_key] = self._bb_rating_outcome_for_season(
                            str(member_id), source_league, int(baseline_year), roster_competition
                        )
                    except (ValueError, KeyError, TypeError, RuntimeError):
                        rating_cache[cache_key] = None
                rating = rating_cache[cache_key]
                if rating is None:
                    continue
                prior_row = player_rows_by_global_year.get(
                    (str(member_id), int(baseline_year)), {}
                )
                meta = meta_by_global.get(str(member_id).casefold(), {})
                role_value = next((
                    value for value in (
                        prior_row.get("ruolo_combinato"),
                        prior_row.get("role"),
                        prior_row.get("position"),
                        meta.get("position"),
                    )
                    if value is not None and not pd.isna(value) and str(value).strip()
                ), None)
                minutes = _finite(prior_row.get("minutes_per_game"), 0.0)
                scored.append({
                    "rating": float(rating),
                    "minutes": max(float(minutes), 0.0) if math.isfinite(float(minutes)) else 0.0,
                    "role": role_bucket(role_value),
                })
            rotation_size = min(len(member_ids), 8)
            minimum_rated = max(5, int(math.ceil(rotation_size * 0.70)))
            if len(scored) < minimum_rated:
                return None
            scored.sort(key=lambda item: (item["minutes"], item["rating"]), reverse=True)
            rotation = scored[:8]
            if len(rotation) < 5:
                return None
            role_counts = {
                bucket: sum(item["role"] == bucket for item in rotation)
                for bucket in ("G", "F", "C")
            }
            known_roles = sum(role_counts.values())
            if known_roles < max(5, int(math.ceil(len(rotation) * 0.70))):
                return None
            probabilities = [
                count / known_roles for count in role_counts.values() if count > 0
            ]
            entropy = -sum(value * math.log(value) for value in probabilities)
            return {
                "quality": float(np.mean([item["rating"] for item in rotation])),
                "role_coverage": float(np.clip(entropy / math.log(3.0), 0.0, 1.0)),
            }

        rotation_cache: dict[tuple[str, int], dict[str, float]] = {}

        def rotation_minutes(team_key: str, year: int) -> dict[str, float]:
            """Top rotation players (games and minutes thresholds) with minutes per game."""
            cache_key = (str(team_key), int(year))
            if cache_key not in rotation_cache:
                ranked = []
                for member in roster_by_team_year.get(cache_key, set()):
                    stat_row = player_rows_by_global_year.get((str(member), int(year)), {})
                    games = _finite(stat_row.get("games_played"), 0.0)
                    minutes = _finite(stat_row.get("minutes_per_game"), 0.0)
                    if games >= TEAMMATE_EXIT_ROTATION_MIN_GAMES and minutes >= TEAMMATE_EXIT_ROTATION_MIN_MINUTES:
                        ranked.append((minutes, str(member)))
                ranked.sort(reverse=True)
                rotation_cache[cache_key] = {m: float(mins) for mins, m in ranked[:TEAMMATE_EXIT_ROTATION_SIZE]}
            return rotation_cache[cache_key]

        def rotation_members(team_key: str, year: int, focal_id: str) -> set[str]:
            return set(rotation_minutes(team_key, year)) - {str(focal_id)}

        def member_rating(member_id: str, year: int):
            cache_key = (str(member_id), int(year))
            if cache_key not in rating_cache:
                try:
                    rating_cache[cache_key] = self._bb_rating_outcome_for_season(
                        str(member_id), source_league, int(year), roster_competition
                    )
                except (ValueError, KeyError, TypeError, RuntimeError):
                    rating_cache[cache_key] = None
            return rating_cache[cache_key]

        def roster_dose(team_key: str, year: int, members: set[str], focal_id: str, rating_year: int):
            """Minutes-share x BB-Rating/100 of ``members`` within a rotation.

            The share is taken over the whole rotation minutes (focal excluded),
            ratings come from ``rating_year`` (strictly before the outcome).
            Returns (dose, unrated_share).
            """
            minutes = {m: v for m, v in rotation_minutes(team_key, year).items() if m != str(focal_id)}
            total = float(sum(minutes.values()))
            if total <= 0 or not members:
                return 0.0, 0.0
            dose = 0.0
            unrated = 0.0
            for member in members:
                share = minutes.get(member, 0.0) / total
                rating = member_rating(member, rating_year)
                if rating is None:
                    unrated += share
                else:
                    dose += share * float(rating) / 100.0
            return float(dose), float(unrated)

        diagnostics = {
            "rotation_rule": (
                f"top {TEAMMATE_EXIT_ROTATION_SIZE} by minutes, at least {TEAMMATE_EXIT_ROTATION_MIN_GAMES} games "
                f"and {TEAMMATE_EXIT_ROTATION_MIN_MINUTES:g} mpg"
            ),
            "base_panel_rows": int(len(base_panel)),
            "focal_team_changed_rows": 0,
            "team_stability_unknown_rows": 0,
            "missing_roster_membership_rows": 0,
            "mixed_join_exit_rows": 0,
            "arrival_only_rows": 0,
            "missing_baseline_roster_metrics_rows": 0,
            "eligible_treated_rows": 0,
            "eligible_control_rows": 0,
        }
        records = []
        for source_row in base_panel.to_dict("records"):
            focal_id = str(source_row.get("global_id") or "").strip()
            transition_year = _nullable_int(source_row.get("transition_season"))
            changed = source_row.get("team_changed")
            if changed is None or pd.isna(changed):
                diagnostics["team_stability_unknown_rows"] += 1
                continue
            if bool(changed):
                diagnostics["focal_team_changed_rows"] += 1
                continue
            team_before = str(source_row.get("team_pre_id") or "").strip()
            team_after = str(source_row.get("team_post_id") or "").strip()
            if not focal_id or transition_year is None or not team_before or team_before != team_after:
                diagnostics["team_stability_unknown_rows"] += 1
                continue

            baseline_year = int(transition_year) - 2
            exposure_year = int(transition_year) - 1
            baseline_team = str(
                source_row.get("context_team_pre_id") or team_before
            ).strip()
            if not baseline_team:
                diagnostics["team_stability_unknown_rows"] += 1
                continue
            members_before = roster_by_team_year.get((team_before, exposure_year))
            members_after = roster_by_team_year.get((team_after, int(transition_year)))
            if members_before is None or members_after is None:
                diagnostics["missing_roster_membership_rows"] += 1
                continue
            # Turnover is judged on the *rotation*, not on every listed player:
            # a roster always loses and gains marginal players each season, which
            # made every row "mixed" and left no clean cohort. A rotation player
            # who left the team is an exit; a rotation player new to the team is
            # an arrival. A bench player promoted into the rotation is neither.
            before_members = set(members_before) - {focal_id}
            after_members = set(members_after) - {focal_id}
            departed = rotation_members(team_before, exposure_year, focal_id) - after_members
            arrived = rotation_members(team_after, int(transition_year), focal_id) - before_members
            if departed and arrived:
                diagnostics["mixed_join_exit_rows"] += 1
                # Validation cohorts (expanded_support) keep these rows: the
                # protocol thresholds (treated >= N departures, control <= M,
                # at most K concurrent arrivals) are applied afterwards by
                # classify_exit_transitions. The legacy strict panel drops them.
                if not expanded_support:
                    continue
            elif arrived:
                diagnostics["arrival_only_rows"] += 1
                if not expanded_support:
                    continue
            treatment = 1 if departed else 0
            exit_dose, exit_unrated = roster_dose(
                team_before, exposure_year, departed, focal_id, exposure_year
            )
            arrival_dose, arrival_unrated = roster_dose(
                team_after, int(transition_year), arrived, focal_id, exposure_year
            )

            baseline_metrics = baseline_roster_metrics(
                baseline_team, baseline_year, focal_id
            )
            if baseline_metrics is None:
                diagnostics["missing_baseline_roster_metrics_rows"] += 1
                continue

            baseline_rating = _finite(
                source_row.get("context_baseline_bb_rating"), np.nan
            )
            outcome = _finite(source_row.get("outcome"), np.nan)
            if not math.isfinite(baseline_rating) or not math.isfinite(outcome):
                diagnostics["missing_baseline_roster_metrics_rows"] += 1
                continue

            row = {
                "global_id": focal_id,
                "league_key": str(source_row.get("league_key") or self._league_key(source_league) or "").strip().upper(),
                "competition": competition_key,
                "transition_season": int(transition_year),
                "treatment": int(treatment),
                "outcome": float(outcome),
                "baseline_bb_rating": float(baseline_rating),
                "pretrend_delta_bb_rating": _finite(
                    source_row.get("pretrend_delta_bb_rating"), np.nan
                ),
                "pretrend_placebo_delta_bb_rating": _finite(
                    source_row.get("pretrend_placebo_delta_bb_rating"), np.nan
                ),
                "team_pre_id": source_row.get("team_pre_id"),
                "team_post_id": source_row.get("team_post_id"),
                "focal_team_changed": False,
                "minutes_pre": _finite(source_row.get("context_minutes_pre"), np.nan),
                "usage_pre": _finite(source_row.get("context_usage_pre"), np.nan),
                "age_pre": _finite(source_row.get("context_age_pre"), np.nan),
                "team_strength_pre": _finite(source_row.get("context_team_strength_pre"), np.nan),
                "role_pre": str(source_row.get("context_role_pre") or source_row.get("role_pre") or "unknown"),
                "roster_quality_pre": float(baseline_metrics["quality"]),
                "roster_complementarity_pre": float(baseline_metrics["role_coverage"]),
                "roster_departed_teammates": int(len(departed)),
                "roster_new_teammates": int(len(arrived)),
                "exit_dose": exit_dose,
                "exit_dose_unrated_share": exit_unrated,
                "arrival_dose": arrival_dose,
                "arrival_dose_unrated_share": arrival_unrated,
                "roster_baseline_season": int(baseline_year),
                "roster_exposure_season": int(exposure_year),
                "roster_outcome_season": int(transition_year),
            }
            records.append(row)
            if treatment == 1:
                diagnostics["eligible_treated_rows"] += 1
            else:
                diagnostics["eligible_control_rows"] += 1

        if not records:
            result = empty
        else:
            result = pd.DataFrame(records).sort_values(
                ["global_id", "transition_season"], kind="stable"
            ).drop_duplicates(
                ["global_id", "transition_season"] if expanded_support else "global_id",
                keep="last",
            ).reset_index(drop=True)
        result.attrs["diagnostics"] = diagnostics
        return result

    def _build_roster_context_causal_panel(
        self, source_league, competition, through_season
    ) -> pd.DataFrame:
        """Build stable-team roster-upgrade cohorts with strictly pre-season values.

        Roster exposure is measured from the baseline roster (t-1) to the
        treatment-season roster (t). Every teammate is valued with canonical
        BB-Rating from t-1, before the treatment season. The focal player must
        remain with the same canonical team from t-3 through outcome season
        t+1. The outcome is the focal player's canonical BB-Rating in t+1,
        compared with baseline t-1.
        """
        empty = pd.DataFrame()
        if self.bb_rating_engine is None:
            return empty
        frame = self.data.get("player_stats", pd.DataFrame()).copy()
        players_frame = self.data.get("players", pd.DataFrame()).copy()
        team_stats = self.data.get("team_season_stats", pd.DataFrame()).copy()
        if frame.empty or players_frame.empty or team_stats.empty:
            return empty
        required_stats = {"player_id", "season", "league_id", "competition", "team_id"}
        if not required_stats.issubset(frame.columns):
            return empty
        if not {"id", "global_id"}.issubset(players_frame.columns):
            return empty
        if not {"team_id", "season", "league_id", "competition"}.issubset(team_stats.columns):
            return empty

        league_id = _nullable_int(source_league)
        competition_key = normalize_competition(competition)
        cutoff = min(
            int(through_season),
            int(pd.Timestamp.utcnow().year) - 1,
        )
        frame["_year"] = frame["season"].map(_nullable_year)
        frame["_league_int"] = frame["league_id"].map(_nullable_int)
        frame["_competition"] = frame["competition"].map(normalize_competition)
        frame = frame[
            frame["_year"].notna()
            & (frame["_league_int"] == league_id)
            & (frame["_competition"] == competition_key)
            & (frame["_year"] <= cutoff)
        ].copy()
        if frame.empty:
            return empty

        canonical = players_frame[
            ["id", "global_id"] + [
                column for column in ("birth_date", "age", "position")
                if column in players_frame.columns
            ]
        ].copy()
        canonical["id"] = canonical["id"].map(_nullable_int)
        canonical["global_id"] = canonical["global_id"].fillna("").astype(str).str.strip()
        canonical = canonical[
            canonical["id"].notna() & canonical["global_id"].ne("")
        ].drop_duplicates("id", keep="last")
        id_to_global = canonical.set_index("id")["global_id"]
        meta_by_global = {
            str(row["global_id"]).strip(): row
            for row in canonical.to_dict("records")
        }
        frame["_player_local_id"] = frame["player_id"].map(_nullable_int)
        frame["_global_id"] = frame["_player_local_id"].map(id_to_global)
        if "global_id" in frame.columns:
            frame["_global_id"] = frame["_global_id"].fillna(
                frame["global_id"].fillna("").astype(str).str.strip()
            )
        frame["_global_id"] = frame["_global_id"].fillna("").astype(str).str.strip()
        frame["_team_int"] = frame["team_id"].map(_nullable_int)
        frame = frame[
            frame["_global_id"].ne("") & frame["_team_int"].notna()
        ].copy()
        if frame.empty:
            return empty

        def normalize_team_global(value):
            if value is None or pd.isna(value):
                return ""
            normalized = str(value).strip().casefold()
            return "" if normalized in {"", "nan", "none", "null", "<na>"} else normalized

        teams_frame = self.data.get("teams", pd.DataFrame()).copy()
        team_global_by_local: dict[int, str] = {}
        global_team_local_ids: dict[str, set[int]] = {}
        if not teams_frame.empty and {"id", "global_id"}.issubset(teams_frame.columns):
            for row in teams_frame[["id", "global_id"]].to_dict("records"):
                local_id = _nullable_int(row.get("id"))
                global_id_value = normalize_team_global(row.get("global_id"))
                if local_id is not None and global_id_value:
                    team_global_by_local[local_id] = global_id_value
                    global_team_local_ids.setdefault(global_id_value, set()).add(local_id)

        direct_team_global = (
            frame["team_global_id"].map(normalize_team_global)
            if "team_global_id" in frame.columns
            else pd.Series("", index=frame.index, dtype=object)
        )
        frame["_team_global_id"] = direct_team_global.where(
            direct_team_global.ne(""),
            frame["_team_int"].map(team_global_by_local).fillna(""),
        )
        frame["_team_key"] = "local:" + frame["_team_int"].astype("Int64").astype(str)
        has_global = frame["_team_global_id"].ne("")
        frame.loc[has_global, "_team_key"] = (
            "global:" + frame.loc[has_global, "_team_global_id"].astype(str)
        )

        if "minutes_per_game" in frame.columns:
            frame["_minutes_sort"] = pd.to_numeric(
                frame["minutes_per_game"], errors="coerce"
            ).fillna(-1.0)
            frame = frame.sort_values(
                ["_global_id", "_year", "_minutes_sort"], kind="stable"
            )
        else:
            frame = frame.sort_values(["_global_id", "_year"], kind="stable")
        frame = frame.drop_duplicates(["_global_id", "_year"], keep="last").copy()
        if frame.empty:
            return empty

        player_rows_by_global_year = {
            (str(row["_global_id"]), int(row["_year"])): row
            for row in frame.to_dict("records")
        }
        roster_by_team_year: dict[tuple[str, int], set[str]] = {}
        for row in frame[["_global_id", "_year", "_team_key"]].to_dict("records"):
            key = (str(row["_team_key"]), int(row["_year"]))
            roster_by_team_year.setdefault(key, set()).add(str(row["_global_id"]))

        # A single stable numeric cluster identifier is required by the existing
        # two-way cluster sandwich. For canonical teams, use the registry ID (or
        # the lowest observed alias ID); for local-only teams, retain the local ID.
        cluster_id_by_team_key: dict[str, int] = {}
        for team_key, group in frame.groupby("_team_key", sort=False):
            global_values = {
                normalize_team_global(value)
                for value in group.get("_team_global_id", pd.Series(dtype=object)).tolist()
            }
            global_values.discard("")
            if global_values:
                canonical_ids = global_team_local_ids.get(next(iter(global_values)), set())
                observed_ids = {
                    _nullable_int(value) for value in group["_team_int"].tolist()
                    if _nullable_int(value) is not None
                }
                candidates = canonical_ids or observed_ids
                if candidates:
                    cluster_id_by_team_key[str(team_key)] = int(min(candidates))
            else:
                candidates = {
                    _nullable_int(value) for value in group["_team_int"].tolist()
                    if _nullable_int(value) is not None
                }
                if len(candidates) == 1:
                    cluster_id_by_team_key[str(team_key)] = int(next(iter(candidates)))

        team_stats["_year"] = team_stats["season"].map(_nullable_year)
        team_stats["_team_int"] = team_stats["team_id"].map(_nullable_int)
        team_stats["_league_int"] = team_stats["league_id"].map(_nullable_int)
        team_stats["_competition"] = team_stats["competition"].map(normalize_competition)
        team_identity = pd.Series("", index=team_stats.index, dtype=object)
        for column in ("global_id", "team_global_id"):
            if column in team_stats.columns:
                candidate = team_stats[column].map(normalize_team_global)
                team_identity = team_identity.where(team_identity.ne(""), candidate)
        team_stats["_team_global_id"] = team_identity.where(
            team_identity.ne(""),
            team_stats["_team_int"].map(team_global_by_local).fillna(""),
        )
        team_stats["_team_key"] = "local:" + team_stats["_team_int"].astype("Int64").astype(str)
        stats_has_global = team_stats["_team_global_id"].ne("")
        team_stats.loc[stats_has_global, "_team_key"] = (
            "global:" + team_stats.loc[stats_has_global, "_team_global_id"].astype(str)
        )
        team_stats = team_stats[
            team_stats["_year"].notna()
            & (team_stats["_league_int"] == league_id)
            & (team_stats["_competition"] == competition_key)
            & team_stats["_team_key"].astype(str).ne("")
            & (team_stats["_year"] <= cutoff)
        ].copy()

        def team_strength(team_key: str, year: int) -> float:
            candidates = team_stats[
                (team_stats["_team_key"].astype(str) == str(team_key))
                & (team_stats["_year"] == int(year))
            ]
            if candidates.empty:
                return float("nan")
            row = candidates.iloc[-1]
            net = _finite(row.get("net_rtg"), np.nan)
            if math.isfinite(net):
                return float(net)
            offense = _finite(row.get("offensive_rating"), np.nan)
            defense = _finite(row.get("defensive_rating"), np.nan)
            return float(offense - defense) if math.isfinite(offense) and math.isfinite(defense) else float("nan")

        def role_bucket(value):
            if value is None or pd.isna(value):
                return None
            raw = str(value).strip().upper()
            if not raw or raw in {"NAN", "NONE", "UNKNOWN", "N/A"}:
                return None
            compact = raw.replace(" ", "").replace("_", "")
            tokens = {
                token for token in compact.replace("-", "/").split("/")
                if token
            }
            if (
                compact in {"C", "5", "CENTER", "CENTRE", "PIVOT"}
                or "CENTER" in compact or "CENTRE" in compact
                or "PIVOT" in compact
                or tokens.intersection({"C", "5"})
            ):
                return "C"
            if (
                compact in {"PG", "SG", "G", "1", "2", "GUARD", "PLAYMAKER"}
                or "GUARD" in compact or "PLAYMAKER" in compact
                or tokens.intersection({"PG", "SG", "G", "1", "2"})
            ):
                return "G"
            if (
                compact in {"F", "SF", "PF", "3", "4", "FORWARD", "ALA"}
                or "FORWARD" in compact or "ALA" in compact
                or tokens.intersection({"F", "SF", "PF", "3", "4"})
            ):
                return "F"
            return None

        meta_by_global_lower = {
            key.casefold(): value for key, value in meta_by_global.items()
        }
        rating_cache: dict[tuple[str, int], int | None] = {}

        def roster_metrics(team_key: str, roster_year: int, focal_id: str, rating_year: int):
            member_ids = sorted(
                roster_by_team_year.get((str(team_key), int(roster_year)), set())
                - {str(focal_id)}
            )
            if not member_ids:
                return None
            scored = []
            for member_id in member_ids:
                cache_key = (str(member_id), int(rating_year))
                if cache_key not in rating_cache:
                    try:
                        rating_cache[cache_key] = self._bb_rating_outcome_for_season(
                            str(member_id), source_league, int(rating_year), competition_key
                        )
                    except (ValueError, KeyError, TypeError, RuntimeError):
                        rating_cache[cache_key] = None
                rating = rating_cache[cache_key]
                if rating is None:
                    continue
                prior_row = player_rows_by_global_year.get((str(member_id), int(rating_year)), {})
                meta = meta_by_global_lower.get(str(member_id).casefold(), {})
                role_value = next((
                    value for value in (
                        prior_row.get("ruolo_combinato"),
                        prior_row.get("role"),
                        prior_row.get("position"),
                        meta.get("position"),
                    )
                    if value is not None and not pd.isna(value) and str(value).strip()
                ), None)
                minutes = _finite(prior_row.get("minutes_per_game"), 0.0)
                scored.append({
                    "global_id": str(member_id),
                    "rating": float(rating),
                    "minutes": max(float(minutes), 0.0) if math.isfinite(float(minutes)) else 0.0,
                    "role": role_bucket(role_value),
                })
            rotation_size = min(len(member_ids), 8)
            minimum_rated = max(5, int(math.ceil(rotation_size * 0.70)))
            if len(scored) < minimum_rated:
                return None
            scored.sort(key=lambda item: (item["minutes"], item["rating"]), reverse=True)
            rotation = scored[:8]
            if len(rotation) < 5:
                return None
            role_counts = {
                bucket: sum(item["role"] == bucket for item in rotation)
                for bucket in ("G", "F", "C")
            }
            known_roles = sum(role_counts.values())
            if known_roles < max(5, int(math.ceil(len(rotation) * 0.70))):
                return None
            probabilities = [
                count / known_roles for count in role_counts.values() if count > 0
            ]
            entropy = -sum(value * math.log(value) for value in probabilities)
            role_coverage = float(np.clip(entropy / math.log(3.0), 0.0, 1.0))
            return {
                "quality": float(np.mean([item["rating"] for item in rotation])),
                "role_coverage": role_coverage,
                "rated_share": min(1.0, float(len(scored) / max(rotation_size, 1))),
                "role_observed_share": float(known_roles / max(len(rotation), 1)),
                "roster_size": int(len(member_ids)),
                "rated_players": int(len(scored)),
                "rotation_ids": [item["global_id"] for item in rotation],
            }

        def focal_role(row, meta):
            return next((
                str(value).strip() for value in (
                    row.get("ruolo_combinato"), row.get("role"), row.get("position"),
                    meta.get("position"),
                )
                if value is not None and not pd.isna(value) and str(value).strip()
            ), "unknown")

        records = []
        for focal_global_id, group in frame.groupby("_global_id", sort=False):
            group = group.sort_values("_year", kind="stable").reset_index(drop=True)
            valid_transitions = []
            # Five consecutive completed seasons are required:
            # t-3/t-2 adjustment, t-2/t-1 placebo, t exposure, t+1 outcome.
            for idx in range(4, len(group)):
                older, prior, baseline, exposure, after = (
                    group.iloc[idx - 4], group.iloc[idx - 3], group.iloc[idx - 2],
                    group.iloc[idx - 1], group.iloc[idx]
                )
                years = [int(row["_year"]) for row in (older, prior, baseline, exposure, after)]
                if years != list(range(years[0], years[0] + 5)):
                    continue
                team_keys = [str(row.get("_team_key", "")).strip()
                             for row in (older, prior, baseline, exposure, after)]
                if not team_keys[0] or len(set(team_keys)) != 1:
                    continue
                cluster_id = cluster_id_by_team_key.get(team_keys[0])
                if cluster_id is None:
                    continue
                valid_transitions.append((older, prior, baseline, exposure, after, years, team_keys[0], cluster_id))
            if not valid_transitions:
                continue

            older, prior, baseline, exposure, after, years, stable_team_key, cluster_id = valid_transitions[-1]
            older_year, prior_year, baseline_year, exposure_year, outcome_year = years
            focal_id = str(focal_global_id).strip()
            baseline_rating = self._bb_rating_outcome_for_season(
                focal_id, source_league, baseline_year, competition_key
            )
            prior_rating = self._bb_rating_outcome_for_season(
                focal_id, source_league, prior_year, competition_key
            )
            older_rating = self._bb_rating_outcome_for_season(
                focal_id, source_league, older_year, competition_key
            )
            outcome_rating = self._bb_rating_outcome_for_season(
                focal_id, source_league, outcome_year, competition_key
            )
            if any(value is None for value in (
                baseline_rating, prior_rating, older_rating, outcome_rating
            )):
                continue

            baseline_roster = roster_metrics(
                stable_team_key, baseline_year, focal_id, baseline_year
            )
            exposure_roster = roster_metrics(
                stable_team_key, exposure_year, focal_id, baseline_year
            )
            if baseline_roster is None or exposure_roster is None:
                continue
            quality_delta = exposure_roster["quality"] - baseline_roster["quality"]
            complementarity_delta = (
                exposure_roster["role_coverage"] - baseline_roster["role_coverage"]
            )
            # Keep upgrade and deterioration contrasts separate. Stable rosters
            # form the shared control group; mixed-direction changes are excluded.
            stable_roster = (
                -2.0 < quality_delta < 2.0
                and -0.10 < complementarity_delta < 0.10
            )
            material_upgrade = (
                (quality_delta >= 2.0 or complementarity_delta >= 0.10)
                and quality_delta > -2.0
                and complementarity_delta > -0.10
            )
            material_deterioration = (
                (quality_delta <= -2.0 or complementarity_delta <= -0.10)
                and quality_delta < 2.0
                and complementarity_delta < 0.10
            )
            if not (stable_roster or material_upgrade or material_deterioration):
                continue
            treatment_upgrade = 1 if material_upgrade else 0 if stable_roster else np.nan
            treatment_decline = 1 if material_deterioration else 0 if stable_roster else np.nan

            baseline_members = roster_by_team_year.get(
                (stable_team_key, baseline_year), set()
            ) - {focal_id}
            exposure_members = roster_by_team_year.get(
                (stable_team_key, exposure_year), set()
            ) - {focal_id}
            union_members = baseline_members | exposure_members
            turnover_share = (
                len(baseline_members.symmetric_difference(exposure_members))
                / max(len(union_members), 1)
            )
            baseline_row = baseline.to_dict()
            focal_meta = meta_by_global_lower.get(focal_id.casefold(), {})
            age = _finite(baseline_row.get("age"), np.nan)
            if not math.isfinite(age):
                age = _finite(focal_meta.get("age"), np.nan)
            if not math.isfinite(age):
                try:
                    birth_year = pd.to_datetime(
                        focal_meta.get("birth_date"), errors="raise"
                    ).year
                    age = float(baseline_year - birth_year)
                except (TypeError, ValueError, OverflowError):
                    age = np.nan

            records.append({
                "global_id": focal_id,
                "league_key": str(self._league_key(source_league) or "").strip().upper(),
                "competition": competition_key,
                "transition_season": int(outcome_year),
                # Legacy alias maps to the upgrade arm; both directional
                # treatment flags are persisted and estimated separately.
                "treatment": int(treatment_upgrade) if pd.notna(treatment_upgrade) else np.nan,
                "treatment_upgrade": treatment_upgrade,
                "treatment_decline": treatment_decline,
                "outcome": float(outcome_rating),
                "baseline_bb_rating": float(baseline_rating),
                "pretrend_delta_bb_rating": float(prior_rating) - float(older_rating),
                "pretrend_placebo_delta_bb_rating": float(baseline_rating) - float(prior_rating),
                "team_pre_id": int(cluster_id),
                "team_post_id": int(cluster_id),
                "focal_team_changed": False,
                "minutes_pre": _finite(baseline_row.get("minutes_per_game"), np.nan),
                "usage_pre": _ratio(baseline_row.get("usg_pct"), np.nan),
                "age_pre": age,
                "team_strength_pre": team_strength(stable_team_key, baseline_year),
                "roster_quality_pre": float(baseline_roster["quality"]),
                "roster_complementarity_pre": float(baseline_roster["role_coverage"]),
                "roster_quality_delta": float(quality_delta),
                "roster_complementarity_delta": float(complementarity_delta),
                "roster_turnover_share": float(turnover_share),
                "roster_exposure_season": int(exposure_year),
                "roster_baseline_season": int(baseline_year),
                "roster_outcome_season": int(outcome_year),
                "roster_size_pre": int(baseline_roster["roster_size"]),
                "roster_size_exposure": int(exposure_roster["roster_size"]),
                "roster_rated_share_pre": float(baseline_roster["rated_share"]),
                "roster_rated_share_exposure": float(exposure_roster["rated_share"]),
                "roster_role_observed_share_pre": float(baseline_roster["role_observed_share"]),
                "roster_role_observed_share_exposure": float(exposure_roster["role_observed_share"]),
                "roster_quality_exposure": float(exposure_roster["quality"]),
                "roster_complementarity_exposure": float(exposure_roster["role_coverage"]),
                "roster_new_teammates": int(len(exposure_members - baseline_members)),
                "roster_departed_teammates": int(len(baseline_members - exposure_members)),
                "role_pre": focal_role(baseline_row, focal_meta),
            })
        if not records:
            return empty
        return pd.DataFrame(records).sort_values(
            ["global_id", "transition_season"], kind="stable"
        ).drop_duplicates("global_id", keep="last").reset_index(drop=True)

    def refresh_roster_context_causal_panel(
        self, database_engine, *, source_league, competition: str, through_season: int
    ) -> dict[str, Any]:
        """Refresh deterioration and upgrade roster cohorts independently."""
        if self.bb_rating_engine is None:
            return {"status": "not_written", "rows": 0, "reason": "canonical_bb_rating_engine_unavailable"}
        league_key = str(self._league_key(source_league) or "").strip().upper()
        if not league_key:
            return {"status": "not_written", "rows": 0, "reason": "league_context_required"}
        competition_key = normalize_competition(competition)
        panel = self._build_roster_context_causal_panel(
            source_league, competition_key, int(through_season)
        )

        def clear_source(source_type: str) -> int:
            with database_engine.begin() as connection:
                result = connection.execute(
                    text(
                        'DELETE FROM "AI_Source"."SimulationCausalPanel" '
                        "WHERE source_type = :source_type "
                        "AND league_key = :league_key AND competition = :competition"
                    ),
                    {
                        "source_type": source_type,
                        "league_key": league_key,
                        "competition": competition_key,
                    },
                )
            return max(0, int(getattr(result, "rowcount", 0) or 0))

        if panel.empty:
            try:
                deleted = clear_source("roster_context") + clear_source("roster_context_upgrade")
                return {
                    "status": "refreshed", "rows": 0, "deleted_rows": deleted,
                    "decline_rows": 0, "upgrade_rows": 0,
                    "reason": "no_supported_completed_roster_transitions",
                }
            except Exception as exc:
                return {
                    "status": "failed", "rows": 0,
                    "reason": "empty_roster_panel_cleanup_failed:" + str(exc)[:200],
                }

        outcomes: dict[str, dict[str, Any]] = {}
        for source_type, treatment_column, label in (
            ("roster_context", "treatment_decline", "deterioration"),
            ("roster_context_upgrade", "treatment_upgrade", "upgrade"),
        ):
            subset = panel[
                pd.to_numeric(panel[treatment_column], errors="coerce").isin([0, 1])
            ].copy()
            if subset.empty:
                try:
                    deleted = clear_source(source_type)
                    outcomes[label] = {
                        "status": "refreshed", "rows": 0,
                        "deleted_rows": deleted,
                        "reason": "no_supported_directional_roster_cohort",
                    }
                except Exception as exc:
                    outcomes[label] = {
                        "status": "failed", "rows": 0,
                        "reason": "empty_directional_panel_cleanup_failed:" + str(exc)[:200],
                    }
                continue
            subset["treatment"] = pd.to_numeric(
                subset[treatment_column], errors="coerce"
            ).astype(int)
            outcomes[label] = persist_causal_panel(
                subset, database_engine, source_type=source_type,
                league_key=league_key, competition=competition_key,
            )

        failed = [
            label for label, result in outcomes.items()
            if result.get("status") == "failed"
        ]
        return {
            "status": "failed" if failed else "refreshed",
            "rows": sum(int(result.get("rows", 0) or 0) for result in outcomes.values()),
            "decline_rows": int(outcomes["deterioration"].get("rows", 0) or 0),
            "upgrade_rows": int(outcomes["upgrade"].get("rows", 0) or 0),
            "directional_results": outcomes,
            "reason": (
                "directional_roster_persistence_failed:" + ",".join(failed)
                if failed else None
            ),
        }
