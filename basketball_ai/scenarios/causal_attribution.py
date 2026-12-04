"""Guarded observational causal estimators for player/team attribution.

This module deliberately returns no effect when design, support or diagnostics
are inadequate. Its estimate is a cohort-level team-switch ATT, not a
player-specific causal effect.
"""
from __future__ import annotations

import math
import json
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import BigInteger, text
from sqlalchemy.dialects.postgresql import JSONB
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler


_REQUIRED = {
    "global_id", "treatment", "outcome", "baseline_bb_rating",
    "minutes_pre", "usage_pre", "age_pre", "team_strength_pre", "transition_season", "role_pre",
}


def roster_change_thresholds(spec: dict[str, Any] | None, key: str) -> dict[str, int]:
    """Return the pre-registered roster-churn thresholds for an exposure estimand.

    Legacy specs (without the keys) keep the original definitions: arrivals are
    "at least one new teammate vs none", exits are "at least one departure and no
    arrival vs no departure and no arrival".
    """
    spec = spec if isinstance(spec, dict) else {}
    nested = spec.get(key) if isinstance(spec.get(key), dict) else {}

    def read(name: str, default: int) -> int:
        value = spec.get(name, nested.get(name, default))
        try:
            return max(0, int(value))
        except (TypeError, ValueError):
            return default

    if key == "teammate_exposure":
        treated_min = max(1, read("treated_min_new_teammates", 1))
        return {
            "treated_min": treated_min,
            "control_max": min(read("control_max_new_teammates", 0), treated_min - 1),
        }
    treated_min = max(1, read("treated_min_departures", 1))
    return {
        "treated_min": treated_min,
        "control_max": min(read("control_max_departures", 0), treated_min - 1),
        "max_concurrent_arrivals": read("maximum_concurrent_arrivals", 0),
    }


def classify_exit_transitions(
    departed: pd.Series, arrived: pd.Series, stable_team: pd.Series, thresholds: dict[str, int]
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (eligible mask, treatment series, excluded-mixed mask) for exits."""
    low_arrivals = arrived <= thresholds["max_concurrent_arrivals"]
    treated = departed >= thresholds["treated_min"]
    control = departed <= thresholds["control_max"]
    base = stable_team & departed.notna() & arrived.notna()
    eligible = base & low_arrivals & (treated | control)
    mixed = base & ~low_arrivals & treated
    return eligible, treated.astype(int), mixed


def _unavailable(reason: str, *, rows: int = 0, treated: int = 0, control: int = 0) -> dict[str, Any]:
    return {
        "available": False,
        "estimand": "average_treatment_effect_on_treated_team_switchers",
        "effect_bb_rating_points": None,
        "confidence_interval_95": None,
        "identification": "unavailable",
        "reason": reason,
        "diagnostics": {
            "rows": int(rows), "treated": int(treated), "control": int(control),
        },
    }


def _smd(x_t: np.ndarray, x_c: np.ndarray) -> float:
    if not len(x_t) or not len(x_c):
        return math.inf
    var_t = float(np.var(x_t, ddof=1)) if len(x_t) > 1 else 0.0
    var_c = float(np.var(x_c, ddof=1)) if len(x_c) > 1 else 0.0
    pooled = math.sqrt((var_t + var_c) / 2.0)
    delta = float(np.mean(x_t) - np.mean(x_c))
    return abs(delta / pooled) if pooled > 1e-9 else (0.0 if abs(delta) < 1e-9 else math.inf)


def _weighted_smd(x_t: np.ndarray, x_c: np.ndarray, w_t: np.ndarray, w_c: np.ndarray) -> float:
    if not len(x_t) or not len(x_c):
        return math.inf
    w_t = np.asarray(w_t, dtype=float)
    w_c = np.asarray(w_c, dtype=float)
    w_t = w_t / max(float(w_t.sum()), 1e-12)
    w_c = w_c / max(float(w_c.sum()), 1e-12)
    mean_t = float(np.sum(w_t * x_t))
    mean_c = float(np.sum(w_c * x_c))
    var_t = float(np.sum(w_t * (x_t - mean_t) ** 2))
    var_c = float(np.sum(w_c * (x_c - mean_c) ** 2))
    pooled = math.sqrt((var_t + var_c) / 2.0)
    delta = abs(mean_t - mean_c)
    return delta / pooled if pooled > 1e-9 else (0.0 if delta < 1e-9 else 999.0)


#: Team-clustered inference. With at least ASYMPTOTIC_TEAM_CLUSTERS clusters the
#: cluster-robust influence-function SE is used as before. With MINIMUM_TEAM_CLUSTERS
#: to ASYMPTOTIC-1 clusters the SE is widened by a Webb wild cluster score-bootstrap-t
#: critical value (never below the t(G-1) value); below the minimum no estimate is made.
ASYMPTOTIC_TEAM_CLUSTERS = 10
MINIMUM_TEAM_CLUSTERS = 6
WILD_BOOTSTRAP_DRAWS = 4999
WILD_BOOTSTRAP_SEED = 20240607
_WEBB_WEIGHTS = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])


def few_cluster_critical_value(cluster_scores: np.ndarray, level: float = 0.95) -> float:
    """Two-sided critical value for a mean of a few clusters' influence scores.

    Score bootstrap-t (Webb 6-point weights, CR1 studentisation) combined with the
    t(G-1) quantile by taking the larger: conservative for small G, converging to
    the normal value as G grows.
    """
    from scipy import stats as scipy_stats

    scores = np.asarray(cluster_scores, dtype=float)
    groups = int(len(scores))
    if groups < 2:
        return math.inf
    rng = np.random.default_rng(WILD_BOOTSTRAP_SEED)
    weights = rng.choice(_WEBB_WEIGHTS, size=(WILD_BOOTSTRAP_DRAWS, groups))
    perturbed = weights * scores[None, :]
    numerator = perturbed.sum(axis=1)
    # Studentise around the bootstrap estimate (re-centred scores), exactly as the
    # CR1 standard error is computed around the point estimate.
    centred = perturbed - perturbed.mean(axis=1, keepdims=True)
    denominator = np.sqrt(groups / (groups - 1.0) * np.square(centred).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(denominator > 1e-12, np.abs(numerator) / denominator, 0.0)
    bootstrap_value = float(np.quantile(t_stat, level))
    t_value = float(scipy_stats.t.ppf(0.5 + level / 2.0, df=groups - 1))
    return max(bootstrap_value, t_value)


def _few_cluster_se(cluster_frame: pd.DataFrame, keys: list[str], n: int) -> tuple[float, int]:
    """CR1 SE widened to the bootstrap-t critical value, expressed as an equivalent SE."""
    grouped = cluster_frame.groupby(keys, sort=False, dropna=False)["influence"].sum().to_numpy(dtype=float)
    groups = int(len(grouped))
    if groups < 2:
        return math.inf, groups
    cr1 = math.sqrt(groups / (groups - 1.0) * float(np.square(grouped).sum())) / n
    return cr1 * few_cluster_critical_value(grouped) / 1.96, groups


def _att_influence_standard_error(
    outcome: np.ndarray,
    outcome_model: np.ndarray,
    treatment: np.ndarray,
    propensity: np.ndarray,
    effect: float,
    clusters: Any = None,
) -> tuple[float, str, int]:
    """Influence-function SE for an ATT, clustered when enough assignment groups exist."""
    n = int(len(outcome))
    t = np.asarray(treatment, dtype=int)
    treated_count = int(t.sum())
    if n < 2 or treated_count < 1 or treated_count >= n:
        return math.inf, "unavailable", 0
    residual = np.asarray(outcome, dtype=float) - np.asarray(outcome_model, dtype=float)
    p = np.clip(np.asarray(propensity, dtype=float), 0.001, 0.999)
    odds = np.zeros(n, dtype=float)
    controls = t == 0
    odds[controls] = p[controls] / (1.0 - p[controls])
    treated_share = treated_count / n
    influence = (
        t * (residual - float(effect))
        - (1 - t) * odds * residual
    ) / treated_share

    # A team-switch assignment links both the departure and destination
    # clubs. Use a two-way cluster sandwich for the primary ATT when both IDs
    # are available; same-team context treatments naturally collapse to one-way
    # clustering because pre/post team IDs are identical.
    if isinstance(clusters, pd.DataFrame) and clusters.shape[1] >= 2 and len(clusters) == n:
        cluster_frame = clusters.iloc[:, :2].copy().reset_index(drop=True)
        cluster_frame.columns = ["team_pre", "team_post"]
        cluster_frame["influence"] = influence
        if cluster_frame[["team_pre", "team_post"]].notna().all(axis=None):
            cluster_frame["team_pre"] = cluster_frame["team_pre"].astype(str)
            cluster_frame["team_post"] = cluster_frame["team_post"].astype(str)

            def cluster_variance(keys: list[str]) -> tuple[float, int]:
                grouped = cluster_frame.groupby(keys, sort=False, dropna=False)["influence"].sum()
                count = int(len(grouped))
                correction = count / (count - 1) if count > 1 else 1.0
                variance = (
                    correction
                    * float(np.square(grouped.to_numpy(dtype=float)).sum())
                    / (n * n)
                )
                return variance, count

            var_pre, n_pre = cluster_variance(["team_pre"])
            var_post, n_post = cluster_variance(["team_post"])
            var_intersection, n_intersection = cluster_variance(["team_pre", "team_post"])
            cluster_count = min(n_pre, n_post)
            if cluster_count >= ASYMPTOTIC_TEAM_CLUSTERS:
                variance = max(var_pre + var_post - var_intersection, 0.0)
                return (
                    math.sqrt(variance),
                    "two_way_team_cluster_robust_influence_function",
                    cluster_count,
                )
            if cluster_count >= MINIMUM_TEAM_CLUSTERS:
                # Two-way sandwiches are unreliable with few clusters: take the
                # more conservative of the two one-way wild-bootstrap SEs.
                se_pre, _ = _few_cluster_se(cluster_frame, ["team_pre"], n)
                se_post, _ = _few_cluster_se(cluster_frame, ["team_post"], n)
                return (
                    max(se_pre, se_post),
                    "wild_cluster_bootstrap_t_few_clusters_max_of_one_way",
                    cluster_count,
                )
            return (
                math.sqrt(max(float(np.var(influence, ddof=1)) / n, 0.0)),
                f"influence_function_iid_fallback_fewer_than_{MINIMUM_TEAM_CLUSTERS}_clusters",
                cluster_count,
            )

    cluster_values = pd.Series(clusters).reset_index(drop=True) if clusters is not None and not isinstance(
        clusters, pd.DataFrame
    ) else None
    if cluster_values is not None and len(cluster_values) == n and cluster_values.notna().all():
        grouped = pd.DataFrame({
            "cluster": cluster_values.astype(str),
            "influence": influence,
        }).groupby("cluster", sort=False)["influence"].sum()
        cluster_count = int(len(grouped))
        if cluster_count >= ASYMPTOTIC_TEAM_CLUSTERS:
            variance = (
                cluster_count / (cluster_count - 1)
                * float(np.square(grouped.to_numpy(dtype=float)).sum())
                / (n * n)
            )
            return math.sqrt(max(variance, 0.0)), "team_cluster_robust_influence_function", cluster_count
        if cluster_count >= MINIMUM_TEAM_CLUSTERS:
            few_frame = pd.DataFrame({"cluster": cluster_values.astype(str), "influence": influence})
            se_few, _ = _few_cluster_se(few_frame, ["cluster"], n)
            return se_few, "wild_cluster_bootstrap_t_few_clusters", cluster_count
        return (
            math.sqrt(max(float(np.var(influence, ddof=1)) / n, 0.0)),
            f"influence_function_iid_fallback_fewer_than_{MINIMUM_TEAM_CLUSTERS}_clusters",
            cluster_count,
        )
    return (
        math.sqrt(max(float(np.var(influence, ddof=1)) / n, 0.0)),
        "influence_function_iid_fallback_no_cluster_ids",
        0,
    )


def _with_player_cluster_se(
    se_result: tuple[float, str, int],
    outcome: np.ndarray,
    outcome_model: np.ndarray,
    treatment: np.ndarray,
    propensity: np.ndarray,
    effect: float,
    players: Any,
) -> tuple[float, str, int]:
    """Take the larger of the team-cluster SE and a player-cluster SE.

    Several transitions of the same player are correlated. When a panel holds
    repeated players, the standard error is the conservative maximum of the
    team-clustered and the player-clustered influence-function estimates.
    """
    se, method, count = se_result
    player_series = pd.Series(players).reset_index(drop=True).astype(str)
    n = int(len(player_series))
    if n < 2 or player_series.nunique() == n:
        return se_result
    t = np.asarray(treatment, dtype=int)
    treated_count = int(t.sum())
    if treated_count < 1 or treated_count >= n:
        return se_result
    residual = np.asarray(outcome, dtype=float) - np.asarray(outcome_model, dtype=float)
    p = np.clip(np.asarray(propensity, dtype=float), 0.001, 0.999)
    odds = np.where(t == 0, p / (1.0 - p), 0.0)
    influence = (t * (residual - float(effect)) - (1 - t) * odds * residual) / (treated_count / n)
    grouped = pd.Series(influence).groupby(player_series).sum()
    clusters = int(len(grouped))
    if clusters < 2:
        return se_result
    variance = clusters / (clusters - 1) * float(np.square(grouped.to_numpy(dtype=float)).sum()) / (n * n)
    player_se = math.sqrt(max(variance, 0.0))
    if player_se > se:
        return player_se, method + "+player_cluster_max", count
    return se, method + "+player_cluster_checked", count


def _estimate_team_switch_att_impl(
    panel: pd.DataFrame,
    *,
    require_pretrend_validation: bool = False,
    focus_global_id: str | None = None,
    treatment_label: str = "team_switch",
    propensity_c: float = 0.5,
    include_missing_pre_treatment_covariates: bool = False,
) -> dict[str, Any]:
    """Estimate a doubly robust ATT on next-season BB-Rating change.

    In strict mode, a pre-treatment BB-Rating trend placebo must have support,
    be balanced after weighting and have a 95% CI fully inside +/-2 BB-Rating
    points. Team-clustered uncertainty is required for a strict result.
    """
    if treatment_label not in {"team_switch", "team_context_decline", "teammate_exposure", "teammate_exit_exposure", "roster_context_upgrade", "roster_context_decline"}:
        return _unavailable("unsupported_team_attribution_treatment")
    if not isinstance(panel, pd.DataFrame) or panel.empty:
        result = _unavailable("causal_panel_empty")
        result["estimand"] = (
            "average_treatment_effect_on_treated_same_team_context_decliners"
            if treatment_label == "team_context_decline"
            else "average_treatment_effect_on_treated_focal_player_roster_exposures"
            if treatment_label == "teammate_exposure"
            else "average_treatment_effect_on_treated_focal_player_teammate_exit_exposures"
            if treatment_label == "teammate_exit_exposure"
            else "average_treatment_effect_on_treated_roster_support_upgrades"
            if treatment_label == "roster_context_upgrade"
            else "average_treatment_effect_on_treated_roster_support_declines"
            if treatment_label == "roster_context_decline"
            else "average_treatment_effect_on_treated_team_switchers"
        )
        return result
    missing = sorted(_REQUIRED - set(panel.columns))
    if missing:
        return _unavailable("causal_panel_missing_columns:" + ",".join(missing), rows=len(panel))

    frame = panel.copy()
    frame["treatment"] = pd.to_numeric(frame["treatment"], errors="coerce")
    frame["outcome"] = pd.to_numeric(frame["outcome"], errors="coerce")
    for col in (
        "baseline_bb_rating", "minutes_pre", "usage_pre", "age_pre",
        "team_strength_pre", "transition_season",
    ):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["role_pre"] = frame["role_pre"].fillna("unknown").astype(str).str.strip().replace("", "unknown")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    complete_case_columns = [
        "global_id", "treatment", "outcome", "baseline_bb_rating", "transition_season",
    ]
    if not include_missing_pre_treatment_covariates:
        complete_case_columns.extend(["minutes_pre", "usage_pre", "age_pre"])
    frame = frame.dropna(subset=complete_case_columns)
    # One row per player and transition season. Panels built for serving and
    # validation can hold several transitions of the same player; those rows are
    # not independent, so the standard error below also clusters by player.
    frame = frame[frame["treatment"].isin([0, 1])].sort_values(
        "transition_season", kind="stable"
    ).drop_duplicates(["global_id", "transition_season"], keep="last")
    if frame.empty:
        return _unavailable("causal_panel_has_no_complete_outcomes")

    # Version 1.2 keeps valid treatment/outcome rows when a pre-treatment
    # covariate is missing. Median imputation is paired with a missingness flag,
    # so missing source history is visible to the propensity/outcome models.
    # Outcomes and baseline BB-Rating are never imputed.
    if include_missing_pre_treatment_covariates:
        for column in ("minutes_pre", "usage_pre", "age_pre"):
            missing = frame[column].isna()
            observed_median = frame[column].median(skipna=True)
            if pd.isna(observed_median) or not math.isfinite(float(observed_median)):
                return _unavailable(
                    "pre_treatment_covariate_history_unavailable:" + column,
                    rows=len(frame),
                    treated=int(frame["treatment"].sum()),
                    control=int((1 - frame["treatment"]).sum()),
                )
            frame[column + "_missing"] = missing.astype(float)
            frame[column] = frame[column].fillna(float(observed_median))

    # Keep rows without a historical team-strength value, while making that
    # missingness explicit in the model. This does not fabricate an observed
    # team metric; the missingness indicator represents absent source history.
    team_strength_missing = frame["team_strength_pre"].isna()
    team_strength_median = frame["team_strength_pre"].median(skipna=True)
    if pd.isna(team_strength_median) or not math.isfinite(float(team_strength_median)):
        return _unavailable(
            "team_strength_history_unavailable",
            rows=len(frame),
            treated=int(frame["treatment"].sum()),
            control=int((1 - frame["treatment"]).sum()),
        )
    source_team_strength_missing_rows = int(team_strength_missing.sum())
    frame["team_strength_pre_missing"] = team_strength_missing.astype(float)
    frame["team_strength_pre"] = frame["team_strength_pre"].fillna(float(team_strength_median))

    roster_pre_covariates: list[str] = []
    if treatment_label in {"roster_context_upgrade", "roster_context_decline", "teammate_exit_exposure"}:
        for column in ("roster_quality_pre", "roster_complementarity_pre"):
            if column not in frame.columns:
                return _unavailable("roster_context_pre_treatment_features_unavailable:" + column, rows=len(frame))
            frame[column] = pd.to_numeric(frame[column], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            if frame[column].isna().any():
                return _unavailable("roster_context_pre_treatment_history_incomplete:" + column, rows=len(frame))
            roster_pre_covariates.append(column)

    if require_pretrend_validation:
        if "pretrend_placebo_delta_bb_rating" not in frame.columns:
            return _unavailable("pretrend_history_unavailable", rows=len(frame))
        frame["pretrend_placebo_delta_bb_rating"] = pd.to_numeric(
            frame["pretrend_placebo_delta_bb_rating"], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)
        if not frame["pretrend_placebo_delta_bb_rating"].notna().any():
            return _unavailable("pretrend_history_unavailable", rows=len(frame))
        if not {"team_pre_id", "team_post_id"}.issubset(frame.columns):
            return _unavailable("team_cluster_ids_unavailable_for_strict_causal_estimate", rows=len(frame))
        if frame["team_pre_id"].isna().any() or frame["team_post_id"].isna().any():
            return _unavailable("team_cluster_ids_incomplete_for_strict_causal_estimate", rows=len(frame))
        if frame["team_pre_id"].nunique() < MINIMUM_TEAM_CLUSTERS or frame["team_post_id"].nunique() < MINIMUM_TEAM_CLUSTERS:
            return _unavailable("team_cluster_support_insufficient", rows=len(frame))

        base_numeric_covariates = [
            "baseline_bb_rating", "minutes_pre", "usage_pre", "age_pre",
            "team_strength_pre", "team_strength_pre_missing", "transition_season",
        ]
        if include_missing_pre_treatment_covariates:
            base_numeric_covariates.extend([
                "minutes_pre_missing", "usage_pre_missing", "age_pre_missing",
            ])
        if treatment_label in {"team_switch", "teammate_exposure", "teammate_exit_exposure", "roster_context_upgrade", "roster_context_decline"}:
            if "pretrend_delta_bb_rating" not in frame.columns:
                return _unavailable("pretrend_covariate_history_unavailable", rows=len(frame))
            frame["pretrend_delta_bb_rating"] = pd.to_numeric(
                frame["pretrend_delta_bb_rating"], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan)
            frame["pretrend_covariate_missing"] = frame["pretrend_delta_bb_rating"].isna().astype(float)
            pretrend_covariate_median = frame["pretrend_delta_bb_rating"].median(skipna=True)
            if pd.isna(pretrend_covariate_median):
                return _unavailable("pretrend_covariate_history_unavailable", rows=len(frame))
            frame["pretrend_delta_bb_rating"] = frame["pretrend_delta_bb_rating"].fillna(
                float(pretrend_covariate_median)
            )
            numeric_covariates = base_numeric_covariates + roster_pre_covariates + [
                "pretrend_delta_bb_rating", "pretrend_covariate_missing",
            ]
        else:
            # For same-team context decline, the placebo is BB-Rating change
            # before the context treatment. Do not include that same delta in
            # the propensity covariates, otherwise the falsification is tautological.
            numeric_covariates = base_numeric_covariates
    else:
        numeric_covariates = [
            "baseline_bb_rating", "minutes_pre", "usage_pre", "age_pre",
            "team_strength_pre", "team_strength_pre_missing", "transition_season",
        ]
        if include_missing_pre_treatment_covariates:
            numeric_covariates.extend([
                "minutes_pre_missing", "usage_pre_missing", "age_pre_missing",
            ])

    role_dummies = pd.get_dummies(frame["role_pre"], prefix="role", drop_first=True, dtype=float)
    covariate_frame = pd.concat(
        [frame[numeric_covariates].reset_index(drop=True), role_dummies.reset_index(drop=True)],
        axis=1,
    )
    covariates = list(covariate_frame.columns)
    n = len(frame)
    t = frame["treatment"].to_numpy(dtype=int) if n else np.array([], dtype=int)
    nt = int(t.sum())
    nc = int(n - nt)
    if n < 60 or nt < 20 or nc < 20:
        return _unavailable("insufficient_treated_control_support", rows=n, treated=nt, control=nc)

    x = covariate_frame.to_numpy(dtype=float)
    # The target is the change from the pre-treatment season to the next
    # completed season. Controls represent the counterfactual change without a
    # team switch, rather than a difference in raw rating levels.
    y = frame["outcome"].to_numpy(dtype=float) - frame["baseline_bb_rating"].to_numpy(dtype=float)
    x_original = x.copy()
    t_original = t.copy()
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    try:
        propensity_model = LogisticRegression(max_iter=2000, C=float(propensity_c), solver="lbfgs")
        propensity = propensity_model.fit(x_scaled, t).predict_proba(x_scaled)[:, 1]
        overlap_lower = 0.05
        overlap_upper = 0.95
        required_treated_overlap_share = 0.80
        required_per_arm = 20
        required_control_effective_sample_size = 20.0
        in_overlap = (propensity >= overlap_lower) & (propensity <= overlap_upper)
        overlap_share = float(in_overlap.mean())
        treated_overlap_count = int((in_overlap & (t == 1)).sum())
        control_overlap_count = int((in_overlap & (t == 0)).sum())
        treated_overlap_share = float(treated_overlap_count / nt) if nt else 0.0
        control_propensity_in_overlap = propensity[(t == 0) & in_overlap]
        control_weights_in_overlap = control_propensity_in_overlap / (1.0 - control_propensity_in_overlap)
        control_weight_sum = float(control_weights_in_overlap.sum())
        control_weight_square_sum = float(np.square(control_weights_in_overlap).sum())
        control_effective_sample_size = (
            control_weight_sum**2 / control_weight_square_sum
            if control_weight_square_sum > 1e-12 else 0.0
        )
        overlap_failure_reasons: list[str] = []
        if treated_overlap_share < required_treated_overlap_share:
            overlap_failure_reasons.append("treated_overlap_share_below_0.80")
        if treated_overlap_count < required_per_arm:
            overlap_failure_reasons.append("treated_overlap_below_20")
        if control_overlap_count < required_per_arm:
            overlap_failure_reasons.append("control_overlap_below_20")

        def arm_diagnostics(arm: int) -> dict[str, Any]:
            scores = propensity[t == arm]
            arm_overlap = in_overlap[t == arm]
            below = scores < overlap_lower
            above = scores > overlap_upper
            quantiles = {
                name: round(float(np.quantile(scores, q)), 5)
                for name, q in (
                    ("min", 0.0), ("p01", 0.01), ("p05", 0.05),
                    ("p25", 0.25), ("p50", 0.50), ("p75", 0.75),
                    ("p95", 0.95), ("p99", 0.99), ("max", 1.0),
                )
            } if len(scores) else {}
            return {
                "rows": int(len(scores)),
                "within_overlap": int(arm_overlap.sum()),
                "within_overlap_share": round(float(arm_overlap.mean()), 5) if len(scores) else 0.0,
                "below_lower": int(below.sum()),
                "below_lower_share": round(float(below.mean()), 5) if len(scores) else 0.0,
                "above_upper": int(above.sum()),
                "above_upper_share": round(float(above.mean()), 5) if len(scores) else 0.0,
                "quantiles": quantiles,
            }

        propensity_overlap_diagnostics = {
            "lower_bound": overlap_lower,
            "upper_bound": overlap_upper,
            "required_treated_overlap_share": required_treated_overlap_share,
            "required_per_arm": required_per_arm,
            "required_control_effective_sample_size": required_control_effective_sample_size,
            "rows_in_overlap": int(in_overlap.sum()),
            "rows_excluded_from_overlap": int((~in_overlap).sum()),
            "treated_in_overlap": treated_overlap_count,
            "control_in_overlap": control_overlap_count,
            "treated_overlap_share": round(treated_overlap_share, 5),
            "control_effective_sample_size": round(control_effective_sample_size, 3),
            "failure_reasons": overlap_failure_reasons,
            "treated": arm_diagnostics(1),
            "control": arm_diagnostics(0),
        }
        base_overlap_diagnostics = {
            "rows": n,
            "treated": nt,
            "control": nc,
            "propensity_overlap_share": round(overlap_share, 5),
            "treated_overlap_share": round(treated_overlap_share, 5),
            "control_effective_sample_size": round(control_effective_sample_size, 3),
            "propensity_overlap": propensity_overlap_diagnostics,
        }
        if overlap_failure_reasons:
            return _unavailable("propensity_overlap_failed", rows=n, treated=nt, control=nc) | {
                "diagnostics": base_overlap_diagnostics,
            }

        frame = frame.loc[in_overlap].reset_index(drop=True)
        x_scaled = x_scaled[in_overlap]
        y = y[in_overlap]
        t = t[in_overlap]
        propensity = propensity[in_overlap]
        nt, nc = int(t.sum()), int((1 - t).sum())
        if min(nt, nc) < 20:
            return _unavailable("insufficient_overlap_after_trim", rows=len(frame), treated=nt, control=nc)

        p = np.clip(propensity, overlap_lower, overlap_upper)
        control_weights_raw = p[t == 0] / (1.0 - p[t == 0])
        control_weight_square_sum = float(np.square(control_weights_raw).sum())
        control_effective_sample_size = (
            float(control_weights_raw.sum()) ** 2 / control_weight_square_sum
            if control_weight_square_sum > 1e-12 else 0.0
        )
        if control_effective_sample_size < required_control_effective_sample_size:
            diagnostic_payload = {
                "rows": len(frame), "treated": nt, "control": nc,
                "propensity_overlap_share": round(overlap_share, 5),
                "treated_overlap_share": round(treated_overlap_share, 5),
                "control_effective_sample_size": round(control_effective_sample_size, 3),
                "propensity_overlap": propensity_overlap_diagnostics,
            }
            return _unavailable(
                "control_effective_sample_size_below_20", rows=len(frame), treated=nt, control=nc
            ) | {"diagnostics": diagnostic_payload}

        # ATT odds are normalized to the treated count, and the augmentation
        # correction is divided by n_t. This is the finite-sample ATT score.
        control_weights = control_weights_raw * (nt / max(float(control_weights_raw.sum()), 1e-12))
        m0 = LinearRegression().fit(x_scaled[t == 0], y[t == 0])
        mu0 = m0.predict(x_scaled)
        # Approximate individual counterfactual prediction intervals from the
        # control outcome model. They include residual outcome variance and the
        # leverage of the requested player's pre-treatment covariates.
        control_x = x_scaled[t == 0]
        control_y = y[t == 0]
        control_mu = mu0[t == 0]
        control_design = np.column_stack([np.ones(len(control_x)), control_x])
        control_rank = int(np.linalg.matrix_rank(control_design))
        residual_df = max(int(len(control_y) - control_rank), 1)
        residual_variance = float(np.square(control_y - control_mu).sum()) / residual_df
        try:
            control_design_inverse = np.linalg.pinv(control_design.T @ control_design)
        except np.linalg.LinAlgError:
            control_design_inverse = None
        treated_residual = y[t == 1] - mu0[t == 1]
        control_residual = y[t == 0] - mu0[t == 0]
        effect = float(
            np.mean(treated_residual)
            - np.sum(control_weights_raw * control_residual) / max(nt, 1)
        )
        team_clusters = (
            frame[["team_pre_id", "team_post_id"]]
            if {"team_pre_id", "team_post_id"}.issubset(frame.columns)
            else None
        )
        se, uncertainty_method, team_cluster_count = _with_player_cluster_se(
            _att_influence_standard_error(
                y, mu0, t, propensity, effect, clusters=team_clusters
            ),
            y, mu0, t, propensity, effect, frame["global_id"].to_numpy(),
        )
        ci = [round(effect - 1.96 * se, 3), round(effect + 1.96 * se, 3)]
        if require_pretrend_validation and team_cluster_count < MINIMUM_TEAM_CLUSTERS:
            return _unavailable(
                "team_cluster_support_insufficient_after_overlap",
                rows=len(frame), treated=nt, control=nc,
            ) | {"diagnostics": {
                **base_overlap_diagnostics,
                "team_cluster_count_after_overlap": team_cluster_count,
                "missing_team_strength_rows_before_imputation": source_team_strength_missing_rows,
            }}

        balance_before = {}
        balance_common_support = {}
        balance_after = {}
        treated_overlap_mask = (t_original == 1) & in_overlap
        control_overlap_mask = (t_original == 0) & in_overlap
        for idx, name in enumerate(covariates):
            balance_before[name] = round(_smd(
                x_original[t_original == 1, idx], x_original[t_original == 0, idx]
            ), 3)
            balance_common_support[name] = round(_smd(
                x_original[treated_overlap_mask, idx], x_original[control_overlap_mask, idx]
            ), 3)
            balance_after[name] = round(_weighted_smd(
                x_scaled[t == 1, idx], x_scaled[t == 0, idx], np.ones(nt), control_weights
            ), 3)
        max_smd_covariate = max(balance_after, key=balance_after.get) if balance_after else None
        max_smd = balance_after[max_smd_covariate] if max_smd_covariate else math.inf
        balance_diagnostics = {
            "standardized_mean_difference_before": balance_before,
            "standardized_mean_difference_common_support_unweighted": balance_common_support,
            "standardized_mean_difference_after": balance_after,
            "max_abs_smd_after": round(max_smd, 3),
            "max_abs_smd_covariate": max_smd_covariate,
        }
        if max_smd > 0.25:
            return _unavailable("covariate_balance_failed", rows=len(frame), treated=nt, control=nc) | {
                "diagnostics": {
                    "rows": len(frame), "treated": nt, "control": nc,
                    "propensity_overlap_share": round(overlap_share, 3),
                    "treated_overlap_share": round(treated_overlap_share, 3),
                    "control_effective_sample_size": round(control_effective_sample_size, 3),
                    "propensity_overlap": propensity_overlap_diagnostics,
                    "missing_team_strength_rows_before_imputation": source_team_strength_missing_rows,
                    **balance_diagnostics,
                }
            }

        pretrend_payload = None
        if require_pretrend_validation:
            # Use a distinct pre-treatment placebo outcome (t-2 to t-1).
            # The propensity model uses the earlier t-3 to t-2 trend, avoiding
            # a tautological test of a variable that was just balanced by design.
            pre_valid = frame["pretrend_placebo_delta_bb_rating"].notna().to_numpy()
            pre_t = t[pre_valid]
            pre_y = frame.loc[pre_valid, "pretrend_placebo_delta_bb_rating"].to_numpy(dtype=float)
            pre_p = propensity[pre_valid]
            pre_nt = int(pre_t.sum())
            pre_nc = int(len(pre_t) - pre_nt)
            if pre_nt < 20 or pre_nc < 20:
                return _unavailable(
                    "pretrend_placebo_support_insufficient",
                    rows=int(len(pre_t)), treated=pre_nt, control=pre_nc,
                ) | {"diagnostics": {
                    **base_overlap_diagnostics,
                    **balance_diagnostics,
                    "pretrend_placebo": {
                        "status": "insufficient_support",
                        "observed_rows": int(len(pre_t)),
                        "treated": pre_nt,
                        "control": pre_nc,
                    },
                }}
            pre_odds_control = pre_p[pre_t == 0] / (1.0 - pre_p[pre_t == 0])
            pre_effect = float(
                np.mean(pre_y[pre_t == 1])
                - np.sum(pre_odds_control * pre_y[pre_t == 0]) / max(pre_nt, 1)
            )
            pre_control_ess = (
                float(pre_odds_control.sum()) ** 2 / float(np.square(pre_odds_control).sum())
                if float(np.square(pre_odds_control).sum()) > 1e-12 else 0.0
            )
            pre_weights = pre_odds_control * (pre_nt / max(float(pre_odds_control.sum()), 1e-12))
            pretrend_smd = _weighted_smd(
                pre_y[pre_t == 1], pre_y[pre_t == 0],
                np.ones(pre_nt, dtype=float), pre_weights,
            )
            pre_clusters = frame.loc[pre_valid, "team_pre_id"]
            pre_se, pre_uncertainty_method, pre_cluster_count = _with_player_cluster_se(
                _att_influence_standard_error(
                    pre_y, np.zeros_like(pre_y), pre_t, pre_p, pre_effect, clusters=pre_clusters
                ),
                pre_y, np.zeros_like(pre_y), pre_t, pre_p, pre_effect,
                frame.loc[pre_valid, "global_id"].to_numpy(),
            )
            pre_ci = [round(pre_effect - 1.96 * pre_se, 3), round(pre_effect + 1.96 * pre_se, 3)]
            pretrend_payload = {
                "status": "passed",
                "placebo_att_bb_rating_points": round(pre_effect, 3),
                "placebo_ci_95": pre_ci,
                "equivalence_margin_bb_rating_points": 2.0,
                "pretrend_smd_after_weighting": round(pretrend_smd, 3),
                "required_max_pretrend_smd": 0.10,
                "observed_rows": int(len(pre_t)),
                "treated": pre_nt,
                "control": pre_nc,
                "control_effective_sample_size": round(pre_control_ess, 3),
                "cluster_count": pre_cluster_count,
                "uncertainty_method": pre_uncertainty_method,
            }
            if pre_cluster_count < MINIMUM_TEAM_CLUSTERS:
                pretrend_payload["status"] = "failed"
                pretrend_payload["reason"] = f"pretrend_team_cluster_support_below_{MINIMUM_TEAM_CLUSTERS}"
            elif pre_control_ess < 20:
                pretrend_payload["status"] = "failed"
                pretrend_payload["reason"] = "pretrend_control_effective_sample_size_below_20"
            elif pretrend_smd > 0.10:
                pretrend_payload["status"] = "failed"
                pretrend_payload["reason"] = "pretrend_weighted_balance_above_0.10"
            elif pre_ci[0] < -2.0 or pre_ci[1] > 2.0:
                pretrend_payload["status"] = "inconclusive"
                pretrend_payload["reason"] = "pretrend_placebo_ci_not_within_equivalence_margin"
            if pretrend_payload["status"] != "passed":
                return _unavailable(
                    "pretrend_placebo_" + str(pretrend_payload["status"]),
                    rows=len(frame), treated=nt, control=nc,
                ) | {
                    "diagnostics": {
                        **base_overlap_diagnostics,
                        **balance_diagnostics,
                        "missing_team_strength_rows_before_imputation": source_team_strength_missing_rows,
                        "pretrend_placebo": pretrend_payload,
                    }
                }

        focus_case = None
        if focus_global_id:
            focus_mask = frame["global_id"].astype(str).str.strip().str.casefold().eq(
                str(focus_global_id).strip().casefold()
            )
            focus_indices = np.flatnonzero(focus_mask.to_numpy())
            if not len(focus_indices):
                focus_case = {
                    "status": "unavailable",
                    "reason": "player_not_in_supported_switch_cohort",
                    "global_id": str(focus_global_id),
                }
            else:
                focus_idx = int(focus_indices[int(np.argmax(
                    pd.to_numeric(frame["transition_season"], errors="coerce")
                    .to_numpy(dtype=float)[focus_indices]
                ))])
                if int(t[focus_idx]) != 1:
                    focus_case = {
                        "status": "not_applicable",
                        "reason": "player_is_not_a_team_switcher_in_selected_transition",
                        "global_id": str(focus_global_id),
                    }
                elif require_pretrend_validation and pd.isna(
                    frame.iloc[focus_idx].get("pretrend_placebo_delta_bb_rating")
                ):
                    focus_case = {
                        "status": "unavailable",
                        "reason": "player_pretrend_placebo_history_missing",
                        "global_id": str(focus_global_id),
                    }
                else:
                    observed_delta = float(y[focus_idx])
                    counterfactual_delta = float(mu0[focus_idx])
                    prediction_se = None
                    if control_design_inverse is not None and math.isfinite(residual_variance):
                        focus_design = np.concatenate([[1.0], x_scaled[focus_idx]])
                        leverage = float(focus_design @ control_design_inverse @ focus_design)
                        if math.isfinite(leverage) and leverage >= -1e-9:
                            prediction_se = math.sqrt(
                                max(residual_variance * (1.0 + max(leverage, 0.0)), 0.0)
                            )
                    no_switch_prediction_interval = (
                        [
                            round(counterfactual_delta - 1.96 * prediction_se, 3),
                            round(counterfactual_delta + 1.96 * prediction_se, 3),
                        ]
                        if prediction_se is not None else None
                    )
                    excess_change_interval = (
                        [
                            round(observed_delta - no_switch_prediction_interval[1], 3),
                            round(observed_delta - no_switch_prediction_interval[0], 3),
                        ]
                        if no_switch_prediction_interval is not None else None
                    )
                    focus_case = {
                        "status": "modelled_counterfactual",
                        "global_id": str(focus_global_id),
                        "transition_season": int(frame.iloc[focus_idx]["transition_season"]),
                        "baseline_season": int(
                            frame.iloc[focus_idx].get(
                                "context_baseline_season",
                                int(frame.iloc[focus_idx]["transition_season"]) - 1,
                            )
                        ),
                        "observed_bb_rating_change_points": round(observed_delta, 3),
                        "counterfactual_label": (
                            "without_team_switch"
                            if treatment_label == "team_switch"
                            else "without_new_teammate_exposure"
                            if treatment_label == "teammate_exposure"
                            else "without_teammate_exit_exposure"
                            if treatment_label == "teammate_exit_exposure"
                            else "without_roster_support_upgrade"
                            if treatment_label == "roster_context_upgrade"
                            else "without_roster_support_deterioration"
                            if treatment_label == "roster_context_decline"
                            else "without_material_team_context_decline"
                        ),
                        "predicted_change_without_treatment_points": round(counterfactual_delta, 3),
                        "predicted_change_without_treatment_interval_95": no_switch_prediction_interval,
                        "observed_minus_counterfactual_points": round(
                            observed_delta - counterfactual_delta, 3
                        ),
                        "observed_minus_counterfactual_interval_95": excess_change_interval,
                        "predicted_change_without_team_switch_points": round(counterfactual_delta, 3),
                        "predicted_change_without_team_switch_interval_95": no_switch_prediction_interval,
                        "observed_minus_no_switch_counterfactual_points": round(
                            observed_delta - counterfactual_delta, 3
                        ),
                        "observed_minus_no_switch_counterfactual_interval_95": excess_change_interval,
                        "interpretation": (
                            "Individual-level modelled contrast, not an observed personal causal effect; "
                            "interpret only with the cohort gates and stated assumptions."
                        ),
                    }

        return {
            "available": True,
            "estimand": (
                "average_treatment_effect_on_treated_same_team_context_decliners"
                if treatment_label == "team_context_decline"
                else "average_treatment_effect_on_treated_focal_player_roster_exposures"
                if treatment_label == "teammate_exposure"
                else "average_treatment_effect_on_treated_focal_player_teammate_exit_exposures"
                if treatment_label == "teammate_exit_exposure"
                else "average_treatment_effect_on_treated_roster_support_upgrades"
                if treatment_label == "roster_context_upgrade"
                else "average_treatment_effect_on_treated_roster_support_declines"
                if treatment_label == "roster_context_decline"
                else "average_treatment_effect_on_treated_team_switchers"
            ),
            "target_population": (
                "stayers_with_material_team_context_decline_retained_within_common_support_[0.05,0.95]"
                if treatment_label == "team_context_decline"
                else "focal_players_with_new_teammate_exposure_retained_within_common_support_[0.05,0.95]"
                if treatment_label == "teammate_exposure"
                else "stable_team_focal_players_with_teammate_exit_only_retained_within_common_support_[0.05,0.95]"
                if treatment_label == "teammate_exit_exposure"
                else "stable_team_players_exposed_to_roster_support_upgrade_retained_within_common_support_[0.05,0.95]"
                if treatment_label == "roster_context_upgrade"
                else "stable_team_players_exposed_to_roster_support_deterioration_retained_within_common_support_[0.05,0.95]"
                if treatment_label == "roster_context_decline"
                else "treated_team_switchers_retained_within_propensity_common_support_[0.05,0.95]"
            ),
            "treatment": (
                "same_team_context_score_decline_from_t_minus_2_to_t_minus_1_at_least_0.10"
                if treatment_label == "team_context_decline"
                else "new_teammate_joins_focal_team_while_focal_team_stays_constant"
                if treatment_label == "teammate_exposure"
                else "at_least_one_preexisting_teammate_exits_and_no_new_teammate_arrives_while_focal_player_stays"
                if treatment_label == "teammate_exit_exposure"
                else "roster_quality_or_role_coverage_improves_between_baseline_and_exposure_season_while_focal_team_is_stable"
                if treatment_label == "roster_context_upgrade"
                else "roster_quality_or_role_coverage_deteriorates_between_baseline_and_exposure_season_while_focal_team_is_stable"
                if treatment_label == "roster_context_decline"
                else "team_switch_between_consecutive_completed_seasons"
            ),
            "outcome": (
                "cumulative_canonical_bb_rating_change_from_t_minus_2_to_t"
                if treatment_label == "team_context_decline"
                else "canonical_bb_rating_change_from_pre_roster_baseline_to_season_after_roster_exposure"
                if treatment_label in {"roster_context_upgrade", "roster_context_decline"}
                else "change_in_next_observed_season_canonical_bb_rating_points"
            ),
            "outcome_window": (
                "t_minus_2_to_t_inclusive_of_the_team_context_decline_period"
                if treatment_label == "team_context_decline"
                else "baseline_t_minus_2_to_outcome_t_after_exit_exposure_in_t_minus_1"
                if treatment_label == "teammate_exit_exposure"
                else "baseline_t_minus_1_to_outcome_t_plus_1_after_roster_exposure_in_t"
                if treatment_label in {"roster_context_upgrade", "roster_context_decline"}
                else "t_minus_1_to_t"
            ),
            "estimator": "doubly_robust_ATT_on_BB_Rating_change",
            "effect_bb_rating_points": round(effect, 3),
            "confidence_interval_95": ci,
            "identification": "observational_assumptions_required",
            "causal_readiness": (
                "partial_pending_out_of_time_and_sensitivity_validation"
                if require_pretrend_validation
                else "observational_estimate_not_causally_validated"
            ),
            "uncertainty_method": uncertainty_method,
            "team_cluster_count": team_cluster_count,
            "pretrend_placebo": pretrend_payload,
            "focus_player_counterfactual": focus_case,
            "diagnostics": {
                "rows": len(frame), "treated": nt, "control": nc,
                "propensity_overlap_share": round(overlap_share, 3),
                "treated_overlap_share": round(treated_overlap_share, 3),
                "control_effective_sample_size": round(control_effective_sample_size, 3),
                "propensity_overlap": propensity_overlap_diagnostics,
                "missing_team_strength_rows_before_imputation": source_team_strength_missing_rows,
                **balance_diagnostics,
            },
            "assumptions": [
                "No unmeasured confounding after conditioning on recorded pre-treatment covariates.",
                (
                    "Consistency of the newly observed shared-team relationship treatment."
                    if treatment_label == "teammate_exposure"
                    else "Consistency of the team-context-decline treatment."
                    if treatment_label == "team_context_decline"
                    else "Consistency of the team-switch treatment definition."
                ),
                "Positivity/common support within the analyzed league and competition and within the defined focal-player roster transition risk set.",
                "BB-Rating calibration is comparable across the included seasons.",
            ],
            "limitations": [
                (
                    "Cohort-level ATT for focal players with a newly observed named-teammate exposure retained within common support; not an individual player's causal effect."
                    if treatment_label == "teammate_exposure"
                    else "Cohort-level ATT for stable-team players exposed to teammate exits without concurrent arrivals; not an individual causal effect."
                    if treatment_label == "teammate_exit_exposure"
                    else "Cohort-level ATT for stayers with material team-context decline retained within common support; not an individual player's causal effect."
                    if treatment_label == "team_context_decline"
                    else "Cohort-level ATT on BB-Rating change for observed switchers retained within common support; not all switchers or an individual player's causal effect."
                ),
                "Observational estimate; it is not proof of causality and remains conditional on untestable assumptions.",
                "The estimate must not be used if calibration releases or league/competition contexts are not comparable.",
            ],
        }
    except (ValueError, np.linalg.LinAlgError) as exc:
        return _unavailable("estimator_failed:" + str(exc)[:160], rows=n, treated=nt, control=nc)



def estimate_team_switch_att(
    panel: pd.DataFrame,
    *,
    require_pretrend_validation: bool = False,
    focus_global_id: str | None = None,
    treatment_label: str = "team_switch",
    propensity_c: float | None = None,
    model_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the promoted causal protocol against a context-specific cohort.

    The active release fixes the estimator specification and primary propensity
    hyperparameter. Historical model validation may override C to run the
    documented sensitivity variants without changing the release artifact.
    """
    try:
        if model_spec is None:
            from basketball_ai.causal_model.protocol import FEATURE_VERSION, load_active_model

            active = load_active_model()
            base_spec = active["spec"]
            if treatment_label == "team_switch":
                if active.get("release_status") != "promoted":
                    return _unavailable(
                        "team_switch_requires_promoted_causal_attribution_release"
                    )
                spec = base_spec
                model_version = active["model_version"]
                release_status = active["release_status"]
            elif treatment_label in {
                "teammate_exposure", "teammate_exit_exposure", "team_context_decline"
            }:
                nested = base_spec.get(treatment_label)
                if not isinstance(nested, dict):
                    return _unavailable(
                        "causal_release_does_not_include_" + treatment_label
                    )
                if active.get("release_status") != "promoted":
                    return _unavailable(
                        treatment_label + "_requires_promoted_causal_attribution_release"
                    )
                if treatment_label in {"teammate_exit_exposure", "team_context_decline"}:
                    if base_spec.get("feature_version") != FEATURE_VERSION:
                        return _unavailable(
                            treatment_label + "_requires_promoted_causal_attribution_v1_4_release"
                        )
                model_version = active["model_version"]
                release_status = active["release_status"]
                spec = {**base_spec, **nested}
            else:
                return _unavailable("unsupported_treatment_protocol:" + treatment_label)
        else:
            root_spec = model_spec
            spec = root_spec
            if treatment_label in {"teammate_exposure", "teammate_exit_exposure", "team_context_decline"}:
                nested = root_spec.get(treatment_label)
                if isinstance(nested, dict):
                    spec = {**root_spec, **nested}
            model_version = str(root_spec.get("model_version", "1.0.0"))
            release_status = "candidate_validation"
            expected_estimand = {
                "team_switch": "average_treatment_effect_on_treated_team_switchers",
                "teammate_exposure": "average_treatment_effect_on_treated_focal_player_roster_exposures",
                "teammate_exit_exposure": "average_treatment_effect_on_treated_focal_player_teammate_exit_exposures",
                "team_context_decline": "average_treatment_effect_on_treated_same_team_context_decliners",
            }.get(treatment_label)
            if (
                treatment_label == "teammate_exposure"
                and spec.get("feature_version") in {
                    "causal-team-switch-pre-treatment-v1",
                    "causal-team-switch-pre-treatment-v2",
                }
            ):
                # Existing promoted v1.1/v1.2 artifacts retain the named-teammate
                # estimand until a v1.3 pooled roster-exposure candidate is promoted.
                expected_estimand = "average_treatment_effect_on_treated_new_teammate_exposures"
            if spec.get("estimand") != expected_estimand:
                return _unavailable("causal_model_estimand_mismatch")
        configured_c = (spec.get("hyperparameters") or {}).get("propensity_c", 0.5)
        resolved_c = float(configured_c if propensity_c is None else propensity_c)
        if not np.isfinite(resolved_c) or resolved_c <= 0:
            return _unavailable("causal_model_invalid_propensity_hyperparameter")
        result = _estimate_team_switch_att_impl(
            panel,
            require_pretrend_validation=require_pretrend_validation,
            focus_global_id=focus_global_id,
            treatment_label=treatment_label,
            propensity_c=resolved_c,
            include_missing_pre_treatment_covariates=bool({
                "minutes_pre_missing", "usage_pre_missing", "age_pre_missing"
            }.intersection(spec.get("features") or [])),
        )
        # Keep the active protocol estimand on both successful and unavailable
        # results; the low-level estimator's generic fallback label must not
        # leak a team-switch estimand for another causal component.
        result["estimand"] = str(spec.get("estimand") or result.get("estimand"))
        result["causal_model"] = {
            "name": "BBallstat Causal Attribution Model",
            "version": model_version,
            "release_status": release_status,
            "estimand": spec.get("estimand"),
            "feature_version": spec.get("feature_version"),
            "estimator": spec.get("estimator"),
            "propensity_c": resolved_c,
        }
        return result
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        return _unavailable("causal_model_release_unavailable:" + str(exc)[:180])


def estimate_teammate_exit_att(
    panel: pd.DataFrame,
    *,
    focus_global_id: str | None = None,
    propensity_c: float | None = None,
    model_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate exits separately from arrivals among players who stay with their team.

    Treatment requires at least one baseline teammate to leave and no new
    teammate to arrive in the same roster transition. Controls have neither
    departures nor arrivals. Mixed join/exit transitions are excluded so this
    estimand does not attribute a combined roster change to exits alone.
    """
    required = {
        "global_id", "roster_departed_teammates", "roster_new_teammates",
        "focal_team_changed", "outcome", "baseline_bb_rating",
    }
    if not isinstance(panel, pd.DataFrame) or panel.empty:
        return _unavailable("teammate_exit_panel_empty")
    missing = sorted(required - set(panel.columns))
    if missing:
        return _unavailable(
            "teammate_exit_panel_missing_columns:" + ",".join(missing),
            rows=len(panel),
        )
    frame = panel.copy()
    departed = pd.to_numeric(frame["roster_departed_teammates"], errors="coerce")
    arrived = pd.to_numeric(frame["roster_new_teammates"], errors="coerce")
    stable_team = frame["focal_team_changed"].map(
        lambda value: value is False or str(value).strip().casefold() in {"false", "0", "no"}
    )
    exit_spec = model_spec
    if exit_spec is None:
        try:
            from basketball_ai.causal_model.protocol import load_active_model

            exit_spec = load_active_model().get("spec")
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            exit_spec = None
    thresholds = roster_change_thresholds(exit_spec, "teammate_exit_exposure")
    # Restrict to clean exits or low-churn controls. Transitions with more than
    # the allowed concurrent arrivals are intentionally not used to estimate the
    # isolated departure exposure.
    eligible, treatment_flags, mixed_mask = classify_exit_transitions(
        departed, arrived, stable_team, thresholds
    )
    frame = frame.loc[eligible].copy()
    if frame.empty:
        return _unavailable("no_clean_teammate_exit_or_stable_roster_transitions", rows=len(panel))
    frame["treatment"] = treatment_flags.loc[frame.index].astype(int)
    result = estimate_team_switch_att(
        frame,
        require_pretrend_validation=True,
        focus_global_id=focus_global_id,
        treatment_label="teammate_exit_exposure",
        propensity_c=propensity_c,
        model_spec=model_spec,
    )
    result["estimand"] = "average_treatment_effect_on_treated_focal_player_teammate_exit_exposures"
    result["treatment"] = (
        "at_least_one_preexisting_teammate_exits_and_no_new_teammate_arrives_while_focal_player_stays"
    )
    result["exposure_unit"] = "unique_focal_player_transition"
    result["excluded_mixed_transitions"] = int(mixed_mask.sum())
    result["roster_change_thresholds"] = thresholds
    result.setdefault("limitations", []).append(
        "The exit estimand isolates departures only when no new teammate arrives in the same transition; mixed transitions are reported separately as roster changes and are not allocated to the exit effect."
    )
    return result




DOSE_RESPONSE_MIN_ROWS = 60
DOSE_RESPONSE_MIN_POSITIVE = 20
DOSE_RESPONSE_MIN_DOSE_SD = 0.02
DOSE_RESPONSE_UNIT = 0.10
_DOSE_COVARIATES = (
    "baseline_bb_rating", "minutes_pre", "usage_pre", "age_pre", "team_strength_pre",
    "roster_quality_pre", "roster_complementarity_pre",
)


def _cluster_ols_dose(
    design: np.ndarray, y: np.ndarray, column: int, teams: np.ndarray, players: np.ndarray,
) -> dict[str, Any]:
    """OLS coefficient of ``column`` with team-cluster (few-cluster aware) and player-cluster SE."""
    n, k = design.shape
    bread = np.linalg.pinv(design.T @ design)
    beta = bread @ design.T @ y
    resid = y - design @ beta
    row_scores = (design @ bread[:, column]) * resid  # influence of each row on beta[column]

    def cluster_scores(labels: np.ndarray) -> np.ndarray:
        return pd.Series(row_scores).groupby(pd.Series(labels).astype(str).to_numpy()).sum().to_numpy(dtype=float)

    team_scores = cluster_scores(teams)
    groups = int(len(team_scores))
    dof_adjust = (n - 1.0) / max(n - k, 1.0)
    se = math.inf
    method = "unavailable"
    if groups >= 2:
        cr1 = math.sqrt(groups / (groups - 1.0) * dof_adjust * float(np.square(team_scores).sum()))
        if groups >= ASYMPTOTIC_TEAM_CLUSTERS:
            se, method = cr1, "team_cluster_cr1"
        else:
            se, method = cr1 * few_cluster_critical_value(team_scores) / 1.96, "team_cluster_wild_bootstrap_t"
    player_scores = cluster_scores(players)
    if 1 < len(player_scores) < n:
        k_players = len(player_scores)
        player_se = math.sqrt(k_players / (k_players - 1.0) * dof_adjust * float(np.square(player_scores).sum()))
        if player_se > se:
            se, method = player_se, method + "+player_cluster_max"
    return {"beta": float(beta[column]), "se": float(se), "teams": groups, "method": method,
            "residual": resid, "beta_all": beta}


def estimate_roster_dose_response(
    panel: pd.DataFrame, *, dose: str, other_dose: str | None = None,
) -> dict[str, Any]:
    """Continuous-exposure (dose-response) effect of a roster change on the focal BB-Rating change.

    Informational estimand that runs alongside the binary treated/control arms: the
    outcome is ``outcome - baseline_bb_rating`` regressed on the dose with baseline
    covariates, the competing dose, role and season effects. The effect is reported
    per +0.10 dose (e.g. a rotation player with 20% of rotation minutes and BB-Rating 50).
    It is not a gate and not a player-specific effect.
    """
    needed = {"global_id", "outcome", "baseline_bb_rating", "team_pre_id", "transition_season", dose}
    if not isinstance(panel, pd.DataFrame) or panel.empty or not needed.issubset(panel.columns):
        return {"available": False, "reason": "dose_panel_missing_columns", "rows": 0}
    frame = panel.copy()
    for column in ("outcome", "baseline_bb_rating", dose):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["outcome", "baseline_bb_rating", dose, "team_pre_id"])
    frame = frame.drop_duplicates(["global_id", "transition_season"], keep="last").reset_index(drop=True)
    rows = int(len(frame))
    values = frame[dose].to_numpy(dtype=float)
    positive = int((values > 0).sum())
    dose_sd = float(np.std(values)) if rows else 0.0
    reasons = []
    if rows < DOSE_RESPONSE_MIN_ROWS:
        reasons.append("rows_below_%d" % DOSE_RESPONSE_MIN_ROWS)
    if positive < DOSE_RESPONSE_MIN_POSITIVE:
        reasons.append("positive_dose_rows_below_%d" % DOSE_RESPONSE_MIN_POSITIVE)
    if dose_sd < DOSE_RESPONSE_MIN_DOSE_SD:
        reasons.append("dose_variation_below_%.2f" % DOSE_RESPONSE_MIN_DOSE_SD)
    teams = frame["team_pre_id"].astype(str).to_numpy() if rows else np.array([])
    team_count = int(len(set(teams))) if rows else 0
    if team_count < MINIMUM_TEAM_CLUSTERS:
        reasons.append("team_clusters_below_%d" % MINIMUM_TEAM_CLUSTERS)
    base = {"rows": rows, "positive_dose_rows": positive, "team_clusters": team_count,
            "dose_sd": round(dose_sd, 4), "unit_dose_increase": DOSE_RESPONSE_UNIT}
    if reasons:
        return {"available": False, "reason": ",".join(reasons), **base}

    columns: list[np.ndarray] = [np.ones(rows), values]
    if other_dose and other_dose in frame.columns:
        columns.append(pd.to_numeric(frame[other_dose], errors="coerce").fillna(0.0).to_numpy(dtype=float))
    for name in _DOSE_COVARIATES:
        if name not in frame.columns:
            continue
        col = pd.to_numeric(frame[name], errors="coerce")
        fill = float(col.median()) if col.notna().any() else 0.0
        col = col.fillna(fill).to_numpy(dtype=float)
        std = float(np.std(col))
        if std > 1e-9:
            columns.append((col - float(np.mean(col))) / std)
    if "pretrend_delta_bb_rating" in frame.columns:
        pre = pd.to_numeric(frame["pretrend_delta_bb_rating"], errors="coerce")
        missing = pre.isna().to_numpy(dtype=float)
        pre_filled = pre.fillna(0.0).to_numpy(dtype=float)
        std = float(np.std(pre_filled))
        if std > 1e-9:
            columns.append(pre_filled / std)
        if 0 < missing.sum() < rows:
            columns.append(missing)
    for column_name, prefix in (("role_pre", "role"), ("transition_season", "season")):
        if column_name not in frame.columns:
            continue
        dummies = pd.get_dummies(frame[column_name].astype(str), prefix=prefix, drop_first=True, dtype=float)
        for dummy in dummies.columns:
            if float(dummies[dummy].std()) > 0:
                columns.append(dummies[dummy].to_numpy(dtype=float))
    design = np.column_stack(columns)
    y = frame["outcome"].to_numpy(dtype=float) - frame["baseline_bb_rating"].to_numpy(dtype=float)
    players = frame["global_id"].astype(str).to_numpy()
    fit = _cluster_ols_dose(design, y, 1, teams, players)
    if not math.isfinite(fit["se"]):
        return {"available": False, "reason": "dose_standard_error_unavailable", **base}
    unit = DOSE_RESPONSE_UNIT
    effect = unit * fit["beta"]
    half = 1.96 * unit * fit["se"]

    # Linearity check: does a quadratic term add anything (cluster-robust t)?
    centred = values - float(np.mean(values))
    quad = _cluster_ols_dose(np.column_stack([design, centred ** 2]), y, design.shape[1], teams, players)
    quad_t = quad["beta"] / quad["se"] if math.isfinite(quad["se"]) and quad["se"] > 0 else None

    positives = values[values > 0]
    cut = float(np.median(positives))
    change = y
    groups = [
        ("zero", values <= 0), ("low", (values > 0) & (values <= cut)), ("high", values > cut),
    ]
    descriptive = [{
        "group": name, "rows": int(mask.sum()),
        "mean_bb_rating_change": round(float(change[mask].mean()), 3) if mask.any() else None,
        "mean_dose": round(float(values[mask].mean()), 4) if mask.any() else None,
    } for name, mask in groups]
    return {
        "available": True, "reason": None, **base,
        "effect_per_0_10_dose_bb_rating_points": round(float(effect), 4),
        "confidence_interval_95": [round(float(effect - half), 4), round(float(effect + half), 4)],
        "ci_excludes_zero": bool(effect - half > 0 or effect + half < 0),
        "standard_error_method": fit["method"],
        "dose_quantiles": {
            f"p{int(q * 100)}": round(float(np.quantile(values, q)), 4) for q in (0.5, 0.75, 0.9, 1.0)
        },
        "quadratic_term_t": None if quad_t is None else round(float(quad_t), 3),
        "linearity_flag": bool(quad_t is not None and abs(quad_t) > 2.0),
        "descriptive_groups": descriptive,
    }


def summarise_dose_response(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Inverse-variance summary of per-context dose-response estimates (nuisance models not pooled)."""
    usable = [
        r for r in results
        if r.get("available") and r.get("confidence_interval_95")
    ]
    if not usable:
        return {"available": False, "contexts": 0}
    effects = np.array([r["effect_per_0_10_dose_bb_rating_points"] for r in usable], dtype=float)
    ses = np.array([(r["confidence_interval_95"][1] - r["confidence_interval_95"][0]) / (2 * 1.96) for r in usable])
    ses = np.where(ses > 1e-9, ses, 1e-9)
    weights = 1.0 / ses ** 2
    pooled = float(np.sum(weights * effects) / weights.sum())
    pooled_se = float(math.sqrt(1.0 / weights.sum()))
    q = float(np.sum(weights * (effects - pooled) ** 2))
    k = len(usable)
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 and k > 1 else 0.0
    return {
        "available": True, "contexts": k,
        "effect_per_0_10_dose_bb_rating_points": round(pooled, 4),
        "confidence_interval_95": [round(pooled - 1.96 * pooled_se, 4), round(pooled + 1.96 * pooled_se, 4)],
        "heterogeneity_i2": round(float(i2), 3),
        "negative_contexts": int((effects < 0).sum()), "positive_contexts": int((effects > 0).sum()),
    }


def estimate_roster_context_upgrade_att(
    panel: pd.DataFrame,
    *,
    focus_global_id: str | None = None,
    propensity_c: float = 0.5,
) -> dict[str, Any]:
    """Estimate the cohort ATT for a pre-defined roster-support upgrade.

    Treatment is a material improvement in prior-season-valued teammate quality
    or roster role coverage, with neither component deteriorating materially.
    Controls have no improvement in either component. The roster is observed
    during season t; focal BB-Rating is compared from baseline t-1 to completed
    outcome season t+1. This experimental estimand is not part of the promoted
    team-switch release and remains partial pending temporal validation.
    """
    estimand = "average_treatment_effect_on_treated_roster_support_upgrades"
    model_metadata = {
        "name": "BBallstat Causal Attribution Model · Roster Context",
        "version": "experimental-roster-context-0.2.0",
        "release_status": "partial_not_promoted",
        "estimand": estimand,
        "feature_version": "roster-quality-role-coverage-pre-treatment-v1",
        "estimator": "doubly_robust_AIPW_ATT",
        "propensity_c": float(propensity_c) if propensity_c is not None else None,
    }
    if not isinstance(panel, pd.DataFrame) or panel.empty:
        result = _unavailable("roster_context_panel_empty")
        result["estimand"] = estimand
        result["causal_model"] = model_metadata
        return result
    required = {"roster_quality_pre", "roster_complementarity_pre"}
    missing = sorted(required - set(panel.columns))
    if missing:
        result = _unavailable(
            "roster_context_pre_treatment_features_unavailable:" + ",".join(missing),
            rows=len(panel),
        )
        result["estimand"] = estimand
        result["causal_model"] = model_metadata
        return result
    if propensity_c is None or not np.isfinite(float(propensity_c)) or float(propensity_c) <= 0:
        result = _unavailable("roster_context_invalid_propensity_hyperparameter", rows=len(panel))
        result["estimand"] = estimand
        result["causal_model"] = model_metadata
        return result

    result = _estimate_team_switch_att_impl(
        panel,
        require_pretrend_validation=True,
        focus_global_id=focus_global_id,
        treatment_label="roster_context_upgrade",
        propensity_c=float(propensity_c),
        include_missing_pre_treatment_covariates=True,
    )
    result["estimand"] = estimand
    model_metadata["propensity_c"] = float(propensity_c)
    result["causal_model"] = model_metadata
    if result.get("available"):
        frame = panel.copy()
        treated = pd.to_numeric(frame["treatment"], errors="coerce").eq(1)
        controls = pd.to_numeric(frame["treatment"], errors="coerce").eq(0)
        component_summary = {}
        for column in ("roster_quality_delta", "roster_complementarity_delta", "roster_turnover_share"):
            if column in frame.columns:
                values = pd.to_numeric(frame.loc[treated, column], errors="coerce").dropna()
                control_values = pd.to_numeric(frame.loc[controls, column], errors="coerce").dropna()
                component_summary[column] = {
                    "treated_mean": round(float(values.mean()), 4) if not values.empty else None,
                    "control_mean": round(float(control_values.mean()), 4) if not control_values.empty else None,
                }
        result["roster_components"] = component_summary
    limitations = result.setdefault("limitations", [])
    limitations.extend([
        "Il trattamento rappresenta un miglioramento composito del supporto del roster: qualità BB-Rating pregressa dei compagni e copertura dei ruoli; non isola il coefficiente causale di ogni singolo compagno.",
        "La copertura dei ruoli è un proxy di complementarità strutturale, non una misura di sinergia osservata nei quintetti.",
        "Il risultato osservazionale non viene sommato alle stime di deterioramento del roster, cambio squadra o singoli compagni.",
        "La branca roster è sperimentale e non promossa: richiede validazione temporale, placebo, sensibilità e verifica del confondimento non osservato.",
    ])
    return result




def estimate_roster_context_decline_att(
    panel: pd.DataFrame,
    *,
    focus_global_id: str | None = None,
    propensity_c: float = 0.5,
) -> dict[str, Any]:
    """Estimate the cohort ATT for a pre-defined roster-support deterioration."""
    estimand = "average_treatment_effect_on_treated_roster_support_declines"
    model_metadata = {
        "name": "BBallstat Causal Attribution Model · Roster Context",
        "version": "experimental-roster-context-0.2.0",
        "release_status": "partial_not_promoted",
        "estimand": estimand,
        "feature_version": "roster-quality-role-coverage-pre-treatment-v1",
        "estimator": "doubly_robust_AIPW_ATT",
        "propensity_c": float(propensity_c) if propensity_c is not None else None,
    }
    if not isinstance(panel, pd.DataFrame) or panel.empty:
        result = _unavailable("roster_context_decline_panel_empty")
        result["estimand"] = estimand
        result["causal_model"] = model_metadata
        return result
    missing = sorted({"roster_quality_pre", "roster_complementarity_pre"} - set(panel.columns))
    if missing:
        result = _unavailable(
            "roster_context_pre_treatment_features_unavailable:" + ",".join(missing),
            rows=len(panel),
        )
        result["estimand"] = estimand
        result["causal_model"] = model_metadata
        return result
    if propensity_c is None or not np.isfinite(float(propensity_c)) or float(propensity_c) <= 0:
        result = _unavailable("roster_context_invalid_propensity_hyperparameter", rows=len(panel))
        result["estimand"] = estimand
        result["causal_model"] = model_metadata
        return result

    result = _estimate_team_switch_att_impl(
        panel,
        require_pretrend_validation=True,
        focus_global_id=focus_global_id,
        treatment_label="roster_context_decline",
        propensity_c=float(propensity_c),
        include_missing_pre_treatment_covariates=True,
    )
    result["estimand"] = estimand
    model_metadata["propensity_c"] = float(propensity_c)
    result["causal_model"] = model_metadata
    if result.get("available"):
        frame = panel.copy()
        treated = pd.to_numeric(frame["treatment"], errors="coerce").eq(1)
        controls = pd.to_numeric(frame["treatment"], errors="coerce").eq(0)
        component_summary = {}
        for column in (
            "roster_quality_delta",
            "roster_complementarity_delta",
            "roster_turnover_share",
        ):
            if column in frame.columns:
                values = pd.to_numeric(frame.loc[treated, column], errors="coerce").dropna()
                control_values = pd.to_numeric(frame.loc[controls, column], errors="coerce").dropna()
                component_summary[column] = {
                    "treated_mean": round(float(values.mean()), 4) if not values.empty else None,
                    "control_mean": round(float(control_values.mean()), 4) if not control_values.empty else None,
                }
        result["roster_components"] = component_summary
    limitations = result.setdefault("limitations", [])
    limitations.extend([
        "Il trattamento rappresenta un deterioramento composito del supporto del roster: calo della qualità BB-Rating pregressa dei compagni o perdita di copertura dei ruoli; non isola il coefficiente causale di ogni singolo compagno.",
        "La copertura dei ruoli è un proxy di complementarità strutturale, non una misura di sinergia osservata nei quintetti.",
        "Il risultato osservazionale non viene sommato alle stime di cambio squadra, upgrade del roster o singoli compagni.",
        "La branca roster è sperimentale e non promossa: richiede validazione temporale, placebo, sensibilità e verifica del confondimento non osservato.",
    ])
    return result



def estimate_teammate_exposure_att(
    panel: pd.DataFrame,
    *,
    teammate_global_id: str | None = None,
    require_pretrend_validation: bool = True,
    propensity_c: float | None = None,
    model_spec: dict[str, Any] | None = None,
    focus_global_id: str | None = None,
) -> dict[str, Any]:
    """Estimate a cohort ATT and optional focal-player contrast for one teammate.

    A named teammate is a distinct treatment definition. The function filters to
    that identity before estimation, preventing a focal player with several
    teammates from being counted repeatedly in one ATT. The promoted protocol
    supplies a separate teammate estimand, while retaining the shared strict
    support/balance/cluster/placebo machinery.
    """
    required = _REQUIRED | {"teammate_global_id", "league_key", "competition"}
    if not isinstance(panel, pd.DataFrame) or panel.empty:
        return _unavailable("teammate_panel_empty")
    missing = sorted(required - set(panel.columns))
    if missing:
        return _unavailable("teammate_panel_missing_columns:" + ",".join(missing), rows=len(panel))
    pooled_roster_exposure = teammate_global_id in (None, "__POOLED_ROSTER_EXPOSURE__")
    if pooled_roster_exposure:
        # Primary estimand: one observation per focal player and transition,
        # irrespective of how many new teammates arrived. This prevents a
        # player with several arrivals from being counted several times.
        frame = panel.copy()
    else:
        frame = panel[
            panel["teammate_global_id"].astype(str).str.strip().str.casefold()
            == str(teammate_global_id).strip().casefold()
        ].copy()
        if frame.empty:
            return _unavailable("named_teammate_not_in_panel")
    # Persisted panels keep the canonical stability decision in the JSONB
    # details payload. Read that decision before consulting local numeric team
    # IDs: local IDs can change between source seasons even when the canonical
    # team identity is unchanged.

    def read_bool(value: Any) -> bool | None:
        if value is None or (not isinstance(value, (dict, list)) and pd.isna(value)):
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        raw = str(value).strip().casefold()
        if raw in {"true", "1", "yes", "y"}:
            return True
        if raw in {"false", "0", "no", "n"}:
            return False
        return None

    def details_flag(value: Any) -> bool | None:
        if isinstance(value, dict):
            return read_bool(value.get("focal_team_changed"))
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except (TypeError, ValueError, json.JSONDecodeError):
                return None
            return read_bool(parsed.get("focal_team_changed")) if isinstance(parsed, dict) else None
        return None

    cohort_rows = int(len(frame))
    cohort_treated = int(pd.to_numeric(frame["treatment"], errors="coerce").eq(1).sum())
    cohort_control = int(pd.to_numeric(frame["treatment"], errors="coerce").eq(0).sum())
    stable_indices = []
    changed_count = 0
    unknown_count = 0
    for index, row in frame.iterrows():
        changed = read_bool(row.get("focal_team_changed"))
        if changed is None:
            changed = details_flag(row.get("details"))
        # Prefer canonical IDs when a future panel schema supplies them.
        if changed is None and {"team_pre_global_id", "team_post_global_id"}.issubset(
            frame.columns
        ):
            before_value = row.get("team_pre_global_id")
            after_value = row.get("team_post_global_id")
            before = (
                "" if before_value is None or pd.isna(before_value)
                else str(before_value).strip().casefold()
            )
            after = (
                "" if after_value is None or pd.isna(after_value)
                else str(after_value).strip().casefold()
            )
            if before and after:
                changed = before != after
        # Equal local IDs are positive stability evidence. Different local IDs
        # are NOT proof of a transfer: registry IDs may be season-scoped.
        if changed is None and {"team_pre_id", "team_post_id"}.issubset(frame.columns):
            before = pd.to_numeric(pd.Series([row.get("team_pre_id")]), errors="coerce").iloc[0]
            after = pd.to_numeric(pd.Series([row.get("team_post_id")]), errors="coerce").iloc[0]
            if pd.notna(before) and pd.notna(after) and before == after:
                changed = False
        if changed is False:
            stable_indices.append(index)
        elif changed is True:
            changed_count += 1
        else:
            unknown_count += 1

    frame = frame.loc[stable_indices].copy()
    if frame.empty:
        if unknown_count and not changed_count:
            reason = "focal_team_stability_unobservable_in_persisted_panel"
        elif unknown_count:
            reason = "no_confirmed_focal_team_stayers_for_named_teammate_exposure"
        else:
            reason = "no_focal_team_stayers_for_named_teammate_exposure"
        unavailable = _unavailable(
            reason,
            rows=cohort_rows,
            treated=cohort_treated,
            control=cohort_control,
        )
        unavailable["diagnostics"].update({
            "focal_team_changed_rows": changed_count,
            "focal_team_stability_unknown_rows": unknown_count,
        })
        return unavailable

    focal_rows_before_aggregation = int(len(frame))
    if pooled_roster_exposure:
        # Treatment is exposure to at least one new teammate. Collapse all
        # teammate-level rows to one focal-player/transition row. Focal
        # pre-treatment covariates and outcome are invariant within that key;
        # treatment is the union of arrivals, not a sum of duplicated players.
        frame["treatment"] = pd.to_numeric(frame["treatment"], errors="coerce")
        frame["_new_teammate_id"] = frame["teammate_global_id"].where(
            frame["treatment"].eq(1)
        )
        group_keys = ["global_id", "transition_season"]
        aggregations: dict[str, Any] = {}
        for column in frame.columns:
            if column in group_keys:
                continue
            if column == "treatment":
                aggregations[column] = "max"
            elif column == "_new_teammate_id":
                aggregations[column] = "nunique"
            elif column == "teammate_global_id":
                aggregations[column] = "first"
            else:
                aggregations[column] = "first"
        frame = frame.groupby(group_keys, as_index=False, dropna=False).agg(aggregations)
        frame = frame.rename(columns={"_new_teammate_id": "new_teammate_count"})
        frame["teammate_global_id"] = "__POOLED_ROSTER_EXPOSURE__"
        frame["new_teammate_count"] = pd.to_numeric(
            frame["new_teammate_count"], errors="coerce"
        ).fillna(0).astype(int)
        frame = frame.sort_values(["transition_season", "global_id"]).drop_duplicates(
            "global_id", keep="last"
        )
        if frame.empty:
            return _unavailable("pooled_roster_exposure_has_no_focal_player_rows")
    contexts = frame[["league_key", "competition"]].dropna().drop_duplicates()
    if len(contexts) != 1:
        return _unavailable("teammate_panel_mixes_league_or_competition", rows=len(frame))
    # Training passes the candidate protocol explicitly; serving resolves the
    # currently promoted release. The teammate specification is never silently
    # replaced with the team-switch estimand.
    if model_spec is None:
        try:
            from basketball_ai.causal_model.protocol import (
                FEATURE_VERSION,
                PREVIOUS_POOLED_FEATURE_VERSION,
                load_active_model,
            )
            active = load_active_model()
            base = active["spec"]
            if active.get("release_status") != "promoted":
                return _unavailable(
                    "teammate_exposure_requires_promoted_causal_attribution_release",
                    rows=len(frame),
                    treated=int(pd.to_numeric(frame["treatment"], errors="coerce").eq(1).sum()),
                    control=int(pd.to_numeric(frame["treatment"], errors="coerce").eq(0).sum()),
                )
            if pooled_roster_exposure and base.get("feature_version") not in {
                FEATURE_VERSION, PREVIOUS_POOLED_FEATURE_VERSION
            }:
                return _unavailable(
                    "pooled_teammate_exposure_requires_promoted_v1_3_or_newer_protocol",
                    rows=len(frame),
                    treated=int(pd.to_numeric(frame["treatment"], errors="coerce").eq(1).sum()),
                    control=int(pd.to_numeric(frame["treatment"], errors="coerce").eq(0).sum()),
                )
            spec = {**base, **base["teammate_exposure"]}
            model_version = active["model_version"]
            release_status = active["release_status"]
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            return _unavailable("causal_model_release_unavailable:" + str(exc)[:180])
    else:
        base = model_spec
        teammate_spec = base.get("teammate_exposure")
        if not isinstance(teammate_spec, dict):
            return _unavailable("causal_model_teammate_estimand_missing")
        spec = {**base, **teammate_spec}
        model_version = str(base.get("model_version", "1.0.0"))
        release_status = "candidate_validation"
    resolved_c = float((spec.get("hyperparameters") or {}).get("propensity_c", 0.5)
                       if propensity_c is None else propensity_c)
    arrival_thresholds = roster_change_thresholds(spec, "teammate_exposure")
    excluded_intermediate_arrivals = 0
    if pooled_roster_exposure:
        # Roster turnover is nearly universal, so "any arrival vs none" leaves
        # almost no controls. The protocol compares material arrivals
        # (>= treated_min) with low-churn stayers (<= control_max); the
        # intermediate dose is excluded rather than assigned to an arm.
        arrivals = pd.to_numeric(frame["new_teammate_count"], errors="coerce").fillna(0)
        keep = (arrivals >= arrival_thresholds["treated_min"]) | (
            arrivals <= arrival_thresholds["control_max"]
        )
        excluded_intermediate_arrivals = int((~keep).sum())
        frame = frame.loc[keep].copy()
        frame["treatment"] = (
            arrivals.loc[frame.index] >= arrival_thresholds["treated_min"]
        ).astype(int)
        if frame.empty:
            return _unavailable("pooled_roster_exposure_has_no_rows_after_churn_thresholds")
    result = estimate_team_switch_att(
        frame,
        require_pretrend_validation=require_pretrend_validation,
        treatment_label="teammate_exposure",
        propensity_c=resolved_c,
        model_spec=spec,
        focus_global_id=focus_global_id,
    )
    result["primary_estimand"] = str(spec.get("estimand"))
    result["estimand"] = (
        "average_treatment_effect_on_treated_focal_player_roster_exposures"
        if pooled_roster_exposure
        else (
            "average_treatment_effect_on_treated_new_teammate_exposures"
            if spec.get("estimand")
            == "average_treatment_effect_on_treated_new_teammate_exposures"
            else "secondary_named_teammate_exposure_ATT"
        )
    )
    result["treatment"] = "new_teammate_joins_focal_team_while_focal_team_stays_constant"
    result["teammate_global_id"] = (
        None if pooled_roster_exposure else str(teammate_global_id)
    )
    result["exposure_unit"] = (
        "focal_player_transition_with_any_new_teammate"
        if pooled_roster_exposure else "named_teammate_exposure"
    )
    result["outcome"] = "change_in_next_observed_season_canonical_bb_rating_points"
    if pooled_roster_exposure:
        result.setdefault("diagnostics", {}).update({
            "exposure_unit": "unique_focal_player_transition",
            "rows_before_player_aggregation": focal_rows_before_aggregation,
            "unique_focal_player_rows": int(len(frame)),
            "treatment_definition": (
                "at_least_one_new_teammate_arrives_while_focal_player_stays"
                if arrival_thresholds["treated_min"] == 1 and arrival_thresholds["control_max"] == 0
                else "material_new_teammate_arrivals_vs_low_churn_while_focal_player_stays"
            ),
            "roster_change_thresholds": arrival_thresholds,
            "excluded_intermediate_arrival_rows": excluded_intermediate_arrivals,
        })
    result["causal_model"] = {
        "name": "BBallstat Causal Attribution Model",
        "version": model_version,
        "release_status": release_status,
        "estimand": spec.get("estimand"),
        "feature_version": spec.get("feature_version"),
        "estimator": spec.get("estimator"),
        "propensity_c": resolved_c,
    }
    result["limitations"] = list(result.get("limitations", [])) + [
        "This is a cohort-level observational teammate-exposure estimate, not the named focal player's individual causal effect.",
        "Treatment definition, temporal ordering and within-context positivity must be verified before interpretation.",
        "Shared minutes, lineup Net Rating and team outcomes are not substitutes for the focal player's canonical BB-Rating outcome.",
    ]
    return result



def discover_focal_new_teammates(
    panel: pd.DataFrame,
    *,
    focal_global_id: str,
    transition_season: int,
    league_key: str | None = None,
    competition: str | None = None,
) -> dict[str, Any]:
    """Find canonical teammates newly exposed to a focal player in one transition.

    Discovery is deliberately exact-transition only: older exposures are not used
    as a proxy for the requested season. A teammate is returned only when the
    focal player was treated (shared team after, not before) and stayed with the
    same team himself. Missing team-stability evidence is not treated as stable.
    """
    required = {"global_id", "teammate_global_id", "transition_season", "treatment"}
    if not isinstance(panel, pd.DataFrame) or panel.empty:
        return {
            "available": False,
            "teammate_global_ids": [],
            "rows_considered": 0,
            "reason": "teammate_panel_empty",
        }
    missing = sorted(required - set(panel.columns))
    if missing:
        return {
            "available": False,
            "teammate_global_ids": [],
            "rows_considered": int(len(panel)),
            "reason": "teammate_panel_missing_columns:" + ",".join(missing),
        }

    frame = panel.copy()
    focal_key = str(focal_global_id or "").strip().casefold()
    if not focal_key:
        return {
            "available": False,
            "teammate_global_ids": [],
            "rows_considered": 0,
            "reason": "focal_canonical_global_id_required",
        }
    frame = frame[
        frame["global_id"].fillna("").astype(str).str.strip().str.casefold().eq(focal_key)
    ].copy()
    if league_key is not None and "league_key" in frame.columns:
        frame = frame[
            frame["league_key"].fillna("").astype(str).str.strip().str.upper()
            .eq(str(league_key).strip().upper())
        ].copy()
    if competition is not None and "competition" in frame.columns:
        frame = frame[
            frame["competition"].fillna("").astype(str).str.strip().str.upper()
            .eq(str(competition).strip().upper())
        ].copy()
    available_years = sorted({
        int(value) for value in pd.to_numeric(
            frame["transition_season"], errors="coerce"
        ).dropna().tolist()
    })
    if int(transition_season) not in available_years:
        return {
            "available": False,
            "teammate_global_ids": [],
            "rows_considered": 0,
            "reason": "requested_transition_not_present_in_teammate_panel",
            "available_transition_seasons": available_years,
            "transition_season": int(transition_season),
        }
    years = pd.to_numeric(frame["transition_season"], errors="coerce")
    frame = frame[years.eq(int(transition_season))].copy()
    frame = frame[pd.to_numeric(frame["treatment"], errors="coerce").eq(1)].copy()
    considered = int(len(frame))
    if frame.empty:
        return {
            "available": False,
            "teammate_global_ids": [],
            "rows_considered": considered,
            "reason": "no_new_teammate_exposure_for_focal_player_in_requested_transition",
            "available_transition_seasons": available_years,
            "transition_season": int(transition_season),
        }

    def read_bool(value: Any) -> bool | None:
        if value is None or (not isinstance(value, (dict, list)) and pd.isna(value)):
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        raw = str(value).strip().casefold()
        if raw in {"true", "1", "yes", "y"}:
            return True
        if raw in {"false", "0", "no", "n"}:
            return False
        return None

    def details_value(value: Any, key: str) -> Any:
        if isinstance(value, dict):
            return value.get(key)
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except (TypeError, ValueError, json.JSONDecodeError):
                return None
            return parsed.get(key) if isinstance(parsed, dict) else None
        return None

    stable_rows = []
    for _, row in frame.iterrows():
        changed = read_bool(row.get("focal_team_changed"))
        if changed is None:
            changed = read_bool(details_value(row.get("details"), "focal_team_changed"))
        if changed is None:
            before, after = row.get("team_pre_id"), row.get("team_post_id")
            try:
                if pd.notna(before) and pd.notna(after):
                    changed = str(before).strip() != str(after).strip()
            except (TypeError, ValueError):
                changed = None
        if changed is False:
            stable_rows.append(row)

    if not stable_rows:
        return {
            "available": False,
            "teammate_global_ids": [],
            "rows_considered": considered,
            "reason": "focal_team_stability_not_confirmed_for_requested_transition",
        }

    stable = pd.DataFrame(stable_rows)
    ids = sorted({
        str(value).strip()
        for value in stable["teammate_global_id"].dropna().tolist()
        if str(value).strip() and str(value).strip().casefold() != focal_key
    }, key=str.casefold)
    return {
        "available": bool(ids),
        "teammate_global_ids": ids,
        "rows_considered": considered,
        "reason": None if ids else "no_canonical_new_teammate_ids_for_requested_transition",
        "transition_season": int(transition_season),
        "focal_global_id": str(focal_global_id).strip(),
        "team_stability_confirmed": True,
    }


def persist_causal_panel(
    panel: pd.DataFrame,
    engine: Any,
    *,
    source_type: str,
    league_key: str,
    competition: str,
) -> dict[str, Any]:
    """Atomically replace one auditable source/context slice of the causal panel.

    The caller must supply outcomes already produced by the canonical BB-Rating
    engine and a pre-registered treatment/control definition. No native source
    rating fallback is accepted. This helper persists evidence; it does not
    validate causal identification or automatically schedule a refresh.
    """
    if not isinstance(panel, pd.DataFrame) or panel.empty:
        return {"status": "not_written", "rows": 0, "reason": "panel_empty"}
    if not source_type.strip() or not league_key.strip() or not competition.strip():
        return {"status": "not_written", "rows": 0, "reason": "context_required"}
    required = _REQUIRED | {"league_key", "competition"}
    missing = sorted(required - set(panel.columns))
    if missing:
        return {
            "status": "not_written", "rows": 0,
            "reason": "panel_missing_columns:" + ",".join(missing),
        }
    frame = panel.copy()
    if "rating" in frame.columns or "native_rating" in frame.columns:
        return {
            "status": "not_written", "rows": 0,
            "reason": "native_rating_columns_forbidden_use_canonical_bb_rating",
        }
    frame["global_id"] = frame["global_id"].astype(str).str.strip()
    frame["league_key"] = frame["league_key"].astype(str).str.strip().str.upper()
    frame["competition"] = frame["competition"].astype(str).str.strip().str.upper()
    frame = frame[
        (frame["league_key"] == league_key.strip().upper())
        & (frame["competition"] == competition.strip().upper())
    ].copy()
    if frame.empty:
        return {"status": "not_written", "rows": 0, "reason": "context_has_no_rows"}
    frame["treatment"] = pd.to_numeric(frame["treatment"], errors="coerce")
    frame["outcome"] = pd.to_numeric(frame["outcome"], errors="coerce")
    if not frame["treatment"].isin([0, 1]).all():
        return {"status": "not_written", "rows": 0, "reason": "treatment_must_be_binary"}
    if frame["global_id"].eq("").any() or frame["global_id"].isna().any():
        return {"status": "not_written", "rows": 0, "reason": "canonical_global_id_required"}
    if frame["outcome"].isna().any() or not frame["outcome"].between(1, 100).all():
        return {"status": "not_written", "rows": 0, "reason": "canonical_bb_rating_outcome_required"}
    identity_columns = ["global_id", "transition_season"]
    if source_type.strip() == "teammate_exposure":
        identity_columns.append("teammate_global_id")
    if frame.duplicated(identity_columns).any():
        return {"status": "not_written", "rows": 0, "reason": "duplicate_player_transition"}
    frame["source_type"] = source_type.strip()
    frame["next_outcome"] = frame["outcome"].astype(float)
    for optional_column in (
        "pretrend_delta_bb_rating", "pretrend_placebo_delta_bb_rating",
        "team_pre_id", "team_post_id",
    ):
        if optional_column not in frame.columns:
            frame[optional_column] = None
    for identity_column in ("team_pre_id", "team_post_id"):
        frame[identity_column] = pd.to_numeric(frame[identity_column], errors="coerce").astype("Int64")
    treatment_definition = (
        "new_teammate_joins_focal_team_while_focal_team_stays_constant"
        if source_type.strip() == "teammate_exposure"
        else "roster_quality_or_role_coverage_deterioration_between_baseline_and_exposure_season_while_focal_team_remains_stable"
        if source_type.strip() == "roster_context"
        else "roster_quality_or_role_coverage_upgrade_between_baseline_and_exposure_season_while_focal_team_remains_stable"
        if source_type.strip() == "roster_context_upgrade"
        else "team_switch_between_adjacent_completed_seasons"
    )

    def build_panel_details(row):
        details = {
            "estimand": source_type.strip(),
            "treatment_definition": treatment_definition,
            "identification": "observational_assumptions_required",
        }
        # Keep the reason attached to the persisted cohort row so the operator
        # can distinguish identity/context gaps from missing source metrics.
        # This uses the existing JSONB details column; no schema migration needed.
        if source_type.strip() in {"teammate_exposure", "roster_context", "roster_context_upgrade"}:
            for flag in ("focal_team_changed", "teammate_team_changed"):
                value = row.get(flag)
                if value is not None and not pd.isna(value):
                    details[flag] = bool(value)
        if source_type.strip() in {"roster_context", "roster_context_upgrade"}:
            for column in (
                "roster_quality_pre", "roster_complementarity_pre",
                "roster_quality_delta", "roster_complementarity_delta",
                "roster_turnover_share", "roster_exposure_season",
                "roster_baseline_season", "roster_outcome_season",
                "roster_size_pre", "roster_size_exposure",
                "roster_rated_share_pre", "roster_rated_share_exposure",
                "roster_role_observed_share_pre", "roster_role_observed_share_exposure",
                "roster_quality_exposure", "roster_complementarity_exposure",
                "roster_new_teammates", "roster_departed_teammates",
            ):
                value = row.get(column)
                if value is not None and not pd.isna(value):
                    details[column] = float(value) if column not in {
                        "roster_exposure_season", "roster_baseline_season",
                        "roster_outcome_season", "roster_size_pre",
                        "roster_size_exposure", "roster_new_teammates",
                        "roster_departed_teammates",
                    } else int(value)
            details["focal_team_changed"] = False
        diagnostic = row.get("_team_strength_diagnostic")
        if (
            source_type.strip() == "teammate_exposure"
            and isinstance(diagnostic, dict)
            and pd.isna(row.get("team_strength_pre"))
        ):
            # Only persist the extra payload for missing values to limit JSONB
            # overhead on the much larger set of complete rows.
            details["team_strength_pre_diagnostic"] = diagnostic
        return json.dumps(details)

    frame["details"] = frame.apply(build_panel_details, axis=1)
    frame["refreshed_at"] = pd.Timestamp.now(tz="UTC")
    if "teammate_global_id" not in frame.columns:
        frame["teammate_global_id"] = None
    columns = [
        "treatment", "next_outcome", "source_type", "details", "global_id",
        "teammate_global_id", "league_key", "competition", "baseline_bb_rating",
        "pretrend_delta_bb_rating", "pretrend_placebo_delta_bb_rating",
        "team_pre_id", "team_post_id",
        "minutes_pre", "usage_pre", "age_pre", "team_strength_pre",
        "transition_season", "role_pre", "refreshed_at",
    ]
    persisted = frame[columns].copy()
    persisted["treatment"] = persisted["treatment"].astype(int).astype(str)
    persisted["details"] = persisted["details"].map(json.loads)
    teammate_ids = (
        frame["teammate_global_id"].dropna().astype(str).str.strip().unique().tolist()
        if "teammate_global_id" in frame.columns else []
    )
    teammate_scope = teammate_ids[0] if len(teammate_ids) == 1 else None
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    'DELETE FROM "AI_Source"."SimulationCausalPanel" '
                    'WHERE source_type = :source_type AND league_key = :league_key '
                    'AND competition = :competition '
                    'AND (CAST(:teammate_global_id AS text) IS NULL '
                    'OR teammate_global_id = CAST(:teammate_global_id AS text))'
                ),
                {
                    "source_type": source_type.strip(),
                    "league_key": league_key.strip().upper(),
                    "competition": competition.strip().upper(),
                    "teammate_global_id": teammate_scope,
                },
            )
            persisted.to_sql(
                "SimulationCausalPanel",
                connection,
                schema="AI_Source",
                if_exists="append",
                index=False,
                method="multi",
                chunksize=1000,
                dtype={
                    "details": JSONB,
                    "team_pre_id": BigInteger(),
                    "team_post_id": BigInteger(),
                },
            )
    except Exception as exc:
        return {
            "status": "failed", "rows": 0,
            "reason": "causal_panel_persist_failed:" + str(exc)[:240],
        }
    return {
        "status": "refreshed",
        "rows": int(len(persisted)),
        "source_type": source_type.strip(),
        "league_key": league_key.strip().upper(),
        "competition": competition.strip().upper(),
    }
