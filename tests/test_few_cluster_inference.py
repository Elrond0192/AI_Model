from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from basketball_ai.scenarios import causal_attribution as ca


def test_critical_value_is_conservative_for_few_clusters_and_converges():
    six, eight, thirty = (ca.few_cluster_critical_value(np.random.default_rng(1).normal(size=g)) for g in (6, 8, 30))
    assert six >= 2.57 - 1e-9  # never below t(5)
    assert six > eight > thirty > 1.96
    assert ca.few_cluster_critical_value(np.array([1.0])) == float("inf")


def test_few_cluster_critical_value_controls_false_positives_unlike_the_normal_value():
    rng = np.random.default_rng(7)
    groups, reps = 7, 4000
    rejected_boot = rejected_normal = 0
    for _ in range(reps):
        true_scores = rng.normal(size=groups)  # scores at the true parameter
        fitted = true_scores - true_scores.mean()  # scores at the estimate, as the estimator sees them
        t = abs(true_scores.sum()) / np.sqrt(groups / (groups - 1) * np.square(fitted).sum())
        rejected_boot += t > ca.few_cluster_critical_value(fitted)
        rejected_normal += t > 1.96
    assert rejected_boot / reps <= 0.065
    assert rejected_normal / reps > 0.09  # the plain 1.96 rule is over-confident with 7 clusters


def _arrays(clusters: int, per_cluster: int = 12, seed: int = 3):
    rng = np.random.default_rng(seed)
    n = clusters * per_cluster
    team = np.repeat(np.arange(clusters), per_cluster)
    treatment = (rng.random(n) < 0.4).astype(int)
    outcome = rng.normal(size=n) + 0.5 * treatment + rng.normal(size=clusters)[team]
    propensity = np.full(n, 0.4)
    outcome_model = np.zeros(n)
    effect = float(outcome[treatment == 1].mean() - outcome[treatment == 0].mean())
    return outcome, outcome_model, treatment, propensity, effect, pd.Series(team)


@pytest.mark.parametrize("clusters, method_prefix", [
    (12, "team_cluster_robust_influence_function"),
    (8, "wild_cluster_bootstrap_t_few_clusters"),
    (6, "wild_cluster_bootstrap_t_few_clusters"),
    (4, "influence_function_iid_fallback_fewer_than_6_clusters"),
])
def test_standard_error_method_follows_the_cluster_count(clusters, method_prefix):
    y, mu, t, p, effect, team = _arrays(clusters)
    se, method, count = ca._att_influence_standard_error(y, mu, t, p, effect, clusters=team)
    assert method == method_prefix and count == clusters and np.isfinite(se) and se > 0


def test_few_clusters_widen_the_interval_relative_to_the_plain_cluster_se():
    y, mu, t, p, effect, team = _arrays(7)
    se_boot, method, _ = ca._att_influence_standard_error(y, mu, t, p, effect, clusters=team)
    assert method.startswith("wild_cluster_bootstrap_t")
    n = len(y)
    odds = np.where(t == 0, p / (1 - p), 0.0)
    influence = (t * (y - mu - effect) - (1 - t) * odds * (y - mu)) / (t.sum() / n)
    sums = pd.Series(influence).groupby(team.to_numpy()).sum().to_numpy()
    cr1 = np.sqrt(7 / 6 * np.square(sums).sum()) / n
    assert se_boot >= cr1 * 2.446 / 1.96 - 1e-9


def test_two_way_clusters_use_the_conservative_one_way_bootstrap_when_few():
    y, mu, t, p, effect, team = _arrays(7)
    clusters = pd.DataFrame({"pre": team.to_numpy(), "post": (team.to_numpy() + 1) % 7})
    se, method, count = ca._att_influence_standard_error(y, mu, t, p, effect, clusters=clusters)
    assert method == "wild_cluster_bootstrap_t_few_clusters_max_of_one_way" and count == 7 and se > 0


def test_protocol_records_the_few_cluster_rule():
    from basketball_ai.causal_model.protocol import MODEL_VERSION, default_model_spec

    gates = default_model_spec()["gates"]
    assert MODEL_VERSION == "1.5.0"
    assert gates["minimum_team_clusters"] == ca.MINIMUM_TEAM_CLUSTERS == 6
    assert gates["asymptotic_team_clusters"] == ca.ASYMPTOTIC_TEAM_CLUSTERS == 10
    assert "wild_cluster" in gates["few_cluster_inference"]
