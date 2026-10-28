# BBallstat Causal Attribution Model

## Purpose and boundary

The Causal Attribution Model is a versioned causal-estimation protocol used to
answer a narrow question: for a player whose BB-Rating changed after a team
switch, what is the estimated average change associated with switching teams
relative to comparable non-switchers? Separately, for a newly observed shared-team
relationship, what is the cohort-level change associated with exposure to that
named teammate relative to focal players without that exposure? Both comparisons
are restricted to comparable league, competition and transition-season cohorts.

It is deliberately separate from BB-Rating calibration and the BB Prediction
Model. It does not replace the canonical 1–100 BB-Rating outcome, and it does
not turn descriptive team-context associations into causal evidence.

This release versions the estimand, input contract, nuisance estimators,
hyperparameters, statistical gates and validation policy. It is not one global
coefficient vector. Propensity and outcome nuisance regressions are fitted
within the target cohort because treatment assignment and outcome relationships
may vary materially by context. The cohort is the comparison population; the
versioned protocol is the model contract governing that comparison.

## Candidate lifecycle

1. In **Model Releases**, choose **Valida / crea candidate** under Causal
   Attribution Model. The job uses the selected PostgreSQL profile and canonical
   BB-Rating engine, and excludes the current in-progress season.
2. The job validates two separate estimands. Team-switch cohorts compare movers
   with non-movers in one league/competition/transition season. Teammate-exposure
   cohorts are additionally split by canonical teammate identity; a focal player
   exposed to several new teammates is never counted several times inside one
   named-teammate ATT. Each cohort is evaluated under the pre-registered doubly
   robust ATT and sensitivity values C = 0.25, 0.5 and 1.0.
   At chat time, the API also discovers all newly exposed canonical teammates for
   the focal player in the exact requested transition and returns a separate
   cohort estimate for each teammate. It never silently substitutes a different
   season when that transition is absent from the persisted panel. For the
   in-progress season, it builds an isolated in-memory cohort and keeps only
   players with at least three observed games; that provisional cohort is never
   mixed with completed-season outcomes or used to validate/promote a release.
3. The candidate is written under
   models_saved/candidates/causal-attribution/<candidate-id>/metadata.json.
   It records the protocol, source cutoff, per-context results, transition-season
   validation summary and any blocking gates. Training does not alter production.
4. Model Releases displays candidate validation. Promotion is possible only when
   artifact validation succeeds; generic promote/rollback retains a previous
   release and restarts inference API readiness checks.
5. The API reads the promoted protocol from
   models_saved/causal_attribution/metadata.json. If there is no release, the
   built-in protocol version is used. If a promoted artifact is unreadable or
   fails validation, the causal estimator fails closed rather than silently
   accepting it.

## Promotion gates in version 1.0.0

Each cohort must pass the existing strict support and identification checks:
minimum 60 rows, at least 20 treated and 20 controls, propensity overlap
[0.05, 0.95], at least 80% treated in common support, control effective sample
size at least 20, weighted maximum absolute standardized mean difference no
greater than 0.25, at least 10 team clusters, and a pre-treatment placebo with
the required support, balance and 95% confidence interval within +/-2
BB-Rating points.

Both mechanisms must independently demonstrate at least five historical
transition-year folds, at least eight supported context-season cohorts with
passing propensity sensitivity, and at least three transition years with a
passing cohort. For teammate exposure, each cohort is specific to one named
canonical teammate in addition to league, competition and transition season.
Supported cohorts must have effects within 3 BB-Rating points across the
configured propensity C values. These thresholds are pre-registered in the
versioned protocol and cannot be lowered by the trainer.

A candidate that fails any required gate remains unpromotable. This is a valid
and useful outcome when the data do not identify the effect.

## Interpretation and limitations

- The reported ATT is a cohort-level observational estimate, not proof of a
  named player's individual causal effect.
- The teammate-exposure estimand requires the focal player to remain with the
  same team across the comparison. It tests whether a named new teammate is
  associated with a change in the focal player's subsequent BB-Rating while
  the focal player's own team identity stays stable.
- The runtime reports each detected teammate's cohort ATT independently. These
  estimates are not individual effects for the focal player and must not be
  summed across teammates or added to the team-switch ATT.
- Named-teammate arrival is not yet a validated causal measure of roster
  complementarity, role fit, or possession-level interactions. Those require a
  distinct, adequately supported exposure definition and their own temporal and
  hidden-confounding validation gates.
- Team-switch ATT and teammate-exposure ATT are separate estimands and must not
  be added together. For a player who switches teams, the team-switch effect
  describes the whole observed move package; it does not isolate the contribution
  of each new teammate. Such an attribution requires independent, well-supported
  teammate exposure variation, not merely that a roster changed at the same time.
- Propensity sensitivity across C values is a model-specification check; it is
  not a complete hidden-confounding sensitivity analysis.
- Temporal validation of historical cohorts is not randomized validation.
  Unmeasured confounding, changes in BB-Rating calibration, selection into teams,
  injuries or changing roles may still bias the estimate.
- A season-in-progress cohort is provisional, built in memory for an explicit
  chat request, and never mixed with completed-season outcomes or used to
  validate a release.
- The release gate does not promote the public feature from partial to available
  for causal claims. Out-of-time, placebo, hidden-confounding sensitivity and
  live production contract tests remain necessary.

## Regression safety

The Causal Attribution Model has its own candidate directory and release key
(causal-attribution). Its release includes both team-switch and named-teammate
exposure specifications, with independently reported gate status. It must not
overwrite BB-Rating, Future Performance or BB Prediction Model artifacts.
Rebuilding its code does not train those models; building a candidate does not
promote it automatically.
