# BBallstat Causal Attribution Model

## Purpose and boundary

The Causal Attribution Model is a versioned protocol for separating a player's
observed BB-Rating trajectory from contextual evidence. It evaluates the overall
team-switch package, same-team context deterioration, pooled teammate arrivals,
clean teammate exits, and player-pair lineup complementarity. The four ATT
estimands are validated separately within comparable league, competition and
transition-season cohorts; the individual trajectory is descriptive and lineup
complementarity remains observational evidence.

It is deliberately separate from BB-Rating calibration and the BB Prediction
Model. It does not replace the canonical 1–100 BB-Rating outcome, and it does
not turn descriptive team-context associations into causal evidence.

This release versions the estimand, input contract, nuisance estimators,
hyperparameters, statistical gates and validation policy. Version 1.4.0 keeps
the model as a protocol rather than a global coefficient vector. Propensity and
outcome nuisance regressions are fitted within the target cohort because
treatment assignment and outcome relationships may vary materially by context.
The cohort is the comparison population; the versioned protocol is the model
contract governing that comparison.

## Candidate lifecycle

1. In **Model Releases**, choose **Valida / crea candidate** under Causal
   Attribution Model. The job uses the selected PostgreSQL profile and canonical
   BB-Rating engine, and excludes the current in-progress season.
2. The job validates four separate cohort ATT estimands (team switch, same-team
   context decline, pooled new-teammate arrivals and clean teammate exits), plus
   a separately gated observational lineup-complementarity analysis. Each
   temporal cutoff uses an
   expanding historical panel from its canonical builder: one latest eligible
   transition per focal player, with no outcome later than the cutoff. The
   team-switch validator must retain this full eligible panel rather than
   narrowing it to the exact cutoff year, which can leave too few treated rows
   and team clusters. Cohorts remain separated by league and competition.
   Teammate exposure is pooled at focal-player/transition level: treatment means
   at least one new teammate arrives while the focal player stays with the same
   team. All teammate-level rows for a focal player and transition are collapsed
   before fitting, so the player contributes once regardless of the number of
   arrivals. Named-teammate estimates remain secondary exact-identity analyses
   and are never summed. Each pooled cohort is evaluated under the same
   pre-registered doubly robust ATT and sensitivity values C = 0.25, 0.5 and 1.0.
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
5. The candidate validation report records each ATT mechanism separately; the
lineup-complementarity evidence is not a promotion claim and must pass its
request-time lineup/game support gates before any interaction estimate is shown.

The API reads the promoted protocol from
   models_saved/causal_attribution/metadata.json. If there is no release, the
   built-in protocol version is used. If a promoted artifact is unreadable or
   fails validation, the causal estimator fails closed rather than silently
   accepting it.

## Promotion gates in version 1.3.0

Each cohort must pass the existing strict support and identification checks:
minimum 60 rows, at least 20 treated and 20 controls, propensity overlap
[0.05, 0.95], at least 80% treated in common support, control effective sample
size at least 20, weighted maximum absolute standardized mean difference no
greater than 0.25, at least 10 team clusters (6 from protocol 1.5.0 with the wild-bootstrap
inference below), and a pre-treatment placebo with
the required support, balance and 95% confidence interval within +/-2
BB-Rating points.

Each of the four cohort ATT mechanisms must independently demonstrate at least five historical
validation cutoffs, at least eight supported context-season cohorts with
passing propensity sensitivity, and at least three cutoffs with a passing cohort.
Version 1.3.0 retains otherwise eligible rows when pre-treatment minutes, usage
or age are missing, using median imputation paired with explicit missingness
indicators; baseline BB-Rating and the outcome are never imputed. A propensity
sensitivity check is marked “not evaluable” when comparable estimates are not
available for all configured C values; that state still blocks promotion, but
is not misreported as measured instability. For pooled teammate exposure, each cohort is specific to league, competition
and temporal cutoff, with one observation per focal player. The minimum 60-row
and 20-per-arm support gates are applied after focal-player aggregation. The
treatment is exposure to at least one newly arriving teammate while the focal
player remains with the same team. Named-teammate estimates are secondary and
cannot inflate the primary pooled sample.
Supported cohorts must have effects within 3 BB-Rating points across the
configured propensity C values. These thresholds are pre-registered in the
versioned protocol and cannot be lowered by the trainer.

A candidate that fails any required gate remains unpromotable. This is a valid
and useful outcome when the data do not identify the effect.

## Lineup complementarity in version 1.1.0

The protocol now includes a separately versioned pair-interaction estimator for
the relationship between a focal player and each teammate observed in the same
five-player lineup. It compares the four lineup cells (both players, focal only,
teammate only, neither) and fits a possession-weighted ridge model with player
membership indicators and context effects. When available, the preferred source
is `AI_Source.SimulationLineupGameStints`, which preserves game IDs and the
team/opponent/lineup observation for each game. A game-cluster bootstrap reports
a 95% interval for the adjusted interaction only after the pre-registered lineup,
possession and game-support gates pass.

This interaction is measured in **team Net Rating points per 100 possessions**,
not individual BB-Rating points. The additive adjustment attempts to separate
pair synergy from the members' estimated additive lineup contributions; it does
not randomize lineup selection or remove unmeasured role, opponent, injury,
coach and game-state confounding. A bootstrap interval that excludes zero is
evidence of a stable observed interaction, not proof that changing the teammate
caused a change in the focal player's individual performance.

If game-level lineup data is missing, the runtime can fall back to the
season-aggregated lineup feed only as an exploratory interaction and does not
report a game-cluster confidence interval. If any of the four lineup cells lacks
the required lineup or possession support, no interaction estimate is returned.
This sub-estimator does not replace or get added to the team-switch or
named-teammate ATT, and it is not independently promoted as a causal claim. It
provides roster-complementarity evidence alongside those separate estimands.

## Interpretation and limitations

- The reported ATT is a cohort-level observational estimate, not proof of a
  named player's individual causal effect.
- The teammate-exposure estimand requires the focal player to remain with the
  same team across the comparison. It tests whether a named new teammate is
  associated with a change in the focal player's subsequent BB-Rating while
  the focal player's own team identity stays stable.
- The lineup-pair interaction is a separate team-performance outcome. It is not
  a causal estimate of the focal player's BB-Rating and must not be summed with
  either ATT.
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


## Teammate and roster interpretation

The pooled ATT estimates the average change in canonical BB-Rating associated
with exposure to at least one new teammate among focal players who remain with
their team. It is not the sum of individual teammate effects and does not
identify which arrival caused a change. Where the source panel supplies
multiple arrivals, the focal player is counted once; the number of arrivals is
retained as a descriptive diagnostic only, not treated as a pre-treatment
confounder. Role fit and lineup complementarity remain separate supporting
analyses: the lineup interaction is observational and must not be presented as
a causal contribution unless its own identification and validation contract is
satisfied.

Version 1.3.0 accepts existing v1.2.0 promoted artifacts for backward
compatibility. New candidates use the pooled exposure contract and must pass
the same temporal, overlap, balance, placebo, cluster and propensity-sensitivity
gates before they can be created or promoted.


## Frozen five-component architecture (protocol 1.4.0)

The architecture contract is now fixed at five named evidence components. Their
semantics are versioned in `basketball_ai/causal_model/architecture.py` and
validated as part of a new 1.4.0 protocol artifact:

1. **Individual trajectory** — observed within-player BB-Rating change. It is a
   reference outcome, not a causal residual and not an individual treatment effect.
2. **Team context** — the team-switch ATT. Unless roster composition is held
   constant or separately identified, this is the effect of the observed team
   transition package, not a pure team-only effect.
3. **Roster exposure** — pooled focal-player transition ATT. The primary unit is
   one focal player per transition, with new arrivals pooled; named teammate
   results are secondary. The contract also reserves exits as the complementary
   roster-change exposure and does not allow arrival/departure estimates to be
   summed without a separately identified design.
4. **Lineup complementarity** — pair interaction on team lineup Net Rating per
   100 possessions. It remains observational supporting evidence, never an
   individual BB-Rating effect or a causal contribution under the current design.
5. **Joint transition** — the combined team-and-roster move package when the
   separate effects cannot be identified. It must be reported as joint rather
   than arbitrarily allocated to team, teammates or player.

The report contract always returns all five slots. Missing or unsupported
components return a null effect with an explicit reason. The composer never
sums effects, fills missing values with zero, or manufactures an individual
residual. The five components are evidence layers with different treatments,
populations and (for lineup complementarity) outcomes; they are not terms in a
mathematical identity.

**Implementation boundary:** the v1.4.0 protocol freezes component meaning and
reporting behavior. The five-component report does not claim that every component
is an individual causal effect: the individual trajectory is descriptive, lineup
complementarity is observational, and the joint-transition package is the
team-switch ATT interpreted as the full transition treatment. A metadata-valid
candidate is not promoted unless the required cohort estimands pass their own
walk-forward, support, overlap, balance, placebo and propensity-sensitivity gates.


## Complete implementation in protocol 1.4.0

The version 1.4 contract is executed as one Player Intelligence response and one
Causal Attribution candidate lifecycle. It includes the following estimands and
evidence paths:

- **Individual trajectory:** observed within-player canonical BB-Rating change,
  with the existing player-specific modelled counterfactual shown only as a
  conditional prediction. Its residual is not labelled an individual causal
  effect and is never calculated by subtracting the other component estimates.
- **Same-team team-context decline:** separate ATT among players who remain at
  the same club. Treatment is a relative team-context decline of at least 0.10
  from the pre-treatment context window; controls have a change no worse than
  -0.05. The intermediate grey zone is excluded. Players who changed clubs
  across either side of the exposure window are excluded, so a transfer is not
  mislabelled as a same-team context decline. Baseline covariates are taken
  before exposure and the BB-Rating outcome spans the subsequent season window.
  This estimand has its own expanding walk-forward cutoffs and C = 0.25, 0.5,
  1.0 sensitivity validation.
- **New teammate arrivals:** pooled AIPW ATT at unique focal-player/transition
  level. One focal player contributes once even if multiple teammates arrive.
  Named-teammate estimates are retained only as secondary analyses.
- **Teammate exits:** separate pooled AIPW ATT among focal players who stay with
  their team and lose at least one pre-existing teammate, with no simultaneous
  arrival. Controls have no teammate exit or arrival. Transitions with both an
  arrival and an exit are excluded from the isolated exit estimand. They are not
  reassigned to whichever treatment produces a convenient answer. This exit
  estimand has its own temporal, support, overlap, balance, placebo and
  propensity-sensitivity gates.
- **Lineup complementarity:** the existing four-cell player-pair interaction
  estimator, using game-level lineup evidence and game-cluster bootstrap only
  when its lineup, possession and game gates pass. Its outcome remains team Net
  Rating points per 100 possessions. It is supporting observational evidence,
  never a causal contribution to the focal player's individual BB-Rating.
- **Joint team/roster transition:** the team-switch ATT is interpreted as the
  effect of the overall move package, including the destination team and roster
  context that arrived with the move. It is not an additional coefficient to be
  added to the same-team context, arrival or exit estimates.

The candidate trainer now performs separate expanding historical validation for
team switches, same-team context declines, pooled new arrivals and clean
teammate exits. Every required ATT component must satisfy at least five temporal
cutoffs, at least eight supported context-season cohorts, at least three passing
cutoffs, and the registered overlap, effective sample size, weighted balance,
team-cluster, placebo and propensity-C sensitivity checks. Failure of any
required component blocks candidate creation/promotion. The lineup interaction
remains independently gated at request time as observational evidence and is
not falsely promoted as a causal individual effect.

The API response always exposes all five fixed component slots under
`causal_attribution_model`. A component without adequate evidence returns a
null effect and a reason. The report composer never sums effects from different
risk sets/outcome windows, never replaces missing estimates with zero, and never
manufactures an individual residual. The separate existing roster-quality
upgrade/deterioration panel remains supporting cohort analysis and is explicitly
kept outside the temporally validated core roster ATT until it has its own
walk-forward release gate.

The protocol continues to accept promoted v1.1, v1.2 and pooled v1.3 metadata
under their original feature contracts. Those older releases are not silently
upgraded to v1.4: the new same-team context and teammate-exit gates apply only to
v1.4 candidates.


## Validation cohort design (candidate validation)

A failed candidate run on production data showed that the original cohort
definitions could not reach the pre-registered support gates: team-switch
panels had at most ~135 rows per context, "no new teammate" controls were about
6% of stayers, and clean-exit cohorts were empty. The gates were left
unchanged; the cohort definitions used **for candidate validation** were
changed instead:

- **All eligible transitions.** Team-switch, same-team context-decline and exit
  panels keep one row per player *and* transition season (`expanded_support`),
  not only the latest transition. Players whose latest transition has no
  canonical BB-Rating fall back to the previous rated transition.
- **Two stable seasons.** Only t-2 and t-1 must be at the same team. The t-3
  season, when present, feeds the pre-trend covariate; otherwise the estimator's
  explicit missingness flag is used.
- **Material churn vs low churn.** New-teammate exposure: treated = at least 2
  new teammates, control = at most 1. Teammate exits: treated = at least 2
  departures, control = at most 1 departure, both with at most 1 concurrent
  arrival; transitions with more arrivals are excluded as mixed. Thresholds live
  in the protocol spec (`treated_min_new_teammates`, `control_max_new_teammates`,
  `treated_min_departures`, `control_max_departures`,
  `maximum_concurrent_arrivals`); specs without them keep the earlier
  "any vs none" definitions.
- **HOME, AWAY and TOT are not independent cohorts.** HOME/AWAY are splits of
  RS and TOT is the aggregate over competitions: they contain the same players
  and transitions as RS, so they are excluded from independent validation and
  listed under `cohort_design.excluded_descriptive_split_contexts`.
- **Rotation-based turnover (exits).** A teammate counts as a departure or an
  arrival only if part of the rotation: top 9 by minutes with at least 10 games
  and 12 minutes per game. A rotation player who left the team is a departure; a
  rotation player new to the team is an arrival; a bench player promoted into the
  rotation is neither. Counting every listed player made nearly every stable team
  "mixed" (production run: 4,859 of 6,341 rows mixed, no treated or control rows).
  With `expanded_support` the builder keeps rows with concurrent arrivals and the
  protocol thresholds decide eligibility (`classify_exit_transitions`); the strict
  legacy panel still drops them.

Serving (chat-time) and persisted cohort refreshes use the same expanded panels
as validation (`expanded_support=True` is the builder default; `False` restores
the strict one-row-per-player panel). The estimator keeps one row per player
and transition season and reports the larger of the team-clustered and
player-clustered standard errors, since several transitions of the same player
are not independent. The focal player's counterfactual always uses their latest
eligible transition. Interpret the validated ATTs as cohort-level observational
evidence.

Each validation cohort now reports `builder_diagnostics` (raw treated/control,
unique players, distinct source/destination teams) and the exit validation
aggregates builder counts and early-exit stages in `builder_diagnostic_totals`.

## Input-data provenance and outcome-context sensitivity

Every candidate artifact records `input_data`: the training-snapshot id/SHA-256
(when the data come from an immutable snapshot) and order-independent SHA-256
fingerprints of the canonical `player_stats`, `team_season_stats` and `players`
inputs (selected key/metric columns, row counts). Comparing two artifacts' fingerprints
shows whether a promoted release was validated on the same data as a later
candidate.

The outcome is the **unrounded** canonical BB-Rating (`bb_rating_unrounded`);
ratings of `insufficient` quality are skipped. Because RAPTOR, RAPTOR_DEF, VORP and
NET_RTG_DIFF embed team context, the validation also reports
`outcome_context_sensitivity` (diagnostic, **not** a promotion gate): for each
context's latest cutoff the nominal team-switch ATT is re-estimated with a
BB-Rating re-weighted without those components, with `same_sign` against the full
outcome. A large drop or sign flip means the estimate is partly driven by
team-context metrics rather than individual production.


## Few-cluster inference and data funnel (protocol 1.5.0)

**Why.** Production validation showed that many leagues have fewer than 10 distinct
source or destination teams among the transitions of one league/competition, so
`team_cluster_support_insufficient` blocked cohorts that otherwise have enough rows.

**Rule.** Team-clustered inference now depends on the number of clusters G (the smaller of
source and destination teams):

| G | Standard error / interval |
|---|---|
| 10 or more | unchanged: two-way (or one-way) cluster-robust influence-function SE |
| 6 to 9 | Webb 6-point wild cluster **score bootstrap-t**: the CR1 SE is widened so that `estimate ± 1.96·SE` equals the bootstrap-t interval, never narrower than the t(G-1) interval. Two-way clustering falls back to the more conservative of the two one-way SEs. 4,999 draws, fixed seed. |
| below 6 | no estimate (`team_cluster_support_insufficient`) |

The same rule applies to the pre-trend placebo. The method is reported in
`uncertainty_method` (`wild_cluster_bootstrap_t_few_clusters`). The other gates (rows, arms,
overlap, balance, effective sample size, placebo equivalence margin) are unchanged. The spec
records `minimum_team_clusters: 6`, `asymptotic_team_clusters: 10` and `few_cluster_inference`.
A Monte Carlo test checks that with 7 clusters the false-positive rate stays within 6.5%,
where the plain 1.96 rule rejects far more often.

**Data funnel.** `validation.data_funnel` lists, for each league and competition, the player-season
rows that survive each step a cohort needs: canonical identity, team, at least 10 games, usable
BB-Rating, two / three / four consecutive rated seasons (transition, placebo and pre-trend
covariate), team switches, stable-team transitions and distinct source/destination teams. It
explains where a context loses support; it never changes a gate. The admin job panel shows it
under the diagnostics.

## Dose-response estimand for teammate exits and arrivals (informational)

The binary exit arms discard how large a roster change is. In parallel, validation estimates a continuous-exposure effect that uses every stable-team transition:

- **Dose.** `exit_dose` is the sum, over rotation players who left the focal player's team, of their share of the rotation minutes (focal player excluded, season t-1) multiplied by their BB-Rating at t-1 divided by 100. `arrival_dose` is the analogue for rotation players new to the team in season t, valued with their t-1 BB-Rating in the same league and competition. The share of dose that could not be rated is stored (`*_dose_unrated_share`).
- **Model.** Per league and competition, at the latest validation cutoff: OLS of BB-Rating(t+1) minus BB-Rating(t-1) on the dose, the competing dose, baseline covariates (baseline rating, minutes, usage, age, team strength, roster quality and complementarity, pre-trend with a missing flag), role and season effects. The reported effect is per +0.10 dose.
- **Inference.** Team-clustered CR1 standard errors, widened with the wild bootstrap-t used elsewhere when there are 6 to 9 teams, and never narrower than the player-clustered standard error. Not evaluated below 60 rows, 20 positive-dose rows, 6 teams or a dose standard deviation of 0.02.
- **Checks.** A quadratic term flags non-linearity; descriptive means for zero, low and high dose; sign agreement with the binary exit ATT; inverse-variance summary across contexts with heterogeneity I². Nuisance models are not pooled.
- **Status.** `role: informational_not_a_gate`. It never changes `gate_failures` or promotion. Whether it should replace the binary arms for exits and arrivals is a decision for a later protocol version, after comparison on real data.
