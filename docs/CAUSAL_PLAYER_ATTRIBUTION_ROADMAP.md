# Causal player-performance attribution: implementation gate

## Decision

The descriptive `performance_attribution` capability is now `available` within a narrowed scope: decomposition and observed associations only. Keep `causal_team_effect` `partial` until causal identification and production validation pass. The implementation can provide:
- canonical BB-Rating (1–100) history and mathematical score decomposition;
- observed changes in minutes, usage and role;
- associations between player-season BB-Rating and observed team context;
- descriptive team Net Rating comparisons across lineups with/without a player
  or a teammate, where possession support passes the existing minimum gates.

These are useful analyses, but none alone identifies the causal effect of a team,
teammate or lineup on an individual's BB-Rating. A numeric coefficient or an
AIPW estimate does not establish causality unless the treatment, outcome,
confounders, overlap and identifying assumptions are defensible.

## Current data readiness

The `AI_Source.SimulationCausalPanel` contract stores canonical focal-player
identity, optional named-teammate identity, league/competition, pre-treatment
BB-Rating, minutes, usage, age, team strength, role, transition season and
refresh timestamp. An incremental migration preserves installations with the
original schema-only table, and the data loader reads the expanded contract.
The guarded team-switch and teammate-exposure ATT estimators build completed
adjacent-season cohorts and can persist them through the canonical BB-Rating
engine and atomic writer.

The **Valida / crea candidate** action is the single operator workflow for causal
panel maintenance and candidate validation. Before temporal validation it
discovers every canonical league/competition context with completed seasons and
refreshes the persisted serving panels for team-switch, named-teammate exposure
and the experimental roster-context deterioration/upgrade estimands. This also
replaces the former separate teammate-support diagnostic: named-teammate
support, overlap, balance and sensitivity are evaluated during candidate
validation for each canonical teammate risk set.

The former separate bulk-refresh buttons have been removed; there is no longer a manual bulk-refresh step to run before candidate validation. This remains an explicit operator action and is not a chat side effect or a recurring scheduler task.

A write failure in either promoted panel (team-switch or named-teammate exposure)
stops candidate creation so production serving cannot silently keep stale rows.
After the walk-forward checks, any failed required gate (temporal coverage,
validated cohort count, passing folds or propensity-specification sensitivity)
returns the validation report but creates no candidate ID, candidate directory
or metadata artifact. Candidate materialization starts only after every required
team-switch and teammate-exposure gate passes. An experimental roster-panel
failure is reported but does not block the two promoted estimands. A context with
no eligible completed transitions is reported as having no cohort, not as a
persistence failure. The candidate job displays the refresh counts, cohort
validation and only then candidate creation; cancellation applies to the complete
sequence. The refresh is never triggered by chat and is not a recurring scheduler
task.

After persisting the current serving panels, the validator independently
rebuilds expanding, cutoff-specific historical cohorts in memory for its
walk-forward folds. Those validation folds must not be replaced by the latest
persisted serving panels, because doing so would leak future transitions into
earlier cutoffs. The experimental roster branch is refreshed for descriptive
serving evidence but remains outside the promoted model's candidate gates.

The **Causal Attribution Model** is now a separate versioned release in Model
Releases. Its candidate-validation job evaluates completed historical transition
cohorts separately by league and competition; it never pools different contexts
to force overlap. It contains two separate estimands: team-switch ATT and named
teammate-exposure ATT. For teammate exposure, each cohort is further separated
by canonical teammate identity, and the same focal player is not duplicated
within one named-teammate risk set. The release freezes the ATT estimands,
pre-treatment feature contract, nuisance-model specification and statistical
gates. Propensity specification sensitivity is checked across C = 0.25, 0.5 and
1.0 within each cohort. Candidate promotion is blocked unless both mechanisms
meet their temporal coverage, validated-cohort, strict cohort and sensitivity
criteria. A candidate that fails remains inspectable but cannot be promoted.

This release is a versioned causal-estimation protocol, not a universal
coefficient vector: propensity and outcome nuisance models are fitted within a
comparable cohort at analysis time. The current-season provisional cohort is
not included in historical candidate validation. Passing the release gates does
not by itself prove the absence of unmeasured confounding or establish an
individual player's causal effect; causal_team_effect remains partial until
the remaining falsification, hidden-confounding sensitivity and production
validation are satisfied.

The existing `causal_effect` scenario can fall back to a constructed next-season
panel based on changes in minutes; that fallback is not an acceptable source
for team/teammate attribution and must never be reused as proof of the requested
causal effect. Production rollout still requires confirming SQL migration,
database permissions, persisted panel coverage and row-level invariants in the
target database.

The version 1.1.0 protocol now adds a roster-complementarity evidence
component alongside (not inside or added to) the two causal ATT estimands. The
refresh procedure writes `AI_Source.SimulationLineupGameStints` from the mapped
play-by-play lineups at game/team/opponent/five-player-lineup grain. The runtime
fits the focal-player × teammate interaction after regularized additive player
indicators and team-game context effects, and uses a game-cluster bootstrap
interval only when the four lineup cells, possessions and distinct-game support
pass their frozen gates. If game-level rows are unavailable, the season-aggregate
fallback is labelled exploratory and returns no cluster interval. This evidence
describes team lineup Net Rating, not the focal player's BB-Rating; a bootstrap
interval does not remove selection or hidden confounding, and the coefficient
must never be presented as a causal individual effect or summed into an ATT.

The season-aggregated lineup source can support descriptive stint-level
comparisons, and the new game-level feed supports better uncertainty estimation
for adjusted pair-interaction evidence. Neither source randomizes the assignment
of teammates or lineups, and team Net Rating is not the player's BB-Rating. The
public outcome for player-performance attribution must remain the canonical
BB-Rating 1–100; never substitute the native source-statistics `rating`.

## Proposed estimands (keep separate)

1. **Team-switch effect (player-level ATT):** for players who switch teams,
   estimate the difference in subsequent BB-Rating under the observed move
   versus a credible counterfactual of the same player not switching, relative
   to comparable non-switchers in the same league/season/competition and with
   similar pre-treatment trajectories.
2. **Teammate exposure effect (within player/team-season):** estimate the
   effect of exposure to a named teammate on the focal player's subsequent
   individual outcome only if exposure can be defined before the outcome and
   there is adequate within-context variation. Shared minutes and lineup Net
   Rating are supporting exposure evidence, not the individual outcome.
3. **Lineup context effect:** estimate team Net Rating for a defined lineup
   exposure, as a team outcome. Do not describe it as an individual player's
   causal BB-Rating contribution.
4. **Role/minutes mediation:** keep this separate from the total team effect.
   Role and minutes may be mediators of a team move; adjusting for them in the
   primary total-effect model can remove part of the effect being estimated.
   Report a controlled/direct effect only as a separately defined secondary
   estimand.

## Candidate identification strategy

Start with a longitudinal player-season panel, not a cross-sectional
correlation. Build a target-trial-style specification before fitting any model:

- **Unit:** canonical global player identity × league × competition × season.
- **Treatment:** a precisely defined team switch or predeclared teammate/lineup
  exposure. Do not infer treatment from the outcome or from future minutes.
- **Outcome:** canonical BB-Rating change from the pre-treatment season to
  the target season. Persisted refreshes use completed seasons only. For an
  explicit chat request involving the current calendar year, evaluate a separate
  provisional cohort of players with at least three games in that season; never
  mix partial-current-season outcomes with completed-season outcomes.
- **Pre-treatment covariates:** prior BB-Rating trajectory, age/experience,
  role/position, prior minutes and usage, team strength/style, league/competition,
  prior availability/injury indicators where actually available, and schedule/
  opportunity measures where reliable.
- **Primary estimator:** matched/weighted difference-in-differences or a
  doubly-robust AIPW estimator with treatment and outcome models fit only on
  pre-treatment covariates. Player and season structure must be respected.
  Cluster uncertainty at the treatment-assignment level (typically player or
  team, depending on the estimand); do not use naive independent-row standard
  errors.
- **Identification checks:** treatment/control counts, propensity overlap,
  covariate balance before/after weighting, effective sample size, missingness,
  common support, pre-trend/event-study diagnostics for DiD, and sensitivity
  to unobserved confounding.
- **Falsification:** placebo treatment dates, pre-treatment outcomes as negative
  controls, alternative comparison cohorts, leave-one-team/season-out tests,
  and checks that results are not driven by league transitions or changing
  rating calibration.
- **Validation:** rolling-origin/out-of-time evaluation; no random split across
  the same player timeline. Freeze the BB-Rating calibration release used to
  construct outcomes, and test sensitivity to calibration version.
- **Reporting:** point estimate, confidence interval, treated/control support,
  overlap/balance diagnostics, identifying assumptions and explicit failure
  reason. If any critical gate fails, return `causal_effect: null` and
  `identification: unavailable`, not a headline causal estimate.

This is a candidate design, not a guarantee that observational data identify
the effect. If key confounders are unavailable or overlap fails, the correct
result is that the causal effect is not identified for that question.

## Capability scope and promotion gates

### `performance_attribution` — available, descriptive scope
- The capability is limited to observed BB-Rating decomposition, role/usage changes, team-context associations and descriptive lineup/team-Net-Rating comparisons.
- Each optional evidence layer must expose its outcome, source, sample size and unavailable/insufficient state.
- It must never describe an observed association as a cause. Requests for causal language must also invoke `causal_team_effect`.

### `causal_team_effect` — remains partial
- The guarded team-switch ATT and persisted-panel refresh path are implemented. The operator can refresh all eligible canonical contexts from Model Releases; the resulting cohort is observational, not a named player's causal effect.
- The bulk refresh records per-context status/counts, exposes a 0–100 progress bar and allows cooperative operator cancellation at the next context boundary; it writes audit events and never promotes a model. Causal cohort builders ignore null/unparseable season and local-ID values instead of raising on pandas `NA` values.
- `ai_scenario_serving.sql` grants the configured runtime roles SELECT/INSERT/UPDATE/DELETE on `SimulationCausalPanel` for the guarded persistence path only. Apply that SQL with the schema owner after this release; canonical player/team statistics remain read-only.
- Promotion requires validated uncertainty and calibration comparability, out-of-time and placebo tests, sensitivity/leave-one-team-season-out checks, prespecified thresholds, and production contract tests.
- The teammate-exposure panel compares focal players only with candidate teammates who have an observed row in the same outcome/transition season. Historical-only identities are excluded from the control pool; otherwise they create artificial treatment=0 rows and inflate counts without supplying eligible controls. The corrected builder must be deployed and the bulk teammate-exposure refresh rerun to replace previously persisted rows.
- A guarded teammate-exposure estimator and bulk refresh path now exist, but teammate-specific causal attribution remains partial until its treatment/exposure design and estimates pass empirical validation. Do not represent implementation presence as validated causality.

A capability can be operationally available while a specific player's result is `insufficient_evidence`; the endpoint must still say so for that query.

## Implementation status

- Implemented in basketball_ai/scenarios/causal_attribution.py: guarded cohort-level team-switch ATT using propensity and outcome models on pre-treatment BB-Rating, minutes, usage, age, team strength, role and transition season.
- The default/persisted in-memory builder uses canonical global player identity and the canonical BB-Rating engine only. Player and team statistics are joined by canonical team identity when available; local numeric IDs are a fallback only when canonical identity is absent. It excludes the current calendar year and keeps one latest completed transition per player. An explicit chat-time option can build a separate provisional cohort for the current year, filtered to that requested transition and at least three games; it is not persisted and is not mixed with completed transitions.
- `performance_attribution` now includes an explicit adjacent-season descriptive decomposition: BB-Rating point change, team-context score change, minutes and usage changes, team switch and role change. It labels this as non-causal and does not assign percentages of responsibility to individual/team factors.
- The estimator suppresses the estimate when treated/control counts, propensity overlap or weighted covariate balance fail. It returns diagnostics and an interval only when the gates pass. The estimate is explicitly cohort-level and conditional on observational assumptions.
- This is an initial guarded estimator, not proof of causality and not a player-specific estimate. Its uncertainty calculation, calibration comparability, residual confounding and out-of-time/placebo performance still require validation against production data.
- Historical coverage diagnostics must distinguish missing player-season source rows, unmatched team-season context, missing canonical BB-Rating context, player identity absent from a rating context, and a rating-engine error. Do not silently collapse these states into a generic "no data" response.

### Primary team-switch estimator: change score and pretrend falsification

The primary cohort estimate is an ATT on the change in canonical BB-Rating
between the pre-treatment season and the outcome season (the next completed
season for persisted cohorts, or the same current-calendar season for an
explicit provisional chat cohort). It uses a doubly robust ATT score on
propensity-weighted controls and a control outcome model; the control residual correction is scaled by the treated count. Missing
pre-treatment team strength is median-imputed within the evaluated context only
with an explicit missingness indicator; an entirely absent strength history
still blocks the estimate.

The team-switch panel requires four consecutive observed seasons: team-stable
t-3, t-2 and t-1, then the observed stay/switch in t-1 to t. For a provisional
current-year cohort, t is the current partial season and every row is drawn from
that same season. The t-3 to t-2
BB-Rating change is the pre-treatment adjustment covariate; the distinct t-2 to
t-1 change is reserved for the placebo test, so the same trend is not used both
to construct and validate the adjustment. Source/destination team IDs are
preserved for two-way clustered uncertainty over departure and destination
teams. The strict Chat V3 path includes the earlier trend in the nuisance models
and withholds the cohort estimate unless:
- treated/control common-support and weighted-covariate gates pass;
- at least 20 treated and 20 controls have an observed pretrend;
- the weighted pretrend SMD is at most 0.10;
- the weighted placebo ATT's 95% interval is fully inside +/-2 BB-Rating points;
- at least ten team clusters are available for the uncertainty calculation.

For the player requested in chat, the model selects the exposure that
matches the observed history:
- If the player changed teams, estimate the team-switch ATT against comparable
  stayers and predict the player's BB-Rating change under no switch.
- If the player stayed with the same team, estimate a separate ATT for a
  material decline in the relative team-context index. Treatment is measured
  before the outcome: the index falls by at least 0.10 between t-2 and t-1;
  controls have a fall no larger than 0.05 over the same interval. Changes
  between those thresholds are left unclassified. Baseline is BB-Rating at t-2,
  outcome is BB-Rating at t, and the placebo is the prior BB-Rating change from
  t-3 to t-2. The index summarizes team offense, defense, creation, spacing and
  pace fit relative to same-season peers; it is not the player's BB-Rating and
  not a direct causal measure.

For either exposure, the estimator returns the observed BB-Rating change, the
modelled change without that exposure, their difference, and an approximate
individual prediction interval alongside the cohort ATT interval. The
player-specific contrast remains a model-based counterfactual, not a directly
observed personal causal effect. The cohort confidence interval is never
presented as an individual interval. Chat describes a team contribution as
supported only when the individual contrast interval is below zero and the
validated cohort ATT is also negative; otherwise it states that the result is
possible but unconfirmed, or inconclusive.

A passed pretrend placebo is a necessary falsification check, not proof of
parallel trends or causality. causal_team_effect remains partial until
rolling-origin evaluation, alternative specifications, leave-one-team/season-
out checks, and sensitivity to unobserved confounding pass on production data.


## Remaining validation sequence

1. On the deployment database, apply/verify the incremental `SimulationCausalPanel`
   migration and permissions by rerunning `basketball_ai/data/ai_source_full.sql`
   and `basketball_ai/data/ai_scenario_serving.sql` as the PostgreSQL database/schema
   owner (normally `hm_admin`). These contracts reapply the minimum database-level
   `CONNECT` privilege to the approved roles (`ai_model`, `hm_admin`,
   `hm_local_workers` and any explicitly configured source-read role), in addition
   to schema/table/procedure grants. If the selected admin profile receives
   `permission denied for database`, a superuser or database owner must first run
   `GRANT CONNECT ON DATABASE <database> TO <profile-login-role>;` from an
   administrative connection; table grants cannot fix a database CONNECT denial.
   Then use the single `Valida / crea candidate` action and verify persisted rows,
   unique player transitions, temporal ordering, per-context status and audit history.
2. Run rolling-origin/out-of-time, placebo, sensitivity and leave-one-team/season-out
   tests on real completed-season data with prespecified acceptance thresholds.
3. Validate teammate exposure timing, selection and overlap; shared minutes and
   lineup presence must not be treated as randomized assignment.
4. Promote `causal_team_effect` beyond partial only after all empirical, uncertainty,
   database-contract and production-readiness gates pass.

### Teammate exposure support diagnostics

The panel builder resolves pre-treatment team strength using the team's canonical global identity before falling back to numeric team ID. For the strength metric it prefers the exact competition, then `TOT`/`RS`, and uses the same pre-treatment team season or at most a one-season lag. It never reads a future or more-than-one-season-old team value, and leaves strength missing when no allowed source row exists. Refresh the persisted teammate panel after deployment and verify missingness before causal interpretation.

The diagnostic also reports overlapping missing-value counts and percentages for baseline BB-Rating, pre-treatment minutes, usage, age, team strength, treatment, outcome and identities. These are intentionally overlapping counts, not additive row categories. A low complete-case rate must be diagnosed at field level before changing support thresholds or imputing covariates. The exposure builder now excludes continuing teammate pairs and pairs without a known teammate team in the baseline season; it defines treatment as a newly observed shared-team relationship, not as proof that the club has acquired that player.

The pooled diagnostic's detail query must pass through the persisted JSONB `details`, `team_pre_id` and `team_post_id` fields to the teammate estimator. The canonical `focal_team_changed` decision is stored in `details`; omitting that payload makes otherwise classifiable focal rows appear to have unobservable team stability. Unequal source-local team IDs alone remain ambiguous and must not be interpreted as a transfer. This is a diagnostics data-flow requirement only: it does not relax identity, support, overlap, balance or causal-validation gates. The same detail query must also project `pretrend_delta_bb_rating` (the adjustment trend) and `pretrend_placebo_delta_bb_rating` (the pre-treatment placebo window). Omitting either persisted field causes strict validation to report unavailable history even when the underlying panel contains it.


- Model Releases offers an explicit diagnostic of the persisted `teammate_exposure` panel pooled by `teammate_global_id × league_key × competition` across the eligible transition seasons. The report preserves the number and range of transition seasons and the CSV audit detail; it does not combine different leagues or competitions.
- Per-season cohorts are too small for the existing ≥20 treated and ≥20 controls gates because the treated count is bounded by the size of a team's eligible roster. The estimator therefore evaluates each named-teammate cohort across seasons, includes transition season as a pre-treatment adjustment covariate, and relies on one latest transition per focal global identity. Duplicate focal identities remain an integrity failure.
- The report checks complete-case covariates and identity integrity first, then evaluates propensity overlap and weighted covariate balance for groups with at least 60 eligible rows, 20 treated and 20 controls. At most 50 raw-supported cohorts are fitted per run; cohorts beyond that cap are explicitly marked not evaluated. No effect estimate is published by this diagnostic.
- Teammate treatment is a newly observed shared-team relationship: the focal player and named teammate must have observed baseline-season team rows, be on different teams in the baseline season, and share the team in the outcome season. Continuing teammate relationships and missing teammate baseline-team observations are excluded. This is not proof that the teammate was newly acquired by the club; it identifies a newly observed player-to-player team exposure in the available context.
- Even groups that pass statistical gates remain observational. Calibration comparability, out-of-time/placebo checks, sensitivity to unobserved confounding and clear exposure measurement remain required. Keep `causal_team_effect` partial.

## Immediate safety rule

The descriptive performance_attribution capability is now marked available because it is explicitly scoped to observed decomposition and associations, with causal claims excluded. Keep causal_team_effect marked partial. Return the existing BB-Rating decomposition and observed associations, and expose the cohort ATT only when its support and balance gates pass; explicitly state that this is not a player-specific causal effect and that causal identification remains conditional on observational assumptions. Never call an observed difference
"caused by the team", "caused by the quintet" or "caused by a teammate".


### Propensity-overlap failure diagnostics

The pooled teammate-exposure report now preserves the exact overlap-gate failure
reasons for each evaluated cohort. A failed cohort still reports the stable
status `propensity_overlap_failed`, while `diagnostics_reason` and the CSV/API
detail distinguish retention of fewer than 80% of treated rows and fewer than
20 treated or controls inside support. The 0.05–0.95 score bounds remain unchanged.
The overall share of all rows within support is retained as a diagnostic, but is
not used as a gate for an ATT target because treated/control class imbalance makes
that combined percentage depend strongly on the much larger control pool. Instead,
the ATT gate requires at least 80% of treated rows retained, at least 20 treated
and 20 controls in common support, an effective sample size of at least 20 among
propensity-weighted controls, and weighted covariate balance with maximum
absolute SMD no greater than 0.25. The target is consequently the treated cohort
within common support, not all treated rows. No numeric estimate is returned if
a gate fails. `causal_team_effect` remains partial.


The ATT-specific support gate was updated after the production diagnostic showed
that all 30 eligible groups failed the total-row overlap-share gate; 23 of those
also retained fewer than 20 treated rows. The updated rule uses treated-row
retention for the ATT target while keeping minimum per-arm counts, adding an
effective sample-size guard for weighted controls, and retaining the strict
weighted balance diagnostic. Existing out-of-time, placebo, calibration and
sensitivity checks remain mandatory before causal capability promotion.


### Covariate-balance failure diagnostics

For evaluated cohorts, the estimator now returns per-covariate standardized mean
differences before trimming, after restricting to propensity common support but
before weighting, and after weighting controls. When the balance gate fails,
the diagnostics preserve the full post-weighting SMD map and name the covariate
with the highest post-weighting SMD. Model Releases displays the dominant
covariate and top weighted SMD values, and the CSV retains all three maps.
This is diagnostic-only; the maximum absolute SMD limit remains 0.25.


### Missing pre-treatment team-season history diagnostics

When a canonical team identity matches rows in TeamCompetitionStats but none
of those rows is eligible at or before the player's baseline season, the panel
now preserves the baseline year, matched source-season range, count of identity
matches, count of post-baseline rows and count of rows with an invalid season.
Model Releases summarizes how often a missing-strength row has a matching team
identity but only later team seasons. This distinguishes source-history coverage
gaps from outright identity mismatches. The estimator still refuses to use
future team statistics; after deployment, refresh the persisted teammate panel
before interpreting the new fields.

### Teammate support must use the same focal-team stability cohort

The pooled support summary now applies the same focal-player team-stability
rule as the teammate ATT estimator before counting eligible rows, treated
players and controls. It reads the persisted `details.focal_team_changed`
decision first. Only when that field is absent may equal pre/post local team
IDs establish stability; different local IDs or missing IDs remain unknown and
are excluded from the support count. Changed and unknown complete-case rows
are reported separately from rows excluded for incomplete model fields.
The admin report displays stable eligible rows, incomplete-data exclusions and
complete rows excluded for changed/unknown focal-team stability as separate
counts, so those distinct exclusion reasons are not conflated.

This prevents the SQL pre-screen from promoting groups whose nominal treated
count includes focal players who changed clubs, even though the estimator
correctly excludes those players to isolate the named-teammate exposure. The
minimums (60 eligible rows, 20 treated and 20 controls), propensity bounds,
retention, effective-sample-size and balance gates are unchanged. No new
imputation, cross-season borrowing or causal claim is introduced.

## Dedicated teammate-exit ATT: isolated departure exposure

The protocol 1.4 teammate-exit mechanism uses a dedicated four-season causal
panel and is separate from the experimental five-season roster-context
upgrade/deterioration panels below. It must not reuse the roster-context panel:
that panel measures a different exposure window and a later outcome season.

For a focal player who remains with the same canonical team, the exit panel
compares roster membership from t-1 to t:
- Treatment: at least one teammate from the t-1 roster is absent in t and no
  new teammate arrives in t.
- Control: no teammate leaves and no new teammate arrives.
- Arrival-only and simultaneous join/exit transitions are excluded from this
  isolated-departure estimand; they are not reassigned to either arm.
- The focal outcome is canonical BB-Rating in t, compared with the
  pre-exposure baseline at t-2. The adjustment pre-trend is t-3 to t-2 and the
  placebo window is t-2 to t-1.
- Pre-treatment roster quality and role-coverage complementarity are valued
  from the t-2 roster, excluding the focal player, and are included as
  covariates alongside baseline BB-Rating, minutes, usage, age, team strength,
  role and transition season.

The same dedicated panel definition is used by walk-forward candidate
validation and runtime serving. Its builder reports focal-team stability,
roster-membership, mixed-transition and baseline-roster-coverage exclusions.
Each propensity specification retains its own estimator diagnostics.

These changes do not relax minimum cohort size, common-support, effective
sample-size, covariate-balance, cluster, pre-trend, placebo, temporal-coverage
or propensity-sensitivity thresholds. A cohort remains unavailable when its
support or identification checks fail; implementation of the panel does not
promote the causal capability by itself.

## Experimental roster-context ATT: deterioration and upgrade

Two distinct, unpromoted `roster_context` estimands measure stable focal players'
exposure to material changes in teammate quality and structural role coverage.
They remain separate from team-switch ATT and one-named-teammate ATT.

### Temporal design and features

- Five consecutive completed seasons are required: `t-3`, `t-2`, `t-1`,
  `t`, `t+1`. The focal player must remain with the same canonical team in
  all five seasons.
- The baseline roster is `t-1`; the exposure roster is `t`; the outcome is
  the focal player's canonical BB-Rating in `t+1`, compared with baseline
  `t-1`.
- Every teammate is valued using canonical BB-Rating from `t-1`, including
  arrivals who played for another team in that baseline season. No teammate
  rating from `t` or `t+1` defines exposure.
- Teammate quality is the mean BB-Rating of the eight highest-minute roster
  players excluding the focal player. At least five ratings and at least 70%
  coverage of the available rotation slots are required.
- Structural role complementarity is the normalized Shannon entropy of the
  rotation's G/F/C role distribution. At least five role labels and 70% role
  coverage are required. This is a roster-balance proxy, not measured lineup
  synergy.

### Direction-specific treatments

Let `q` be the change in teammate roster quality (BB-Rating points) and
`c` the change in role-coverage entropy.

- Shared stable-roster controls require `-2 < q < 2` and
  `-0.10 < c < 0.10).
- Upgrade treatment requires `q >= 2` or `c >= 0.10), without a material
  deterioration in the other component (`q > -2` and `c > -0.10)).
- Deterioration treatment requires `q <= -2` or `c <= -0.10), without a
  material improvement in the other component (`q < 2` and `c < 0.10`).
- Mixed-direction cases, intermediate bands and materially ambiguous changes
  are excluded from both comparisons rather than forced into a treatment arm.

The two panels are persisted separately: `roster_context` for deterioration
and `roster_context_upgrade` for upgrades. Each panel includes its treated
players and the same definition of stable-roster controls; it is estimated
separately and is never combined with the other directional ATT.

### Estimation and release status

Each experimental cohort uses the doubly robust ATT machinery with baseline
roster quality and role coverage as pre-treatment covariates, distinct pretrend
adjustment and placebo windows, team clustering, common-support and balance
gates. Both estimate the focal player's canonical BB-Rating change from
baseline `t-1` to outcome season `t+1`, after roster exposure in `t`.

The results are exposed separately as
`roster_context_deterioration_cohort_att` and
`roster_context_upgrade_cohort_att`. The requested player's observed roster
decomposition is exposed in `focal_player_roster_context`; it is descriptive
and does not itself establish a causal effect.

Both branches remain `partial_not_promoted`. Their ATT values are not summed
with each other, team-switch ATT or named-teammate effects, and they do not
assign an individual causal coefficient to any one arrival. Before promotion
they require out-of-time validation, placebo equivalence, sensitivity analysis,
calibration comparability and an explicit assessment of unobserved confounding.
The existing team-switch and teammate release specifications and their support
thresholds are unchanged.
