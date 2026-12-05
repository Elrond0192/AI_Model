# Changelog

All notable changes to Basketball Performance AI are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]
### Fixed
- Causal Attribution teammate-exit cohorts: the baseline roster role check used the first non-empty of `ruolo_combinato`/`role`/`position`, but `ruolo_combinato` is an archetype label that never maps to guard/forward/center, so `position` was never read and ~98% of stable-team rows (4,755 of 4,869) were dropped as `missing_baseline_roster_metrics_rows`. Each candidate is now tried in order until one maps to a position (also Italian/Spanish position words, accents ignored), in both the exit and roster-context builders. The builder diagnostics now split baseline losses into `baseline_roster_empty_rows`, `baseline_too_few_rated_teammates_rows`, `baseline_rotation_roles_unknown_rows` and `focal_baseline_or_outcome_rating_missing_rows`. Gates and thresholds are unchanged.
- `Internal Server Error` on every request (including `/health/ready`) after rebuilding the image: FastAPI >= 0.142 adds a native OpenTelemetry ASGI layer that crashes with `TypeError: get_logger() ...` when the installed `opentelemetry-api` does not match. `fastapi` is now capped below 0.142 in `requirements.txt` and `pyproject.toml`.
### Added
- Complete player scouting tool (`docs/PLAYER_SCOUTING.md`): every candidate carries a `scouting_report` with 20–80 skill grades (scoring, shooting, playmaking, rebounding, defense, impact), age stage and development upside, physical profile versus position, BB-Rating trajectory, floor/ceiling, reliability flags, recommendation tier and an Italian summary. With a team and `all_leagues`/`leagues`, candidates from other leagues are translated into the team's league using historical cross-league transitions, placed in the team's observed rotation and ranked together with same-league candidates by `team_ranking_score`. No salary, contract or injury data is used or estimated.
- Scouting limits reduced: cross-league translation now also uses moves in the opposite direction and reports a projected role range; archetype needs of other-league candidates are re-graded against the target league; reports list up to three comparable players of the candidate's league; new CLI mode and admin action `scouting-calibrate` backtest next-season BB-Rating to propose the fit/BB blend weights and tier cut-offs, with shrinkage toward the heuristic defaults.
- Admin page "Configurazione scouting" (administrators only): every scouting parameter is editable globally or per league and competition, versioned with rollback and audit under `MODEL_DIR/scouting`, applied by the API without restart (`support.scouting_config`), with in-page calibration (run, review, apply) and a preview that uses unsaved values.

- Causal Attribution: informational dose-response estimand for teammate exits and arrivals, run in parallel to the binary treated/control arms and never a promotion gate. Dose = sum over departed (or arrived) rotation players of rotation-minutes share x BB-Rating(t-1)/100; the effect on the focal BB-Rating change per +0.10 dose is estimated per league/competition with covariate adjustment, team-cluster inference (wild bootstrap-t below 10 clusters) and a linearity check, then summarised by inverse variance. Reported in `validation.roster_dose_response` and in the admin job panel.

### Removed
- Remove the native Prediction Model (XGBoost ensemble 2.6.0): `basketball_ai/models/`, the legacy `features/` package, `scenarios/engine.py`, the `train`/`backtest`/`promote`/`rollback`/`publish-batch` CLI modes, the batch forecast publisher, the admin training/backtest/registry routes and UI code, and the corresponding tests. Chat what-if scenarios that depended on it (`player_team`, `style_change`, `player_role_change`, `role_minutes_projection`, `age_trajectory`) now return a structured "non disponibile" result; cross-league `player_team`/`style_change` keep using the empirical league-transfer estimate. `/health/ready` depends only on canonical data plus BB-Rating, BB Prediction or Future Performance. Shared helpers (`normalize_competition`, `forecast_competitions`, `resolve_league_id`, `season_year`, `_numeric_seasons`, XGBoost device selection and source-value canonicalisation) moved to `basketball_ai/utils/`. The positional peak-age prior is now always static.

### Changed
- Causal Attribution protocol 1.5.0: team-clustered inference with 6 to 9 clusters uses a Webb wild cluster score bootstrap-t (never narrower than the t(G-1) interval) instead of failing at fewer than 10 clusters; 10+ clusters and every other gate are unchanged. Candidate validation now reports a per league/competition data funnel (identity, BB-Rating coverage, consecutive-season history, switches, distinct teams) in the admin panel.
- Causal Attribution teammate-exit cohorts: turnover is now judged on the rotation (top 9 by minutes, at least 10 games and 12 mpg) instead of every listed player, and validation cohorts (`expanded_support`) keep rows with concurrent arrivals so the protocol thresholds (`maximum_concurrent_arrivals`) are actually applied. In production validation 4,859 of 6,341 stable-team rows were classified as mixed and no treated/control row survived. Gates and thresholds are unchanged.
- Player scouting: percentiles are now measured against every qualified player of the league/season/competition (falling back to the filtered candidates only when the pool has fewer than 10 players), so a shortlist of few matches no longer scores high merely for being small. Without a league (or with `parameters.all_leagues` / `parameters.leagues`) every league with a pool is searched independently and the shortlists are merged. The ranking now blends scouting fit (40%), observed BB-Rating (40%) and BB Prediction next-season BB-Rating (20%), renormalising when a component is missing; candidates expose `ranking_score`, `bb_rating`, `bb_prediction_next_season`, `league` and `percentile_reference`.
- Causal Attribution candidates record `input_data` (snapshot id/SHA and fingerprints of canonical inputs) and an `outcome_context_sensitivity` diagnostic that re-estimates the team-switch ATT with a BB-Rating outcome without team-context components (RAPTOR, RAPTOR_DEF, VORP, NET_RTG_DIFF); it is not a promotion gate.
- BB-Rating exposes `bb_rating_unrounded`; Causal Attribution outcomes use it and skip insufficient-quality ratings.
- BB Prediction reports MAE skill versus baseline overall and per segment.
- Future Performance shrinks low-attempt shooting rates toward the league mean and uses regularised parameters for rate targets (new feature version).
- Add a consistency test between BB-Rating and Metric Rating percentiles.

### Fixed
- Team-switch causal panel: when a player's latest eligible transition lacks a canonical BB-Rating for the baseline or outcome season, fall back to the previous eligible transition instead of dropping the player from the cohort. Support, overlap, balance, placebo and sensitivity gates are unchanged.
- Rebuild teammate-exit roster membership and baseline teammate quality from full Regular Season (RS) records when the focal-player outcome context is HOME/AWAY. HOME/AWAY remain the requested performance split; missing appearances in those descriptive splits are no longer treated as roster exits or arrivals. Add regression coverage and keep causal support/promotion gates unchanged.
- Align pooled teammate-exit validation and runtime serving with a dedicated stable-focal-team cohort: measure roster exits from t-1 to t, BB-Rating from baseline t-2 to outcome t, and retain separate pre-trend/placebo windows. Exclude arrival-only and mixed join/exit transitions from the isolated-exit estimand; keep all existing support, overlap, balance, placebo, temporal and sensitivity promotion thresholds unchanged.
- Preserve per-propensity estimator diagnostics and raw-support exclusions across team-switch, pooled new-teammate, same-team context-decline and teammate-exit validation. Expose the corresponding cohort counts and diagnostic reason summaries in Model Releases so unevaluable support can be distinguished from measured sensitivity failure.

### Changed
- Redesign the Causal Attribution validation cohorts after a failed candidate run showed unreachable support gates (team-switch panels of at most ~135 rows per context, ~6% "no new teammate" controls, empty exit cohorts). Candidate validation now (1) keeps every eligible transition per player in the team-switch, same-team context and exit panels (one row per player and transition season) instead of only the latest, (2) requires only two stable pre-outcome seasons (t-2, t-1) with t-3 optional for the pre-trend covariate, (3) compares material roster churn with low churn: new-teammate treatment is >=2 arrivals vs <=1 and exit treatment is >=2 departures vs <=1 with at most 1 concurrent arrival, and (4) validates HOME, AWAY and TOT as descriptive overlaps of RS instead of independent cohorts. Chat-time serving and persisted cohort refreshes use the same expanded panels, so serving matches what was validated; the estimator keeps one row per player and transition season and takes the larger of the team-clustered and player-clustered standard errors, and the focal player's counterfactual always uses their latest eligible transition. All support, overlap, balance, placebo, temporal and sensitivity gates are unchanged. The thresholds are versioned in the protocol spec; specs without them keep the previous definitions.
- Export builder diagnostics for every validation cohort (raw treated/control, unique players, team clusters) and aggregate teammate-exit builder counts and early-exit stages in Model Releases.
- Complete the five-component Causal Attribution runtime contract in protocol 1.4.0: add a distinct same-team context-decline ATT, pooled teammate-exit ATT restricted to clean exit-only transitions, the full Player Intelligence component report and a joint transition-package interpretation that reuses the team-switch ATT without double-counting.
- Add one sequenced Model Releases workflow for onboarding new leagues/seasons: optionally rebuild canonical SQL contracts, refresh each selected season, reload canonical data, refresh both causal cohorts, and train BB-Rating calibration, BB Prediction Model, Future Performance and Causal Attribution candidates; the workflow records per-step status, supports cooperative cancellation and never promotes releases automatically.
- Consolidate causal cohort refresh and teammate-support diagnostics inside the Causal Attribution Model panel, removing the duplicate standalone “Refresh pannelli causali” section while preserving the existing operations and API handlers.
- Replace named-teammate-only temporal validation with a pooled new-teammate exposure estimand at unique focal-player/transition level. Multiple arrivals no longer multiply the same player's outcome; the primary treatment is at least one new teammate while the focal player stays with the team, and named-teammate estimates remain secondary.
- Apply minimum row and arm-support gates after focal-player deduplication, and version the new exposure unit in Causal Attribution Model 1.3.0. Preserve validation compatibility with already-promoted v1.2.0 named-teammate artifacts.

### Added
- Add independent expanding walk-forward validation and hard promotion gates for same-team context decline and teammate exits, alongside team-switch and pooled new-arrival ATT. Keep individual trajectory descriptive, lineup complementarity observational, and roster-quality upgrade/deterioration secondary until their own temporal release gates exist. Preserve v1.1/v1.2/v1.3 artifact compatibility.
- Introduce a first-class, versioned Causal Attribution Model release with a temporal candidate-validation workflow in Model Releases. It versions the doubly robust ATT specification and strict causal gates, evaluates completed historical cohorts separately by league/competition, runs propensity-C sensitivity checks, and blocks promotion when required evidence is insufficient. The artifact is isolated from BB-Rating, Future Performance and BB Prediction Model; promotion remains an explicit operator action.
- Automatically discover canonical new teammates for the focal player's exact requested transition and expose separate teammate-cohort ATTs; do not backfill another season or sum overlapping estimates.
- Version the roster-complementarity estimator in Causal Attribution Model 1.1.0. Build game-level lineup outcomes from play-by-play, estimate the focal–teammate interaction above additive player/context effects, and report game-cluster bootstrap uncertainty only when strict support gates pass; otherwise keep the result exploratory or unavailable.

### Fixed
- Fix the Model Releases full-onboarding button binding: define the onboarding status label in its render scope, bind the Start handler before initial API requests and status rendering, declare the control as `type="button"`, and bump the admin JavaScript cache to v2.7.5 so a render-time or initial-API error cannot leave the start action inert.
- Bump the admin CSS cache to v2.7.5 so recent Model Releases/onboarding stylesheet fixes are not masked by the stale v2.7.0 URL; clear and page-guard the full-onboarding polling timer when navigating away from Model Releases.
- Restore teammate-exposure focal-team stability from the persisted canonical JSONB flag before interpreting season-local team IDs; unequal local IDs alone are no longer treated as proof of a transfer. Add regression coverage for remapped local IDs and unknown stability.
- Expose the focal player's modelled counterfactual for each named new-teammate exposure, alongside the cohort ATT; keep estimates separate and explicitly non-additive.
- Fix the league/season onboarding SQL-contract checkbox sizing so it stays a native 16×16 control instead of expanding to the full input width.
- Correct causal temporal validation to use the expanding history visible at each cutoff instead of restricting team-switch estimates to one thin transition-season slice; keep league/competition cohorts separate.
- Retain eligible rows with missing pre-treatment minutes, usage or age using explicit missingness indicators, and distinguish a non-evaluable propensity-sensitivity check from measured sensitivity failure.
- Preserve historical BB-Rating exclusion reasons in team-attribution responses. Expose per-season source, team-context and canonical-rating coverage, and return structured insufficient-evidence diagnostics when no historical season is evaluable instead of a generic missing-data answer.
- Build team-switch and same-team context panels using canonical team identities when available, with local numeric IDs only as a fallback. This prevents source-local ID drift from fabricating transfers or dropping historical team-context scores.
- Evaluate an explicitly requested in-progress current season in a separate provisional team-switch cohort, restricted to same-season outcomes and players with at least three games. Keep persisted refreshes completed-season-only, retain every overlap/balance/placebo/cluster gate, and report when the focal player lacks a usable current transition rather than substituting an older transition.
- Align descriptive player/team history joins and observed team-switch detection with canonical team identity.
- Preserve the canonical `team_global_id` on each `PlayerCompetitionStats` row and require it in the PostgreSQL loader contract. Teammate-exposure causal refresh now resolves pre-treatment team strength by that explicit identity even when local numeric team IDs differ between player and team-stat sources.
### Fixed
- Corrected the missing blank line in the causal panel persistence helper; no runtime behavior changes.
### Changed
- Changed the teammate ATT common-support gate from a combined all-row retention percentage to retention of at least 80% of treated observations. The overall overlap remains in diagnostics; the 0.05–0.95 propensity bounds, minimum 20 treated/control rows and weighted covariate-balance gate remain, with a new minimum effective sample size of 20 for weighted controls.
### Added
- Added player-specific team attribution through two separated estimands: team-switch exposure for movers, and material deterioration in same-team relative context for stayers. The latter is measured before the outcome as a context-index drop >=0.10 from t-2 to t-1; controls have a drop <=0.05, with a gray zone left unclassified. Its baseline is BB-Rating at t-2, outcome at t, and placebo pretrend at t-3 to t-2. Each path returns the observed BB-Rating change, counterfactual change without the exposure, excess change and approximate individual prediction interval. Team contribution is described as supported only when the player-specific interval and cohort ATT are both negative; individual effects are not presented as proven causality.
- Added a pre-treatment BB-Rating trend to the team-switch cohort panel, with source/destination team clusters. Eligible transitions require a stable t-3 to t-1 team period; the t-3 to t-2 trend adjusts the model while the distinct t-2 to t-1 trend is reserved for placebo validation. The primary ATT is now estimated on next-season BB-Rating change with the doubly robust ATT score, two-way team-clustered influence-function uncertainty across departure/destination teams, and a strict pretrend-placebo equivalence gate before a cohort estimate is exposed.
- Added temporal source-coverage diagnostics for missing pre-treatment team strength: persist the baseline year, matching team-stat seasons, identity-match row count, future-only matches and invalid source-season counts, and summarize these in Model Releases. Future team stats remain ineligible.
- Added per-covariate standardized mean differences before trimming, inside common support before weighting, and after weighting. The balance-failure report now identifies the worst post-weighting covariate and retains the full SMD maps in CSV/API; the 0.25 balance gate is unchanged.
- Added arm-specific propensity-overlap failure diagnostics to the teammate-exposure estimator and Model Releases report: gate-specific failure codes, kept treated/control counts, tail counts and p05/p50/p95 score quantiles are available in the API and CSV. Existing overlap thresholds and the observational-only status are unchanged.
- Added per-row diagnostics for missing pre-treatment team strength in teammate-exposure panels. Model Releases now distinguishes identity-match failures, absent pre-treatment team seasons, incompatible competition contexts, stale team data, and unavailable rating metrics; older persisted rows are explicitly flagged for refresh. This is diagnostic-only and does not relax causal support, overlap, or balance gates.
- Extended teammate-exposure diagnostics with row-level missingness counts and percentages for identities, treatment, outcome and every model covariate, globally and per teammate/context group. This separates low raw treatment support from complete-case attrition before any estimator threshold is changed.
- Added a Model Releases diagnostic for the persisted teammate-exposure panel, pooled by named teammate × league × competition across eligible transitions (while retaining season coverage in the CSV). It reports complete-case treated/control support, identity integrity, propensity overlap and weighted covariate balance for up to 50 raw-supported cohorts per run; passing gates remains observational and does not promote `causal_team_effect`.
- Redefined teammate treatment as a newly observed shared-team relationship between adjacent completed seasons. Continuing relationships and pairs without an observed teammate baseline team are excluded from the initiation cohort; treatment is not inferred from outcome-season co-membership alone.

### Fixed
- Fixed teammate-exposure `team_strength_pre` lookup to prefer canonical team global identity before numeric team IDs. The builder now falls back from the exact competition to `TOT`/`RS`, then to the same pre-treatment team season or at most a one-season-lagged value; it never uses future or stale multi-season team strength. Added regression tests for team-ID drift, aggregate-comp coverage and temporal leakage. Persisted teammate panels must be refreshed.
- Corrected teammate-exposure panel construction: treatment/control candidates are now restricted to players with observed statistics in each focal transition's outcome season. Previously, every player ever observed in historical data could be counted as a control even when inactive in that season, artificially inflating the control count. Existing persisted panels must be rebuilt with the bulk teammate-exposure refresh after deployment.
- Added a regression test proving that a historical-only player is excluded from later-season teammate-exposure controls.
- Hardened team-switch and teammate-exposure cohort builders against nullable pandas IDs and missing/unparseable season values. Invalid rows are excluded before integer conversion; usable transitions in the same context continue to be processed.
- Fixed `refresh_context_seasonal` PostgreSQL permission failures by granting the configured runtime roles DML only on the physical derived Simulation/Training/Scenario serving tables that the allow-listed refresh procedures rebuild. Canonical player/team facts and upstream PBP/anagraphic/analysis inputs remain read-only.
- Fixed admin navigation after login: repeated `.nav-item`, `.admin-only` and `.jump` controls now use `querySelectorAll` before `forEach`, preventing a runtime TypeError from blocking the shell and menu. Bumped the JavaScript asset version to `2.6.9` and added a regression test.
- Fixed the JavaScript syntax error that prevented the admin console scripts, including the login handler, from running; separated causal refresh button state from the existing job-state variable and bumped static asset cache versions.
- Prevented login credentials from being submitted in URL query strings: the form now uses POST, the backend safely handles a native form POST fallback with clean redirects, and admin assets are cache-busted.
- Added a BB Prediction Model-style progress bar and a cooperative stop control to
  the global causal-panel refresh. Cancellation stops at a safe context boundary;
  persistence permission failures are now counted as errors rather than missing cohorts.
- Granted the runtime roles scoped DML on `AI_Source.SimulationCausalPanel` through
  the schema-owner SQL contract, fixing persisted cohort refresh permission failures.
- Reset the main document and content scroll positions to the top on every page
  navigation. Serialized the initial overview render and PostgreSQL auto-load on
  login/session restore, then refreshes overview from the loaded state to avoid
  concurrent renders racing and leaving the dashboard blank or stale.
- Fixed scheduler HTTP 500s for restricted PostgreSQL runtime roles: the web
  process now validates access without attempting privileged runtime `ALTER TABLE`
  operations, and the serving SQL grants CRUD only on scheduler metadata tables
  and their sequences. Missing schema/permissions now return an actionable HTTP 503.
- Removed the obsolete PR #76 implementation-label copy from Model Releases while
  retaining a concise description of the causal-panel refresh action.
- Fixed Model Releases promotion and rollback button binding: operate on the full
  button collection, and submit the exact validated candidate ID shown in the UI.
- Populate release cutoff/season metadata from the schema used by BB-Rating and
  Future Performance artifacts.
- Prefer the lifecycle-managed BB-Rating release over a stale legacy uncertainty
  JSON when loading the runtime artifact.
- Remove orphaned release-candidate directories when the required primary artifact
  was never written; show/promote the newest valid candidate instead of a stale,
  incomplete directory. Prediction calibration failures now retain the real error
  and clean up candidates that never produced their JSON artifact.

### Documentation
- Added `docs/SCHEDULER.md` and synchronized README, RUNBOOK and Player
  Intelligence/causal roadmaps with the current scheduler, causal-panel refresh
  implementation and operational boundaries. Updated scheduler migration
  ownership and least-privilege runtime permissions guidance.
- Added a release-documentation policy and automated checks: runtime/API/data
  changes in a pull request must include documentation or changelog updates,
  and CI checks for known stale capability statements.
- Repository-wide Markdown audit: corrected the PostgreSQL installation order, replaced the obsolete `PlayerStats` references with the competition-preserving `PlayerCompetitionStats` contract, documented the current API route families and health/restart behavior, refreshed the first-prediction tutorial and architecture overview, and added the referenced WordPress/Chat V3 integration guide.

### Added
- Persistent scheduler controls for recurring tasks: interval-in-hours or daily
  local clock time (`Europe/Rome`), optional inclusive start/end dates, and
  enable/disable switches. Existing schedules migrate as interval-based jobs.
- Model Releases bulk refresh for persisted team-switch and teammate-exposure
  observational cohorts across eligible canonical league/competition contexts,
  with per-context result counts and audit events. These actions do not train or
  promote models; `causal_team_effect` remains partial pending empirical gates.
- Model Center cancellation for Prediction training, BB-Rating calibration,
  Future Performance training and Prediction 1–100 calibration. Cancellation
  is cooperative at safe checkpoints; incomplete candidates are removed and
  production artifacts remain unchanged.
- Model Center P0/P1 model lifecycle controls: isolated candidate artifacts for
  Prediction 1–100 calibration, BB-Rating and Future Performance; artifact
  validation; atomic promotion; retained previous releases and rollback; and
  runtime readiness/version diagnostics. The native Prediction Model registry
  remains a separate lifecycle.
- Control Center promotions and rollbacks now request an authenticated API
  restart and wait for `/health/ready`. Candidate training/calibration does
  not restart production. CLI workflows remain separate and require the
  documented manual restart when they change serving artifacts.
- BB-Rating 1.9 introduces a competition-tier context registry for cross-competition analysis: Tier 1 European elite (EL/EC), Tier 2 national first divisions (including BEL1), and Tier 3 national second division (ITA2). Tier is metadata for competitive level/transferability and does not modify the within-league BB-Rating score.
- Player Future Performance Model v1.0: independent player-centric season-ahead multivariate forecasts for per-36 production, shooting/usage rates, role metrics and minutes, with expanding walk-forward OOS validation, persistence baselines, target-level uncertainty and a separate serving artifact. Prediction Model 2.6.0 and BB-Rating 1.8 remain unchanged.
- Player Future Performance is exposed through the API at `POST /api/v2/future-performance/player`, the AI Model Control Center and the WordPress player profile proxy.
- AI_Model Control Center v2.5.0: dedicated BB-Rating operations page with
  calibration/artifact status, dataset and uncertainty diagnostics, runtime
  version checks, and a separate calibration job. BB-Rating remains outside
  the Prediction Model candidate/promotion lifecycle.
- BB-Rating calibration can now persist `calibration_version` and
  `bb_rating_version` directly in `bb_rating_uncertainty.json`.
- BB-Rating calibration 1.14: separates between-league variation from the
  within-league exposure signal using league-adjusted rank diagnostics and
  fixed-effect incremental R². Diagnostic-only; BB-Rating 1.8 and Prediction
  Model outputs are unchanged.
- BB-Rating calibration 1.13 league/exposure uncertainty decomposition:
  empirical league × exposure variation tables and rank-based incremental R²
  diagnostics testing whether league context adds information beyond exposure.
