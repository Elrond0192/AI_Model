# Player Scouting

`player_scouting` ranks players the way a professional scout reads the data we hold.
It uses only observed statistics, listed age/height/weight, roles, the BB-Rating
history and the BB Prediction Model. **Salaries, contracts, injuries and
availability are not in the data and are never estimated.**

## Search scopes

| Request | Behaviour |
|---|---|
| a league | candidates of that league; percentiles are measured against every qualified player of the league/season/competition |
| no league, or `parameters.all_leagues` / `parameters.leagues` | every league with a pool is searched independently (league-relative percentiles) and the shortlists are merged |
| a team (same league) | roster-aware Team Fit: complementarity with the observed rotation, archetype gaps and position depth |
| a team + `all_leagues` / `leagues` | the team's league is scored with the roster-aware Team Fit; other leagues are searched and **translated** into the team's league |

Cross-league translation uses same-player historical transitions between the two
leagues **in both directions** (a move the other way counts with the sign flipped),
with the median delta shrunk toward a league-quality prior when samples are few.
The response reports `translation.direction`, `samples`, `samples_both_directions`,
`method` and `confidence` (alta ≥30 samples, media ≥10, bassa otherwise). The spread
of the observed deltas gives `projected_role_range` (pessimistico / atteso /
ottimistico), so a candidate on the edge of the rotation is shown as such.

For candidates of other leagues the archetype gaps of the target roster are scored
against the **target league's** distributions (`need_alignment.status =
ricalcolato_sulla_lega_della_squadra`), not the league of origin.

## Ranking

`ranking_score` = 40% scouting fit, 40% observed BB-Rating, 20% BB Prediction
next-season BB-Rating (weights renormalised when a component is missing).
With a team, `scouting_report.for_team.team_ranking_score` = 50% `ranking_score`,
30% team alignment (Team Fit, or the indicative archetype-need alignment for other
leagues) and 20% role opportunity (starter-level 100, rotation 70, depth 35).

## `scouting_report` (per candidate)

- `skill_grades_20_80`: scoring, shooting, playmaking, rebounding, defense, impact, as league-relative percentiles on the 20–80 scale.
- `age_stage` (prospect ≤21, in_sviluppo 22–24, prime 25–29, veterano 30–33, fine_carriera 34+) and `development_upside` for players ≤24.
- `physical`: height/weight and size relative to the listed position.
- `trajectory`: BB-Rating of the last seasons, slope per season and label.
- `floor_ceiling`: min/max of the last three observed seasons and the predicted BB-Rating.
- `comparables`: up to three most similar players of the candidate's own league and season (percentile profile over the skill metrics, same position first), with similarity 0-100.
- `reliability_flags`: small sample, low minutes, single season, possible regression to the mean, inefficient high usage, missing age.
- `tier`: A_obiettivo, B_opzione_forte, C_da_monitorare, D_profondita (one step down if a major reliability flag applies).
- `for_team` (when a team is given): `translation`, `projected_role` in the observed rotation, `need_alignment`, `team_ranking_score`.
- `summary`: short Italian reading of strengths, weaknesses, stage, role and warnings.

## Configuration (admin page "Configurazione scouting", administrators only)

Every tunable lives in `basketball_ai/scenarios/scouting_config.py` (`PARAM_SPECS`: default,
bounds, Italian label) and is editable from the admin UI: ranking blend, team-ranking
weights and role opportunity, tier cut-offs, reliability thresholds, age stages, number of
comparables, minimum games for percentiles, cross-league translation settings.

- **Scopes.** Values are global, with optional overrides for one `LEAGUE:COMPETITION`
  (e.g. `LBA:RS`). Resolution: defaults → global → override of the league/competition.
- **Versioned.** Each save writes `MODEL_DIR/scouting/config.json` and a copy in
  `MODEL_DIR/scouting/history/vNNNNN.json`; the admin lists the versions and can restore
  one (as a new version). Saves are validated (bounds, tier A>B>C, ascending ages, at least
  one positive weight) and rejected if another administrator saved in the meantime.
- **Live.** The API re-reads the file only when it changes, so a saved configuration applies
  from the next request without restarting. A broken file never stops scouting: defaults are
  used. Every scouting response reports `support.scouting_config` (`version`, `source` =
  `default` / `global` / `override`).
- **Preview.** The page can run a search with *unsaved* values on the dataset loaded in the admin.
- **Audit.** Saves, restores and calibrations are written to the audit log.

## Calibration

Defaults (40/40/20 blend, tier cut-offs 75/65/55) are heuristics. The page "Calibra da storico"
(or `python -m basketball_ai --mode scouting-calibrate --competition RS --min-season 2019
--max-season 2024 [--league-key LBA] [--scouting-apply global|LBA:RS]`) learns better values:

Each source season S is scored and judged on the observed BB-Rating of S+1 (same league and
competition). Non-negative least squares learns the fit and observed BB-Rating weights, shrunk
toward the defaults by `n / (n + 500)`; below 200 samples nothing is proposed. The BB Prediction
weight is kept at 20% because historical out-of-sample predictions are not stored. Tier cut-offs
become the 90th/70th/40th percentile of the blended score (needs 300+ samples). The report lists
Spearman correlations and, per tier, the share of players who finish in the top 35% of next-season
BB-Rating. The result is a **proposal**: it changes the configuration only when you apply it,
to the global values or to a league/competition.

## Limits

Scores are transparent rankings, not calibrated probabilities, until a calibration
has been run and applied on the real data. Cross-league translation is
empirical but not a league-strength model: pairs with few movers fall back to a
league-quality prior and are marked `confidence: bassa`. The projected role compares
the translated rating with the team's observed rotation of the same season; it says
nothing about coaching decisions. Comparable players are statistical neighbours in
the same league, not a claim of equal style or level across leagues.
