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
leagues (median delta, shrunk toward a league-quality prior when samples are few).
The response reports `translation.direction`, `samples`, `method` and `confidence`.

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
- `reliability_flags`: small sample, low minutes, single season, possible regression to the mean, inefficient high usage, missing age.
- `tier`: A_obiettivo, B_opzione_forte, C_da_monitorare, D_profondita (one step down if a major reliability flag applies).
- `for_team` (when a team is given): `translation`, `projected_role` in the observed rotation, `need_alignment`, `team_ranking_score`.
- `summary`: short Italian reading of strengths, weaknesses, stage, role and warnings.

## Limits

Heuristic, transparent scoring: not a calibrated probability. Tiers and weights
are untuned. Between leagues of different level BB-Ratings are not normalised.
The projected role compares the translated rating with the team's observed
rotation of the same season; it says nothing about coaching decisions.
