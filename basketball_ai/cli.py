"""Production command-line operations for AI_Model."""
from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from basketball_ai.utils.competitions import normalize_competition


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BBallstat AI_Model operations")
    parser.add_argument(
        "--mode",
        choices=(
            "validate-data", "bb-rating-calibrate", "bb-rating-prediction-train", "future-performance-train",
            "scouting-calibrate", "prepare-snapshot", "refresh-serving", "api",
        ),
        required=True,
    )
    parser.add_argument("--database-profile", default=None)
    parser.add_argument("--model-dir", default="models_saved")
    parser.add_argument("--snapshot-id", default=None)
    parser.add_argument("--snapshot-dir", default=None)
    parser.add_argument("--league-key", default=None)
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--competition", default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output-dir", default="models_saved/bb_rating_calibration")
    parser.add_argument("--bb-rating-prediction-output-dir", default="models_saved")
    parser.add_argument("--bb-rating-prediction-min-oof-samples", type=int, default=500)
    parser.add_argument("--bb-rating-prediction-include-latest-target-season", action="store_true", help="Include the latest observed target season only when it is confirmed complete.")
    parser.add_argument("--future-performance-model-dir", default=None)
    parser.add_argument("--future-performance-max-target-season", type=int, default=None)
    parser.add_argument("--future-performance-include-latest-target-season", action="store_true")
    parser.add_argument("--min-peer-samples", type=int, default=25)
    parser.add_argument("--min-context-samples", type=int, default=10)
    parser.add_argument("--uncertainty-min-samples", type=int, default=50)
    parser.add_argument(
        "--include-latest-validation-season",
        action="store_true",
        help="Include the latest observed target season in OOS uncertainty validation.",
    )
    parser.add_argument("--scouting-output", default="models_saved/scouting/calibration_report.json")
    parser.add_argument(
        "--scouting-apply", default=None,
        help="Apply the calibration to the saved config: 'global' or LEAGUE:COMPETITION.",
    )
    parser.add_argument("--scouting-max-players-per-league", type=int, default=150)
    parser.add_argument("--min-season", type=int, default=None)
    parser.add_argument("--max-season", type=int, default=None)
    return parser.parse_args(argv)


def _load_data(args: argparse.Namespace) -> dict[str, Any]:
    snapshot_id = getattr(args, "snapshot_id", None)
    if snapshot_id:
        from basketball_ai.data.training_snapshots import load_training_snapshot

        return load_training_snapshot(snapshot_id, getattr(args, "snapshot_dir", None))
    if args.database_profile:
        os.environ["DATABASE_PROFILE"] = args.database_profile
    from basketball_ai.data.postgres_loader import load_all_data
    return load_all_data(purpose="training")


def mode_prepare_snapshot(args: argparse.Namespace) -> None:
    from basketball_ai.data.training_snapshots import create_training_snapshot

    data = _load_data(argparse.Namespace(database_profile=args.database_profile, snapshot_id=None))
    manifest = create_training_snapshot(
        data,
        profile=args.database_profile or os.getenv("DATABASE_PROFILE", "production"),
        root=args.snapshot_dir,
    )
    print(json.dumps(manifest, indent=2))


def mode_refresh_serving(args: argparse.Namespace) -> None:
    """Refresh every league/competition partition for one season."""
    if args.season is None:
        raise SystemExit("--season is required")
    if args.database_profile:
        os.environ["DATABASE_PROFILE"] = args.database_profile
    from sqlalchemy import text

    from basketball_ai.data.postgres_loader import get_engine

    engine = get_engine()
    try:
        with engine.begin() as connection:
            connection.execute(
                text('CALL "AI_Source"."RefreshContextSeasonal"(:season)'),
                {"season": args.season},
            )
    finally:
        engine.dispose()
    print(json.dumps({
        "refreshed": True,
        "season": args.season,
        "scope": "all_leagues_and_competitions",
    }))


def mode_bb_rating_calibrate(args: argparse.Namespace) -> None:
    from basketball_ai.bb_rating.calibration import (
        BBRatingCalibrationConfig,
        build_calibration_report,
        write_calibration_report,
    )
    if args.database_profile:
        os.environ["DATABASE_PROFILE"] = args.database_profile

    if args.snapshot_id:
        from basketball_ai.data.training_snapshots import load_training_snapshot
        data = load_training_snapshot(args.snapshot_id, args.snapshot_dir)
    else:
        # BB-Rating calibration describes observed performance, so use the
        # canonical analysis contract rather than the training-serving view.
        from basketball_ai.data.postgres_loader import load_all_data
        data = load_all_data(purpose="analysis")

    stats = data["player_stats"].copy()
    if args.league_key:
        league_value = str(args.league_key).strip().upper()
        if "league_key" in stats.columns:
            stats = stats.loc[stats["league_key"].astype(str).str.upper() == league_value]
    if args.season is not None:
        stats = stats.loc[pd.to_numeric(stats["season"], errors="coerce") == int(args.season)]
    if args.min_season is not None:
        stats = stats.loc[pd.to_numeric(stats["season"], errors="coerce") >= int(args.min_season)]
    if args.max_season is not None:
        stats = stats.loc[pd.to_numeric(stats["season"], errors="coerce") <= int(args.max_season)]
    if args.competition:
        competition_value = str(args.competition).strip().upper()
        stats = stats.loc[stats["competition"].astype(str).str.upper() == competition_value]
    if stats.empty:
        raise RuntimeError("No player_stats rows remain after BB-Rating calibration filters")
    data = {**data, "player_stats": stats.reset_index(drop=True)}

    report = build_calibration_report(
        data,
        config=BBRatingCalibrationConfig(
            min_peer_samples=args.min_peer_samples,
            min_context_samples=args.min_context_samples,
            uncertainty_min_samples=args.uncertainty_min_samples,
            exclude_latest_target_season=not args.include_latest_validation_season,
        ),
    )
    paths = write_calibration_report(report, args.output_dir)
    payload = {
        "calibration_version": report["calibration_version"],
        "bb_rating_version": report["bb_rating_version"],
        "dataset": report["dataset"],
        "contexts": report["contexts"],
        "score_distribution": report["score_distribution"],
        "uncertainty_validation": report["uncertainty_validation"],
        "uncertainty_calibration": {
            "status": report["uncertainty_calibration"]["status"],
            "training_target_seasons": report["uncertainty_calibration"]["training_target_seasons"],
            "excluded_target_seasons": report["uncertainty_calibration"]["excluded_target_seasons"],
            "training_rows": report["uncertainty_calibration"]["training_rows"],
            "support": report["uncertainty_calibration"]["support"],
        },
        "validation_signals": report["validation_signals"],
        "warnings": report["warnings"],
        "output": paths,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def mode_scouting_calibrate(args: argparse.Namespace) -> None:
    """Learn scouting ranking weights and tier cut-offs from a next-season backtest."""
    from basketball_ai.bb_rating.engine import BBRatingEngine
    from basketball_ai.scenarios.chat_scenario_engine import ChatScenarioEngine
    from basketball_ai.scenarios.scouting_calibration import calibrate_scouting
    from basketball_ai.scenarios.scouting_config import ScoutingConfigStore, apply_suggestion

    if args.min_season is None or args.max_season is None:
        raise SystemExit("--min-season and --max-season (source seasons; each is judged on the next one) are required")
    data = _load_data(args)
    rating = BBRatingEngine(data["player_stats"], data.get("players"), data.get("leagues"))
    engine = ChatScenarioEngine(None, data, bb_rating_engine=rating)
    leagues = None
    if args.league_key:
        wanted = str(args.league_key).strip().upper()
        leagues = [lid for lid in {int(i) for i in data["leagues"]["id"]} if engine._league_key(lid) == wanted]
    report = calibrate_scouting(
        engine,
        competition=normalize_competition(args.competition or "RS"),
        seasons=list(range(int(args.min_season), int(args.max_season) + 1)),
        leagues=leagues,
        max_players_per_league=int(args.scouting_max_players_per_league),
    )
    target = Path(args.scouting_output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    applied = None
    if args.scouting_apply:
        config = apply_suggestion(
            ScoutingConfigStore(args.model_dir), report.get("suggested") or {}, args.scouting_apply,
            actor="cli", note=f"Calibrazione automatica ({report['competition']}, {report['samples']} campioni)",
        )
        applied = {"scope": args.scouting_apply, "config_version": config.version}
    print(json.dumps({"written": str(target), "applied": applied, **{k: report[k] for k in (
        "status", "samples", "rank_weights", "tier_cuts", "suggested", "component_spearman", "tier_precision")
        if k in report}}, indent=2, default=float))


def mode_future_performance_train(args: argparse.Namespace) -> None:
    from basketball_ai.future_performance import PlayerFuturePerformanceModel

    data = _load_data(args)
    stats = data.get("player_stats")
    if stats is None or stats.empty:
        raise RuntimeError(
            "No player_stats rows are available for Future Performance training"
        )

    years = sorted(
        {
            int(str(value).split("-")[0])
            for value in stats["season"].dropna()
        }
    )
    if not years:
        raise RuntimeError(
            "No season values are available for Future Performance training"
        )

    max_target = args.future_performance_max_target_season
    if max_target is not None:
        target_seasons = {year for year in years if year <= int(max_target)}
    elif args.future_performance_include_latest_target_season:
        target_seasons = set(years)
    else:
        # The latest observed season may still be in progress. Do not use it as
        # a target by default; it can remain the source season for live serving.
        target_seasons = {year for year in years if year < max(years)}

    if len(target_seasons) < 3:
        raise RuntimeError(
            "At least three target seasons are required; use "
            "--future-performance-max-target-season or "
            "--future-performance-include-latest-target-season."
        )

    output_dir = Path(
        args.future_performance_model_dir
        or (Path(args.model_dir) / "future_performance")
    )
    model = PlayerFuturePerformanceModel()
    metadata = model.fit(
        data,
        target_seasons=sorted(target_seasons),
        backtest=True,
    )
    manifest = model.save(output_dir)

    print(
        json.dumps(
            {
                "future_performance_version": metadata.get(
                    "future_performance_version"
                ),
                "feature_version": metadata.get("feature_version"),
                "output_dir": str(output_dir),
                "training_target_seasons": metadata.get(
                    "training_target_seasons"
                ),
                "n_pairs": metadata.get("n_pairs"),
                "n_players": metadata.get("n_players"),
                "targets": metadata.get("targets"),
                "backtest": metadata.get("backtest"),
                "artifact": manifest,
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )


def mode_validate_data(args: argparse.Namespace) -> None:
    data = _load_data(args)
    stats = data["player_stats"].copy()
    players = data["players"]
    teams = data["teams"]
    team_history = data["team_season_stats"].copy()

    issues: list[str] = []
    warnings: list[str] = []
    for name, frame, required in (
        ("players", players, ("id", "global_id", "name", "position")),
        ("teams", teams, ("id", "global_id", "name", "league_id")),
        ("player_stats", stats, ("player_id", "league_id", "season", "competition", "games_played", "rating")),
        ("team_season_stats", team_history, ("team_id", "league_id", "season", "competition", "pace", "offensive_rating", "defensive_rating")),
    ):
        missing = [column for column in required if column not in frame.columns]
        if missing:
            issues.append(f"{name}: missing {missing}")

    bad = pd.to_numeric(stats["rating"], errors="coerce").dropna()
    if ((bad < 0) | (bad > 10)).any():
        issues.append("player_stats.rating contains values outside [0, 10]")

    stats["competition"] = stats["competition"].map(normalize_competition)
    team_history["competition"] = team_history["competition"].map(normalize_competition)
    if stats.duplicated(["player_id", "league_id", "season", "competition"], keep=False).any():
        issues.append("player_stats has duplicate player+league+season+competition rows")
    if team_history.duplicated(["team_id", "league_id", "season", "competition"], keep=False).any():
        issues.append("team history has duplicate team+league+season+competition rows")

    seasons = sorted(int(value) for value in pd.to_numeric(stats["season"], errors="coerce").dropna().unique())
    if len(seasons) < 5:
        issues.append(f"only {len(seasons)} season(s) available; at least 5 are required")

    consecutive_pairs = 0
    pairs_by_competition: dict[str, int] = {}
    contexts_with_gaps = 0
    for (_, _, competition), group in stats.groupby(["player_id", "league_id", "competition"]):
        years = sorted(int(value) for value in pd.to_numeric(group["season"], errors="coerce").dropna().unique())
        pairs = sum(1 for year in years if year + 1 in years)
        consecutive_pairs += pairs
        pairs_by_competition[str(competition)] = pairs_by_competition.get(str(competition), 0) + pairs
        if len(years) > 1 and pairs < len(years) - 1:
            contexts_with_gaps += 1
    if consecutive_pairs == 0:
        issues.append("no consecutive t -> t+1 player/league/competition pairs are available")

    rating_by_league: dict[str, dict[str, float]] = {}
    for league_id, group in stats.groupby("league_id"):
        values = pd.to_numeric(group["rating"], errors="coerce").dropna()
        if not values.empty:
            rating_by_league[str(league_id)] = {
                "n": int(len(values)), "mean": float(values.mean()), "std": float(values.std(ddof=0))
            }
    means = [entry["mean"] for entry in rating_by_league.values() if entry["n"] >= 20]
    if len(means) >= 2 and max(means) - min(means) > 1.0:
        warnings.append("league rating means differ by more than 1.0; verify target comparability")

    rating_by_competition: dict[str, dict[str, float]] = {}
    for competition, group in stats.groupby("competition"):
        values = pd.to_numeric(group["rating"], errors="coerce").dropna()
        games = pd.to_numeric(group["games_played"], errors="coerce").fillna(0)
        rating_by_competition[str(competition)] = {
            "n": int(len(values)),
            "games": int(games.sum()),
            "mean": float(values.mean()) if not values.empty else 0.0,
            "std": float(values.std(ddof=0)) if not values.empty else 0.0,
            "consecutive_pairs": int(pairs_by_competition.get(str(competition), 0)),
        }
        if pairs_by_competition.get(str(competition), 0) == 0:
            warnings.append(
                f"competition {competition} has no consecutive training pairs and will not be served until more history exists"
            )

    report = {
        "status": "FAIL" if issues else ("PASS_WITH_WARNINGS" if warnings else "PASS"),
        "source_contract": data.get("source_contract"),
        "players": len(players),
        "teams": len(teams),
        "player_stats": len(stats),
        "team_season_stats": len(team_history),
        "seasons": seasons,
        "consecutive_pairs": consecutive_pairs,
        "consecutive_pairs_by_competition": pairs_by_competition,
        "contexts_with_non_consecutive_gaps": contexts_with_gaps,
        "rating_by_league": rating_by_league,
        "rating_by_competition": rating_by_competition,
        "issues": issues,
        "warnings": warnings,
    }
    print(json.dumps(report, indent=2))
    if issues:
        raise SystemExit(2)


def mode_bb_rating_prediction_train(args: argparse.Namespace) -> None:
    """Train a direct future BB-Rating model from official target-season labels."""
    from basketball_ai.bb_rating.future_prediction import BBRatingFuturePredictionModel

    data = _load_data(args)
    model = BBRatingFuturePredictionModel(
        min_oof_samples=args.bb_rating_prediction_min_oof_samples
    )
    metadata = model.fit(
        data,
        include_latest_target_season=args.bb_rating_prediction_include_latest_target_season,
    )
    metadata["database_profile"] = args.database_profile or os.getenv("DATABASE_PROFILE", "")
    metadata["training_snapshot_id"] = data.get("training_snapshot_manifest", {}).get("snapshot_id")
    model.metadata.update(metadata)
    if not metadata.get("promotion_gate_passed", False):
        print(json.dumps({
            "status": "validation_failed",
            "reason": "Walk-forward baseline or supported-segment regression gate failed; no artifact was saved.",
            "model": metadata,
        }, indent=2, default=str))
        raise SystemExit(2)
    candidate_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    candidate_dir = (
        Path(args.bb_rating_prediction_output_dir)
        / "candidates" / "bb-rating-prediction" / candidate_id
    )
    artifact = model.save(candidate_dir)
    print(json.dumps({
        "status": "candidate_created",
        "candidate_id": candidate_id,
        "model": artifact,
        "artifact_dir": str(candidate_dir),
        "promotion": "not_promoted",
    }, indent=2, default=str))


def mode_api(args: argparse.Namespace) -> None:
    if args.database_profile:
        os.environ["DATABASE_PROFILE"] = args.database_profile
    os.environ.setdefault("DATA_SOURCE", "postgres")
    root = Path(args.model_dir)
    production = root / "production"
    if production.is_dir():
        os.environ["MODEL_DIR"] = str(production)
    elif os.environ.get("API_ENV", "development").lower() == "development":
        os.environ["MODEL_DIR"] = str(root)
    else:
        raise RuntimeError("API requires a promoted production model release")
    import uvicorn
    uvicorn.run("basketball_ai.api.main:app", host=args.host, port=args.port, reload=False)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    {
        "validate-data": mode_validate_data,
        "bb-rating-calibrate": mode_bb_rating_calibrate,
        "bb-rating-prediction-train": mode_bb_rating_prediction_train,
        "scouting-calibrate": mode_scouting_calibrate,
        "future-performance-train": mode_future_performance_train,
        "prepare-snapshot": mode_prepare_snapshot,
        "refresh-serving": mode_refresh_serving,
        "api": mode_api,
    }[args.mode](args)


if __name__ == "__main__":
    main()
