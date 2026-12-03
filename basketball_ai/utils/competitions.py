"""Competition and league identity helpers shared by every model."""
from __future__ import annotations

import os
import re
from typing import Any, Dict

import pandas as pd

from basketball_ai.data.loader import _to_int

_COMP_ALIASES = {
    "": "RS",
    "REGULAR": "RS",
    "REGULAR SEASON": "RS",
    "REG SEASON": "RS",
    "RS": "RS",
    "PLAYOFF": "PO",
    "PLAYOFFS": "PO",
    "POSTSEASON": "PO",
    "PO": "PO",
    "TOTAL": "TOT",
    "ALL": "TOT",
    "TOT": "TOT",
    "SUPER CUP": "SUPERCUP",
    "SUPERCUP": "SUPERCUP",
    "CUP": "CUP",
}


def forecast_competitions() -> set[str]:
    """Return contexts that are statistically valid forecast identities.

    Home/Away are descriptive splits of RS in the source database.  They stay
    available to chat analysis, but must never become independent t -> t+1
    targets.  The allow-list is explicit and configurable for future cups.
    """
    configured = os.getenv("MODEL_TRAINING_COMPETITIONS", "RS,PO,TOT")
    return {
        normalize_competition(value)
        for value in configured.split(",")
        if str(value).strip()
    }


def normalize_competition(value: Any) -> str:
    text = re.sub(r"[\s_-]+", " ", str(value or "RS").strip().upper())
    canonical = _COMP_ALIASES.get(text)
    if canonical:
        return canonical
    return re.sub(r"[^A-Z0-9_]", "", text.replace(" ", "_")) or "RS"


def resolve_league_id(data: Dict[str, Any], league: str | int) -> int:
    try:
        raw = int(league)
        if raw in data.get("league_dict", {}):
            return raw
    except (TypeError, ValueError):
        pass

    wanted = str(league or "").strip().upper()
    leagues = data.get("leagues", pd.DataFrame())
    if leagues is None or leagues.empty:
        raise ValueError(f"League {league!r} is unavailable")
    for row in leagues.to_dict("records"):
        candidates = {
            str(row.get("name", "") or "").strip().upper(),
            str(row.get("league_key", "") or "").strip().upper(),
        }
        if wanted in candidates:
            return _to_int(row["id"])
    raise ValueError(f"League {league!r} is unavailable")
