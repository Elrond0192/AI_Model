"""Editable, versioned scouting configuration (global + per league/competition).

Every tunable of the scouting tool is declared once in ``PARAM_SPECS`` with its
default, bounds and an Italian label. The admin UI is generated from the same
specs, so adding a parameter here exposes it everywhere.

Storage lives under ``MODEL_DIR/scouting`` (shared by the admin and the API):
``config.json`` is the active version, ``history/v00001.json`` keeps every
version. The API re-reads the file only when it changes on disk, so a saved
configuration applies to the next request without a restart.

Resolution order for a request on league L and competition C:
defaults, then ``global``, then ``overrides["L:C"]`` (upper-case league key).
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

SCOPE_GLOBAL = "global"

#: key, group, label (it), kind, default, min, max, step, help (it)
_SPECS: list[tuple[str, str, str, str, float, float, float, float, str]] = [
    ("rank.fit", "Ranking", "Peso fit di scouting", "number", 0.4, 0.0, 1.0, 0.05,
     "Quanto pesa l'aderenza al profilo cercato nel punteggio di ordinamento."),
    ("rank.bb", "Ranking", "Peso BB-Rating osservato", "number", 0.4, 0.0, 1.0, 0.05,
     "Quanto pesa il BB-Rating osservato della stagione."),
    ("rank.pred", "Ranking", "Peso BB Prediction", "number", 0.2, 0.0, 1.0, 0.05,
     "Quanto pesa il BB-Rating previsto per la stagione successiva."),
    ("team.ranking", "Ricerca per squadra", "Peso punteggio individuale", "number", 0.5, 0.0, 1.0, 0.05,
     "Peso del ranking_score nella classifica per squadra."),
    ("team.alignment", "Ricerca per squadra", "Peso allineamento ai bisogni", "number", 0.3, 0.0, 1.0, 0.05,
     "Peso di Team Fit o dell'allineamento ai bisogni del roster."),
    ("team.opportunity", "Ricerca per squadra", "Peso opportunità di ruolo", "number", 0.2, 0.0, 1.0, 0.05,
     "Peso del ruolo atteso nella rotazione osservata."),
    ("role.starter", "Ricerca per squadra", "Opportunità: quintetto base", "number", 100.0, 0.0, 100.0, 5.0,
     "Punteggio dato a chi entrerebbe tra i primi cinque della rotazione."),
    ("role.rotation", "Ricerca per squadra", "Opportunità: rotazione", "number", 70.0, 0.0, 100.0, 5.0,
     "Punteggio dato a chi entrerebbe tra i primi otto."),
    ("role.depth", "Ricerca per squadra", "Opportunità: fondo rotazione", "number", 35.0, 0.0, 100.0, 5.0,
     "Punteggio dato a chi resterebbe fuori dalla rotazione."),
    ("tier.a", "Tier", "Soglia tier A (obiettivo)", "number", 75.0, 1.0, 100.0, 1.0,
     "Punteggio minimo per il tier A_obiettivo."),
    ("tier.b", "Tier", "Soglia tier B (opzione forte)", "number", 65.0, 1.0, 100.0, 1.0,
     "Punteggio minimo per il tier B_opzione_forte."),
    ("tier.c", "Tier", "Soglia tier C (da monitorare)", "number", 55.0, 1.0, 100.0, 1.0,
     "Punteggio minimo per il tier C_da_monitorare; sotto è D_profondita."),
    ("reliability.min_games", "Affidabilità", "Partite minime", "int", 15, 1, 60, 1,
     "Sotto questa soglia il giocatore ha il flag campione_ridotto."),
    ("reliability.min_minutes", "Affidabilità", "Minuti per partita minimi", "number", 15.0, 1.0, 40.0, 1.0,
     "Sotto questa soglia il giocatore ha il flag minutaggio_basso."),
    ("reliability.regression_delta", "Affidabilità", "Salto BB-Rating sospetto", "number", 8.0, 1.0, 40.0, 0.5,
     "Punti BB-Rating sopra la media storica oltre cui c'è rischio di regressione."),
    ("reliability.high_usage_percentile", "Affidabilità", "Usage alto (percentile)", "number", 0.8, 0.5, 0.99, 0.01,
     "Percentile di usage oltre cui si controlla l'efficienza."),
    ("reliability.low_efficiency_percentile", "Affidabilità", "Efficienza bassa (percentile)", "number", 0.5, 0.1, 0.9, 0.01,
     "Percentile di true shooting sotto cui l'usage alto è segnalato."),
    ("age.prospect_max", "Fasce d'età", "Prospect fino a (anni)", "int", 21, 17, 30, 1, "Ultima età considerata prospect."),
    ("age.development_max", "Fasce d'età", "In sviluppo fino a (anni)", "int", 24, 18, 32, 1, "Ultima età in sviluppo."),
    ("age.prime_max", "Fasce d'età", "Prime fino a (anni)", "int", 29, 20, 38, 1, "Ultima età nel pieno della carriera."),
    ("age.veteran_max", "Fasce d'età", "Veterano fino a (anni)", "int", 33, 22, 45, 1, "Ultima età da veterano; oltre è fine carriera."),
    ("comparables.count", "Report", "Giocatori comparabili", "int", 3, 0, 8, 1, "Quanti giocatori simili elencare (0 = nessuno)."),
    ("percentiles.min_games", "Report", "Partite minime per i percentili", "int", 5, 1, 40, 1,
     "Solo chi ha almeno queste partite entra nel pool su cui si misurano i percentili."),
    ("translation.shrink_samples", "Traduzione tra leghe", "Campioni per fidarsi dello storico", "number", 8.0, 1.0, 100.0, 1.0,
     "Con pochi passaggi osservati la stima torna verso il prior di livello lega."),
    ("translation.tier_step", "Traduzione tra leghe", "Scarto per fascia di lega", "number", 0.35, 0.0, 1.5, 0.05,
     "Variazione del rating interno per ogni fascia di livello tra due leghe, usata come prior."),
]

PARAM_SPECS: dict[str, dict[str, Any]] = {
    key: {"key": key, "group": group, "label": label, "kind": kind, "default": default,
          "min": low, "max": high, "step": step, "help": help_text}
    for key, group, label, kind, default, low, high, step, help_text in _SPECS
}
DEFAULT_VALUES: dict[str, float] = {key: spec["default"] for key, spec in PARAM_SPECS.items()}


def scope_key(league_key: str | None, competition: str | None) -> str:
    """Canonical override scope, e.g. ``LBA:RS``."""
    return f"{str(league_key or '').strip().upper()}:{str(competition or '').strip().upper()}"


def _coerce(key: str, value: Any) -> float:
    spec = PARAM_SPECS[key]
    if isinstance(value, bool):
        raise ValueError(f"{key}: valore non valido")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key}: valore non numerico") from exc
    if not np.isfinite(number):
        raise ValueError(f"{key}: valore non finito")
    if number < spec["min"] or number > spec["max"]:
        raise ValueError(f"{key}: deve essere tra {spec['min']} e {spec['max']}")
    if spec["kind"] == "int":
        if number != int(number):
            raise ValueError(f"{key}: deve essere un intero")
        return int(number)
    return number


def validate_partial(values: Any) -> dict[str, float]:
    """Validate a partial ``{key: value}`` mapping against the specs."""
    if not isinstance(values, dict):
        raise ValueError("i parametri devono essere un oggetto chiave/valore")
    out: dict[str, float] = {}
    for key, value in values.items():
        if key not in PARAM_SPECS:
            raise ValueError(f"parametro sconosciuto: {key}")
        out[key] = _coerce(key, value)
    return out


def validate_resolved(values: dict[str, float], label: str = "configurazione") -> None:
    """Cross-field constraints that only make sense on a complete set of values."""
    if not values["tier.a"] > values["tier.b"] > values["tier.c"]:
        raise ValueError(f"{label}: le soglie dei tier devono essere A > B > C")
    ages = [values["age.prospect_max"], values["age.development_max"], values["age.prime_max"], values["age.veteran_max"]]
    if not all(a < b for a, b in zip(ages, ages[1:])):
        raise ValueError(f"{label}: le fasce d'età devono essere crescenti")
    for group in ("rank", "team"):
        keys = [k for k in values if k.startswith(group + ".")]
        if sum(values[k] for k in keys) <= 0:
            raise ValueError(f"{label}: almeno un peso del gruppo '{group}' deve essere maggiore di zero")
    if not values["role.starter"] >= values["role.rotation"] >= values["role.depth"]:
        raise ValueError(f"{label}: l'opportunità deve scendere da quintetto base a rotazione a fondo rotazione")


class ScoutingConfigConflict(ValueError):
    """The stored configuration changed since the editor loaded it."""


class ScoutingParams:
    """Resolved parameters for one league/competition, with typed accessors."""

    def __init__(self, values: dict[str, float], source: str = "default", version: int = 0) -> None:
        self.values = dict(values)
        self.source = source
        self.version = version

    def __getitem__(self, key: str) -> float:
        return self.values[key]

    @staticmethod
    def _normalised(values: dict[str, float]) -> dict[str, float]:
        total = sum(values.values())
        return {k: v / total for k, v in values.items()}

    @property
    def rank_weights(self) -> dict[str, float]:
        return self._normalised({k: self.values[f"rank.{k}"] for k in ("fit", "bb", "pred")})

    @property
    def team_weights(self) -> dict[str, float]:
        return self._normalised({k: self.values[f"team.{k}"] for k in ("ranking", "alignment", "opportunity")})

    @property
    def role_opportunity(self) -> dict[str, float]:
        return {
            "starter_level": float(self.values["role.starter"]),
            "rotazione": float(self.values["role.rotation"]),
            "profondita": float(self.values["role.depth"]),
        }

    @property
    def tier_cuts(self) -> tuple[float, float, float]:
        return (float(self.values["tier.a"]), float(self.values["tier.b"]), float(self.values["tier.c"]))

    @property
    def age_cuts(self) -> tuple[int, int, int, int]:
        return tuple(int(self.values[f"age.{k}_max"]) for k in ("prospect", "development", "prime", "veteran"))  # type: ignore[return-value]

    def public(self) -> dict[str, Any]:
        return {"version": self.version, "source": self.source}


@dataclass
class ScoutingConfig:
    version: int = 0
    global_values: dict[str, float] = field(default_factory=dict)
    overrides: dict[str, dict[str, float]] = field(default_factory=dict)
    updated_at: str | None = None
    updated_by: str | None = None
    note: str | None = None
    status: str = "default"

    def resolve(self, league_key: str | None = None, competition: str | None = None) -> ScoutingParams:
        values = {**DEFAULT_VALUES, **self.global_values}
        source = "global" if self.global_values else "default"
        override = self.overrides.get(scope_key(league_key, competition))
        if override:
            values.update(override)
            source = "override"
        return ScoutingParams(values, source=source, version=self.version)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version, "global": self.global_values, "overrides": self.overrides,
            "updated_at": self.updated_at, "updated_by": self.updated_by, "note": self.note,
        }

    @classmethod
    def build(
        cls, global_values: Any, overrides: Any, *, version: int = 0, updated_by: str | None = None,
        note: str | None = None,
    ) -> "ScoutingConfig":
        """Validate and assemble a configuration; raises ``ValueError`` on any problem."""
        glob = validate_partial(global_values or {})
        validate_resolved({**DEFAULT_VALUES, **glob}, "globale")
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, dict):
            raise ValueError("gli override devono essere un oggetto per ambito")
        clean: dict[str, dict[str, float]] = {}
        for raw_scope, values in overrides.items():
            parts = str(raw_scope).strip().upper().split(":")
            if len(parts) != 2 or not all(parts):
                raise ValueError(f"ambito non valido (usa LEGA:COMPETIZIONE): {raw_scope}")
            scope = f"{parts[0]}:{parts[1]}"
            partial = validate_partial(values)
            if not partial:
                continue
            validate_resolved({**DEFAULT_VALUES, **glob, **partial}, scope)
            clean[scope] = partial
        return cls(
            version=version, global_values=glob, overrides=clean,
            updated_at=datetime.now(timezone.utc).isoformat(), updated_by=updated_by,
            note=(note or "")[:300] or None, status="saved" if version else "default",
        )


class ScoutingConfigStore:
    """File-backed store with history, shared between admin (writer) and API (reader)."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.dir = Path(root) / "scouting"
        self.path = self.dir / "config.json"
        self.history_dir = self.dir / "history"
        self._lock = threading.Lock()
        self._cache: tuple[tuple[int, int], ScoutingConfig] | None = None

    def load(self) -> ScoutingConfig:
        try:
            stat = self.path.stat()
        except OSError:
            return ScoutingConfig()
        signature = (stat.st_mtime_ns, stat.st_size)
        cached = self._cache
        if cached and cached[0] == signature:
            return cached[1]
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            config = ScoutingConfig.build(
                payload.get("global"), payload.get("overrides"), version=int(payload.get("version") or 0),
                updated_by=payload.get("updated_by"), note=payload.get("note"),
            )
            config.updated_at = payload.get("updated_at")
        except (OSError, ValueError, TypeError, AttributeError):
            # A broken file must never take scouting down: fall back to the defaults.
            config = ScoutingConfig(status="invalid_file_using_defaults")
        self._cache = (signature, config)
        return config

    def _write(self, config: ScoutingConfig) -> None:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        text = json.dumps(config.to_dict(), indent=2, ensure_ascii=False)
        (self.history_dir / f"v{config.version:05d}.json").write_text(text, encoding="utf-8")
        tmp = self.dir / "config.json.tmp"
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, self.path)
        self._cache = None

    def save(
        self, global_values: Any, overrides: Any, *, actor: str, note: str | None = None,
        base_version: int | None = None,
    ) -> ScoutingConfig:
        with self._lock:
            current = self.load()
            if base_version is not None and int(base_version) != current.version:
                raise ScoutingConfigConflict("la configurazione è stata modificata da un altro utente: ricarica e riprova")
            config = ScoutingConfig.build(
                global_values, overrides, version=current.version + 1, updated_by=actor, note=note
            )
            self._write(config)
            return config

    def history(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.history_dir.exists():
            return []
        rows = []
        for path in sorted(self.history_dir.glob("v*.json"), reverse=True)[:limit]:
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            rows.append({
                "version": payload.get("version"), "updated_at": payload.get("updated_at"),
                "updated_by": payload.get("updated_by"), "note": payload.get("note"),
                "scopes": sorted(payload.get("overrides") or {}),
            })
        return rows

    def rollback(self, version: int, *, actor: str) -> ScoutingConfig:
        path = self.history_dir / f"v{int(version):05d}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"versione {version} non trovata") from exc
        return self.save(
            payload.get("global"), payload.get("overrides"), actor=actor, note=f"Ripristino della versione {int(version)}"
        )


def apply_suggestion(
    store: ScoutingConfigStore, suggested: dict[str, float], scope: str, *, actor: str, note: str,
    base_version: int | None = None,
) -> ScoutingConfig:
    """Merge a calibration proposal into the global values or one league:competition override."""
    if not suggested:
        raise ValueError("la calibrazione non ha prodotto valori applicabili")
    current = store.load()
    glob = dict(current.global_values)
    overrides = {k: dict(v) for k, v in current.overrides.items()}
    if str(scope).strip().lower() == SCOPE_GLOBAL:
        glob.update(suggested)
    else:
        parts = str(scope).strip().upper().split(":")
        if len(parts) != 2 or not all(parts):
            raise ValueError("ambito non valido (usa 'global' oppure LEGA:COMPETIZIONE)")
        overrides.setdefault(f"{parts[0]}:{parts[1]}", {}).update(suggested)
    return store.save(glob, overrides, actor=actor, note=note, base_version=base_version)


def specs_for_ui() -> list[dict[str, Any]]:
    return [dict(spec) for spec in PARAM_SPECS.values()]
