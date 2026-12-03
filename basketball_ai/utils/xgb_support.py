"""Source-value canonicalisation and XGBoost device selection."""
from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_RATE_FRACTION_COLUMNS = frozenset({
    "ts_pct", "usg_pct", "tov_pct", "ast_pct", "stl_pct", "blk_pct",
    "orb_pct", "drb_pct", "three_par", "true_usg_pct",
})
_PER40_SANITY_MAX = 60.0


def _canonical_source_value(column: str, value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(number):
        return float("nan")
    if column in _RATE_FRACTION_COLUMNS and abs(number) > 1.0:
        number /= 100.0
    if column == "pts_per_40":
        # A per-40 rate above 60 is a small-minute ratio outlier, not useful
        # signal for a season-ahead model. Treat it as bounded domain noise.
        number = float(np.clip(number, 0.0, _PER40_SANITY_MAX))
    return number


def _xgb_device() -> str:
    """Return 'cuda' when an NVIDIA GPU with CUDA is available, else 'cpu'.

    ``XGB_DEVICE`` (cpu|cuda) overrides auto-detection — useful on hosts whose
    xgboost build cannot run the detected GPU (e.g. "not compiled for SM 52").
    Prediction-neutral: default behaviour is unchanged.
    """
    override = os.getenv("XGB_DEVICE", "").strip().lower()
    if override in {"cpu", "cuda", "gpu"}:
        return "cuda" if override == "gpu" else override
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return "cuda"
    except Exception:
        pass
    return "cpu"


_XGB_DEVICE = _xgb_device()
if _XGB_DEVICE == "cuda":
    logger.info("XGBoost: GPU (CUDA) accelerazione attiva.")
else:
    logger.info("XGBoost: nessuna GPU rilevata, uso CPU.")
