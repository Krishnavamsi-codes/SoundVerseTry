"""Confidence scalar (PLAN 5.5): conf = 0.4*peak + 0.4*fit + 0.2*downbeat."""
from __future__ import annotations

import numpy as np


def confidence(peak: float, resid_s: np.ndarray, db_agreement: float) -> tuple[float, dict]:
    med = float(np.median(np.abs(resid_s))) * 1000.0 if len(resid_s) else 100.0
    fit = float(np.exp(-med / 10.0))
    peak = float(np.clip(peak, 0, 1))
    db = float(np.clip(db_agreement, 0, 1))
    conf = 0.4 * peak + 0.4 * fit + 0.2 * db
    return conf, {"peak": round(peak, 4), "fit": round(fit, 4), "downbeat": round(db, 4)}
