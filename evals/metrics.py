"""mir_eval based metrics (Part 1)."""
from __future__ import annotations

import numpy as np
import mir_eval


def load_ref(path):
    a = np.loadtxt(path, ndmin=2)
    beats = a[:, 0]
    downs = a[a[:, 1] == 1, 0] if a.shape[1] > 1 else None
    return beats, downs


def beat_scores(ref, est):
    ref, est = np.asarray(ref), np.asarray(est)
    out = {"F_untrimmed": float(mir_eval.beat.f_measure(ref, est))}
    cmlc, cmlt, amlc, amlt = mir_eval.beat.continuity(ref, est)
    out.update(CMLt=float(cmlt), AMLt=float(amlt), CMLc=float(cmlc), AMLc=float(amlc))
    out["Pscore"] = float(mir_eval.beat.p_score(ref, est))
    rt, et = mir_eval.beat.trim_beats(ref), mir_eval.beat.trim_beats(est)
    out["F_trimmed"] = float(mir_eval.beat.f_measure(rt, et)) if len(rt) and len(et) else 0.0
    return out


def downbeat_f(ref_db, est_db):
    if ref_db is None or len(ref_db) == 0:
        return None
    return float(mir_eval.beat.f_measure(np.asarray(ref_db), np.asarray(est_db)))


def median_tempo(beats):
    return 60.0 / float(np.median(np.diff(beats)))


def drift_stats(ref, est):
    """Signed error (est - ref) of the nearest grid beat for every reference beat."""
    est = np.asarray(est)
    err = np.array([est[np.argmin(np.abs(est - r))] - r for r in ref])
    a = np.abs(err) * 1000
    return {"max_ms": float(a.max()), "p95_ms": float(np.percentile(a, 95)), "median_ms": float(np.median(a)),
            "pct_within_10ms": float(100 * np.mean(a <= 10.0)), "err_s": err}
