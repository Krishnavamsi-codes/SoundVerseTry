"""Meter and downbeat phase (PLAN 5.4)."""
from __future__ import annotations

from collections import Counter

import numpy as np

from beatagent.analysis.grid_model import TimeSig

DB_TOL_S = 0.07


def map_downbeats(raw_db: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Grid-beat index for each raw downbeat within +/-70 ms (others dropped)."""
    out = []
    if len(times) == 0:
        return np.array([], int)
    for d in raw_db:
        j = int(np.argmin(np.abs(times - d)))
        if abs(times[j] - d) <= DB_TOL_S:
            out.append(j)
    return np.array(sorted(set(out)), int)


def beats_per_bar(db_idx: np.ndarray) -> tuple[int, float]:
    if len(db_idx) < 3:
        return 4, 0.0
    diffs = np.diff(db_idx)
    c = Counter(int(d) for d in diffs if int(d) in (2, 3, 4, 6))
    if not c:
        return 4, 0.0
    top = max(c.values())
    winners = [k for k, v in c.items() if v == top]
    bpb = 4 if 4 in winners else min(winners)
    return bpb, top / len(diffs)


def phase_for(db_idx: np.ndarray, bpb: int) -> int:
    if len(db_idx) == 0:
        return 0
    counts = [int(np.sum((db_idx - phi) % bpb == 0)) for phi in range(bpb)]
    return int(np.argmax(counts))


def downbeat_flags(n: int, bpb: int, db_idx: np.ndarray, seg_bounds: list[tuple[int, int]]) -> tuple[np.ndarray, list[int]]:
    """Per-segment phase (resets only at tempo-change boundaries). Returns (flags, phases)."""
    flags = np.zeros(n, bool)
    phases = []
    prev_phi = 0
    for lo, hi in seg_bounds:
        sel = db_idx[(db_idx >= lo) & (db_idx < hi)]
        if len(sel) >= 2:
            phi = phase_for(sel, bpb)
        elif len(phases):
            # continue counting from the previous segment's bar grid
            phi = (prev_phi) % bpb
        else:
            phi = phase_for(sel, bpb)
        phases.append(phi)
        prev_phi = phi
        for i in range(lo, hi):
            if (i - phi) % bpb == 0:
                flags[i] = True
    return flags, phases


def is_ternary(times: np.ndarray, env) -> bool:
    if env is None or len(times) < 5:
        return False
    ibi = np.diff(times)
    t0 = times[:-1]
    tern = float(np.mean((env.at(t0 + ibi / 3) + env.at(t0 + 2 * ibi / 3)) / 2))
    binr = float(np.mean(env.at(t0 + ibi / 2)))
    return tern > 1.15 * binr and tern > 0


def time_signature(bpb: int, times: np.ndarray, env, conf: float, tempo_bpm: float) -> TimeSig:
    """Subdivision test: onset energy at IBI/3 and 2*IBI/3 (ternary) vs IBI/2 (binary)."""
    ternary = is_ternary(times, env)
    note = ""
    if bpb == 4:
        s = "4/4"
    elif bpb == 3:
        s, note = ("9/8", "3 beats with ternary subdivision (beat = dotted quarter)") if ternary and tempo_bpm < 110 else ("3/4", "")
    elif bpb == 2:
        if ternary:
            s, note = "6/8", "2 beats per bar with ternary subdivision (beat = dotted quarter)"
        else:
            s = "2/4"
    elif bpb == 6:
        s, note = "6/8", "6 beats per bar (beat = eighth)"
    else:
        s = f"{bpb}/4"
    return TimeSig(string=s, beats_per_bar=bpb, meter_note=note, confidence=round(conf, 3))
