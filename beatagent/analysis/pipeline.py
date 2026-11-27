"""Part 1 orchestrator: audio -> Grid (PLAN 5)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from beatagent import __version__
from beatagent.audio_io import AudioDoc
from beatagent.analysis import grid as G
from beatagent.analysis import meter as M
from beatagent.analysis import onsets as O
from beatagent.analysis.beats import RawBeats, track_beats
from beatagent.analysis.confidence import confidence
from beatagent.analysis.grid_model import Grid, Track

CAL_PATH = Path(__file__).with_name("calibration.json")
ACT_THR = 0.30
SUPPORT_THR = 0.40  # onset-envelope evidence (fraction of the median beat strength)
FOLD_BPM = 160.0  # tempo prior: above this the tracker is assumed to be counting a half-time feel at double speed


def load_calibration() -> dict:
    if CAL_PATH.exists():
        return json.loads(CAL_PATH.read_text())
    return {"per_clip": {}}


def beta_for(band: str, exclude: str | None = None, cal: dict | None = None) -> float:
    """Calibrated envelope bias (ms): median over calibration clips, never including `exclude`."""
    cal = cal or load_calibration()
    vals = [v[band] for k, v in cal.get("per_clip", {}).items() if k != exclude and band in v]
    return float(np.median(vals)) if vals else 0.0


def delta_star(env: O.Envelope, times: np.ndarray, max_ms: float = 25.0) -> float:
    """Shift (ms) that maximises envelope energy at `times` (used for calibration on exact refs)."""
    deltas = np.arange(-max_ms, max_ms + 1e-9, 0.5) / 1000.0
    score = np.array([env.at(times + d).sum() for d in deltas])
    score = np.convolve(score, np.ones(3) / 3, mode="same")
    return float(deltas[int(np.argmax(score))] * 1000.0)


@dataclass
class Diag:
    raw: RawBeats
    band: str = ""
    resid_s: np.ndarray = field(default_factory=lambda: np.array([]))
    stages: dict = field(default_factory=dict)
    unrefined_times: np.ndarray = field(default_factory=lambda: np.array([]))


def _trim_by_activation(act: np.ndarray, support: np.ndarray, k: int = 4):
    n = len(act)
    ok = (act >= ACT_THR) & (support >= SUPPORT_THR)
    start, end = None, None
    for i in range(0, n - k + 1):
        if ok[i:i + k].all():
            start = i
            break
    for i in range(n - 1, k - 2, -1):
        if ok[i - k + 1:i + 1].all():
            end = i
            break
    return start, end


def analyze_doc(doc: AudioDoc, raw: RawBeats | None = None, refine: bool = True, name: str | None = None,
                exclude_cal: str | None = None, beta_override: dict | None = None) -> tuple[Grid, Diag]:
    t_all = time.time()
    stages = {}
    warnings: list[str] = []
    name = name or (Path(doc.path).stem if doc.path else "track")
    raw = raw or track_beats(doc)
    stages["beat_tracker_s"] = raw.runtime_s
    env_full = O.envelope(doc, "full")
    beats = G.clean_beats(raw.beats)
    if len(beats) < 4:
        raise ValueError("Too few beats detected to build a grid (found %d)." % len(beats))
    # Half-time fold: a tracker reading a half-time groove (e.g. hip-hop with fast hats) reports 2x the felt tempo.
    # Above FOLD_BPM keep every second beat; the parity is the one whose beats carry more onset energy (kick/snare
    # land on the felt beats, hats on the offbeats).
    raw_bpm = 60.0 / float(np.median(np.diff(beats)))
    if raw_bpm > FOLD_BPM:
        def _e(ts):
            return float(np.mean([env_full.values[max(0, int((t - 0.03) * doc.sr / O.HOP)):int((t + 0.03) * doc.sr / O.HOP) + 1].max(initial=0.0)
                                  for t in ts]))
        par = 0 if _e(beats[0::2]) >= _e(beats[1::2]) else 1
        beats = beats[par::2]
        warnings_fold = (f"Tracker tempo {raw_bpm:.1f} BPM > {FOLD_BPM:.0f}: folded to {raw_bpm / 2:.1f} BPM "
                         "(half-time prior, parity chosen by onset energy).")
    else:
        warnings_fold = None
    if warnings_fold:
        warnings.append(warnings_fold)
    act = raw.activation_at(beats)
    strength = np.array([env_full.values[max(0, int((t - 0.04) * doc.sr / O.HOP)):int((t + 0.04) * doc.sr / O.HOP) + 1].max(initial=0.0)
                         for t in beats])
    support = strength / (np.median(strength) + 1e-9)
    s, e = _trim_by_activation(act, support)
    if s is None or e is None or e - s + 1 < 8:
        warnings.append("Low beat activation everywhere; using all detected beats.")
        s, e = 0, len(beats) - 1
    conf_beats = beats[s:e + 1]
    t1 = time.time()
    idx, kept = G.assign_indices(conf_beats)
    conf_beats = conf_beats[kept]
    cl = G.classify(idx, conf_beats)
    times, gi, src = G.grid_times(idx, conf_beats, cl)
    bounds = G.segment_bounds(gi, cl, idx)
    # residuals of detected beats vs the (unrefined) grid
    det_pos = np.searchsorted(gi, idx)
    resid = conf_beats - times[det_pos]
    stages["grid_s"] = time.time() - t1
    unrefined = times.copy()
    # ---- refinement
    t2 = time.time()
    refinement = {"applied": False}
    band = ""
    if refine:
        # Full band only: the low-band bias depends on the kick design (A7: +22 ms vs ~0 for the rest),
        # whereas the full-band bias is consistent across clips (see evals/calibrate.py, DECISIONS.md).
        band = "full"
        beta = (beta_override or {}).get(band, beta_for(band, exclude_cal))
        if cl.type == "variable":
            times, d_med = G.refine_free(times, env_full, beta)
            refinement = {"applied": True, "delta_ms": round(d_med, 3), "bias_ms": round(beta, 3), "band": band,
                          "mode": "per-beat"}
        else:
            times, applied = G.refine_by_segments(times, gi, bounds, env_full, beta)
            refinement = {"applied": True, "delta_ms": [round(a, 3) for a in applied], "bias_ms": round(beta, 3),
                          "band": band, "mode": "per-segment"}
    stages["refine_s"] = time.time() - t2
    # ---- tail extension (mirror of the head back-extrapolation): the tracker can drop the final beat; continue the
    # last segment's period while the next beat still has onset evidence, stopping at the first beat that has none
    n_tail = 0
    if cl.type != "variable" and len(times) > 8:
        p_last = float(np.median(np.diff(times[-8:])))
        med_strength = float(np.median(strength)) + 1e-9
        t_next = float(times[-1]) + p_last
        new_t = []
        while t_next < doc.duration_s - 0.05:
            i0, i1 = max(0, int((t_next - 0.04) * doc.sr / O.HOP)), int((t_next + 0.04) * doc.sr / O.HOP) + 1
            if env_full.values[i0:i1].max(initial=0.0) / med_strength < SUPPORT_THR:
                break
            new_t.append(t_next)
            t_next += p_last
        if new_t:
            times = np.concatenate([times, new_t])
            src = list(src) + ["interpolated"] * len(new_t)
            bounds = list(bounds)
            bounds[-1] = (bounds[-1][0], bounds[-1][1] + len(new_t))
            n_tail = len(new_t)
            warnings.append(f"{n_tail} trailing beat(s) added by extending the last segment (onset-supported).")
    # ---- meter
    db_idx = M.map_downbeats(raw.downbeats, times)
    bpb, bpb_conf = M.beats_per_bar(db_idx)
    pos_bounds = [(lo - int(gi[0]), hi - int(gi[0])) for lo, hi in bounds]
    flags, phases = M.downbeat_flags(len(times), bpb, db_idx, pos_bounds)
    if len(db_idx) < 3:
        warnings.append("Fewer than 3 downbeats detected; assuming 4 beats per bar and phase from the first downbeat.")
    tempo_guess = 60.0 / float(np.median(np.diff(times)))
    if tempo_guess > FOLD_BPM:
        warnings.append(f"Tempo {tempo_guess:.1f} BPM > {FOLD_BPM:.0f}: reported at the tracker's metrical level "
                        "(no fold applied).")
    ternary = M.is_ternary(times, env_full)
    if bpb == 2 and not ternary and tempo_guess >= 100:
        # 2/4 at >= 100 BPM with binary subdivision is implausible; fixed-in-advance prior (DECISIONS A17/A18)
        warnings.append("Tracker produced 2-beat bars at a fast tempo with binary subdivision; using 4/4 (prior).")
        bpb = 4
        flags, phases = M.downbeat_flags(len(times), bpb, db_idx, pos_bounds)
    ts = M.time_signature(bpb, times, env_full, bpb_conf, tempo_guess)
    # ---- confidence
    peak = float(np.mean(raw.activation_at(times)))
    db_agree = float(np.mean(flags[db_idx])) if len(db_idx) else 0.0
    conf, comps = confidence(peak, resid, db_agree)
    # ---- extrapolated beats (A16): back-extrapolate to t=0 along the first segment
    extrap = []
    if len(times) > 1:
        p0 = float(np.median(np.diff(times[: min(len(times), 16)])))
        k = 1
        while times[0] - k * p0 >= 0:
            extrap.append(float(times[0] - k * p0))
            k += 1
        extrap = extrap[::-1]
        if s and s > 0:
            warnings.append(f"{s} early beat(s) with low activation were not scored (grid starts at "
                            f"{times[0]:.3f} s).")
    track = Track(file=Path(doc.path).name if doc.path else name, duration_s=doc.duration_s, sample_rate=doc.sr,
                  channels=doc.channels, subtype=doc.subtype)
    total = time.time() - t_all
    analysis = {"tracker": raw.tracker, "refinement": refinement, "runtime_s": round(total, 2),
                "stages_s": {k: round(v, 2) for k, v in stages.items()}, "code_version": __version__,
                "phases": phases, "raw_beats": int(len(raw.beats)), "p95_resid_ms": round(cl.p95_ms, 2)}
    g = G.assemble_grid(times, flags, src, bpb, track, doc.sr, time_sig=ts, warnings=warnings, analysis=analysis,
                        extrapolated=extrap, confidence=conf, components=comps, tempo_type=cl.type, seg_bounds=pos_bounds)
    # tempo changes use the classification's bar numbers; keep grid_start in sync
    d = Diag(raw=raw, band=band, resid_s=resid, stages=stages, unrefined_times=unrefined)
    return g, d

