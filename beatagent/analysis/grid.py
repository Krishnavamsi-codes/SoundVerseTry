"""Grid construction (PLAN 5.3): index assignment, robust fit, change points,
piecewise segmentation, phase refinement, and Grid assembly.

`assemble_grid` is shared by the analyser and by the edit engine (which rebuilds
a grid from edited beat times and re-runs `classify`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import theilslopes

from beatagent.analysis.grid_model import (Beat, Grid, Segment, TempoChange, TimeSig,
                                           Track)

MIN_SEG = 16
CONST_P95_S = 0.025  # tracker frames are 20 ms: +-10 ms quantisation + beat-shape noise
INLIER_TOL_S = 0.035
INLIER_FRAC = 0.85
MAX_PIECEWISE_SEGMENTS = 8
MIN_PIECEWISE_MEAN_LEN = 32


# ----------------------------------------------------------------- step 1-2
def clean_beats(b: np.ndarray) -> np.ndarray:
    b = np.sort(np.asarray(b, float))
    if len(b) < 3:
        return b
    ibi = np.median(np.diff(b))
    keep = [b[0]]
    for x in b[1:]:
        if x - keep[-1] >= 0.4 * ibi:
            keep.append(x)
    return np.array(keep)


def assign_indices(b: np.ndarray, tol: float = 0.30, resync_after: int = 4):
    """Integer beat indices by a phase-locked chain. Beats that do not fit the running period
    (spurious extra beats, e.g. inside drumless breakdowns) are rejected; missed beats become
    index gaps. Returns (idx, keep_mask)."""
    b = np.asarray(b, float)
    d = np.diff(b)
    if len(b) < 3:
        return np.arange(len(b)), np.ones(len(b), bool)
    p0 = float(np.median(d))
    near = d[(d > 0.7 * p0) & (d < 1.4 * p0)]
    p0 = float(np.median(near)) if len(near) else p0
    keep = np.zeros(len(b), bool)
    keep[0] = True
    idx = [0]
    hist: list[float] = []
    last_t, last_i, skipped = b[0], 0, 0
    for k in range(1, len(b)):
        p = float(np.median(hist[-8:])) if len(hist) >= 3 else p0
        n = int(round((b[k] - last_t) / p))
        err = b[k] - (last_t + n * p) if n >= 1 else 1.0
        if n < 1 or abs(err) > tol * p:
            skipped += 1
            if skipped < resync_after:
                continue
            n = max(1, n)  # persistent phase change: re-anchor on this beat
            hist = []
        hist.append((b[k] - last_t) / n)
        last_t, last_i, skipped = b[k], last_i + n, 0
        keep[k] = True
        idx.append(last_i)
    return np.array(idx), keep


# ----------------------------------------------------------------- step 3
def robust_line(idx: np.ndarray, t: np.ndarray, tol: float = INLIER_TOL_S):
    """Theil-Sen start, then inlier least-squares refit. Returns (t0, P, resid, inliers)."""
    idx = np.asarray(idx, float)
    if len(idx) < 3:
        p = (t[-1] - t[0]) / max(idx[-1] - idx[0], 1)
        return t[0] - p * idx[0], p, np.zeros(len(t)), np.ones(len(t), bool)
    sub = slice(None, None, max(1, len(idx) // 800))
    slope, icpt, _, _ = theilslopes(t[sub], idx[sub])
    r = t - (icpt + slope * idx)
    inl = np.abs(r) < tol
    for _ in range(3):
        if inl.sum() < 3:
            break
        a = np.vstack([np.ones(inl.sum()), idx[inl]]).T
        (icpt, slope), *_ = np.linalg.lstsq(a, t[inl], rcond=None)
        r = t - (icpt + slope * idx)
        inl = np.abs(r) < tol
    return float(icpt), float(slope), r, inl


def _is_constant(r, inl) -> bool:
    """Constant if >=85% of beats are inliers of one line and their p95 residual <= 25 ms."""
    if not inl.any() or inl.mean() < INLIER_FRAC:
        return False
    return bool(np.percentile(np.abs(r[inl]), 95) <= CONST_P95_S)


# ----------------------------------------------------------------- step 4
def segment_dp(idx, t, min_len=MIN_SEG, pen_mult=3.0, var_floor=0.004 ** 2):
    """Piecewise-linear segmentation by DP with a BIC-like penalty. Returns [(a, b), ...] (b exclusive)."""
    n = len(idx)
    if n < 2 * min_len:
        return [(0, n)]
    x = np.asarray(idx, float)
    y = np.asarray(t, float) - t[0]
    pre = lambda a: np.concatenate([[0.0], np.cumsum(a)])  # noqa: E731
    sx, sy, sxx, sxy, syy = pre(x), pre(y), pre(x * x), pre(x * y), pre(y * y)
    pen = pen_mult * 3 * np.log(n)

    def cost(a_arr, b):
        m = b - a_arr
        px, py = sx[b] - sx[a_arr], sy[b] - sy[a_arr]
        pxx, pxy, pyy = sxx[b] - sxx[a_arr], sxy[b] - sxy[a_arr], syy[b] - syy[a_arr]
        den = m * pxx - px * px
        den = np.where(den <= 1e-9, 1e-9, den)
        slope = (m * pxy - px * py) / den
        rss = np.maximum(pyy - py * py / m - slope * (pxy - px * py / m), 0.0)
        return m * np.log(rss / m + var_floor)

    f = np.full(n + 1, np.inf)
    f[0] = 0.0
    prev = np.zeros(n + 1, int)
    for b in range(min_len, n + 1):
        a_arr = np.arange(0, b - min_len + 1)
        valid = np.isfinite(f[a_arr])
        if not valid.any():
            continue
        a_arr = a_arr[valid]
        tot = f[a_arr] + cost(a_arr, b) + pen
        j = int(np.argmin(tot))
        f[b], prev[b] = tot[j], a_arr[j]
    segs, b = [], n
    while b > 0:
        a = int(prev[b])
        segs.append((a, b))
        b = a
    return segs[::-1]


@dataclass
class Classification:
    type: str  # constant | piecewise | variable
    segs: list  # [(a, b)] positions in the idx/t arrays, b exclusive
    fits: list  # [(icpt, slope)] per segment (index -> time lines)
    p95_ms: float = 0.0


def _merge_transitions(idx, t, segs):
    """The tracker lags abrupt tempo changes, producing a short bad segment around the change.
    Drop such segments and place the boundary where the neighbouring fitted lines intersect."""
    segs = list(segs)
    fits = [robust_line(idx[a:b], t[a:b]) for a, b in segs]
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for k, (a, b) in enumerate(segs):
            ic, sl, rr, ii = fits[k]
            if _is_constant(rr, ii) or (b - a) > 24:
                continue
            if 0 < k < len(segs) - 1:
                (ic0, sl0), (ic1, sl1) = fits[k - 1][:2], fits[k + 1][:2]
                istar = (ic1 - ic0) / (sl0 - sl1) if abs(sl0 - sl1) > 1e-9 else idx[a]
                pb = int(np.searchsorted(idx, round(istar)))
                pb = int(np.clip(pb, segs[k - 1][0] + 1, segs[k + 1][1] - 1))
                segs[k - 1:k + 2] = [(segs[k - 1][0], pb), (pb, segs[k + 1][1])]
                fits[k - 1:k + 2] = [robust_line(idx[x:y], t[x:y]) for x, y in segs[k - 1:k + 1]]
            elif k == 0:
                segs[0:2] = [(a, segs[1][1])]
                fits[0:2] = [robust_line(idx[a:segs[0][1]], t[a:segs[0][1]])]
            else:
                segs[k - 1:k + 1] = [(segs[k - 1][0], b)]
                fits[k - 1:k + 1] = [robust_line(idx[segs[k - 1][0]:b], t[segs[k - 1][0]:b])]
            changed = True
            break
    # merge neighbours with the same tempo (< 0.3 %) when a joint line still fits
    k = 0
    while k < len(segs) - 1:
        if abs(fits[k][1] / fits[k + 1][1] - 1) < 0.003:
            a, b = segs[k][0], segs[k + 1][1]
            f = robust_line(idx[a:b], t[a:b])
            if _is_constant(f[2], f[3]):
                segs[k:k + 2] = [(a, b)]
                fits[k:k + 2] = [f]
                continue
        k += 1
    return segs, fits


def classify(idx: np.ndarray, t: np.ndarray) -> Classification:
    idx = np.asarray(idx)
    t = np.asarray(t, float)
    n = len(idx)
    icpt, slope, r, inl = robust_line(idx, t)
    p95 = float(np.percentile(np.abs(r[inl] if inl.any() else r), 95)) * 1000
    if _is_constant(r, inl):
        return Classification("constant", [(0, n)], [(icpt, slope)], p95)
    segs, fits = _merge_transitions(idx, t, segment_dp(idx, t))
    ok = all(_is_constant(f[2], f[3]) for f in fits)
    if 1 < len(segs) <= MAX_PIECEWISE_SEGMENTS and n / len(segs) >= MIN_PIECEWISE_MEAN_LEN and ok:
        return Classification("piecewise", segs, [(f[0], f[1]) for f in fits], p95)
    return Classification("variable", [(0, n)], [(icpt, slope)], p95)


# ------------------------------------------------------------ steps 5-6
def grid_times(idx, t, cl: Classification):
    """Return (times, global_indices, src) for the regular beat grid."""
    idx = np.asarray(idx)
    detected = set(int(i) for i in idx)
    if cl.type == "variable":
        gi = np.arange(idx[0], idx[-1] + 1)
        times = np.interp(gi, idx, t)
        # detected beats keep their own time; missed ones are interpolated
        src = ["detected" if int(i) in detected else "interpolated" for i in gi]
        return times, gi, src
    times, gis = [], []
    for s, ((a, b), (ic, sl)) in enumerate(zip(cl.segs, cl.fits)):
        lo = idx[a]
        hi = idx[cl.segs[s + 1][0]] if s + 1 < len(cl.segs) else idx[-1] + 1
        gi = np.arange(lo, hi)
        times.append(ic + sl * gi)
        gis.append(gi)
    times, gi = np.concatenate(times), np.concatenate(gis)
    src = ["detected" if int(i) in detected else "interpolated" for i in gi]
    return times, gi, src


# ------------------------------------------------------------ step 7
def refine_by_segments(times, gi, bounds, env, beta_ms, max_ms=25.0):
    """bounds: list of (lo_global_idx, hi_global_idx) per segment."""
    times = times.copy()
    deltas = np.arange(-max_ms, max_ms + 1e-9, 0.5) / 1000.0
    applied = []
    for lo, hi in bounds:
        m = (gi >= lo) & (gi < hi)
        if m.sum() < 3:
            applied.append(0.0)
            continue
        score = np.array([env.at(times[m] + d).sum() for d in deltas])
        # smooth the score curve slightly to avoid picking a noise spike
        score = np.convolve(score, np.ones(3) / 3, mode="same")
        d_star = deltas[int(np.argmax(score))]
        shift = d_star - beta_ms / 1000.0
        times[m] += shift
        applied.append(shift * 1000.0)
    return times, applied


def refine_free(times, env, beta_ms, search_ms=15.0, smooth=5):
    deltas = np.arange(-search_ms, search_ms + 1e-9, 0.5) / 1000.0
    d_best = np.array([deltas[int(np.argmax([env.at(t + d) for d in deltas]))] for t in times])
    k = smooth // 2
    pad = np.pad(d_best, k, mode="edge")
    d_med = np.array([np.median(pad[i:i + smooth]) for i in range(len(d_best))])
    return times + d_med - beta_ms / 1000.0, float(np.median(d_med) * 1000.0)


def segment_bounds(gi, cl: Classification, idx):
    """Global-index bounds [lo, hi) for each segment of the classification."""
    out = []
    for s, (a, b) in enumerate(cl.segs):
        lo = int(idx[a])
        hi = int(idx[cl.segs[s + 1][0]]) if s + 1 < len(cl.segs) else int(idx[-1]) + 1
        out.append((lo, hi))
    return out


# ------------------------------------------------------------ assembly
def local_tempos(times: np.ndarray) -> np.ndarray:
    n = len(times)
    if n < 2:
        return np.full(n, 120.0)
    ibi = np.diff(times)
    ibi_pad = np.concatenate([[ibi[0]], ibi, [ibi[-1]]])
    # average of the IBI before and after each beat (3-tap)
    loc = (ibi_pad[:-1] + ibi_pad[1:]) / 2.0
    return 60.0 / loc


def assemble_grid(times: np.ndarray, is_down: np.ndarray, src: list[str], bpb: int, track: Track,
                  sr: int, time_sig: TimeSig | None = None, warnings: list[str] | None = None,
                  analysis: dict | None = None, extrapolated: list[float] | None = None,
                  confidence: float = 0.0, components: dict | None = None,
                  tempo_type: str | None = None, seg_bounds: list[tuple[int, int]] | None = None) -> Grid:
    """Build a Grid from beat times and downbeat flags. Recomputes index, bar, position,
    local tempo, tempo segments/type, tempo changes and irregular bars."""
    times = np.asarray(times, float)
    n = len(times)
    is_down = np.asarray(is_down, bool)
    idx = np.arange(n)
    if tempo_type is None:
        if n >= 4:
            c = classify(idx, times)
            tempo_type, seg_bounds = c.type, [(a, b) for a, b in c.segs]
        else:
            tempo_type, seg_bounds = "variable", [(0, n)]
    # bars and positions
    bar_no = np.cumsum(is_down)
    first_db = int(np.argmax(is_down)) if is_down.any() else n
    pos = np.zeros(n, int)
    last_db = None
    for i in range(n):
        if is_down[i]:
            last_db = i
        if last_db is not None:
            pos[i] = i - last_db + 1
        else:
            pos[i] = ((i - first_db) % bpb) + 1 if first_db < n else (i % bpb) + 1
    lt = local_tempos(times)
    beats = [Beat(index=i, time=float(times[i]), sample=int(round(times[i] * sr)), bar=int(bar_no[i]),
                  position=int(pos[i]), is_downbeat=bool(is_down[i]), local_tempo_bpm=float(lt[i]), src=src[i])
             for i in range(n)]
    segments, changes = [], []
    if tempo_type == "variable":
        segments = [Segment(start_beat=0, end_beat=n - 1, start_s=float(times[0]), end_s=float(times[-1]),
                            tempo_bpm=float(np.median(lt)))]
        tempo = float(np.median(lt))
    else:
        for s_, (lo, hi) in enumerate(seg_bounds):
            if hi - lo >= 2:
                slope = np.polyfit(np.arange(lo, hi), times[lo:hi], 1)[0]
            else:
                slope = times[min(hi, n - 1)] - times[lo]
            bpm = 60.0 / slope
            segments.append(Segment(start_beat=int(lo), end_beat=int(hi - 1), start_s=float(times[lo]),
                                    end_s=float(times[hi - 1]), tempo_bpm=float(bpm)))
            if s_ > 0:
                changes.append(TempoChange(beat=int(lo), bar=int(bar_no[lo]), time=float(times[lo]),
                                           from_bpm=segments[-2].tempo_bpm, to_bpm=float(bpm)))
        tempo = float(segments[0].tempo_bpm) if tempo_type == "constant" else float(np.median(lt))
    # irregular bars: interior bars whose beat count != bpb (and a partial last bar)
    irregular = []
    if is_down.any():
        starts = list(np.flatnonzero(is_down)) + [n]
        for k in range(len(starts) - 1):
            if starts[k + 1] - starts[k] != bpb:
                irregular.append(k + 1)
    return Grid(track=track, tempo_bpm=tempo, tempo_type=tempo_type, segments=segments, tempo_changes=changes,
                time_signature=time_sig or TimeSig(string=f"{bpb}/4", beats_per_bar=bpb),
                confidence=confidence, confidence_components=components or {},
                grid_start_s=float(times[0]) if n else 0.0, grid_end_s=float(times[-1]) if n else 0.0,
                beats=beats, downbeats=[float(t) for t in times[is_down]], extrapolated_beats=extrapolated or [],
                irregular_bars=irregular, warnings=warnings or [], analysis=analysis or {})


def rebuild_after_edit(prev: Grid, times: np.ndarray, is_down: np.ndarray, src: list[str],
                       duration_s: float) -> Grid:
    """Used by the edit engine: same track metadata, new beat list, fresh classification."""
    tr = prev.track.model_copy(update={"duration_s": duration_s})
    g = assemble_grid(times, is_down, src, prev.beats_per_bar, tr, prev.track.sample_rate,
                      time_sig=prev.time_signature, warnings=[w for w in prev.warnings if "edit" in w],
                      analysis=dict(prev.analysis), extrapolated=[], confidence=prev.confidence,
                      components=prev.confidence_components)
    return g
