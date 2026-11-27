"""Rubber Band R3 time-map stretch via pylibrb. PLAN 5.8 step 3.

pyrubberband.timemap_stretch needs the `rubberband` CLI (absent on the dev machine) and pylibrb's
set_keyframe_map cannot be called from Python (no std::map conversion in the binding). So the map is
realised as consecutive segments, each stretched offline at a CONSTANT ratio (R3 engine) with input
context on both sides, cropped to the exact output span and joined with short equal-power
crossfades. Beat-to-beat mapping is exact by construction. See DECISIONS.md.
"""
from __future__ import annotations

import numpy as np
from pylibrb import Option, RubberBandStretcher

_BLOCK = 8192
_OPTS = Option.PROCESS_OFFLINE | Option.ENGINE_FINER | Option.TRANSIENTS_CRISP
_MAX_SEG_S = 30.0
_CTX_S = 0.3
_XF_S = 0.008


def stretch_constant(y: np.ndarray, sr: int, ratio: float) -> np.ndarray:
    """y: float32 [n, ch] -> float32 [~n*ratio, ch]. Offline R3, time-aligned to the input start."""
    x = np.ascontiguousarray(y.T.astype(np.float32))
    ch, n = x.shape
    rb = RubberBandStretcher(sr, ch, _OPTS, float(ratio), 1.0)
    rb.set_expected_input_duration(n)
    for s in range(0, n, _BLOCK):
        rb.study(np.ascontiguousarray(x[:, s:s + _BLOCK]), final=s + _BLOCK >= n)
    outs = []
    for s in range(0, n, _BLOCK):
        rb.process(np.ascontiguousarray(x[:, s:s + _BLOCK]), final=s + _BLOCK >= n)
        a = rb.retrieve_available()
        if a.shape[-1]:
            outs.append(a)
    while True:
        a = rb.retrieve_available()
        if a.shape[-1] == 0:
            break
        outs.append(a)
    out = np.concatenate(outs, axis=1) if outs else np.zeros((ch, 0), np.float32)
    return np.ascontiguousarray(out.T)


def timemap_stretch(y: np.ndarray, sr: int, time_map: list[tuple[int, int]]) -> np.ndarray:
    """y [n, ch]; time_map [(in_sample, out_sample), ...] increasing in both. Output sample out_k is
    where input sample in_k lands. Output length = last out_sample (relative to the first keyframe)."""
    tm = sorted(set((int(a), int(b)) for a, b in time_map))
    tm = [(a, b) for i, (a, b) in enumerate(tm) if i == 0 or (a > tm[i - 1][0] and b > tm[i - 1][1])]
    n_total = tm[-1][1] - tm[0][1]
    ratios = [(tm[k + 1][1] - tm[k][1]) / (tm[k + 1][0] - tm[k][0]) for k in range(len(tm) - 1)]
    ch = y.shape[1]
    out = np.zeros((n_total, ch), np.float32)
    # Seams: none while the ratio is constant (< 0.1 % change) except a mid-beat split every _MAX_SEG_S;
    # at a ratio change the seam is mid-interval (small change) or on the keyframe (abrupt change > 2 %),
    # so crossfades avoid kick transients wherever possible.
    seams = [tm[0]]
    r0, acc = ratios[0], tm[0][1]
    for k in range(len(ratios)):
        dev = abs(ratios[k] / r0 - 1)
        if dev > 0.001:
            if dev > 0.02:
                seams.append(tm[k])
            else:
                seams.append(((tm[k][0] + tm[k + 1][0]) // 2, (tm[k][1] + tm[k + 1][1]) // 2))
            r0, acc = ratios[k], seams[-1][1]
        elif (tm[k + 1][1] - acc) / sr > _MAX_SEG_S:
            seams.append(((tm[k][0] + tm[k + 1][0]) // 2, (tm[k][1] + tm[k + 1][1]) // 2))
            acc = seams[-1][1]
    seams.append(tm[-1])
    seams = [x for i, x in enumerate(seams) if i == 0 or (x[0] > seams[i - 1][0] and x[1] > seams[i - 1][1])]
    tm = seams
    groups = [(k, k + 1) for k in range(len(tm) - 1)]
    h = int(_XF_S * sr / 2)
    for gi, (k0, k1) in enumerate(groups):
        in0, in1 = tm[k0][0], tm[k1][0]
        o0, o1 = tm[k0][1] - tm[0][1], tm[k1][1] - tm[0][1]
        r = (o1 - o0) / (in1 - in0)
        ctx = int(_CTX_S * sr)
        a, b = max(0, in0 - ctx), min(len(y), in1 + ctx)
        seg = stretch_constant(y[a:b], sr, r)
        # input sample in0 lands at (in0 - a) * r in this stretched segment
        c0 = int(round((in0 - a) * r))
        lo, hi = c0 - h, c0 + (o1 - o0) + h
        if lo < 0:
            lo = 0
        piece = seg[lo:min(hi, len(seg))]
        dst0 = o0 - (c0 - lo)
        piece = piece.copy()
        n_p = len(piece)
        w = np.ones(n_p, np.float32)
        if gi > 0 and n_p > 2 * h:
            t = np.linspace(0, np.pi / 2, 2 * h, dtype=np.float32)
            w[:2 * h] = np.sin(t)
        if gi < len(groups) - 1 and n_p > 2 * h:
            t = np.linspace(0, np.pi / 2, 2 * h, dtype=np.float32)
            w[-2 * h:] *= np.cos(t)
        piece *= w[:, None]
        d0, d1 = max(dst0, 0), min(dst0 + n_p, n_total)
        if d1 > d0:
            out[d0:d1] += piece[d0 - dst0:d1 - dst0]
    return out
