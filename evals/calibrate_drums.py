"""Calibrate the drum detector thresholds on DEV renders (different MIDI seeds from the eval clips P1-P4).

Writes beatagent/recreate/drum_params.json. Never touches P1-P4 (they are the Part 3 eval clips).
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
import mir_eval

from beatagent.recreate import drums as D
from beatagent.recreate.separate import separate, rel_db
from testpack import build_synthetic as B

CACHE = Path("data/cache")
OUT = Path("data/dev")
DEV = {"D1": ("P1", 1000), "D2": ("P2", 1000), "D3": ("P2", 2000), "D4": ("P4", 1000)}
CLASS_HZ = {"kick": 100.0, "snare": 200.0, "hat_closed": 400.0, "hat_open": 800.0}
GM_CLASS = {36: "kick", 38: "snare", 42: "hat_closed", 46: "hat_open"}


def dev_clip(name):
    pid, off = DEV[name]
    pm, bpm, bars = B.make_midi(pid, off)
    secs = bars * 4 * 60.0 / bpm + B.TAIL_S
    x = B.render_midi(pm, 44100, secs, pid)
    ref = [(n.start, GM_CLASS[n.pitch]) for i in pm.instruments if i.is_drum for n in i.notes]
    return x.astype(np.float32), ref


def f_score(ref, est, tol=0.05):
    """Per-class onset F (micro-averaged over classes) and class-agnostic F."""
    tp = fp = fn = 0
    for c in CLASS_HZ:
        r = np.array(sorted(t for t, k in ref if k == c)); e = np.array(sorted(t for t, k in est if k == c))
        if len(r) == 0 and len(e) == 0:
            continue
        m = mir_eval.util.match_events(r, e, tol) if len(r) and len(e) else []
        tp += len(m); fp += len(e) - len(m); fn += len(r) - len(m)
    p = tp / max(1, tp + fp); r_ = tp / max(1, tp + fn)
    return 2 * p * r_ / max(1e-9, p + r_)


def main():
    clips = {}
    for n in DEV:
        x, ref = dev_clip(n)
        x2 = x if x.ndim == 2 else x[:, None]
        x = x2.mean(axis=1).astype(np.float32)
        st = separate(x2, 44100, CACHE)
        harm = 10 * np.log10(10 ** (rel_db(st["bass"], x) / 10) + 10 ** (rel_db(st["other"], x) / 10))
        src = x if harm < -30.0 else st["drums"]
        clips[n] = (src, ref)
    # Coordinate descent (the product grid was too slow once k widened to 0.75): start from the current defaults and
    # sweep one parameter at a time over a grid whose lower edge is well below the previous edge (k = 1.5), for two rounds.
    grid = dict(k_kick=[0.5, 0.75, 1.0, 1.5, 2, 3], k_snare=[0.5, 0.75, 1.0, 1.5, 2, 3], k_hat=[0.5, 0.75, 1.0, 1.5, 2, 3],
                local_win_s=[0.0, 1.0, 2.0, 4.0], floor_frac=[0.02, 0.04, 0.08, 0.12],
                kick_snare_ratio=[0.7, 1.0, 1.5, 2.0], hat_snare_ratio=[0.8, 1.2, 2.0], open_decay_s=[0.05, 0.08, 0.12])

    def score(P):
        fs = [f_score(ref, [(h.t, h.instrument) for h in D.detect_drums(src, 44100, P)]) for src, ref in clips.values()]
        return float(np.mean(fs)), fs

    cur = {"k_kick": 1.5, "k_snare": 1.5, "k_hat": 1.5, "kick_snare_ratio": 1.0, "hat_snare_ratio": 1.2, "open_decay_s": 0.12,
           "local_win_s": 0.0, "floor_frac": 0.08, "t_off_s": 0.0}
    best = (*score(cur), )
    best = (best[0], dict(cur), best[1])
    print("start dev F", round(best[0], 3), flush=True)
    for rnd in range(2):
        for key, vals in grid.items():
            for v in vals:
                P = {**best[1], key: v}
                m, fs = score(P)
                if m > best[0] + 1e-9:
                    best = (m, P, fs)
            print(f"round {rnd} {key} -> {best[1][key]}  dev F {best[0]:.3f}", flush=True)
    # latency compensation: median (est - ref) of matched onsets with the best thresholds, then re-score
    dts = []
    for n, (src, ref) in clips.items():
        est = [(h.t, h.instrument) for h in D.detect_drums(src, 44100, best[1])]
        for c in CLASS_HZ:
            r = np.array(sorted(t for t, k in ref if k == c)); e = np.array(sorted(t for t, k in est if k == c))
            if len(r) and len(e):
                dts += [e[j] - r[i] for i, j in mir_eval.util.match_events(r, e, 0.05)]
    t_off = -float(np.median(dts)) if dts else 0.0
    P2 = {**best[1], "t_off_s": round(t_off, 4)}
    fs2 = [f_score(ref, [(h.t, h.instrument) for h in D.detect_drums(src, 44100, P2)]) for src, ref in clips.values()]
    best = (float(np.mean(fs2)), P2, fs2)
    print("best dev F", round(best[0], 3), best[1], [round(f, 3) for f in best[2]])
    (Path("beatagent/recreate/drum_params.json")).write_text(json.dumps({**best[1], "_calibrated_on": list(DEV), "_dev_f": round(best[0], 4)}, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibrate_drums.json").write_text(json.dumps({"best": best[1], "dev_f_mean": best[0], "dev_f_per_clip": dict(zip(DEV, best[2]))}, indent=1))


if __name__ == "__main__":
    main()
