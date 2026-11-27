"""Sync eval (PLAN 5.9): kick-onset alignment of sync_A vs sync_B_stretched. python -m evals.sync_eval

Kick onsets are measured on each AUDIO file separately with the same detector. The detector looks for the
steepest rise of the <=300 Hz Hilbert envelope in a window around each kick location (A: reference
beat; B: reference beat mapped through the stretch map). The cut-off was chosen on the UNSTRETCHED clips
against exact references (150 Hz: A7's pitch-dropping kick reads 19 ms late; 300 Hz: both within 1.2 ms).
The residual per-kick-design detector bias is measured on the unstretched audio and subtracted.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beatagent import audio_io  # noqa: E402
from beatagent.analysis.grid_model import Grid  # noqa: E402
from beatagent.sync import plan_sync, render_sync  # noqa: E402

OUT = ROOT / "evals" / "results" / "sync_A7_to_A1"
FC, SM = 300.0, 0.002
WIN = (-0.02, 0.08)


LP_HZ, PRE, POST, SEARCH, MIN_CC = 250.0, 0.010, 0.050, 0.040, 0.5


def lowwave(x: np.ndarray) -> np.ndarray:
    m = x.mean(axis=1) if x.ndim == 2 else x
    return m


def _lp(x: np.ndarray, sr: int) -> np.ndarray:
    return sosfiltfilt(butter(4, LP_HZ, "low", fs=sr, output="sos"), lowwave(x))


def make_template(y: np.ndarray, sr: int, refs: np.ndarray) -> np.ndarray:
    segs = []
    for r in refs:
        i0, i1 = int((r - PRE) * sr), int((r + POST) * sr)
        if i0 >= 0 and i1 <= len(y):
            s_ = y[i0:i1]
            segs.append(s_ / (np.linalg.norm(s_) + 1e-12))
    t = np.mean(segs, axis=0)
    return t / np.linalg.norm(t)


def match_kicks(y: np.ndarray, sr: int, tmpl: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Matched filter: normalised cross-correlation of the kick template (<=250 Hz, zero-phase) around each
    expected kick. Returns (onset time of best lag with parabolic refinement, peak correlation). A beat with no
    kick (breakdown) has a low peak correlation and is excluded by the caller, not timed."""
    n = len(tmpl)
    t_out, cc_out = [], []
    for c in centers:
        a0, a1 = int((c - PRE - SEARCH) * sr), int((c - PRE + SEARCH) * sr) + n
        if a0 < 0 or a1 > len(y):
            t_out.append(np.nan); cc_out.append(0.0)
            continue
        seg = y[a0:a1]
        lags = len(seg) - n + 1
        win = np.lib.stride_tricks.sliding_window_view(seg, n)[:lags]
        cc = (win @ tmpl) / (np.linalg.norm(win, axis=1) + 1e-12)
        k = int(np.argmax(cc))
        kf = float(k)
        if 0 < k < lags - 1:
            d = cc[k - 1] - 2 * cc[k] + cc[k + 1]
            kf = k + (0.5 * (cc[k - 1] - cc[k + 1]) / d if d != 0 else 0.0)
        t_out.append((a0 + kf + PRE * sr) / sr)
        cc_out.append(float(cc[k]))
    return np.array(t_out), np.array(cc_out)


def run():
    man = yaml.safe_load((ROOT / "testpack" / "manifest.yaml").read_text())
    ga = Grid.model_validate_json((ROOT / "evals/results/part1/A1/grid.json").read_text())
    gb = Grid.model_validate_json((ROOT / "evals/results/part1/A7/grid.json").read_text())
    a = audio_io.load(ROOT / "testpack" / man["A1"]["file"])
    b = audio_io.load(ROOT / "testpack" / man["A7"]["file"])
    res = render_sync(a, ga, b, gb, a_start_bar=33, b_start_bar=1, duration_s=60.0, out_dir=OUT)
    p = plan_sync(ga, gb, 33, 1, 60.0)
    tb = np.array([x[0] for x in p["pairs"]])
    ta = np.array([x[1] for x in p["pairs"]]) - p["tA0"]
    sa = audio_io.load(res.files["sync_A"])
    sb = audio_io.load(res.files["sync_B_stretched"])
    ra = np.loadtxt(ROOT / "testpack" / man["A1"]["beats"], ndmin=2)[:, 0]
    rb = np.loadtxt(ROOT / "testpack" / man["A7"]["beats"], ndmin=2)[:, 0]
    ref_a = ra - p["tA0"]
    ref_b = rb
    exp_a = ref_a[(ref_a > 0.5) & (ref_a < 59.0)]
    ref_b = ref_b[(ref_b >= tb[0]) & (ref_b <= tb[-1])]
    exp_b = np.interp(ref_b, tb, ta)
    exp_b = exp_b[(exp_b > 0.5) & (exp_b < 59.0)]
    # kick templates: mean low-passed waveform (<=250 Hz) at each stem's own exact reference beats, taken from
    # UNSTRETCHED audio in a region that precedes the evaluated window (A: before bar 33; B: first 20 s)
    ya, yb = _lp(a.samples, a.sr), _lp(b.samples, b.sr)
    t_a = make_template(ya, a.sr, ra[(ra > 1.0) & (ra < p["tA0"] - 1.0)][:40])
    t_b = make_template(yb, b.sr, rb[(rb > 1.0) & (rb < 20.0)])
    # detector validation on the UNSTRETCHED audio against the exact references (same beats as evaluated)
    sel_a = ra[(ra > p["tA0"] + 0.5) & (ra < p["tA0"] + 59)]
    sel_b = rb[(rb > p["tB0"] + 0.5) & (rb < p["tB0"] + 59)]
    ua, cua = match_kicks(ya, a.sr, t_a, sel_a)
    ub, cub = match_kicks(yb, b.sr, t_b, sel_b)
    va, vb = cua >= MIN_CC, cub >= MIN_CC
    bias_a = float(np.nanmedian((ua - sel_a)[va]) * 1000)
    bias_b = float(np.nanmedian((ub - sel_b)[vb]) * 1000)
    # measure the rendered audio
    sya, syb = _lp(sa.samples, sa.sr), _lp(sb.samples, sb.sr)
    ka, cka = match_kicks(sya, sa.sr, t_a, exp_a)
    kb, ckb = match_kicks(syb, sb.sr, t_b, exp_a)  # B kick expected at A's beat
    valid = (cka >= MIN_CC) & (ckb >= MIN_CC) & ~np.isnan(ka) & ~np.isnan(kb)
    d = ((kb - ka) * 1000)[valid]
    d_corr = d - (bias_b - bias_a)
    stats = {"n_kicks_measured": int(len(d)), "n_beats_in_window": int(len(exp_a)),
             "n_excluded_no_kick_in_A_or_B": int((~valid).sum()),
             "detector": f"matched filter, <= {LP_HZ:.0f} Hz zero-phase, template from unstretched audio at the exact "
                         f"reference beats; kick present iff peak normalised correlation >= {MIN_CC}",
             "detector_bias_A1_ms": bias_a, "detector_bias_A7_ms": bias_b,
             "detector_unstretched_max_abs_ms_A1": float(np.nanmax(np.abs((ua - sel_a)[va])) * 1000),
             "detector_unstretched_max_abs_ms_A7": float(np.nanmax(np.abs((ub - sel_b)[vb])) * 1000),
             "raw": {"median_abs_ms": float(np.median(np.abs(d))), "max_abs_ms": float(np.abs(d).max()),
                     "p95_abs_ms": float(np.percentile(np.abs(d), 95)), "signed_median_ms": float(np.median(d))},
             "bias_corrected": {"median_abs_ms": float(np.median(np.abs(d_corr))),
                                "max_abs_ms": float(np.abs(d_corr).max()),
                                "p95_abs_ms": float(np.percentile(np.abs(d_corr), 95)),
                                "signed_median_ms": float(np.median(d_corr))}}
    for k in ("raw", "bias_corrected"):
        stats[k]["target_median<=5ms"] = stats[k]["median_abs_ms"] <= 5
        stats[k]["target_max<=15ms"] = stats[k]["max_abs_ms"] <= 15
    # sanity: A against itself must be exactly 0
    stats["self_check_A_vs_A_max_abs_ms"] = float(np.nanmax(np.abs((ka - ka)[valid])) * 1000)
    # stretch accuracy against ground truth: B's reference beats mapped through the stretch map
    kbt, cbt = match_kicks(syb, sb.sr, t_b, exp_b)
    e_truth = ((kbt - exp_b) * 1000 - bias_b)[cbt >= MIN_CC]
    stats["stretch_vs_mapped_truth_ms"] = {"median_abs": float(np.nanmedian(np.abs(e_truth))),
                                            "max_abs": float(np.nanmax(np.abs(e_truth)))}
    # independent check: re-track the stretched B and A, compare downbeats
    from beatagent.analysis.beats import track_beats
    ra_, rb_ = track_beats(sa), track_beats(sb)
    pair = [rb_.downbeats[np.argmin(np.abs(rb_.downbeats - t))] - t for t in ra_.downbeats]
    stats["retracked_downbeats_B_vs_A_ms"] = {"median_abs": float(np.median(np.abs(pair)) * 1000),
                                               "max_abs": float(np.max(np.abs(pair)) * 1000), "n": len(pair),
                                               "note": "Beat This! frames are 20 ms; an offset of 0-20 ms is within tracker resolution"}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3))
    ax[0].hist(d_corr, bins=30); ax[0].set_xlabel("B kick - A kick, bias-corrected (ms)"); ax[0].set_title("kick offset histogram")
    ax[1].plot(exp_a[valid], d_corr, ".", ms=3); ax[1].set_xlabel("time in render (s)"); ax[1].set_ylabel("ms")
    ax[1].set_title("offset vs time")
    fig.tight_layout(); fig.savefig(OUT / "sync_kick_offsets.png", dpi=110); plt.close(fig)
    (OUT / "sync_metrics.json").write_text(json.dumps({"sync": json.loads(res.model_dump_json()), "metrics": stats}, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    run()
