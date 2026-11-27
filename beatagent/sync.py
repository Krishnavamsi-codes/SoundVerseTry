"""Two-track sync (PLAN 5.8): B (slave) is time-mapped so every B beat lands on an A beat."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soxr
from pydantic import BaseModel

from beatagent import audio_io
from beatagent.analysis.grid_model import Grid
from beatagent.stretch import timemap_stretch


class SyncError(Exception):
    """User-facing sync failure (message names the problem)."""


class SyncResult(BaseModel):
    a_file: str
    b_file: str
    tempo_a: float
    tempo_b: float
    playback_rate: float
    stretch_ratio: float
    octave_relation: str
    a_start_bar: int
    b_start_bar: int
    a_start_s: float
    b_start_s: float
    offset_s: float
    duration_s: float
    method: str = "rubberband R3 segmented time map (pylibrb)"
    warnings: list[str] = []
    files: dict[str, str] = {}


def _bar_beat(grid: Grid, bar: int, name: str) -> int:
    starts = grid.bar_starts()
    if bar < 1 or bar > len(starts):
        raise SyncError(f"{name} has bars 1-{len(starts)}; bar {bar} does not exist.")
    return starts[bar - 1]


def _a_time_at(grid: Grid, idx: float) -> float:
    ts = np.array(grid.beat_times())
    return float(np.interp(idx, np.arange(len(ts)), ts))


def plan_sync(a: Grid, b: Grid, a_start_bar: int, b_start_bar: int = 1, duration_s: float = 60.0) -> dict:
    ia, ib = _bar_beat(a, a_start_bar, "Track A"), _bar_beat(b, b_start_bar, "Track B")
    warnings: list[str] = []
    ta = a.beats[ia].local_tempo_bpm
    tb = b.beats[ib].local_tempo_bpm
    cands = {"1:1": 1.0, "B x2": 2.0, "B x0.5": 0.5}
    best = min(cands, key=lambda k: abs(np.log(ta / (cands[k] * tb))))
    f = cands[best]
    rate = ta / (f * tb)
    if abs(rate - 1) > 0.25:
        raise SyncError(f"Tempos too far apart to sync cleanly: A {ta:.2f} BPM, B {tb:.2f} BPM "
                        f"(needs a {abs(rate - 1) * 100:.0f}% change even after octave matching).")
    if abs(rate - 1) > 0.12:
        warnings.append(f"B must be sped/slowed by {abs(rate - 1) * 100:.1f}% (> 12%): expect audible artifacts.")
    if best != "1:1":
        warnings.append(f"Octave relation {best}: B's beats are matched to every {'2nd' if f == 2 else '0.5'} "
                        "A beat.")
    tA0, tB0 = a.beats[ia].time, b.beats[ib].time
    a_left = a.track.duration_s - tA0
    dur = duration_s
    if a_left < dur:
        dur = a_left
        warnings.append(f"Only {a_left:.1f} s of A remain after bar {a_start_bar}; render shortened.")
    if b_start_bar == 1 and ib > 0:
        warnings.append(f"B has {ib} pickup beat(s) before bar 1 that are not used.")
    if tB0 > 20:
        warnings.append(f"B's bar {b_start_bar} starts at {tB0:.1f} s (long intro skipped).")
    # keyframes: B beat j <-> A beat (ia + f*j)
    pairs = []
    j = 0
    while True:
        if ib + j >= b.n_beats:
            break
        ai = ia + f * j
        if ai > a.n_beats - 1:
            break
        pairs.append((b.beats[ib + j].time, _a_time_at(a, ai)))
        if pairs[-1][1] - tA0 >= dur + 0.5 * 60 / ta:
            break
        j += 1
    if len(pairs) < 3 or pairs[-1][1] - tA0 < dur - 1e-6:
        shorter = pairs[-1][1] - tA0 if pairs else 0.0
        if shorter < 4:
            raise SyncError("Not enough overlapping beats to sync.")
        dur = min(dur, shorter)
        warnings.append(f"B only has material for {dur:.1f} s after bar {b_start_bar}; render shortened.")
    return {"ia": ia, "ib": ib, "tA0": tA0, "tB0": tB0, "ta": ta, "tb": tb, "f": f, "octave": best, "rate": rate,
            "pairs": pairs, "duration": dur, "warnings": warnings}


def _resample(x, sr_in, sr_out):
    if sr_in == sr_out:
        return x
    return soxr.resample(x, sr_in, sr_out, quality="HQ").astype(np.float32)


def render_sync(a_doc, a_grid: Grid, b_doc, b_grid: Grid, a_start_bar: int, b_start_bar: int = 1,
                duration_s: float = 60.0, out_dir: str | Path | None = None, ext: str = "flac") -> SyncResult:
    p = plan_sync(a_grid, b_grid, a_start_bar, b_start_bar, duration_s)
    sr = a_doc.sr
    dur = p["duration"]
    n_out = int(round(dur * sr))
    s0 = int(round(p["tA0"] * sr))
    a_seg = a_doc.samples[s0:s0 + n_out]
    if len(a_seg) < n_out:
        a_seg = np.pad(a_seg, ((0, n_out - len(a_seg)), (0, 0)))
    # B at A's rate and channel count
    yb = _resample(b_doc.samples, b_doc.sr, sr)
    if yb.shape[1] != a_seg.shape[1]:
        yb = np.repeat(yb.mean(axis=1, keepdims=True), a_seg.shape[1], axis=1)
    b0 = int(round(p["tB0"] * sr))
    yb = yb[b0:]
    tm = [(int(round((tb - p["tB0"]) * sr)), int(round((ta - p["tA0"]) * sr))) for tb, ta in p["pairs"]]
    tm = [(max(0, i), max(0, o)) for i, o in tm]
    tm[0] = (0, 0)
    b_str = timemap_stretch(yb, sr, tm)
    if len(b_str) < n_out:
        b_str = np.pad(b_str, ((0, n_out - len(b_str)), (0, 0)))
    b_str = b_str[:n_out].astype(np.float32)
    # mix: both -3 dB, B RMS-matched to A, 2-bar equal-power fade-in on B
    rms_a = float(np.sqrt(np.mean(a_seg ** 2)) + 1e-12)
    rms_b = float(np.sqrt(np.mean(b_str ** 2)) + 1e-12)
    g3 = 10 ** (-3 / 20)
    bar_s = p["ta"] and (60.0 / p["ta"]) * a_grid.beats_per_bar
    n_fade = min(n_out, int(2 * bar_s * sr))
    fade = np.ones(n_out, np.float32)
    fade[:n_fade] = np.sin(np.linspace(0, np.pi / 2, n_fade, dtype=np.float32))
    mix = g3 * a_seg + g3 * (rms_a / rms_b) * b_str * fade[:, None]
    peak = float(np.abs(mix).max())
    if peak > 0.89:
        mix *= 0.89 / peak
    mono_a, mono_b = a_seg.mean(axis=1), b_str.mean(axis=1)
    split = np.stack([mono_a, mono_b], axis=1)
    pk = float(np.abs(split).max())
    if pk > 0.89:
        split = split * (0.89 / pk)
    tp_b = p["tb"] * p["f"]
    res = SyncResult(
        a_file=a_grid.track.file, b_file=b_grid.track.file, tempo_a=p["ta"], tempo_b=p["tb"],
        playback_rate=p["rate"], stretch_ratio=tp_b / p["ta"], octave_relation=p["octave"],
        a_start_bar=a_start_bar, b_start_bar=b_start_bar, a_start_s=p["tA0"], b_start_s=p["tB0"],
        offset_s=p["tA0"] - p["tB0"] * (tp_b / p["ta"]), duration_s=dur, warnings=p["warnings"])
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sub = "PCM_24"
        for name, x in (("sync_A", a_seg), ("sync_B_stretched", b_str), ("sync_mix", mix), ("sync_split", split)):
            doc = audio_io.AudioDoc(np.asarray(x, np.float32), sr, sub, "FLAC", x.shape[1], None)
            audio_io.save(doc, out / f"{name}.{ext}", subtype=sub)
            res.files[name] = str(out / f"{name}.{ext}")
        (out / "sync.json").write_text(res.model_dump_json(indent=1))
    res._arrays = None
    return res
