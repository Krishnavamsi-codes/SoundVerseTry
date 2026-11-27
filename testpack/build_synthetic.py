"""Deterministic synthetic test pack (PLAN section 3).

Part 1/2 clips A1-A7: numpy synthesis on a known beat timeline; annotations are
written from that same timeline (exact ground truth).
Part 3 clips P1-P4: MIDI (pretty_midi) rendered with a small numpy GM-like
renderer. FluidSynth/SoundFont is NOT available on the dev machine, so the
renderer here is a stand-in (documented in DECISIONS.md).

Usage: python testpack/build_synthetic.py [--only A1,A2] [--verify]
"""
from __future__ import annotations

import argparse
import os
import hashlib
import sys
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
import yaml
from scipy.signal import butter, fftconvolve, sosfilt

HERE = Path(__file__).resolve().parent
AUDIO = HERE / "audio"
REFS = HERE / "refs"


# --------------------------------------------------------------------------- synth
def _env(n, sr, dec):
    return np.exp(-np.arange(n) / (sr * dec))


def kick(sr, f0=50.0, f1=150.0, pd=0.04, dec=0.30, click=0.15, dur=0.6):
    n = int(sr * dur)
    t = np.arange(n) / sr
    phase = 2 * np.pi * (f0 * t + (f1 - f0) * pd * (1 - np.exp(-t / pd)))
    x = np.sin(phase) * _env(n, sr, dec)
    x[: int(0.002 * sr)] += click * np.hanning(int(0.002 * sr) * 2)[: int(0.002 * sr)]
    return x


def snare(sr, tone=190.0, bp=2400.0, dec=0.15, seed=1, dur=0.5):
    n = int(sr * dur)
    t = np.arange(n) / sr
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    sos = butter(2, [bp * 0.6, min(bp * 1.8, sr * 0.45)], btype="band", fs=sr, output="sos")
    noise = sosfilt(sos, noise) * _env(n, sr, dec)
    body = np.sin(2 * np.pi * tone * t) * _env(n, sr, dec * 0.6)
    x = 0.6 * noise / (np.abs(noise).max() + 1e-9) + 0.5 * body
    return x


def hat(sr, hp=8000.0, dec=0.04, seed=2, dur=None):
    dur = dur or max(0.12, dec * 6)
    n = int(sr * dur)
    rng = np.random.default_rng(seed)
    sos = butter(4, hp, btype="high", fs=sr, output="sos")
    x = sosfilt(sos, rng.standard_normal(n)) * _env(n, sr, dec)
    return 0.5 * x / (np.abs(x).max() + 1e-9)


def clap(sr, seed=3):
    n = int(sr * 0.3)
    rng = np.random.default_rng(seed)
    sos = butter(2, [900, 3500], btype="band", fs=sr, output="sos")
    x = sosfilt(sos, rng.standard_normal(n))
    env = np.zeros(n)
    for k, off in enumerate([0, 0.011, 0.022]):
        i = int(off * sr)
        env[i:] += 0.5 * np.exp(-np.arange(n - i) / (sr * 0.01))
    env += 0.8 * np.exp(-np.arange(n) / (sr * 0.09)) * (np.arange(n) > int(0.03 * sr))
    return 0.6 * x * env / (np.abs(x * env).max() + 1e-9)


def membrane(sr, f=120.0, bend=0.5, dec=0.18, noise=0.15, seed=4):
    """Dholak-like pitched membrane hit: sine with downward bend + noise burst."""
    n = int(sr * 0.5)
    t = np.arange(n) / sr
    freq = f * (1 + bend * np.exp(-t / 0.03))
    x = np.sin(2 * np.pi * np.cumsum(freq) / sr) * _env(n, sr, dec)
    rng = np.random.default_rng(seed)
    x += noise * rng.standard_normal(n) * _env(n, sr, 0.01)
    return 0.7 * x


def saw_note(sr, freq, dur, cutoff=900.0, dec=0.3, rel=0.05, nh=24):
    n = int((dur + rel) * sr)
    t = np.arange(n) / sr
    x = np.zeros(n)
    for h in range(1, nh + 1):
        if freq * h > min(cutoff * 3, sr * 0.45):
            break
        x += np.sin(2 * np.pi * freq * h * t) / h
    sos = butter(2, min(cutoff, sr * 0.4), btype="low", fs=sr, output="sos")
    x = sosfilt(sos, x)
    env = np.minimum(1, t / 0.004) * (0.4 + 0.6 * np.exp(-t / dec))
    env[int(dur * sr):] *= np.exp(-np.arange(n - int(dur * sr)) / (sr * rel / 3))
    return 0.5 * x * env


def pad_chord(sr, freqs, dur, attack=0.6, release=0.8, detune=0.004):
    n = int((dur + release) * sr)
    t = np.arange(n) / sr
    outs = []
    for side in (-1, 1):
        x = np.zeros(n)
        for f in freqs:
            for h in range(1, 7):
                x += np.sin(2 * np.pi * f * (1 + side * detune) * h * t + 0.3 * h) / (h * h)
        env = np.minimum(1, t / attack)
        env[int(dur * sr):] *= np.linspace(1, 0, n - int(dur * sr))
        outs.append(0.12 * x * env / len(freqs))
    return np.stack(outs, axis=1)


def reverb_ir(sr, secs=1.2, seed=7):
    rng = np.random.default_rng(seed)
    n = int(sr * secs)
    ir = rng.standard_normal((n, 2)) * np.exp(-np.arange(n) / (sr * secs / 5))[:, None]
    ir[0] = 0
    return ir / np.sqrt((ir ** 2).sum(axis=0))


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


# REALISM=1 (opt-in; default 0 = the pack exactly as the brief describes it): hit-time jitter, velocity variation, room reverb and a noise floor, so references stay the
# exact grid but the audio is no longer machine-perfect. REALISM=0 reproduces the original clean pack.
REALISM = os.environ.get('REALISM', '0') in ('1', 'light')
LIGHT = os.environ.get('REALISM', '0') == 'light'  # REALISM=light: half the timing jitter, milder velocity spread, less reverb and noise
CLIP_JITTER_MS = {'A1': 0, 'A2': 14, 'A3': 0, 'A4': 10, 'A5': 12, 'A6': 16, 'A7': 0}  # A1/A7 keep exact kicks (sync is measured on them)


class Mix:
    jitter_ms = 0.0

    def __init__(self, sr, seconds):
        self.sr = sr
        self.n = int(seconds * sr)
        self.dry = np.zeros((self.n, 2))
        self.bus = np.zeros((self.n, 2))  # pitched stuff that gets ducked
        self.kick_idx: list[int] = []
        self._rng = np.random.default_rng(777)

    def add(self, buf, sample, t, gain=1.0, pan=0.0, ducked=False):
        if REALISM and not ducked:  # human feel: timing jitter (per clip) + velocity variation
            t += self._rng.normal(0, Mix.jitter_ms * (0.5 if LIGHT else 1.0) / 1000.0) if Mix.jitter_ms else 0.0
            gain = gain * (self._rng.uniform(0.85, 1.1) if LIGHT else self._rng.uniform(0.7, 1.15))
        i = int(round(t * self.sr))
        if i < 0 or i >= self.n:
            return
        s = np.asarray(sample)
        m = min(len(s), self.n - i)
        tgt = self.bus if ducked else self.dry
        if s.ndim == 1:
            gl, gr = np.sqrt((1 - pan) / 2), np.sqrt((1 + pan) / 2)
            tgt[i:i + m, 0] += gain * gl * s[:m]
            tgt[i:i + m, 1] += gain * gr * s[:m]
        else:
            tgt[i:i + m] += gain * s[:m]

    def finish(self, duck=0.0, wet=0.12, floor_db=-70, ceiling=0.89, seed=11):
        sr = self.sr
        bus = self.bus
        if duck > 0 and self.kick_idx:
            g = np.ones(self.n)
            for k in self.kick_idx:
                m = min(int(0.3 * sr), self.n - k)
                if m <= 0:
                    continue
                curve = 1 - duck * np.exp(-np.arange(m) / (sr * 0.1))
                g[k:k + m] = np.minimum(g[k:k + m], curve)
            bus = bus * g[:, None]
        x = self.dry + bus
        if REALISM:
            wet, floor_db = (max(wet, 0.2), max(floor_db, -48)) if LIGHT else (max(wet, 0.3), max(floor_db, -34))
        if wet > 0:
            ir = reverb_ir(sr)
            w = np.stack([fftconvolve(x[:, c], ir[:, c])[: self.n] for c in range(2)], axis=1)
            x = x + wet * w
        rng = np.random.default_rng(seed)
        x += rng.standard_normal(x.shape) * 10 ** (floor_db / 20)
        x = np.tanh(1.2 * x / (np.abs(x).max() + 1e-9)) / np.tanh(1.2)
        return (x * ceiling).astype(np.float32)


# ----------------------------------------------------------------- beat timelines
def constant_timeline(bpm, n_beats, t0):
    return t0 + np.arange(n_beats) * 60.0 / bpm


def step_timeline(bpm1, bpm2, change_beat, n_beats, t0):
    gaps = np.where(np.arange(n_beats) < change_beat, 60.0 / bpm1, 60.0 / bpm2)
    t = np.concatenate([[0], np.cumsum(gaps[:-1])])
    return t0 + t


def ramp_timeline(bpm1, bpm2, ramp_start_beat, ramp_beats, n_beats, t0):
    """Used by unit tests (A5 ramp variant)."""
    bpms = np.full(n_beats, float(bpm1))
    for i in range(n_beats):
        if i >= ramp_start_beat + ramp_beats:
            bpms[i] = bpm2
        elif i >= ramp_start_beat:
            bpms[i] = bpm1 + (bpm2 - bpm1) * (i - ramp_start_beat) / ramp_beats
    t = np.concatenate([[0], np.cumsum(60.0 / bpms[:-1])])
    return t0 + t


def walk_timeline(mean_bpm, sigma, n_beats, t0, seed, lim=4.0, revert=0.08):
    rng = np.random.default_rng(seed)
    b, out = mean_bpm, []
    for _ in range(n_beats):
        out.append(b)
        b += -revert * (b - mean_bpm) + rng.normal(0, sigma)
        b = float(np.clip(b, mean_bpm - lim, mean_bpm + lim))
    gaps = 60.0 / np.array(out)
    return t0 + np.concatenate([[0], np.cumsum(gaps[:-1])])


def sub_time(tl, i, frac, swing=0.5):
    """Time at fractional beat position `frac` after beat i (swing on 8ths)."""
    t0 = tl[i]
    t1 = tl[i + 1] if i + 1 < len(tl) else tl[i] + (tl[i] - tl[i - 1])
    if swing != 0.5:
        frac = frac / 0.5 * swing if frac <= 0.5 else swing + (frac - 0.5) / 0.5 * (1 - swing)
    return t0 + frac * (t1 - t0)


def write_beats(path, tl, bpb, first_pos=1, with_pos=True):
    lines = []
    for i, t in enumerate(tl):
        pos = (i + first_pos - 1) % bpb + 1
        lines.append(f"{t:.6f}\t{pos}" if with_pos else f"{t:.6f}")
    path.write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------------ clips
def drums_for(sr, kind):
    if kind == "house":
        return dict(kick=kick(sr), snare=snare(sr), hat_c=hat(sr, dec=0.035), hat_o=hat(sr, dec=0.2, seed=5), clap=clap(sr))
    if kind == "house2":
        return dict(kick=kick(sr, f0=44, f1=210, pd=0.03, dec=0.42, click=0.3, dur=0.8),
                    snare=snare(sr), hat_c=hat(sr, hp=9000, dec=0.03, seed=8), hat_o=hat(sr, hp=7000, dec=0.25, seed=9), clap=clap(sr, seed=9))
    if kind == "hiphop":
        return dict(kick=kick(sr, f0=55, f1=120, dec=0.35, dur=0.7), snare=snare(sr, tone=170, bp=2000, dec=0.2),
                    hat_c=hat(sr, hp=7500, dec=0.03, seed=6), hat_o=hat(sr, dec=0.2))
    if kind == "band":
        return dict(kick=kick(sr, f0=60, f1=110, dec=0.22), snare=snare(sr, tone=200, bp=3000, dec=0.12, seed=21),
                    hat_c=hat(sr, hp=6500, dec=0.05, seed=22))
    if kind == "electro":
        return dict(kick=kick(sr, f0=48, f1=170, dec=0.28), snare=snare(sr, bp=2800), hat_c=hat(sr, dec=0.03), clap=clap(sr, seed=33))
    raise KeyError(kind)


def hits(mix, tl, items, rng, jitter_ms=0.0):
    """items: list of (beat_index, frac, sample, gain, swing, ducked_flag_unused)"""
    for (i, frac, sample, gain, swing) in items:
        t = sub_time(tl, i, frac, swing)
        if jitter_ms:
            t += rng.normal(0, jitter_ms / 1000.0)
        mix.add(None, sample, t, gain)


def make_A1(sr=44100):
    n_beats = 744  # 186 bars @124
    tl = constant_timeline(124.0, n_beats, 0.21)
    secs = tl[-1] + 60 / 124.0 * 2 + 1.0
    mix, d, rng = Mix(sr, secs), drums_for(sr, "house"), np.random.default_rng(101)
    sections = [(1, 16, "intro"), (17, 32, "groove"), (33, 48, "drop"), (49, 64, "break"), (65, 80, "drop"),
                (81, 96, "groove"), (97, 112, "break2"), (113, 128, "drop"), (129, 144, "drop"),
                (145, 160, "groove"), (161, 176, "break"), (177, 186, "outro")]
    chords = [[57, 60, 64], [53, 57, 60], [55, 59, 62], [52, 55, 59]]
    for bar0, bar1, kind in sections:
        for bar in range(bar0, bar1 + 1):
            b0 = (bar - 1) * 4
            for k in range(4):
                i = b0 + k
                if kind in ("intro", "groove", "drop", "outro"):
                    mix.add(None, d["kick"], tl[i], 0.9)
                    mix.kick_idx.append(int(round(tl[i] * sr)))
                if kind in ("intro", "groove", "drop", "outro", "break2"):
                    g = 0.25 if kind in ("intro", "outro", "break2") else 0.35
                    mix.add(None, d["hat_o"], sub_time(tl, i, 0.5), g * 0.8)
                    if kind in ("groove", "drop"):
                        mix.add(None, d["hat_c"], sub_time(tl, i, 0.0), 0.22)
                        mix.add(None, d["hat_c"], sub_time(tl, i, 0.75), 0.18)
                if kind in ("groove", "drop") and k in (1, 3):
                    mix.add(None, d["clap"], tl[i], 0.5)
                if kind in ("groove", "drop"):
                    root = chords[((bar - 1) // 2) % 4][0] - 24
                    for frac in (0.5,):
                        mix.add(None, saw_note(sr, mtof(root), 0.18, cutoff=600), sub_time(tl, i, frac), 0.5, ducked=True)
            if kind in ("drop", "break", "break2", "outro") and (bar - 1) % 2 == 0:
                ch = chords[((bar - 1) // 2) % 4]
                dur = 2 * 4 * 60 / 124.0
                mix.add(None, pad_chord(sr, [mtof(m) for m in ch], dur), tl[b0], 1.0 if kind != "drop" else 0.8, ducked=True)
    return mix.finish(duck=0.55), sr, tl, 4


def make_A2(sr=44100):
    n_beats = 4 * 48  # 48 bars @90
    tl = constant_timeline(90.0, n_beats, 0.35)
    secs = tl[-1] + 4.0
    mix, d, rng = Mix(sr, secs), drums_for(sr, "hiphop"), np.random.default_rng(102)
    sw = 0.55
    for bar in range(48):
        for k in range(4):
            i = bar * 4 + k
            if k == 0 or (k == 2 and bar % 2 == 1 and False):
                mix.add(None, d["kick"], sub_time(tl, i, 0.0), 0.9)
            if k == 3 and bar % 2 == 0:
                mix.add(None, d["kick"], sub_time(tl, i, 0.5, sw), 0.8)
            if k == 2:  # half-time snare on beat 3
                mix.add(None, d["snare"], tl[i], 0.9)
            for fr in (0, 0.25, 0.5, 0.75):
                mix.add(None, d["hat_c"], sub_time(tl, i, fr, sw), 0.18 + 0.05 * (fr == 0))
            if bar % 4 == 3 and k == 3:  # 32nd-note roll
                for fr in np.arange(0, 1, 0.125):
                    mix.add(None, d["hat_c"], sub_time(tl, i, float(fr), sw), 0.15 + 0.1 * fr)
            if k == 0:
                root = [45, 41, 43, 40][(bar // 2) % 4]
                mix.add(None, saw_note(sr, mtof(root - 12), 0.8, cutoff=400, dec=0.6), tl[i], 0.55, ducked=True)
    return mix.finish(duck=0.2, wet=0.1), sr, tl, 4


def make_A3(sr=44100):
    n_beats = 4 * 84
    tl = walk_timeline(96.0, 0.9, n_beats, 0.4, seed=103)
    secs = tl[-1] + 3.0
    mix, d, rng = Mix(sr, secs), drums_for(sr, "band"), np.random.default_rng(104)
    jit = 12.0
    for i in range(n_beats):
        k = i % 4
        t_ = lambda fr, sw=0.5: sub_time(tl, i, fr, sw) + rng.normal(0, jit / 1000)  # noqa: E731
        if k in (0, 2):
            mix.add(None, d["kick"], t_(0.0), 0.8 + 0.1 * rng.random())
        if k in (1, 3):
            mix.add(None, d["snare"], t_(0.0), 0.7 + 0.2 * rng.random())
        for fr in (0.0, 0.5):
            mix.add(None, d["hat_c"], t_(fr, 0.53), 0.2 + 0.1 * rng.random())
        if k == 0:
            root = [43, 48, 45, 50][(i // 8) % 4]
            mix.add(None, saw_note(sr, mtof(root - 12), 0.4, cutoff=500, dec=0.4), t_(0.0), 0.5, ducked=True)
        if k in (0, 2) and (i // 4) % 2 == 0:
            ch = [[55, 59, 62], [60, 64, 67], [57, 60, 64], [62, 66, 69]][(i // 8) % 4]
            for m in ch:
                mix.add(None, saw_note(sr, mtof(m), 0.3, cutoff=1800, dec=0.2), t_(0.5, 0.55), 0.18, ducked=True)
    return mix.finish(duck=0.0, wet=0.2, floor_db=-60), sr, tl, 4


def make_A4(sr=48000):
    pad_s = 45.0
    n_beats = 4 * 28
    tl = constant_timeline(100.0, n_beats, pad_s + 0.5)
    secs = tl[-1] + 3.0
    mix, d = Mix(sr, secs), drums_for(sr, "electro")
    chords = [[57, 60, 64], [53, 57, 60], [55, 59, 62], [52, 55, 59]]
    t, ci = 0.0, 0
    while t < secs - 6:
        mix.add(None, pad_chord(sr, [mtof(m) for m in chords[ci % 4]], 7.0, attack=2.5, release=3.0), t, 1.0, ducked=True)
        t += 6.0
        ci += 1
    for i in range(n_beats):
        k = i % 4
        mix.add(None, d["kick"], tl[i], 0.9) if k in (0, 2) else None
        if k in (1, 3):
            mix.add(None, d["snare"], tl[i], 0.7)
        mix.add(None, d["hat_c"], sub_time(tl, i, 0.5), 0.25)
        if k == 0:
            mix.add(None, saw_note(sr, mtof([38, 41, 43, 36][(i // 4) % 4]), 0.35, cutoff=500), tl[i], 0.5, ducked=True)
    return mix.finish(duck=0.0, wet=0.2), sr, tl, 4


def make_A5(sr=48000):
    change_beat = 32 * 4  # abrupt change at start of bar 33
    n_beats = 64 * 4
    tl = step_timeline(120.0, 128.0, change_beat, n_beats, 0.3)
    secs = tl[-1] + 4.0
    mix, d = Mix(sr, secs), drums_for(sr, "electro")
    for i in range(n_beats):
        k = i % 4
        if k in (0, 2) or (k == 3 and (i // 4) % 2):
            mix.add(None, d["kick"], tl[i], 0.9)
            mix.kick_idx.append(int(round(tl[i] * sr)))
        if k in (1, 3):
            mix.add(None, d["clap"], tl[i], 0.55)
        mix.add(None, d["hat_c"], sub_time(tl, i, 0.5), 0.25)
        if k == 0:
            r = [45, 43, 41, 43][(i // 4) % 4]
            mix.add(None, saw_note(sr, mtof(r - 12), 0.45, cutoff=700), tl[i], 0.5, ducked=True)
            mix.add(None, pad_chord(sr, [mtof(m) for m in [r + 12, r + 15, r + 19]], 1.8), tl[i], 0.8, ducked=True)
    return mix.finish(duck=0.4), sr, tl, 4


def make_A6(sr=44100):
    n_beats = 2 * 70  # 70 bars, 2 beats/bar, dotted quarter = 70
    tl = constant_timeline(70.0, n_beats, 0.4)
    secs = tl[-1] + 3.0
    mix = Mix(sr, secs)
    low, high, slap = membrane(sr, 95, 0.6, 0.25), membrane(sr, 210, 0.45, 0.12, seed=5), membrane(sr, 340, 0.3, 0.06, 0.4, seed=6)
    pat = {0: [(0, low, 0.9), (1 / 3, slap, 0.4), (2 / 3, high, 0.5)],
           1: [(0, high, 0.7), (1 / 3, slap, 0.4), (2 / 3, low, 0.6)]}
    for i in range(n_beats):
        for frac, s, g in pat[i % 2]:
            mix.add(None, s, sub_time(tl, i, frac), g)
        if i % 2 == 0:
            r = [50, 45, 47, 43][(i // 8) % 4]
            for m in (r, r + 7, r + 12):
                mix.add(None, saw_note(sr, mtof(m), 0.7, cutoff=1500, dec=0.5), tl[i], 0.18, ducked=True)
    return mix.finish(duck=0.0, wet=0.15), sr, tl, 2


def make_A7(sr=44100):
    n_beats = 384
    tl = constant_timeline(128.0, n_beats, 0.37)
    secs = tl[-1] + 3.0
    mix, d = Mix(sr, secs), drums_for(sr, "house2")
    for i in range(n_beats):
        k, bar = i % 4, i // 4
        mix.add(None, d["kick"], tl[i], 0.95)
        mix.kick_idx.append(int(round(tl[i] * sr)))
        mix.add(None, d["hat_o"], sub_time(tl, i, 0.5), 0.22)
        if k in (1, 3):
            mix.add(None, d["clap"], tl[i], 0.45)
        if bar >= 8:
            mix.add(None, d["hat_c"], sub_time(tl, i, 0.75), 0.15)
            r = [46, 44, 41, 43][(bar // 2) % 4]
            mix.add(None, saw_note(sr, mtof(r - 12), 0.2, cutoff=650), sub_time(tl, i, 0.5), 0.5, ducked=True)
        if bar >= 16 and k == 0 and bar % 2 == 0:
            r = [46, 44, 41, 43][(bar // 2) % 4]
            mix.add(None, pad_chord(sr, [mtof(r + 12), mtof(r + 15), mtof(r + 19)], 3.7), tl[i], 0.7, ducked=True)
    return mix.finish(duck=0.5), sr, tl, 4


SUBTYPE = {"A1": "PCM_24", "A2": "PCM_16", "A4": "PCM_24", "A5": "PCM_24", "A6": "PCM_16", "A7": "PCM_24"}

# ------------------------------------------------------------------- MIDI clips
TAIL_S = 0.6


def _drum_pattern(pm_inst, bpm, bars, rng, ghost=True, open_hat=True):
    spb = 60.0 / bpm
    for bar in range(bars):
        for step in range(16):
            t = (bar * 16 + step) * spb / 4
            if step in (0, 10) or (step == 7 and bar % 2):
                pm_inst.notes.append(pretty_midi.Note(int(100 + rng.integers(0, 20)), 36, t, t + 0.1))
            if step in (4, 12):
                pm_inst.notes.append(pretty_midi.Note(int(105 + rng.integers(0, 18)), 38, t, t + 0.1))
            elif ghost and step in (7, 15) and rng.random() < 0.6:
                pm_inst.notes.append(pretty_midi.Note(int(30 + rng.integers(0, 12)), 38, t, t + 0.1))
            if step % 2 == 0:
                if open_hat and step == 14:
                    pm_inst.notes.append(pretty_midi.Note(90, 46, t, t + 0.3))
                else:
                    pm_inst.notes.append(pretty_midi.Note(int(70 + rng.integers(0, 30)), 42, t, t + 0.05))


def make_midi(pid, seed_off=0):
    rng = np.random.default_rng({"P1": 201, "P2": 202, "P3": 203, "P4": 204}[pid] + seed_off)
    cfg = {"P1": (120, 2), "P2": (100, 4), "P3": (90, 8), "P4": (124, 8)}[pid]
    bpm, bars = cfg
    spb = 60.0 / bpm
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
    if pid in ("P1", "P2", "P4"):
        _drum_pattern(drums, bpm, bars, rng)
        pm.instruments.append(drums)
    if pid in ("P2", "P4"):
        bass = pretty_midi.Instrument(program=33, name="bass")
        roots = [40, 43, 38, 41]
        for bar in range(bars):
            r = roots[(bar // (1 if pid == "P2" else 2)) % 4]
            for st, dur, off in [(0, 3, 0), (3, 2, 12), (6, 2, 0), (10, 3, 7), (13, 2, 0)]:
                t = (bar * 16 + st) * spb / 4
                bass.notes.append(pretty_midi.Note(int(90 + rng.integers(0, 15)), r + off, t, t + dur * spb / 4 * 0.9))
        pm.instruments.append(bass)
    if pid == "P3":
        piano = pretty_midi.Instrument(program=0, name="piano")
        chords = [[48, 52, 55], [45, 48, 52], [41, 45, 48], [43, 47, 50]]
        mel = [72, 74, 76, 79, 76, 74, 72, 67]
        for bar in range(bars):
            t = bar * 4 * spb
            for m in chords[bar % 4]:
                piano.notes.append(pretty_midi.Note(70, m, t, t + 4 * spb * 0.95))
            for j in range(4):
                tt = t + j * spb
                pitch = mel[(bar * 4 + j) % len(mel)] + (2 if bar % 4 == 3 and j == 3 else 0)
                piano.notes.append(pretty_midi.Note(int(85 + rng.integers(0, 20)), pitch, tt, tt + spb * 0.85))
        pm.instruments.append(piano)
    if pid == "P4":
        pad = pretty_midi.Instrument(program=89, name="pad")
        lead = pretty_midi.Instrument(program=80, name="lead")
        arp = pretty_midi.Instrument(program=81, name="arp")
        chords = [[57, 60, 64], [53, 57, 60], [55, 59, 62], [52, 55, 59]]
        for bar in range(bars):
            t = bar * 4 * spb
            for m in chords[(bar // 2) % 4]:
                pad.notes.append(pretty_midi.Note(60, m, t, t + 4 * spb))
            for j in range(16):
                tt = t + j * spb / 4
                arp.notes.append(pretty_midi.Note(70, chords[(bar // 2) % 4][j % 3] + 12, tt, tt + spb / 4 * 0.8))
            for st, p in [(0, 76), (4, 79), (8, 81), (12, 79)]:
                tt = t + st * spb / 4
                lead.notes.append(pretty_midi.Note(95, p - (0 if bar % 2 == 0 else 2), tt, tt + spb * 0.9))
        pm.instruments += [pad, lead, arp]
    return pm, bpm, bars


def render_midi(pm, sr, secs, pid):
    mix = Mix(sr, secs)
    d = dict(kick=kick(sr, f0=58, f1=130, dec=0.26), snare=snare(sr, tone=205, bp=2600, dec=0.14, seed=31),
             hc=hat(sr, hp=7000, dec=0.04, seed=32), ho=hat(sr, hp=6500, dec=0.26, seed=33))
    for inst in pm.instruments:
        for n in inst.notes:
            vel = n.velocity / 127.0
            if inst.is_drum:
                s = {36: d["kick"], 38: d["snare"], 42: d["hc"], 46: d["ho"]}[n.pitch]
                mix.add(None, s, n.start, vel ** 1.3 * 1.2)
                continue
            dur = n.end - n.start
            f = mtof(n.pitch)
            if inst.program == 33:
                s = saw_note(sr, f, dur, cutoff=550, dec=0.25)
            elif inst.program == 0:
                s = saw_note(sr, f, dur, cutoff=2500, dec=0.5, nh=12) * 0.8
            elif inst.program == 89:
                s = pad_chord(sr, [f], dur, attack=0.25, release=0.3)
                mix.add(None, s, n.start, vel * 1.2)
                continue
            elif inst.program == 80:
                s = saw_note(sr, f, dur, cutoff=3500, dec=0.8)
            else:
                s = saw_note(sr, f, dur, cutoff=2500, dec=0.08)
            mix.add(None, s, n.start, vel * 0.7)
    return mix.finish(duck=0.0, wet=0.18 if pid == "P4" else 0.06, floor_db=-80)


# ------------------------------------------------------------------------ driver
A_CLIPS = {"A1": make_A1, "A2": make_A2, "A3": make_A3, "A4": make_A4, "A5": make_A5, "A6": make_A6, "A7": make_A7}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def build(only=None):
    AUDIO.mkdir(exist_ok=True)
    REFS.mkdir(exist_ok=True)
    manifest = {}
    notes = {
        "A1": "House 4-on-the-floor, 124.000 BPM constant, 16-bar sections incl. drumless breakdowns (boring-part candidates).",
        "A2": "Hip-hop 90 BPM, half-time snare on beat 3, 16th/32nd hat rolls, 55% swing.",
        "A3": "Live-band feel: tempo random walk 96 +/-4 BPM, 12 ms hit jitter; MP3 192k; beats only (no downbeats in reference).",
        "A4": "45 s ambient pad then a beat at 100 BPM; annotations start where the beat starts.",
        "A5": "Electronic 120->128 BPM abrupt change at bar 33.",
        "A6": "6/8 folk-pop, dotted quarter = 70, dholak-like membrane hits, 2 beats per bar.",
        "A7": "House 128.000 BPM, different kick from A1.",
    }
    ext = {"A1": "wav", "A2": "wav", "A3": "mp3", "A4": "flac", "A5": "wav", "A6": "wav", "A7": "wav"}
    for cid, fn in A_CLIPS.items():
        if only and cid not in only:
            continue
        print("building", cid, flush=True)
        Mix.jitter_ms = CLIP_JITTER_MS.get(cid, 0.0)
        x, sr, tl, bpb = fn()
        path = AUDIO / f"{cid}.{ext[cid]}"
        if ext[cid] == "mp3":
            sf.write(str(path), x, sr, format="MP3", bitrate_mode="CONSTANT", compression_level=0.0)
        elif ext[cid] == "flac":
            sf.write(str(path), x, sr, subtype=SUBTYPE[cid], format="FLAC")
        else:
            sf.write(str(path), x, sr, subtype=SUBTYPE[cid], format="WAV")
        ref = REFS / f"{cid}.beats"
        write_beats(ref, tl, bpb, with_pos=(cid != "A3"))
        manifest[cid] = dict(file=f"audio/{path.name}", kind="beats", beats=f"refs/{cid}.beats",
                             has_downbeats=(cid != "A3"), origin="SYNTHETIC", notes=notes[cid])
    for pid in ("P1", "P2", "P3", "P4"):
        if only and pid not in only:
            continue
        print("building", pid, flush=True)
        pm, bpm, bars = make_midi(pid)
        mid = REFS / f"{pid}.mid"
        pm.write(str(mid))
        sr = 44100
        secs = bars * 4 * 60.0 / bpm + TAIL_S
        x = render_midi(pm, sr, secs, pid)
        sf.write(str(AUDIO / f"{pid}.wav"), x, sr, subtype="PCM_16")
        manifest[pid] = dict(file=f"audio/{pid}.wav", kind="midi" if pid != "P4" else "none",
                             midi=f"refs/{pid}.mid" if pid != "P4" else None, bpm=bpm, bars=bars,
                             origin="SYNTHETIC", notes="MIDI rendered by testpack numpy renderer (no SoundFont available)")
    if not only:
        (HERE / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
        hashes = {p.name: sha(p) for p in sorted(AUDIO.iterdir()) + sorted(REFS.iterdir())}
        (HERE / "HASHES.txt").write_text("\n".join(f"{k}  {v}" for k, v in hashes.items()) + "\n")
        (HERE / "SOURCES.md").write_text(
            "# Test pack sources\n\nAll clips are SYNTHETIC, generated by `build_synthetic.py` with fixed seeds "
            "(no external audio, no licence issues).\n\n"
            + "\n".join(f"- **{k}**: {v['notes']}" for k, v in manifest.items())
            + "\n\nThe real Soundverse pack was not attached; drop real files in and edit `manifest.yaml` "
            "(set `origin: REAL`). No REAL clips are included.\n")
    print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    build(set(a.only.split(",")) if a.only else None)
