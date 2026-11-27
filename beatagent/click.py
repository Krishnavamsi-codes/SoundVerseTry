"""Click audition renderer (PLAN 5.7). Each click starts exactly on the beat sample."""
from __future__ import annotations

import numpy as np

from beatagent.audio_io import AudioDoc
from beatagent.analysis.grid_model import Grid


def _click(sr, freq, dur, gain):
    n = int(sr * dur)
    t = np.arange(n) / sr
    return gain * np.sin(2 * np.pi * freq * t) * np.exp(-t / (dur / 5))


def click_track(grid: Grid, n_samples: int, sr: int) -> np.ndarray:
    out = np.zeros(n_samples, np.float32)
    beat_c, down_c = _click(sr, 1000, 0.025, 0.5), _click(sr, 2000, 0.035, 1.0)
    soft_c = _click(sr, 500, 0.025, 0.25)

    def put(c, t):
        i = int(round(t * sr))
        if 0 <= i < n_samples:
            m = min(len(c), n_samples - i)
            out[i:i + m] += c[:m]

    for t in grid.extrapolated_beats:
        put(soft_c, t)
    for b in grid.beats:
        put(down_c if b.is_downbeat else beat_c, b.time)
    return out


def render_click_audition(doc: AudioDoc, grid: Grid) -> tuple[AudioDoc, AudioDoc]:
    """Returns (mix, stereo_split): mix = original*0.7 + clicks; split = mono original L, clicks R."""
    clicks = click_track(grid, doc.n_samples, doc.sr)
    mix = doc.samples * 0.7 + clicks[:, None]
    peak = float(np.abs(mix).max())
    ceiling = 10 ** (-1 / 20)
    if peak > ceiling:
        mix = mix * (ceiling / peak)
    mono = doc.samples.mean(axis=1)
    split = np.stack([mono, clicks], axis=1)
    pk = float(np.abs(split).max())
    if pk > ceiling:
        split = split * (ceiling / pk)
    return doc.replace(mix.astype(np.float32)), doc.replace(split.astype(np.float32))
