"""High-resolution onset envelopes (hop 128) for phase refinement. PLAN 5.3 step 7."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt

from beatagent.audio_io import AudioDoc

HOP = 128


@dataclass
class Envelope:
    values: np.ndarray
    times: np.ndarray  # seconds on the original timeline
    band: str

    def at(self, t):
        return np.interp(t, self.times, self.values, left=0.0, right=0.0)


def _full_band(mono, sr):
    import librosa
    env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=HOP, n_fft=512, n_mels=64, center=True)
    times = np.arange(len(env)) * HOP / sr
    return env, times


def _low_band(mono, sr, fc=150.0):
    sos = butter(4, fc, btype="low", fs=sr, output="sos")
    x = np.abs(sosfiltfilt(sos, mono))
    w = max(3, int(0.003 * sr)) | 1
    x = np.convolve(x, np.hanning(w) / np.hanning(w).sum(), mode="same")
    e = x[::HOP]
    d = np.maximum(0.0, np.diff(e, prepend=e[0]))
    times = (np.arange(len(e)) - 0.5) * HOP / sr
    return d, times


def envelope(doc: AudioDoc, band: str) -> Envelope:
    mono = doc.samples.mean(axis=1).astype(np.float64)
    if band == "low":
        v, t = _low_band(mono, doc.sr)
    elif band == "full":
        v, t = _full_band(mono.astype(np.float32), doc.sr)
    else:
        raise ValueError(band)
    v = v / (np.percentile(v, 99.5) + 1e-12)
    return Envelope(v, t, band)


def best_band(envs: dict[str, Envelope], grid_times: np.ndarray) -> str:
    """Pick the band whose envelope has the highest contrast at the grid beats."""
    best, score = "full", -1.0
    for name, e in envs.items():
        mean = e.values.mean() + 1e-12
        c = float(np.mean(e.at(grid_times)) / mean)
        if c > score:
            best, score = name, c
    return best
