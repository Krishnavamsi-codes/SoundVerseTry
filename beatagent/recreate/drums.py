"""Multi-label drum hit detection from band envelopes (PLAN 8.1 step 3).

kick: 30-150 Hz; snare: 150-400 Hz body AND 1.5-5 kHz noise (both required); hat: > 7 kHz.
Thresholds live in drum_params.json, calibrated on *dev renders* (evals/calibrate_drums.py), never on the eval clips.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

PARAMS_PATH = Path(__file__).with_name("drum_params.json")
DEFAULTS = {"k_kick": 3.0, "k_snare": 3.0, "k_hat": 3.0, "kick_snare_ratio": 1.5, "hat_snare_ratio": 1.2, "open_decay_s": 0.12,
            "min_gap_s": 0.04, "t_off_s": 0.0, "local_win_s": 0.0, "floor_frac": 0.08}
N_FFT, HOP = 2048, 128
GM = {"kick": 36, "snare": 38, "hat_closed": 42, "hat_open": 46}


def load_params() -> dict:
    p = dict(DEFAULTS)
    if PARAMS_PATH.exists():
        p.update(json.loads(PARAMS_PATH.read_text()))
    return p


@dataclass
class Hit:
    t: float
    instrument: str  # kick | snare | hat_closed | hat_open
    velocity: int
    decay_s: float = 0.0


_STFT_CACHE: dict = {}


def _stft_mag(x: np.ndarray, sr: int):
    key = (hash(np.ascontiguousarray(x[::397]).tobytes()), len(x), sr)
    if key in _STFT_CACHE:
        return _STFT_CACHE[key]
    r = _stft_mag_uncached(x, sr)
    if len(_STFT_CACHE) > 8:
        _STFT_CACHE.clear()
    _STFT_CACHE[key] = r
    return r


def _stft_mag_uncached(x: np.ndarray, sr: int):
    win = np.hanning(N_FFT).astype(np.float32)
    n = 1 + len(x) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    xp = np.pad(x, (N_FFT // 2, N_FFT)).astype(np.float32)
    frames = xp[idx] * win
    mag = np.abs(np.fft.rfft(frames, axis=1))
    return mag, np.fft.rfftfreq(N_FFT, 1 / sr)


def band_env(mag, freqs, lo, hi):
    sel = (freqs >= lo) & (freqs < hi)
    return mag[:, sel].sum(axis=1)


def _flux(env: np.ndarray) -> np.ndarray:
    le = np.log1p(env * 50.0 / (env.max() + 1e-9) * 20.0)
    d = np.maximum(0, np.diff(le, prepend=le[0]))
    return np.convolve(d, np.ones(3) / 3, mode="same")


def _pick(flux: np.ndarray, sr: int, k: float, gap_s: float, local_win_s: float = 0.0, floor_frac: float = 0.08) -> np.ndarray:
    """Peak picking on a flux curve. local_win_s > 0: threshold = windowed median + k * MAD over that window, so a
    quiet (ghost) hit in a quiet passage still crosses it; 0 = one global threshold. The floor (fraction of the
    strongest event) is what suppresses weak hits in loud material, so it is tunable."""
    if local_win_s > 0:
        from scipy.ndimage import median_filter
        w = int(local_win_s * sr / HOP) | 1
        med = median_filter(flux, size=w, mode="nearest")
        mad = median_filter(np.abs(flux - med), size=w, mode="nearest") + 1e-9
        thr = med + k * 1.4826 * mad
    else:
        med = np.median(flux)
        mad = np.median(np.abs(flux - med)) + 1e-9
        thr = med + k * 1.4826 * mad
    thr = np.maximum(thr, floor_frac * flux.max())
    pk, _ = find_peaks(flux, height=thr, distance=max(1, int(gap_s * sr / HOP)))
    return pk


def _t(frame: int, sr: int, off: float = 0.0) -> float:
    return frame * HOP / sr + off  # off = calibrated detector latency compensation (flux peaks early with a 46 ms window)


def _window_energy(env, f0, a_s, b_s, sr):
    a, b = int(f0 + a_s * sr / HOP), int(f0 + b_s * sr / HOP) + 1
    return float(env[max(0, a):max(a + 1, b)].mean())


def _decay_s(x: np.ndarray, sr: int, t: float, max_s: float = 0.5) -> float:
    """Time for the short-time RMS to fall 20 dB below its peak after the onset."""
    a = int(t * sr)
    seg = x[a:a + int(max_s * sr)]
    if len(seg) < 64:
        return 0.0
    w = int(0.004 * sr)
    rms = np.sqrt(np.convolve(seg ** 2, np.ones(w) / w, mode="same")) + 1e-9
    pk = int(np.argmax(rms[: int(0.04 * sr) + 1]))
    thr = rms[pk] * 0.1
    below = np.where(rms[pk:] < thr)[0]
    return float((below[0] if len(below) else len(rms) - pk) / sr)


def detect_drums(x: np.ndarray, sr: int, params: dict | None = None) -> list[Hit]:
    P = {**load_params(), **(params or {})}
    PAD = 0.1  # leading silence so an onset at exactly t=0 produces spectral flux (no earlier frame exists)
    x = np.concatenate([np.zeros(int(PAD * sr), np.float32), x.astype(np.float32)])
    off = float(P.get('t_off_s', 0.0)) - PAD
    from scipy.signal import butter, sosfiltfilt
    xh = sosfiltfilt(butter(4, 7000, 'highpass', fs=sr, output='sos'), x).astype(np.float32) if sr > 16000 else x
    mag, fr = _stft_mag(x, sr)
    low, mid = band_env(mag, fr, 30, 150), band_env(mag, fr, 150, 400)
    noise, hi = band_env(mag, fr, 1500, 5000), band_env(mag, fr, 7000, min(sr / 2 - 100, 16000))
    gap = P["min_gap_s"]
    lw, ff = P["local_win_s"], P["floor_frac"]
    kick_f = _pick(_flux(low), sr, P["k_kick"], gap, lw, ff)
    snare_body = _pick(_flux(mid), sr, P["k_snare"], gap, lw, ff)
    snare_noise = _pick(_flux(noise), sr, P["k_snare"], gap, lw, ff)
    hat_f = _pick(_flux(hi), sr, P["k_hat"], gap, lw, ff)
    tol = int(0.025 * sr / HOP)
    snares = sorted({int(b) for b in snare_body if len(snare_noise) and np.min(np.abs(snare_noise - b)) <= tol})
    snare_set = np.array(snares, int)

    def near(a, s):
        return len(s) and np.min(np.abs(s - a)) <= tol

    hits: list[Hit] = []
    ref_pk = {"kick": max(low.max(), 1e-9), "snare": max(mid.max(), 1e-9), "hat": max(hi.max(), 1e-9)}

    def vel(env, f0, key):
        v = _window_energy(env, f0, 0.0, 0.03, sr) / ref_pk[key]
        return int(np.clip(round(127 * (np.log10(max(v, 1e-3)) + 3) / 3), 1, 127))

    for f0 in snares:
        hits.append(Hit(_t(f0, sr, off), "snare", vel(mid, f0, "snare"), _decay_s(x, sr, _t(f0, sr, off) + PAD)))
    for f0 in kick_f:
        if near(f0, snare_set):  # kick under a snare only if the low band clearly dominates the body band
            ratio = _window_energy(low, f0, 0.0, 0.04, sr) / (_window_energy(mid, f0, 0.0, 0.04, sr) + 1e-9)
            if ratio < P["kick_snare_ratio"]:
                continue
        hits.append(Hit(_t(f0, sr, off), "kick", vel(low, f0, "kick"), _decay_s(x, sr, _t(f0, sr, off) + PAD, 0.6)))
    for f0 in hat_f:
        if near(f0, snare_set):
            ratio = _window_energy(hi, f0, 0.0, 0.03, sr) / (_window_energy(noise, f0, 0.0, 0.03, sr) + 1e-9)
            if ratio < P["hat_snare_ratio"]:
                continue
        d = _decay_s(xh, sr, _t(f0, sr, off) + PAD, 0.6)
        hits.append(Hit(_t(f0, sr, off), "hat_open" if d > P["open_decay_s"] else "hat_closed", vel(hi, f0, "hat"), d))
    return sorted(hits, key=lambda h: h.t)
