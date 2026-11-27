"""Section candidates for subjective requests like "chop out the boring part" (PLAN 6.6 get_sections).
Code computes candidates from per-bar RMS, spectral-flux novelty and onset density; the LLM only
presents them and asks which one to remove. Nothing is edited here."""
from __future__ import annotations

import numpy as np

from beatagent.analysis.grid_model import Grid
from beatagent.audio_io import AudioDoc

MIN_BARS = 8


def bar_features(doc: AudioDoc, grid: Grid) -> list[dict]:
    import librosa
    sr = doc.sr
    mono = doc.samples.mean(axis=1)
    starts = grid.bar_starts()
    ends = starts[1:] + [grid.n_beats]
    S = np.abs(librosa.stft(mono, n_fft=1024, hop_length=512)) + 1e-9
    flux_t = np.maximum(0, np.diff(np.log(S), axis=1)).mean(axis=0)  # per-frame novelty
    frame_t = librosa.frames_to_time(np.arange(len(flux_t)) + 1, sr=sr, hop_length=512)
    onset_env = librosa.onset.onset_strength(y=mono, sr=sr, hop_length=512)
    peaks = librosa.util.peak_pick(onset_env, pre_max=3, post_max=3, pre_avg=5, post_avg=5, delta=0.5 * onset_env.std(),
                                   wait=4)
    peak_t = librosa.frames_to_time(peaks, sr=sr, hop_length=512)
    out = []
    for k, (a, b) in enumerate(zip(starts, ends)):
        t0 = grid.beats[a].time
        t1 = grid.beats[b].time if b < grid.n_beats else doc.duration_s
        i0, i1 = int(t0 * sr), int(t1 * sr)
        seg = mono[i0:i1]
        rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-9) if len(seg) else 1e-9
        m = (frame_t >= t0) & (frame_t < t1)
        flux = float(flux_t[m].mean()) if m.any() else 0.0
        dens = float(np.sum((peak_t >= t0) & (peak_t < t1)) / max(t1 - t0, 1e-3))
        out.append({"bar": k + 1, "rms_db": 20 * np.log10(rms), "flux": flux, "onset_density": dens})
    return out


def find_sections(doc: AudioDoc, grid: Grid, max_candidates: int = 4) -> list[dict]:
    """Contiguous runs (>= 8 bars) of low energy / low novelty, starting on an 8-bar phrase boundary."""
    feats = bar_features(doc, grid)
    if len(feats) < MIN_BARS:
        return []
    rms = np.array([f["rms_db"] for f in feats])
    flux = np.array([f["flux"] for f in feats])
    dens = np.array([f["onset_density"] for f in feats])
    rms_ref, flux_ref, dens_ref = np.median(rms), np.median(flux), np.median(dens)
    # a bar is "boring" if clearly quieter than typical, or low in novelty AND onset density
    boring = (rms < rms_ref - 1.5) | ((flux < 0.8 * flux_ref) & (dens < 0.7 * dens_ref))
    cands, i, n = [], 0, len(feats)
    while i < n:
        if not boring[i]:
            i += 1
            continue
        j = i
        while j < n and boring[j]:
            j += 1
        # snap the run to 8-bar phrase boundaries that fit inside it
        s = i + (-i) % 8
        e = j - ((j - s) % 8) if j > s else s
        if e - s >= MIN_BARS:
            idx = slice(s, e)
            cands.append({
                "start_bar": s + 1, "end_bar": e, "n_bars": e - s,
                "start_s": round(grid.beats[grid.bar_starts()[s]].time, 3),
                "end_s": round(grid.beats[grid.bar_starts()[e]].time if e < len(feats) else doc.duration_s, 3),
                "rms_db_vs_track_median": round(float(rms[idx].mean() - rms_ref), 1),
                "onset_density_vs_median": round(float(dens[idx].mean() / (dens_ref + 1e-9)), 2),
                "novelty_vs_median": round(float(flux[idx].mean() / (flux_ref + 1e-9)), 2),
            })
        i = j
    cands.sort(key=lambda c: (c["rms_db_vs_track_median"], -c["n_bars"]))
    return cands[:max_candidates]
