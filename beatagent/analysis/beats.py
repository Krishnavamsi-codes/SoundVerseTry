"""Beat This! wrapper (+ librosa baseline). PLAN 5.2."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from beatagent.audio_io import AudioDoc, analysis_mono

FRAME_RATE = 50.0  # Beat This! frames per second
_MODELS: dict = {}


@dataclass
class RawBeats:
    beats: np.ndarray
    downbeats: np.ndarray
    beat_prob: np.ndarray  # per-frame sigmoid(beat logit), 50 fps
    downbeat_prob: np.ndarray
    runtime_s: float
    tracker: str = "beat_this final0 (cpu)"
    extra: dict = field(default_factory=dict)

    def activation_at(self, t: np.ndarray, half_window_frames: int = 2) -> np.ndarray:
        """Max beat probability within +/-N frames around each time."""
        n = len(self.beat_prob)
        out = np.zeros(len(t))
        for k, tt in enumerate(t):
            c = int(round(tt * FRAME_RATE))
            a, b = max(0, c - half_window_frames), min(n, c + half_window_frames + 1)
            out[k] = self.beat_prob[a:b].max() if b > a else 0.0
        return out


def _models(checkpoint: str):
    if checkpoint not in _MODELS:
        from beat_this.inference import Audio2Beats, Audio2Frames
        a2f = Audio2Frames(checkpoint_path=checkpoint, device="cpu")
        a2b = Audio2Beats(checkpoint_path=checkpoint, device="cpu", dbn=False)
        _MODELS[checkpoint] = (a2f, a2b)
    return _MODELS[checkpoint]


def track_beats(doc: AudioDoc, checkpoint: str = "final0") -> RawBeats:
    """Raw beats/downbeats on the ORIGINAL file timeline (Beat This! works at 22.05 kHz,
    which does not shift time)."""
    import torch
    t0 = time.time()
    a2f, a2b = _models(checkpoint)
    mono, sr = analysis_mono(doc, 22050)
    bl, dl = a2f(mono, sr)
    beats, downbeats = a2b.frames2beats(bl, dl)
    bp = torch.sigmoid(bl).cpu().numpy()
    dp = torch.sigmoid(dl).cpu().numpy()
    return RawBeats(np.asarray(beats, float), np.asarray(downbeats, float), bp, dp, time.time() - t0,
                    tracker=f"beat_this {checkpoint} (cpu)")


def librosa_baseline(doc: AudioDoc) -> tuple[np.ndarray, float, float]:
    """librosa beat_track baseline (beats only). Returns (beats, tempo, runtime)."""
    import librosa
    t0 = time.time()
    mono, sr = analysis_mono(doc, 22050)
    tempo, frames = librosa.beat.beat_track(y=mono, sr=sr, units="frames")
    beats = librosa.frames_to_time(frames, sr=sr)
    return np.asarray(beats, float), float(np.atleast_1d(tempo)[0]), time.time() - t0
