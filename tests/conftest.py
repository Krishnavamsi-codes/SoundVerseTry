import numpy as np
import pytest

from beatagent.analysis import grid as G
from beatagent.analysis.grid_model import Track
from beatagent.audio_io import AudioDoc
from beatagent.edit.engine import State


def make_state(n_beats=64, bpm=120.0, sr=44100, t0=0.25, bpb=4, pickup=0, times=None, subtype="PCM_24",
               tail_s=0.4, channels=1):
    """Click-track state: one impulse per beat with a distinct amplitude identifying the beat."""
    if times is None:
        times = t0 + np.arange(n_beats) * 60.0 / bpm
    times = np.asarray(times)
    n_beats = len(times)
    n = int(round(times[-1] * sr)) + int(tail_s * sr) + int(60.0 / bpm * sr)
    x = np.zeros((n, channels), np.float32)
    samples = np.round(times * sr).astype(int)
    for i, s in enumerate(samples):
        x[s, :] = 0.05 + 0.9 * (i + 1) / (n_beats + 1)
    is_down = np.zeros(n_beats, bool)
    is_down[pickup::bpb] = True
    track = Track(file="click.wav", duration_s=n / sr, sample_rate=sr, channels=channels, subtype=subtype)
    g = G.assemble_grid(times, is_down, ["detected"] * n_beats, bpb, track, sr)
    doc = AudioDoc(x, sr, subtype, "WAV", channels, None)
    return State(doc, g)


def impulse_amps(state):
    """Amplitude at each grid beat sample."""
    x = state.audio.samples[:, 0]
    return np.array([x[b.sample] for b in state.grid.beats])


@pytest.fixture
def click_state():
    return make_state()
