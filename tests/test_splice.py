import numpy as np

from beatagent.edit import ops as O
from beatagent.edit.checks import click_scores
from beatagent.edit.engine import apply_op
from tests.conftest import make_state


def _tonal_state(sr=44100, n_beats=64):
    s = make_state(n_beats=n_beats, sr=sr)
    t = np.arange(s.audio.n_samples) / sr
    # two unrelated sines in alternating bars so every splice joins uncorrelated material
    bar = (t / 2.0).astype(int)
    x = np.where(bar % 2 == 0, np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 330.7 * t + 1.3)) * 0.4
    s.audio.samples[:, 0] = x.astype(np.float32)
    return s


def test_splices_click_free_and_length_exact():
    s = _tonal_state()
    ap = apply_op(O.Move(range=O.Absolute(unit="bar", start=3, end=3), to=O.Position(unit="bar", index=1)), s)
    assert ap.state.audio.n_samples == ap.expected_len
    scores = click_scores(ap.state.audio, ap.splices)
    assert len(scores) == len(ap.splices) >= 2
    assert max(scores) < 3.0, scores
    ap2 = apply_op(O.Repeat(range=O.Absolute(unit="bar", start=2, end=3), total_plays=3), s)
    assert max(click_scores(ap2.state.audio, ap2.splices)) < 3.0


def test_naive_hard_cut_would_be_flagged():
    s = _tonal_state()
    x = s.audio.samples[:, 0]
    sr = s.audio.sr
    a, b = int(2.0 * sr), int(7.3 * sr)
    cut = np.concatenate([x[:a], x[b:]])
    from beatagent.audio_io import AudioDoc
    doc = AudioDoc(cut[:, None].astype(np.float32), sr, "PCM_24", "WAV", 1)
    assert max(click_scores(doc, [a])) > 3.0  # sanity: the detector does detect hard cuts
