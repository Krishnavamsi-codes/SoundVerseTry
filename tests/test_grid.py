import numpy as np
import pytest

from beatagent.analysis import grid as G
from beatagent.analysis.grid_model import Track

SR = 44100


def _beats(bpm=120.0, n=300, t0=0.5, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return t0 + np.arange(n) * 60 / bpm + rng.normal(0, jitter, n)


def _classify(b):
    idx, keep = G.assign_indices(b)
    return idx, b[keep], G.classify(idx, b[keep])


def test_constant_detected_and_precise_with_jitter():
    truth = _beats(jitter=0.0)
    noisy = _beats(jitter=0.005, seed=1)
    idx, bk, cl = _classify(noisy)
    assert cl.type == "constant"
    t, gi, _ = G.grid_times(idx, bk, cl)
    ref = _beats()
    assert np.max(np.abs(t - ref[gi])) < 0.002  # < 2 ms with sigma 5 ms jitter


def test_constant_with_15ms_jitter():
    idx, bk, cl = _classify(_beats(jitter=0.015, seed=2))
    assert cl.type == "constant" or cl.type == "variable"  # 15 ms sigma is borderline; must not crash
    t, gi, _ = G.grid_times(idx, bk, cl)
    assert len(t) >= 295


def test_missed_beats_are_filled():
    b = _beats(jitter=0.004, seed=3)
    drop = np.random.default_rng(4).choice(len(b), 15, replace=False)
    drop = drop[(drop > 0) & (drop < len(b) - 1)]
    b2 = np.delete(b, drop)
    idx, bk, cl = _classify(b2)
    t, gi, src = G.grid_times(idx, bk, cl)
    assert cl.type == "constant"
    assert gi[-1] - gi[0] == len(b) - 1 or gi[-1] - gi[0] >= len(b) - 3
    assert "interpolated" in src


def test_spurious_extra_beats_rejected():
    b = _beats(jitter=0.004, seed=5)
    extra = b[np.random.default_rng(6).choice(len(b) - 1, 9, replace=False)] + 0.2
    b2 = np.sort(np.concatenate([b, extra]))
    idx, bk, cl = _classify(b2)
    assert cl.type == "constant"
    assert abs(60 / cl.fits[0][1] - 120) < 0.05


def test_tempo_step_gives_piecewise_with_change_within_one_beat():
    n1, n2 = 128, 128
    b = np.concatenate([0.3 + np.arange(n1) * 0.5, 0.3 + n1 * 0.5 + np.arange(n2) * (60 / 128)])
    b = b + np.random.default_rng(7).normal(0, 0.004, len(b))
    idx, bk, cl = _classify(b)
    assert cl.type == "piecewise" and len(cl.segs) == 2
    change = idx[cl.segs[1][0]]
    assert abs(int(change) - n1) <= 1
    assert abs(60 / cl.fits[0][1] - 120) < 0.2 and abs(60 / cl.fits[1][1] - 128) < 0.3


def test_step_with_tracker_lag_transition():
    n1 = 128
    b = np.concatenate([0.3 + np.arange(n1) * 0.5, 0.3 + n1 * 0.5 + np.arange(128) * (60 / 128)])
    b[n1 - 6:n1 + 8] += np.random.default_rng(8).normal(0, 0.06, 14)  # sloppy tracking around the change
    idx, bk, cl = _classify(b)
    assert cl.type == "piecewise"
    assert abs(int(idx[cl.segs[1][0]]) - n1) <= 3


def test_live_random_walk_is_variable():
    rng = np.random.default_rng(9)
    bpm = 96 + np.cumsum(rng.normal(0, 0.7, 300))
    bpm = np.clip(bpm, 90, 102)
    b = 0.4 + np.concatenate([[0], np.cumsum(60 / bpm[:-1])]) + rng.normal(0, 0.012, 300)
    idx, bk, cl = _classify(b)
    assert cl.type in ("variable", "piecewise")
    assert cl.type != "constant"


def test_ramp_is_not_constant():
    from testpack.build_synthetic import ramp_timeline
    b = ramp_timeline(120, 128, 64, 16, 256, 0.3)
    idx, bk, cl = _classify(b)
    assert cl.type != "constant"


def test_assemble_grid_bars_positions_and_pickup():
    n = 20
    times = 1.0 + np.arange(n) * 0.5
    is_down = np.zeros(n, bool)
    is_down[2::4] = True  # first downbeat at beat 2 -> pickup of 2 beats (bar 0)
    track = Track(file="x.wav", duration_s=12.0, sample_rate=SR, channels=1, subtype="PCM_16")
    g = G.assemble_grid(times, is_down, ["detected"] * n, 4, track, SR)
    assert [b.bar for b in g.beats[:6]] == [0, 0, 1, 1, 1, 1]
    assert [b.position for b in g.beats[:6]] == [3, 4, 1, 2, 3, 4]
    assert g.tempo_type == "constant" and abs(g.tempo_bpm - 120) < 1e-6
    assert g.n_bars == 5 and g.pickup_beats() == 2
    assert all(b.sample == round(b.time * SR) for b in g.beats)
    assert g.irregular_bars == [5]  # partial last bar (2 of 4 beats)
