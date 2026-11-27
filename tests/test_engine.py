import numpy as np
import pytest

from beatagent.edit import ops as O
from beatagent.edit.engine import PRE_S, apply_op
from beatagent.edit.resolve import EditError, NeedsClarification
from tests.conftest import impulse_amps, make_state

A = lambda u, s, e=None: O.Absolute(unit=u, start=s, end=e)  # noqa: E731


def check_consistent(before, ap, expect_amps):
    st = ap.state
    amps = impulse_amps(st)
    assert len(amps) == len(expect_amps)
    assert np.allclose(amps, expect_amps, atol=2e-7), "impulses must land exactly on the new grid beat samples"
    assert st.audio.n_samples == ap.expected_len  # length exact: sum of segment lengths
    assert all(b.sample == round(b.time * st.audio.sr) for b in st.grid.beats)


def test_repeat_twice(click_state):
    s = click_state
    a = impulse_amps(s)
    ap = apply_op(O.Repeat(range=A("beat", 16, 32), total_plays=2), s)
    exp = np.concatenate([a[:32], a[16:32], a[32:]])
    check_consistent(s, ap, exp)
    assert ap.state.grid.n_beats == s.grid.n_beats + 16
    assert ap.state.grid.n_bars == s.grid.n_bars + 4
    d = ap.state.audio.n_samples - s.audio.n_samples
    one_beat = s.grid.beats[32].sample - s.grid.beats[16].sample
    assert d == one_beat  # +16 beats exactly (the segment's length in samples)
    assert abs(d / s.audio.sr - 16 * 0.5) < 2e-5
    assert len(ap.splices) == 1  # [0,32) + [16,64): the copy continues contiguously into the tail


def test_repeat_four_total_plays_of_bars(click_state):
    s = click_state
    a = impulse_amps(s)
    ap = apply_op(O.Repeat(range=O.FromStart(unit="bar", count=4), total_plays=4), s)
    assert ap.state.grid.n_bars == s.grid.n_bars + 12
    exp = np.concatenate([a[:16]] * 4 + [a[16:]])
    check_consistent(s, ap, exp)


def test_remove_keep_move_copy(click_state):
    s = click_state
    a = impulse_amps(s)
    check_consistent(s, apply_op(O.Remove(range=A("bar", 5)), s), np.concatenate([a[:16], a[20:]]))
    check_consistent(s, apply_op(O.KeepOnly(range=A("beat", 8, 16)), s), a[8:16])
    check_consistent(s, apply_op(O.Move(range=A("bar", 3, 4), to=O.Position(unit="beat", index=0)), s),
                     np.concatenate([a[8:16], a[:8], a[16:]]))
    check_consistent(s, apply_op(O.Move(range=A("bar", 1, 2), to=O.Position(unit="bar", index=6, side="before")), s),
                     np.concatenate([a[8:20], a[:8], a[20:]]))
    check_consistent(s, apply_op(O.Copy(range=A("bar", 3), to=O.Position(unit="beat", index=-1)), s),
                     np.concatenate([a, a[8:12]]))


def test_remove_from_start_keeps_pre_roll_lead_in(click_state):
    s = click_state
    ap = apply_op(O.Remove(range=A("beat", 0, 8)), s)
    st = ap.state
    assert st.grid.n_beats == s.grid.n_beats - 8
    pre = int(round(PRE_S * s.audio.sr))
    assert st.grid.beats[0].sample == pre
    assert st.audio.n_samples == ap.expected_len


def test_bar_alignment_warning(click_state):
    ap = apply_op(O.Remove(range=A("beat", 0, 6)), click_state)
    assert any("not bar-aligned" in n for n in ap.notes)
    ap2 = apply_op(O.Remove(range=A("beat", 8, 16)), click_state)
    assert not any("not bar-aligned" in n for n in ap2.notes)


def test_fade_out_end_and_clarification(click_state):
    s = click_state
    # put a constant tone so the fade is visible
    s.audio.samples[:] += 0.2
    ap = apply_op(O.Fade(range=O.FromEnd(unit="beat", count=8), direction="out"), s)
    assert ap.state.audio.n_samples == s.audio.n_samples
    assert ap.state.grid.n_beats == s.grid.n_beats
    assert abs(float(ap.state.audio.samples[-1, 0])) < 1e-6
    with pytest.raises(NeedsClarification):
        apply_op(O.Fade(range=A("beat", 8, 16), direction="out"), s)
    with pytest.raises(NeedsClarification):
        apply_op(O.Fade(range=A("beat", 8, 16), direction="in"), s)


def test_fade_in_first_bars(click_state):
    s = click_state
    s.audio.samples[:] += 0.2
    ap = apply_op(O.Fade(range=O.FromStart(unit="bar", count=2), direction="in", curve="linear"), s)
    assert abs(float(ap.state.audio.samples[0, 0])) < 1e-6
    assert ap.resolved.s_start == 0


def test_gain_clip_refusal_and_ok(click_state):
    s = click_state
    with pytest.raises(EditError) as e:
        apply_op(O.Gain(range=O.WholeTrack(), db=24), s)
    assert e.value.kind == "clip" and "maximum safe gain" in e.value.message
    safe = e.value.data["max_safe_db"]
    ap = apply_op(O.Gain(range=O.WholeTrack(), db=min(safe, 0.5)), s)
    assert ap.state.audio.n_samples == s.audio.n_samples
    ap2 = apply_op(O.Gain(range=A("bar", 2), db=-6.0), s)
    # mid-bar window (clear of any edge fade): RMS ratio must be -6 dB; outside bar 2 the audio is untouched
    i0, i1 = s.grid.beats[5].sample, s.grid.beats[6].sample
    rms = lambda x: float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)))
    ratio = rms(ap2.state.audio.samples[i0:i1]) / rms(s.audio.samples[i0:i1])
    assert abs(ratio - 10 ** (-6 / 20)) < 5e-3
    j = s.grid.beats[0].sample
    assert np.allclose(ap2.state.audio.samples[:j + 1000], s.audio.samples[:j + 1000], atol=1e-6)  # only 24-bit requantisation noise outside the range


def test_errors_name_valid_ranges(click_state):
    with pytest.raises(EditError, match="bars 1-16"):
        apply_op(O.Remove(range=A("bar", 200, 210)), click_state)
    with pytest.raises(EditError, match="constant 120.0 BPM"):
        apply_op(O.Repeat(range=O.AtEvent(side="before", unit="bar", count=1), total_plays=2), click_state)
    with pytest.raises(EditError, match="inside"):
        apply_op(O.Move(range=A("beat", 4, 12), to=O.Position(unit="beat", index=8)), click_state)
    with pytest.raises(EditError):
        apply_op(O.Remove(range=A("beat", 10, 5)), click_state)
    with pytest.raises(EditError, match="no pickup"):
        apply_op(O.Remove(range=A("bar", 0)), click_state)


def test_tempo_change_repeat_keeps_grid_true():
    from testpack.build_synthetic import step_timeline
    s = make_state(times=step_timeline(120, 128, 128, 256, 0.3))
    assert s.grid.tempo_type == "piecewise"
    a = impulse_amps(s)
    ap = apply_op(O.Repeat(range=O.AtEvent(side="before", unit="bar", count=1), total_plays=2), s)
    assert ap.resolved.bar_start == 32 and ap.resolved.bar_end == 32
    exp = np.concatenate([a[:128], a[124:128], a[128:]])
    check_consistent(s, ap, exp)
    g = ap.state.grid
    assert g.tempo_type == "piecewise" and len(g.segments) == 2 and len(g.tempo_changes) == 1
    assert abs(g.segments[0].tempo_bpm - 120) < 0.1 and abs(g.segments[1].tempo_bpm - 128) < 0.1
    assert g.tempo_changes[0].bar == 34


def test_ramp_repeat_within_one_sample():
    from testpack.build_synthetic import ramp_timeline
    s = make_state(times=ramp_timeline(120, 128, 64, 16, 192, 0.3))
    ap = apply_op(O.Repeat(range=O.Absolute(unit="beat", start=60, end=84), total_plays=2), s)
    sr = s.audio.sr
    t_old = np.array([b.time for b in s.grid.beats])
    new = ap.state.grid.beats
    # first segment unchanged, repeated copy shifted by the segment duration, tail shifted likewise
    seg = s.grid.beats[84].sample - s.grid.beats[60].sample
    for i in range(0, 84):
        assert new[i].sample == s.grid.beats[i].sample
    for k in range(24):
        assert abs(new[84 + k].sample - (s.grid.beats[60 + k].sample + seg)) <= 1
    for k in range(84, len(t_old)):
        assert abs(new[k + 24].sample - (s.grid.beats[k].sample + seg)) <= 1


def test_16bit_has_dither_only_on_gain_ops(click_state):
    s = make_state(subtype="PCM_16")
    s.audio.samples[:] += 0.1234567
    ap = apply_op(O.Gain(range=O.WholeTrack(), db=-3), s)
    vals = np.unique(np.round(ap.state.audio.samples[:2000, 0] * 32768))
    assert len(vals) > 1  # dithered
    ap2 = apply_op(O.Remove(range=A("bar", 2)), s)
    assert ap2.state.audio.subtype == "PCM_16"
