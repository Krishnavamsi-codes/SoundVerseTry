from types import SimpleNamespace

from beatagent.agent.edit_agent import BeatAgent
from tests.conftest import make_state


def _agent(n_beats=64):
    st = make_state(n_beats=n_beats)
    entry = SimpleNamespace(history=SimpleNamespace(state=st))
    a = BeatAgent.__new__(BeatAgent)
    a.lib = SimpleNamespace(active="T", tracks={"T": entry})
    return a, st.grid


def test_out_of_range_bars_refused_by_code():
    a, g = _agent()
    msg = a._range_precheck("Delete bars 200-210.")
    assert msg and f"1-{g.n_bars}" in msg and "Nothing was changed" in msg


def test_backwards_range_refused():
    a, _ = _agent()
    assert "backwards" in a._range_precheck("repeat beat 10-5")


def test_valid_ranges_pass_through_to_the_model():
    a, g = _agent()
    assert a._range_precheck("Cut beat 16-32 and repeat it twice.") is None
    assert a._range_precheck(f"remove bars 1-{g.n_bars}") is None
    assert a._range_precheck("Sync A7 to A1 starting at bar 33") is None
    assert a._range_precheck("Loop the first 4 bars four times") is None
