import numpy as np

from beatagent.edit import ops as O
from beatagent.edit.engine import apply_op
from beatagent.edit.history import History, Turn, audio_hash, replay
from tests.conftest import make_state


def test_undo_redo_branching_and_replay(tmp_path):
    s0 = make_state(n_beats=32)
    h = History(tmp_path, s0)
    op1 = O.Repeat(range=O.Absolute(unit="beat", start=8, end=16), total_plays=2)
    s1 = apply_op(op1, h.state).state
    h.push(Turn("t1", [op1.model_dump()]), s1)
    h1 = audio_hash(s1)
    op2 = O.Remove(range=O.Absolute(unit="bar", start=2))
    s2 = apply_op(op2, h.state).state
    h.push(Turn("t2", [op2.model_dump()]), s2)
    assert h.pointer == 2
    st = h.undo()
    assert audio_hash(st) == h1 and h.pointer == 1
    assert audio_hash(h.redo()) == audio_hash(s2)
    h.undo()
    # new turn after undo drops the redo stack
    op3 = O.KeepOnly(range=O.Absolute(unit="beat", start=0, end=8))
    s3 = apply_op(op3, h.state).state
    h.push(Turn("t3", [op3.model_dump()]), s3)
    assert not h.can_redo and h.pointer == 2
    # cache == recompute from original + op list
    assert audio_hash(h.state) == audio_hash(replay(s0, [op1, op3]))
    # disk cache round-trips bit-identically
    h2 = History.__new__(History)
    h2.root, h2._mem = h.root, {}
    h2.states = h.states
    assert audio_hash(h2._load(2)) == audio_hash(s3)
    assert h2._load(2).grid.n_beats == s3.grid.n_beats
