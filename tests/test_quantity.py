from beatagent.edit import ops as O
from beatagent.edit.quantity import correct_plan, read_ranges


def _plan(rng, plays=4):
    return O.EditPlan(ops=[O.Repeat(range=rng, total_plays=plays)])


def test_first_four_bars_overrides_a_one_bar_misread():
    wrong = O.Absolute(unit="bar", start=1)  # what the small model returned
    plan, fixes = correct_plan("Loop the first 4 bars four times, then let the track play on.", _plan(wrong))
    assert fixes and plan.ops[0].range == O.FromStart(unit="bar", count=4)
    assert "code read" in plan.interpretation


def test_number_words_and_last():
    assert read_ranges("fade out the last eight beats")[0][1] == O.FromEnd(unit="beat", count=8)


def test_bars_before_and_after_use_inclusive_bars_halfopen_beats():
    assert read_ranges("remove the 4 bars before bar 9")[0][1] == O.Absolute(unit="bar", start=5, end=8)
    assert read_ranges("copy 8 beats before beat 32")[0][1] == O.Absolute(unit="beat", start=24, end=32)
    assert read_ranges("cut the 2 bars after bar 10")[0][1] == O.Absolute(unit="bar", start=11, end=12)


def test_correct_model_and_unrecognised_phrases_are_left_alone():
    ok = O.FromStart(unit="bar", count=4)
    assert correct_plan("loop the first 4 bars", _plan(ok))[1] == []
    other = O.Absolute(unit="bar", start=3, end=4)
    assert correct_plan("repeat bars 3-4", _plan(other))[1] == []
    assert correct_plan("repeat the last bar before the tempo change twice", _plan(other, 2))[1] == []


def test_explicit_ranges_and_single_units():
    assert read_ranges("Cut beat 0 to beat 8.")[0][1] == O.Absolute(unit="beat", start=0, end=8)
    assert read_ranges("remove bars 5-8")[0][1] == O.Absolute(unit="bar", start=5, end=8)
    assert read_ranges("copy bar 3 to the end")[0][1] == O.Absolute(unit="bar", start=3)
    wrong = O.EditPlan(ops=[O.Remove(range=O.Absolute(unit="beat", start=0))])
    plan, fixes = correct_plan("Cut beat 0 to beat 8.", wrong)
    assert fixes and plan.ops[0].range == O.Absolute(unit="beat", start=0, end=8)


def test_move_or_copy_target_is_not_read_as_a_range():
    plan = O.EditPlan(ops=[O.Copy(range=O.Absolute(unit="bar", start=3), to=O.Position(unit="bar", index=9))])
    assert correct_plan("copy bar 3 to bar 9", plan)[1] == []
