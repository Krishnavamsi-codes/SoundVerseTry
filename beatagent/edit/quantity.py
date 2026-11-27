"""Code-side reading of explicit quantities in the user's sentence ("first 4 bars", "last 8 beats", "the 4 bars before
bar 9"). The language model proposes an EditPlan; for phrases whose meaning is fully fixed by a number and a unit, code
re-derives the range and overrides the model if it disagrees (a small model once turned "first 4 bars" into 1 bar).

Conventions (same as the rest of the tool): beats are 0-based and ranges half-open, bars are 1-based and inclusive.
Phrases code does not recognise are left to the model; nothing here ever invents a time, only bar/beat indices."""
from __future__ import annotations

import re

from beatagent.edit import ops as O

WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen".split())}
WORDS.update({"twenty": 20, "thirty": 30, "thirty-two": 32, "thirtytwo": 32, "sixty-four": 64})
NUM = r"(\d+|" + "|".join(sorted(WORDS, key=len, reverse=True)) + r")"
UNIT = r"(bars?|beats?)"
FIRST = re.compile(rf"\b(?:first|opening)\s+{NUM}\s+{UNIT}\b", re.I)
LAST = re.compile(rf"\b(?:last|final|closing)\s+{NUM}\s+{UNIT}\b", re.I)
BEFORE = re.compile(rf"\b{NUM}\s+{UNIT}\s+before\s+(?:the\s+)?(bar|beat)\s+(\d+)\b", re.I)
AFTER = re.compile(rf"\b{NUM}\s+{UNIT}\s+after\s+(?:the\s+)?(bar|beat)\s+(\d+)\b", re.I)
DASH_RANGE = re.compile(r"\b(bars?|beats?)\s*(\d+)\s*(?:-|–|—|through)\s*(?:bars?|beats?)?\s*(\d+)\b", re.I)
TO_RANGE = re.compile(r"\b(bars?|beats?)\s*(\d+)\s+to\s+(?:bars?|beats?)?\s*(\d+)\b", re.I)
SINGLE = re.compile(r"\b(bar|beat)\s+(\d+)\b(?!\s*(?:-|–|—|through)\s*(?:bars?|beats?)?\s*\d)", re.I)


def _n(tok: str) -> int:
    t = tok.lower()
    return int(t) if t.isdigit() else WORDS[t]


def _unit(u: str) -> str:
    return "bar" if u.lower().startswith("bar") else "beat"


def read_ranges(text: str, allow_to: bool = True) -> list[tuple[int, object, str]]:
    """[(position in sentence, RangeRef, description)] for every phrase code can resolve on its own.
    allow_to=False ignores 'bar 3 to bar 9' (for move/copy it names a target, not a range)."""
    found = []
    for m in FIRST.finditer(text):
        n, u = _n(m.group(1)), _unit(m.group(2))
        if n >= 1:
            found.append((m.start(), O.FromStart(unit=u, count=n), f"first {n} {u}s"))
    for m in LAST.finditer(text):
        n, u = _n(m.group(1)), _unit(m.group(2))
        if n >= 1:
            found.append((m.start(), O.FromEnd(unit=u, count=n), f"last {n} {u}s"))
    for m in BEFORE.finditer(text):
        n, u, ru, x = _n(m.group(1)), _unit(m.group(2)), _unit(m.group(3)), int(m.group(4))
        if ru == u and n >= 1 and x - n >= (1 if u == "bar" else 0):
            rng = O.Absolute(unit=u, start=x - n, end=x - 1 if u == "bar" else x)
            found.append((m.start(), rng, f"{n} {u}s before {u} {x}"))
    for m in AFTER.finditer(text):
        n, u, ru, x = _n(m.group(1)), _unit(m.group(2)), _unit(m.group(3)), int(m.group(4))
        if ru == u and n >= 1:
            rng = O.Absolute(unit=u, start=x + 1, end=x + n if u == "bar" else x + 1 + n)
            found.append((m.start(), rng, f"{n} {u}s after {u} {x}"))
    taken = [(m.start(), m.end()) for m in list(BEFORE.finditer(text)) + list(AFTER.finditer(text))]
    rng_pats = [DASH_RANGE] + ([TO_RANGE] if allow_to else [])
    for pat in rng_pats:
        for m in pat.finditer(text):
            u, a, b = _unit(m.group(1)), int(m.group(2)), int(m.group(3))
            if a <= b and (u == "beat" or a >= 1) and not any(lo <= m.start() < hi for lo, hi in taken):
                found.append((m.start(), O.Absolute(unit=u, start=a, end=b), f"{u}s {a}-{b}"))
                taken.append((m.start(), m.end()))
    for m in SINGLE.finditer(text):
        if any(lo <= m.start() < hi for lo, hi in taken):
            continue
        u, a = _unit(m.group(1)), int(m.group(2))
        found.append((m.start(), O.Absolute(unit=u, start=a), f"{u} {a}"))
    return sorted(found, key=lambda t: t[0])


def _same(a, b) -> bool:
    return a.model_dump(exclude_none=True) == b.model_dump(exclude_none=True)


def correct_plan(text: str, plan: O.EditPlan) -> tuple[O.EditPlan, list[str]]:
    """Override a model range that disagrees with an explicit quantity phrase. Applied only when the sentence has exactly
    as many recognisable phrases as the plan has operations (matched in order), so ambiguous sentences are untouched."""
    found = read_ranges(text, allow_to=not any(hasattr(op, "to") for op in plan.ops))
    ops = [op for op in plan.ops if hasattr(op, "range")]
    if not found or len(found) != len(ops) or len(ops) != len(plan.ops):
        return plan, []
    fixes = []
    new_ops = []
    for op, (_, rng, desc) in zip(plan.ops, found):
        if _same(op.range, rng):
            new_ops.append(op)
            continue
        fixes.append(f"code read '{desc}' from your sentence and replaced the model's range")
        new_ops.append(op.model_copy(update={"range": rng}))
    if not fixes:
        return plan, []
    note = " ".join(fixes) + "."
    return plan.model_copy(update={"ops": new_ops, "interpretation": (plan.interpretation + " " + note).strip()}), fixes
