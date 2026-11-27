"""Typed edit operations (PLAN 6.2). The LLM fills these; code resolves and applies them.
The LLM never supplies times, tempos, samples or JavaScript: only unit indices and relative references."""
from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, confloat, conint


class Absolute(BaseModel):
    kind: Literal["absolute"] = "absolute"
    unit: Literal["beat", "bar"]
    start: int
    end: int | None = None  # None = a single unit. Beat ranges are half-open, bar ranges inclusive.


class FromStart(BaseModel):
    kind: Literal["from_start"] = "from_start"
    unit: Literal["beat", "bar"]
    count: conint(ge=1)


class FromEnd(BaseModel):
    kind: Literal["from_end"] = "from_end"
    unit: Literal["beat", "bar"]
    count: conint(ge=1)


class AtEvent(BaseModel):
    kind: Literal["at_event"] = "at_event"
    event: Literal["tempo_change"] = "tempo_change"
    event_index: conint(ge=0) = 0
    side: Literal["before", "after"]
    unit: Literal["beat", "bar"]
    count: conint(ge=1)


class WholeTrack(BaseModel):
    kind: Literal["whole"] = "whole"


RangeRef = Annotated[Union[Absolute, FromStart, FromEnd, AtEvent, WholeTrack], Field(discriminator="kind")]


class Position(BaseModel):
    """Insertion point, always on a grid line. index=-1 means the end of the track."""
    unit: Literal["beat", "bar"]
    index: int
    side: Literal["before", "after"] = "before"


class Remove(BaseModel):
    op: Literal["remove"] = "remove"
    range: RangeRef


class KeepOnly(BaseModel):
    op: Literal["keep_only"] = "keep_only"
    range: RangeRef


class Repeat(BaseModel):
    op: Literal["repeat"] = "repeat"
    range: RangeRef
    total_plays: conint(ge=2, le=64)  # N = total plays (original + N-1 copies), DECISIONS A8


class Move(BaseModel):
    op: Literal["move"] = "move"
    range: RangeRef
    to: Position


class Copy(BaseModel):
    op: Literal["copy"] = "copy"
    range: RangeRef
    to: Position


class Fade(BaseModel):
    op: Literal["fade"] = "fade"
    range: RangeRef
    direction: Literal["in", "out"]
    curve: Literal["logarithmic", "equal_power", "linear", "exponential"] = "logarithmic"


class Gain(BaseModel):
    op: Literal["gain"] = "gain"
    range: RangeRef
    db: confloat(ge=-60, le=60)  # wide on purpose: clipping is checked by code and refused with the max safe gain


EditOp = Annotated[Union[Remove, KeepOnly, Repeat, Move, Copy, Fade, Gain], Field(discriminator="op")]


class EditPlan(BaseModel):
    """What the LLM returns for an edit turn."""
    ops: list[EditOp] = Field(min_length=1)
    interpretation: str = ""
    alternative_readings: list[str] = []
