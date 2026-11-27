"""Per-turn history with disk-cached states, undo/redo (PLAN 6.1). Undo/redo is per turn."""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

from beatagent import audio_io
from beatagent.analysis.grid_model import Grid
from beatagent.edit.engine import State, apply_op


def audio_hash(state: State) -> str:
    return hashlib.sha256(state.audio.samples.tobytes()).hexdigest()[:16]


@dataclass
class Turn:
    user_text: str
    ops: list = field(default_factory=list)  # EditOp dicts
    resolved: list = field(default_factory=list)
    echo: str = ""
    kind: str = "edit"  # edit | clarify | error | chat | undo | redo
    checks: dict = field(default_factory=dict)
    state_changed: bool = False
    version: int = 0


class History:
    """States: index 0 = original; index k = state after the k-th state-changing turn."""

    def __init__(self, root: Path | str, original: State):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.turns: list[Turn] = []  # every chat turn (incl. clarifications) for the transcript
        self.states: list[Turn | None] = [None]  # state-changing turns only; states[0] = original
        self._mem: dict[int, State] = {0: original}
        self.pointer = 0
        self._save(0, original)

    # ---- storage
    def _dir(self, k: int) -> Path:
        return self.root / f"turn_{k}"

    def _save(self, k: int, st: State):
        d = self._dir(k)
        d.mkdir(parents=True, exist_ok=True)
        sub = audio_io.output_subtype(st.audio, "FLAC" if st.audio.subtype in ("PCM_16", "PCM_24", "MP3") else "WAV")
        ext = "flac" if st.audio.subtype in ("PCM_16", "PCM_24", "MP3") else "wav"
        audio_io.save(st.audio, d / f"audio.{ext}", subtype=sub)
        (d / "grid.json").write_text(st.grid.model_dump_json())

    def _load(self, k: int) -> State:
        if k in self._mem:
            return self._mem[k]
        d = self._dir(k)
        f = next(d.glob("audio.*"))
        st = State(audio_io.load(f), Grid.model_validate_json((d / "grid.json").read_text()))
        self._mem[k] = st
        return st

    # ---- API
    @property
    def state(self) -> State:
        return self._load(self.pointer)

    @property
    def can_undo(self) -> bool:
        return self.pointer > 0

    @property
    def can_redo(self) -> bool:
        return self.pointer < len(self.states) - 1

    def push(self, turn: Turn, new_state: State) -> int:
        # a new state-changing turn after undo drops the redo stack
        for k in range(self.pointer + 1, len(self.states)):
            self._mem.pop(k, None)
            shutil.rmtree(self._dir(k), ignore_errors=True)
        self.states = self.states[: self.pointer + 1]
        self.pointer += 1
        turn.state_changed = True
        turn.version = self.pointer
        self.states.append(turn)
        self._mem[self.pointer] = new_state
        self._save(self.pointer, new_state)
        self.turns.append(turn)
        return self.pointer

    def note(self, turn: Turn):
        turn.version = self.pointer
        self.turns.append(turn)

    def undo(self) -> State | None:
        if not self.can_undo:
            return None
        self.pointer -= 1
        return self.state

    def redo(self) -> State | None:
        if not self.can_redo:
            return None
        self.pointer += 1
        return self.state

    def summary(self, n: int = 5) -> list[str]:
        return [t.echo.split("\n")[0] for t in self.turns[-n:] if t.echo]

    def listing(self) -> list[dict]:
        return [{"turn": i, "user": t.user_text, "kind": t.kind, "state_changed": t.state_changed,
                 "version": t.version, "echo": t.echo} for i, t in enumerate(self.turns)]


def replay(original: State, ops: list) -> State:
    """Recompute a state from the original plus a flat op list (determinism test)."""
    st = original
    for op in ops:
        st = apply_op(op, st).state
    return st
