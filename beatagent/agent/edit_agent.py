"""One chat turn of the single BeatAgent (PLAN 6.6).

pre-parse (undo/redo) -> context -> LLM tool call (<= 3 calls) -> validate -> resolve -> apply -> checks -> echo.
Numbers in every reply come from code. Errors never crash a turn and never change state.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict
from pathlib import Path

from pydantic import ValidationError

from beatagent.agent.library import Library
from beatagent.agent.llm import LLM, BudgetExceeded
from beatagent.agent.prompts import SYSTEM_PROMPT
from beatagent.agent.tools import TOOLS
from beatagent.analysis.sections import find_sections
from beatagent.edit import echo as E
from beatagent.edit.checks import click_scores, format_ok
from beatagent.edit.engine import State, apply_op
from beatagent.edit.history import Turn, audio_hash
from beatagent.edit.ops import EditPlan
from beatagent.edit.quantity import correct_plan
from beatagent.edit.resolve import EditError, NeedsClarification

UNDO_RE = re.compile(r"^\s*(undo( that| it| the last( one| edit| change)?)?|go back|revert( that)?)\W*$", re.I)
REDO_RE = re.compile(r"^\s*(redo( that| it)?|do it again|put it back)\W*$", re.I)
MAX_LLM_CALLS = 3
EDIT_VERB_RE = re.compile(r"\b(delete|remove|cut|drop|repeat|loop|move|copy|duplicate|fade|keep|trim)\b", re.I)
RANGE_RE = re.compile(r"\b(bars?|beats?)\s*(\d+)\s*(?:-|–|—|to|through)\s*(?:bars?|beats?)?\s*(\d+)", re.I)


def _highlight(r: dict | None) -> dict | None:
    """Range of an edit for the waveform band (beat indices plus seconds, so the band matches the real audio span)."""
    if not r or r.get("beat_start") is None:
        return None
    return {k: r.get(k) for k in ("beat_start", "beat_end", "t_start", "t_end")}


class BeatAgent:
    def __init__(self, library: Library, llm: LLM, recreate=None, sync_dir: Path | None = None):
        self.lib = library
        self.llm = llm
        self.recreate = recreate  # RecreateService (Part 3), optional
        self.sync_dir = sync_dir or (library.data_dir / "sync")
        self.log: list[dict] = []

    # ------------------------------------------------------------------ context
    def context(self) -> dict:
        e = self.lib.tracks.get(self.lib.active) if self.lib.active else None
        ctx = {"library": self.lib.summary(), "active_track": self.lib.active}
        if e:
            ctx["active_grid"] = e.history.state.grid.summary()
            ctx["recent_edits"] = e.history.summary(5)
        if self.recreate and self.recreate.active:
            ctx["recreated_clip"] = self.recreate.summary()
        return ctx

    # ------------------------------------------------------------------ public
    def chat(self, text: str) -> dict:
        try:
            return self._chat(text)
        except BudgetExceeded as ex:
            return self._plain("error", str(ex))
        except Exception as ex:  # a turn must never crash the session
            return self._plain("error", f"Something went wrong handling that ({type(ex).__name__}: {ex}). "
                                        "Nothing was changed.")

    def _range_precheck(self, text: str) -> str | None:
        """Deterministic guard: an explicit 'bars A-B' / 'beats A-B' in an edit request must exist on the active track
        and run forwards. Measured against the grid by code, so the answer never depends on the language model."""
        if not self.lib.active or not EDIT_VERB_RE.search(text) or re.search(r"\bsync\b", text, re.I):
            return None
        g = self._active().history.state.grid
        for m in RANGE_RE.finditer(text):
            unit, a, b = m.group(1).lower(), int(m.group(2)), int(m.group(3))
            word = "bars" if unit.startswith("bar") else "beats"
            if a > b:
                return (f"That range is backwards: {word} {a}-{b} ends before it starts. Give the lower number first, "
                        f"for example {word} {b}-{a}. Nothing was changed.")
            if word == "bars" and (a > g.n_bars or b > g.n_bars):
                return (f"The track only has {g.n_bars} bars, so bars {a}-{b} do not exist. Please specify a valid bar "
                        f"range within 1-{g.n_bars}. Nothing was changed.")
            if word == "beats" and (a >= g.n_beats or b > g.n_beats):
                return (f"The track only has {g.n_beats} beats (numbered 0-{g.n_beats - 1}), so beats {a}-{b} do not exist. "
                        f"Please specify a valid beat range within 0-{g.n_beats}. Nothing was changed.")
        return None

    # ------------------------------------------------------------------ internals
    def _plain(self, kind: str, text: str, **extra) -> dict:
        out = {"kind": kind, "reply": text, "echo": "", "state_changed": False, "ops": [], "resolved": [],
               "errors": [text] if kind == "error" else [], "tool_calls": [], **extra}
        e = self.lib.tracks.get(self.lib.active) if self.lib.active else None
        if e:
            out["version"] = e.history.pointer
            out["grid"] = e.history.state.grid.summary()
        return out

    def _active(self):
        if not self.lib.active:
            raise EditError("No track is loaded. Upload or select a track first.")
        return self.lib.tracks[self.lib.active]

    def _chat(self, text: str) -> dict:
        if UNDO_RE.match(text):
            return self._undo(text)
        if REDO_RE.match(text):
            return self._redo(text)
        bad = self._range_precheck(text)
        if bad:  # code, not the model, refuses ranges that cannot exist on this track
            self._note(text, "error", bad)
            return self._plain("error", bad)
        system = SYSTEM_PROMPT
        user = f"CONTEXT:{json.dumps(self.context(), default=float)}\nUSER: {text}"
        msgs = [{"role": "user", "content": user}]
        tool_calls = []
        resp = None
        for _ in range(MAX_LLM_CALLS):
            resp = self.llm.call(system, msgs, TOOLS)
            tool_calls.append({"tool": resp.tool, "args": resp.args, "provider": resp.provider})
            if resp.tool == "get_sections":
                e = self._active()
                cands = find_sections(e.history.state.audio, e.history.state.grid)
                tid = resp.tool_use_id
                msgs += [{"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": "get_sections",
                                                            "input": {}, **resp.extra}]},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid,
                                                       "content": json.dumps({"candidates": cands})}]}]
                continue
            break
        out = self._dispatch(text, resp, msgs, tool_calls)
        out["tool_calls"] = tool_calls
        self.log.append({"user": text, "kind": out["kind"], "tool_calls": tool_calls})
        return out

    def _dispatch(self, text, resp, msgs, tool_calls) -> dict:
        t, a = resp.tool, resp.args
        if t == "apply_edits":
            return self._edits(text, a, msgs, tool_calls)
        if t == "ask_clarification":
            opts = a.get("options") or []
            body = a.get("question", "Could you clarify?")
            if opts:
                body += "\n" + "\n".join(f"- {o}" for o in opts)
            self._note(text, "clarify", body)
            return self._plain("clarify", body, options=opts)
        if t == "reply":
            self._note(text, "chat", a.get("text", ""))
            return self._plain("chat", a.get("text", ""))
        if t == "undo":
            return self._undo(text)
        if t == "redo":
            return self._redo(text)
        if t == "select_track":
            return self._select(a["track_id"])
        if t == "analyze_track":
            return self._analyze(a["track_id"])
        if t == "sync_tracks":
            return self._sync(a)
        if t in ("recreate_clip", "set_mute", "set_solo", "set_gain", "set_tempo", "adjust_param"):
            return self._recreate_tool(t, a)
        if t == "get_sections":  # LLM kept asking for sections: stop the loop politely
            return self._plain("error", "I couldn't turn that into a question after looking at the sections.")
        return self._plain("error", f"Unknown action '{t}'.")

    def _note(self, text, kind, body):
        if self.lib.active:
            self._active().history.note(Turn(text, kind=kind, echo=body))

    # ---- edits
    def _edits(self, text, args, msgs, tool_calls) -> dict:
        plan, err = self._validate(args)
        if plan is None:  # one retry with the validation message, then a polite failure
            retry = msgs + [{"role": "user", "content": f"Your apply_edits call failed validation: {err}. "
                                                        "Call apply_edits again with a valid schema."}]
            resp = self.llm.call(SYSTEM_PROMPT, retry, TOOLS)
            tool_calls.append({"tool": resp.tool, "args": resp.args, "provider": resp.provider, "retry": True})
            if resp.tool == "apply_edits":
                plan, err = self._validate(resp.args)
            if plan is None:
                msg = "I couldn't turn that into a valid edit. Could you rephrase it using beat or bar numbers? Nothing was changed."
                self._note(text, "error", msg)
                return self._plain("error", msg)
        plan, fixes = correct_plan(text, plan)  # code re-reads 'first N bars' / 'last N beats' / 'N bars before bar X'
        if fixes:
            tool_calls.append({"tool": "code_correction", "fixes": fixes})
        if not re.search(r"equal.?power|linear|exponential|curve", text, re.I):  # models copy the first enum value; use the steady fade
            plan = plan.model_copy(update={"ops": [op.model_copy(update={"curve": "logarithmic"}) if getattr(op, "op", "") == "fade" else op
                                                   for op in plan.ops]})
        e = self._active()
        before = e.history.state
        st, steps, resolved, notes = before, [], [], []
        try:
            for op in plan.ops:
                ap = apply_op(op, st)
                steps.append((op, ap, st, ap.state))
                resolved.append(asdict(ap.resolved) if ap.resolved else {})
                st = ap.state
        except NeedsClarification as ex:
            body = ex.message + "\n" + "\n".join(f"- {o}" for o in ex.data.get("options", []))
            self._note(text, "clarify", body)
            return self._plain("clarify", body, options=ex.data.get("options", []))
        except EditError as ex:
            self._note(text, "error", ex.message)
            return self._plain("error", ex.message, error_kind=ex.kind, error_data=ex.data)
        after = st
        scores = []
        for _, ap, _, sa in steps:
            if ap.splices:
                scores += click_scores(sa.audio, ap.splices)
        checks = {"splices": sum(len(ap.splices) for _, ap, _, _ in steps),
                  "click_scores": [round(s, 2) for s in scores],
                  "max_click_score": max(scores) if scores else 0.0,
                  "clicks_flagged": sum(s > 3.0 for s in scores),
                  "format_ok": format_ok(e.original.audio, after.audio),
                  "length_ok": all(ap.state.audio.n_samples == ap.expected_len for _, ap, _, _ in steps),
                  "audio_hash": audio_hash(after)}
        echo = E.build_echo(steps, before, after, plan.interpretation, plan.alternative_readings, checks)
        ops_dump = [op.model_dump() for op in plan.ops]
        turn = Turn(text, ops_dump, resolved, echo, "edit", checks)
        e.history.push(turn, after)
        out = self._plain("edit", echo)
        out.update({"echo": echo, "state_changed": True, "ops": ops_dump, "resolved": resolved, "checks": checks,
                    "version": e.history.pointer, "grid": after.grid.summary(),
                    "highlight": _highlight(resolved[-1] if resolved else None)})
        return out

    @staticmethod
    def _validate(args):
        try:
            return EditPlan.model_validate(args), ""
        except ValidationError as ex:
            return None, "; ".join(f"{'/'.join(map(str, x['loc']))}: {x['msg']}" for x in ex.errors()[:4])

    # ---- undo / redo
    def _undo(self, text) -> dict:
        e = self._active()
        turn = e.history.states[e.history.pointer]
        st = e.history.undo()
        if st is None:
            self._note(text, "chat", "Nothing to undo.")
            return self._plain("chat", "Nothing to undo; the track is in its original state.")
        what = turn.echo.split("\n")[0] if turn and turn.echo else "the last edit"
        body = f"Undid: {what}\n**Result:** version {e.history.pointer}, {E.fmt_t(st.audio.duration_s)} long, " \
               f"{st.grid.n_beats} beats, {st.grid.n_bars} bars, {E.tempo_text(st.grid)}."
        e.history.turns.append(Turn(text, kind="undo", echo=body, state_changed=True, version=e.history.pointer,
                                    checks={"audio_hash": audio_hash(st)}))
        out = self._plain("undo", body)
        out.update({"echo": body, "state_changed": True, "checks": {"audio_hash": audio_hash(st)},
                    "highlight": _highlight(turn.resolved[-1] if turn and turn.resolved else None)})
        return out

    def _redo(self, text) -> dict:
        e = self._active()
        st = e.history.redo()
        if st is None:
            self._note(text, "chat", "Nothing to redo.")
            return self._plain("chat", "Nothing to redo.")
        turn = e.history.states[e.history.pointer]
        body = f"Redid: {turn.echo.split(chr(10))[0]}\n**Result:** version {e.history.pointer}, " \
               f"{E.fmt_t(st.audio.duration_s)} long, {st.grid.n_beats} beats, {st.grid.n_bars} bars, " \
               f"{E.tempo_text(st.grid)}."
        e.history.turns.append(Turn(text, kind="redo", echo=body, state_changed=True, version=e.history.pointer,
                                    checks={"audio_hash": audio_hash(st)}))
        out = self._plain("redo", body)
        out.update({"echo": body, "state_changed": True, "checks": {"audio_hash": audio_hash(st)},
                    "highlight": _highlight(turn.resolved[-1] if turn.resolved else None)})
        return out

    # ---- library / analysis / sync
    def _select(self, tid) -> dict:
        try:
            e = self.lib.get(tid)
        except KeyError as ex:
            return self._plain("error", str(ex))
        self.lib.active = e.id
        g = e.history.state.grid
        return self._plain("chat", f"Active track is now {e.id}: {g.tempo_type} {g.tempo_bpm:.2f} BPM, "
                                   f"{g.time_signature.string}, {g.n_bars} bars, {E.fmt_t(e.history.state.audio.duration_s)}.",
                           active_track=e.id)

    def _analyze(self, tid) -> dict:
        try:
            e = self.lib.get(tid)
        except KeyError as ex:
            return self._plain("error", str(ex))
        self.lib.active = e.id
        g = e.original.grid
        ch = f"; tempo change at bar {g.tempo_changes[0].bar} ({g.tempo_changes[0].from_bpm:.2f} -> " \
             f"{g.tempo_changes[0].to_bpm:.2f} BPM)" if g.tempo_changes else ""
        txt = (f"{e.id}: {g.tempo_type} tempo {g.tempo_bpm:.3f} BPM{ch}, {g.time_signature.string}, {g.n_beats} beats in "
               f"{g.n_bars} bars, confidence {g.confidence:.2f}. Grid starts at {g.grid_start_s:.3f} s.")
        if g.warnings:
            txt += " Warnings: " + " ".join(g.warnings)
        return self._plain("analyze", txt, grid=g.summary(), active_track=e.id)

    def _sync(self, a) -> dict:
        from beatagent.sync import SyncError, render_sync
        try:
            ma, sl = self.lib.get(a["master_id"]), self.lib.get(a["slave_id"])
        except KeyError as ex:
            return self._plain("error", str(ex))
        out_dir = self.sync_dir / f"{ma.id}_{sl.id}_bar{a['a_start_bar']}"
        try:
            res = render_sync(ma.original.audio, ma.original.grid, sl.original.audio, sl.original.grid,
                              a["a_start_bar"], a.get("b_start_bar") or 1, 60.0, out_dir)
        except SyncError as ex:
            return self._plain("error", str(ex))
        txt = (f"Synced {sl.id} ({res.tempo_b:.2f} BPM) to {ma.id} ({res.tempo_a:.2f} BPM): B's bar {res.b_start_bar} "
               f"lands on A's bar {res.a_start_bar} ({res.a_start_s:.3f} s). Playback rate {res.playback_rate:.4f} "
               f"(stretch ratio {res.stretch_ratio:.4f}), offset {res.offset_s:.3f} s, {res.duration_s:.0f} s rendered with "
               f"{res.method}.")
        if res.warnings:
            txt += " Warnings: " + " ".join(res.warnings)
        return self._plain("sync", txt, sync=json.loads(res.model_dump_json()))

    def _recreate_tool(self, tool, a) -> dict:
        if not self.recreate:
            return self._plain("error", "Recreation (Part 3) isn't enabled in this session.")
        return self.recreate.handle(tool, a, self)
