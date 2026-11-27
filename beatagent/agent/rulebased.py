"""Deterministic offline STAND-IN for the LLM (clearly NOT an LLM).

It reads the user's latest sentence and emits the same tool-call interface the real model uses. It exists so the
pipeline downstream of the tool call (schema validation -> resolve -> engine -> echo -> checks -> history) can be
exercised and evaluated without an API key. It only knows the phrasings below; anything else yields a clarification
question, never a guess.
"""
from __future__ import annotations

import json
import re

from beatagent.agent.llm import LLMResponse

WORDS = {"zero": 0, "one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3, "four": 4, "five": 5, "six": 6,
         "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "sixteen": 16}
NUM = r"(\d+|" + "|".join(WORDS) + r")"


def _n(s: str) -> int:
    return int(s) if s.isdigit() else WORDS[s]


def _norm(t: str) -> str:
    t = t.lower().replace("–", "-").replace("—", "-").replace("−", "-")
    return re.sub(r"\s+", " ", t).strip()


def parse_range(s: str):
    """Return a RangeRef dict or None."""
    m = re.search(r"(beats?|bars?)\s*(\d+)\s*(?:to|-|through|until)\s*(?:beats?|bars?)?\s*(\d+)", s)
    if m:
        return {"kind": "absolute", "unit": m.group(1)[:-1] if m.group(1).endswith("s") else m.group(1),
                "start": int(m.group(2)), "end": int(m.group(3))}
    m = re.search(rf"(?:the\s+)?(?:last|final)\s*{NUM}?\s*(beats?|bars?)\s+(before|after)\s+the\s+tempo\s*(?:change|shift)", s)
    if m:
        return {"kind": "at_event", "event": "tempo_change", "event_index": 0, "side": m.group(3),
                "unit": m.group(2).rstrip("s"), "count": _n(m.group(1)) if m.group(1) else 1}
    m = re.search(rf"{NUM}?\s*(beats?|bars?)\s+(before|after)\s+the\s+tempo\s*(?:change|shift)", s)
    if m:
        return {"kind": "at_event", "event": "tempo_change", "event_index": 0, "side": m.group(3),
                "unit": m.group(2).rstrip("s"), "count": _n(m.group(1)) if m.group(1) else 1}
    m = re.search(rf"(?:the\s+)?first\s*{NUM}?\s*(beats?|bars?)", s)
    if m:
        return {"kind": "from_start", "unit": m.group(2).rstrip("s"), "count": _n(m.group(1)) if m.group(1) else 1}
    m = re.search(rf"(?:the\s+)?(?:last|final)\s*{NUM}?\s*(beats?|bars?)", s)
    if m:
        return {"kind": "from_end", "unit": m.group(2).rstrip("s"), "count": _n(m.group(1)) if m.group(1) else 1}
    m = re.search(r"(beats?|bars?)\s*(\d+)", s)
    if m:
        return {"kind": "absolute", "unit": m.group(1).rstrip("s"), "start": int(m.group(2)), "end": None}
    if re.search(r"\b(whole|entire|everything|the track|the song)\b", s):
        return {"kind": "whole"}
    return None


def parse_position(s: str):
    if re.search(r"to the (start|beginning)|to the top|at the start", s):
        return {"unit": "beat", "index": 0, "side": "before"}
    if re.search(r"to the end|at the end", s):
        return {"unit": "beat", "index": -1, "side": "before"}
    m = re.search(r"(before|after|to|at)\s+(?:the\s+)?(beat|bar)\s*(\d+)", s)
    if m:
        side = "after" if m.group(1) == "after" else "before"
        return {"unit": m.group(2), "index": int(m.group(3)), "side": side}
    return None


class RuleBasedProvider:
    name = "rule-based-standin"
    deterministic = True

    def call(self, system, messages, tools, tool_choice="any") -> LLMResponse:
        last = messages[-1]
        ctx = {}
        # a tool_result from get_sections -> must ask the clarification with the candidates
        if isinstance(last["content"], list) and last["content"] and last["content"][0].get("type") == "tool_result":
            res = json.loads(last["content"][0]["content"])
            cands = res.get("candidates", [])
            if not cands:
                return LLMResponse("reply", {"text": "I couldn't find a clearly weak section (no run of 8 or more "
                                                    "low-energy bars). Tell me the bars to remove."}, provider=self.name)
            opts = [f"bars {c['start_bar']}–{c['end_bar']} ({c['n_bars']} bars, "
                    f"{c['rms_db_vs_track_median']:+.1f} dB vs the track median)" for c in cands]
            return LLMResponse("ask_clarification",
                               {"question": "\"Boring\" is subjective, so I haven't changed anything. These are the "
                                            "lowest-energy sections I measured. Which one should I remove?",
                                "options": opts}, provider=self.name)
        text = last["content"] if isinstance(last["content"], str) else last["content"][0]["text"]
        m = re.search(r"CONTEXT:(.*?)\nUSER:", text, re.S)
        if m:
            try:
                ctx = json.loads(m.group(1))
            except Exception:
                ctx = {}
        user = text.split("USER:", 1)[-1].strip()
        return self.parse(_norm(user), ctx)

    # ------------------------------------------------------------------ parsing
    def parse(self, u: str, ctx: dict) -> LLMResponse:
        P = self.name
        ids = [t["id"] for t in ctx.get("library", [])]
        lowered = {i.lower(): i for i in ids}

        def track_ids(s):
            return [lowered[w] for w in re.findall(r"\b([a-z]\d+)\b", s) if w in lowered]

        # ---- sync / analyse / select / recreate
        if re.search(r"\bsync(hroni[sz]e)?\b", u):
            found = track_ids(u)
            m = re.search(r"sync\w*\s+([a-z]\d+)\s+(?:to|with|onto|against)\s+([a-z]\d+)", u)
            bar = re.search(r"bar\s*(\d+)", u)
            if m and bar and m.group(1) in lowered and m.group(2) in lowered:
                return LLMResponse("sync_tracks", {"master_id": lowered[m.group(2)], "slave_id": lowered[m.group(1)],
                                                   "a_start_bar": int(bar.group(1))}, provider=P)
            return LLMResponse("ask_clarification", {"question": "Which track is the master, which should follow it, and "
                                                                 "at which bar of the master should the overlap start?"},
                               provider=P)
        if re.search(r"\b(analy[sz]e|analysis|find the beats|beat grid)\b", u) and track_ids(u):
            return LLMResponse("analyze_track", {"track_id": track_ids(u)[0]}, provider=P)
        if re.search(r"\b(select|switch to|open|use)\b", u) and track_ids(u) and not re.search(r"\bbars?\b|\bbeats?\b", u):
            return LLMResponse("select_track", {"track_id": track_ids(u)[0]}, provider=P)
        if re.search(r"\b(recreate|re-create|web page|webpage|web audio|resynth|turn .* into)\b", u) and track_ids(u):
            return LLMResponse("recreate_clip", {"track_id": track_ids(u)[0]}, provider=P)
        # ---- recreate score tools
        m = re.search(r"\b(mute|unmute)\s+(?:the\s+)?(drums?|bass|lead|melody|other|piano|pad|arp)", u)
        if m:
            return LLMResponse("set_mute", {"track": _track_name(m.group(2)), "mute": m.group(1) == "mute"}, provider=P)
        m = re.search(r"\bsolo\s+(?:the\s+)?(drums?|bass|lead|melody|other|piano|pad|arp)", u)
        if m:
            return LLMResponse("set_solo", {"track": _track_name(m.group(1))}, provider=P)
        m = re.search(r"(?:play|set tempo|tempo|bpm).{0,12}?(\d{2,3})\s*(?:bpm)?$|\bat\s+(\d{2,3})\s*bpm|play it at (\d{2,3})", u)
        if m and not re.search(r"\bbars?\b|\bbeats?\b", u):
            return LLMResponse("set_tempo", {"bpm": float(next(g for g in m.groups() if g))}, provider=P)
        m = re.search(r"make (?:the\s+)?(drums?|bass|lead|melody|piano|pad|arp)\s+(brighter|darker|louder|quieter|punchier|longer|shorter)", u)
        if m:
            t, how = _track_name(m.group(1)), m.group(2)
            table = {"brighter": ("cutoff_hz", 40), "darker": ("cutoff_hz", -30), "louder": ("gain_db", None),
                     "quieter": ("gain_db", None), "punchier": ("decay_s", -30), "longer": ("decay_s", 40),
                     "shorter": ("decay_s", -30)}
            param, pct = table[how]
            if param == "gain_db":
                return LLMResponse("set_gain", {"track": t, "db": 3.0 if how == "louder" else -3.0}, provider=P)
            return LLMResponse("adjust_param", {"track": t, "param": param, "relative_pct": float(pct)}, provider=P)
        # ---- questions
        if re.search(r"\b(what('s| is) the (tempo|bpm)|how fast|what tempo)\b", u):
            g = ctx.get("active_grid", {})
            return LLMResponse("reply", {"text": f"The active track has a {g.get('tempo_type')} tempo of "
                                                 f"{g.get('tempo_bpm')} BPM in {g.get('time_signature')}."}, provider=P)
        if re.search(r"\bhow many (bars|beats)\b|\bhow long\b", u):
            g = ctx.get("active_grid", {})
            return LLMResponse("reply", {"text": f"It has {g.get('n_beats')} beats in {g.get('n_bars')} bars "
                                                 f"({g.get('duration_s')} s)."}, provider=P)
        # ---- subjective
        if re.search(r"\b(boring|dull|weak|bad part|worst part|drag|lifeless|best part)\b", u):
            return LLMResponse("get_sections", {}, provider=P)
        if re.search(r"\b(better|improve|fix it|nicer|more energy|polish)\b", u) and not parse_range(u):
            return LLMResponse("ask_clarification", {
                "question": "\"Better\" is subjective and I'd rather not guess. What would you like changed? I can "
                            "remove, repeat, move, copy, fade or change the gain of any beats or bars.",
                "options": ["Remove a section", "Repeat a section", "Fade in/out", "Change volume"]}, provider=P)
        # ---- edits (possibly several clauses)
        clauses = [c.strip() for c in re.split(r"\s*(?:;|\.\s+|,?\s*\bthen\b(?!\s+let)|,\s*and then)\s*", u) if c.strip(" .")]
        ops, readings, alts = [], [], []
        for c in clauses:
            r = self._edit_clause(c.strip(" ."))
            if isinstance(r, LLMResponse):
                return r
            o, rd, al = r
            ops.append(o); readings.append(rd); alts += al
        if not ops:
            return LLMResponse("ask_clarification", {"question": "I didn't understand that as an edit. Which beats or "
                                                                 "bars, and what should happen to them?"}, provider=P)
        return LLMResponse("apply_edits", {"ops": ops, "interpretation": " ".join(readings),
                                           "alternative_readings": alts}, provider=P)

    def _edit_clause(self, c: str):
        P = self.name
        rng = parse_range(c)
        # fade
        m = re.search(r"fade[- ]?(in|out)", c)
        if m:
            if not rng:
                return LLMResponse("ask_clarification", {"question": "Over how many beats or bars should the fade be?"}, provider=P)
            return ({"op": "fade", "range": rng, "direction": m.group(1), "curve": "logarithmic"},
                    f"fade {m.group(1)} over the stated range.", [])
        # gain
        m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*db", c)
        if m and re.search(r"gain|louder|quieter|boost|raise|lower|reduce|turn (up|down)|volume|db", c):
            db = float(m.group(1))
            if re.search(r"quieter|lower|reduce|turn down|decrease|cut the volume", c) and db > 0:
                db = -db
            return ({"op": "gain", "range": rng or {"kind": "whole"}, "db": db},
                    f"change gain by {db:+g} dB" + ("" if rng else " over the whole track (no range given)") + ".", [])
        # cut X and repeat/loop/move/copy it
        m = re.search(r"\b(cut|select|take|grab)\b(.*?)\b(and|then|,)\b\s*(?:then\s+)?(repeat|loop|move|copy|duplicate)\b(.*)", c)
        if m and rng_in(m.group(2)):
            rng = parse_range(m.group(2))
            verb, rest = m.group(4), m.group(5)
            return self._verb(verb, rng, rest, c, cut_select=True)
        for verb in ("repeat", "loop", "duplicate", "move", "copy"):
            if re.search(rf"\b{verb}\b", c):
                if not rng:
                    return LLMResponse("ask_clarification", {"question": f"Which beats or bars should I {verb}?"}, provider=P)
                return self._verb(verb, rng, c, c)
        if re.search(r"\b(keep only|only keep|just keep|keep just)\b", c) and rng:
            return ({"op": "keep_only", "range": rng}, "keep only the stated range.", [])
        if re.search(r"\b(cut|remove|delete|chop out|chop|take out|trim out|drop|get rid of)\b", c) and rng:
            return ({"op": "remove", "range": rng}, "remove the stated range.", [])
        return LLMResponse("ask_clarification", {"question": "I didn't understand that as an edit. Which beats or bars, "
                                                             "and what should happen to them?"}, provider=P)

    def _verb(self, verb, rng, rest, whole, cut_select=False):
        P = self.name
        read = "'cut … and " + verb + "' = select the section, then " + verb + " it (not remove it)." if cut_select else ""
        if verb in ("repeat", "loop", "duplicate"):
            m = re.search(rf"{NUM}\s*(?:times|x)\b|\b(twice|thrice|once)\b", rest)
            if m:
                n = _n(m.group(1) or m.group(2))
            elif re.search(rf"\b(?:play|loop|repeat)\s+(?:it\s+)?{NUM}\b", rest):
                n = _n(re.search(rf"\b(?:play|loop|repeat)\s+(?:it\s+)?{NUM}\b", rest).group(1))
            else:
                n = 2
            n = max(2, n)
            alts = [f"if you meant {n} extra copies, say 'repeat it {WORDS_INV.get(n, n)} more times'"] if n else []
            return ({"op": "repeat", "range": rng, "total_plays": n},
                    (read + " " if read else "") + f"{verb} so the section plays {n}× in total (original + {n - 1}).", alts)
        pos = parse_position(rest)
        if not pos:
            return LLMResponse("ask_clarification", {"question": f"Where should I {verb} it to (the start, the end, or "
                                                                 "before/after a bar or beat)?"}, provider=P)
        return ({"op": "move" if verb == "move" else "copy", "range": rng, "to": pos},
                (read + " " if read else "") + f"{verb} the section to the stated position.", [])


WORDS_INV = {2: "two", 3: "three", 4: "four"}


def rng_in(s):
    return parse_range(s) is not None


def _track_name(w: str) -> str:
    w = w.rstrip("s") if w.startswith("drum") else w
    return {"drum": "drums", "melody": "lead", "other": "other"}.get(w, w)
