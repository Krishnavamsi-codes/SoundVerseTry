"""RecreateService: builds a score + page from a library track and applies whitelisted score tools (PLAN 8.5)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from beatagent.edit.resolve import EditError
from beatagent.recreate.build_score import build_score
from beatagent.recreate.page import build_page
from beatagent.recreate.score_model import DRUM_PARAMS, PITCHED_PARAMS, Score


class RecreateService:
    def __init__(self, lib, out_dir: Path):
        self.lib, self.out = lib, Path(out_dir)
        self.score: dict | None = None
        self.track_id: str | None = None
        self.diag: dict = {}

    @property
    def active(self) -> bool:
        return self.score is not None

    def page_path(self) -> Path:
        return self.out / "page.html"

    def score_json(self) -> dict:
        return self.score

    def summary(self) -> dict:
        s = self.score
        return {"track_id": self.track_id, "tempo_bpm": s["tempo_bpm"], "loop_beats": s["loop_beats"],
                "tracks": [{"id": t["id"], "mute": t.get("mute", False), "solo": t.get("solo", False), "gain_db": t["gain_db"],
                            "notes": len(t["notes"])} for t in s["tracks"]]}

    def _write(self):
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "score.json").write_text(json.dumps(self.score, indent=1))
        self.page_path().write_text(build_page(self.score, f"Recreated: {self.track_id}"), encoding="utf-8")

    def build(self, track_id: str, on_stage=None):
        e = self.lib.get(track_id)
        st = e.history.state
        score, diag = build_score(st.audio, st.grid, self.lib.cache_dir, name=e.id)
        self.score = json.loads(score.model_dump_json())
        self.track_id, self.diag = e.id, diag
        self._write()
        return diag

    # ---- agent tool dispatch -------------------------------------------------------------------------
    def _track(self, tid: str) -> dict:
        for t in self.score["tracks"]:
            if t["id"].lower() == str(tid).lower():
                return t
        raise EditError(f"No score track '{tid}' (have: {', '.join(t['id'] for t in self.score['tracks'])}).")

    def handle(self, tool: str, a: dict, agent) -> dict:
        try:
            if tool == "recreate_clip":
                tid = a.get("track_id") or self.lib.active
                diag = self.build(tid)
                s = self.score
                parts = ", ".join(f"{t['id']} ({len(t['notes'])} notes)" for t in s["tracks"])
                txt = (f"Recreated **{self.track_id}** as a Web Audio page: {s['tempo_bpm']:.2f} BPM, {s['source']['bars']} bars "
                       f"({s['loop_beats']} beats, looped), tracks: {parts}. "
                       + ("Drums-only clip detected; separation skipped for the transcription. " if diag.get("drums_only") else "")
                       + "The page synthesises everything with oscillators, filters and seeded noise — no samples.")
                return agent._plain("chat", txt, recreate={"track_id": self.track_id, "summary": self.summary()})
            if not self.active:
                raise EditError("Nothing has been recreated yet. Ask me to recreate a clip first.")
            before = copy.deepcopy(self.score)
            if tool == "set_mute":
                t = self._track(a["track"]); old = t.get("mute", False); t["mute"] = bool(a["mute"])
                msg = f"{t['id']}: mute {old} → {t['mute']}."
            elif tool == "set_solo":
                tid = a.get("track")
                for t in self.score["tracks"]:
                    t["solo"] = False
                msg = "Solo cleared."
                if tid:
                    t = self._track(tid); t["solo"] = True; msg = f"{t['id']}: solo on (the others are silent)."
            elif tool == "set_gain":
                t = self._track(a["track"]); db = max(-40.0, min(6.0, float(a["db"]))); old = t["gain_db"]; t["gain_db"] = db
                msg = f"{t['id']}: gain {old:+.1f} dB → {db:+.1f} dB" + (" (clamped to the −40…+6 dB range)." if db != float(a["db"]) else ".")
            elif tool == "set_tempo":
                bpm = float(a["bpm"])
                if not 40 <= bpm <= 240:
                    raise EditError(f"Tempo {bpm:g} BPM is outside 40–240 BPM; nothing changed.")
                old = self.score["tempo_bpm"]; self.score["tempo_bpm"] = bpm
                msg = f"Tempo {old:.2f} BPM → {bpm:.2f} BPM (notes are stored in beats, so nothing else moves)."
            elif tool == "adjust_param":
                t = self._track(a["track"]); p = a["param"]
                if t["kind"] == "pitched":
                    tbl, store = PITCHED_PARAMS, t["synth"]
                else:  # drums: apply to every instrument that has the parameter
                    tbl, store = DRUM_PARAMS, None
                if p not in tbl:
                    raise EditError(f"'{p}' isn't an adjustable parameter for {t['id']}. Options: {', '.join(tbl)}.")
                lo, hi = tbl[p]
                targets = [store] if store is not None else [i["params"] for i in t["instruments"].values() if p in i["params"]]
                if not targets or all(p not in d for d in targets):
                    raise EditError(f"{t['id']} has no '{p}'.")
                chg = []
                for d in targets:
                    if p not in d:
                        continue
                    old = float(d[p])
                    new = float(a["absolute"]) if a.get("absolute") is not None else old * (1 + float(a.get("relative_pct", 0)) / 100.0)
                    new = max(lo, min(hi, new)); d[p] = round(new, 4); chg.append(f"{old:g} → {new:g}")
                msg = f"{t['id']}.{p}: " + ", ".join(chg) + f" (allowed range {lo:g}–{hi:g})."
            else:
                raise EditError(f"Unknown recreate tool {tool}.")
            Score.model_validate(self.score)
            self._write()
            return agent._plain("chat", msg, recreate={"track_id": self.track_id, "summary": self.summary()})
        except EditError as ex:
            return agent._plain("error", str(ex))
        except (KeyError, ValueError) as ex:
            return agent._plain("error", f"Couldn't apply that: {ex}")
