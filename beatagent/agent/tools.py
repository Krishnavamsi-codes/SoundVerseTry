"""Tool schemas exposed to the LLM (PLAN 6.6 step 3). The LLM passes IDs, bar/beat numbers and
relative references only; every number in a reply comes from code."""
from __future__ import annotations

from beatagent.edit.ops import EditPlan


def _schema(model) -> dict:
    return model.model_json_schema()


TOOLS = [
    {"name": "apply_edits",
     "description": "Apply one or more edit operations to the ACTIVE track. Use typed ops with unit indices and "
                    "relative references only (never seconds, tempos or sample positions). Ops run in order; each "
                    "is resolved against the track as it is after the previous op. 'Cut X' alone = remove; "
                    "'cut X and repeat/loop/move/copy it' = select X for the follow-up verb. total_plays = how often "
                    "the section is heard in total.",
     "input_schema": _schema(EditPlan)},
    {"name": "ask_clarification",
     "description": "Ask the user a question instead of editing. Use for subjective requests ('the boring part', "
                    "'make it better'), ambiguity the conventions do not settle, or destructive edits beyond what "
                    "was said. If candidate sections are relevant call get_sections first and list them.",
     "input_schema": {"type": "object", "properties": {"question": {"type": "string"},
                                                       "options": {"type": "array", "items": {"type": "string"}}},
                      "required": ["question"]}},
    {"name": "get_sections",
     "description": "Returns CODE-COMPUTED candidate low-energy sections (bar numbers) of the active track. Then "
                    "call ask_clarification with these candidates. Does not edit anything.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "reply",
     "description": "Answer a question or chat without editing. Use only facts present in the context.",
     "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "undo", "description": "Undo the last state-changing turn.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "redo", "description": "Redo the last undone turn.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "select_track", "description": "Make a track from the library the active track.",
     "input_schema": {"type": "object", "properties": {"track_id": {"type": "string"}}, "required": ["track_id"]}},
    {"name": "analyze_track",
     "description": "(Re)run beat/downbeat analysis on a library track and return its grid summary and click-audition link.",
     "input_schema": {"type": "object", "properties": {"track_id": {"type": "string"}}, "required": ["track_id"]}},
    {"name": "sync_tracks",
     "description": "Time-stretch the slave track so its beats land on the master's beats, starting at the given "
                    "master bar (renders 60 s). Pass only IDs and bar numbers.",
     "input_schema": {"type": "object", "properties": {"master_id": {"type": "string"}, "slave_id": {"type": "string"},
                                                       "a_start_bar": {"type": "integer"},
                                                       "b_start_bar": {"type": "integer"}},
                      "required": ["master_id", "slave_id", "a_start_bar"]}},
    {"name": "recreate_clip",
     "description": "Transcribe a short clip into a score and build a self-contained Web Audio page that re-synthesises it.",
     "input_schema": {"type": "object", "properties": {"track_id": {"type": "string"}}, "required": ["track_id"]}},
    {"name": "set_mute", "description": "Mute/unmute a score track of the recreated clip.",
     "input_schema": {"type": "object", "properties": {"track": {"type": "string"}, "mute": {"type": "boolean"}},
                      "required": ["track", "mute"]}},
    {"name": "set_solo", "description": "Solo a score track (others muted); track=null clears solo.",
     "input_schema": {"type": "object", "properties": {"track": {"type": ["string", "null"]}}, "required": ["track"]}},
    {"name": "set_gain", "description": "Set a score track's gain in dB (-40..+6).",
     "input_schema": {"type": "object", "properties": {"track": {"type": "string"}, "db": {"type": "number"}},
                      "required": ["track", "db"]}},
    {"name": "set_tempo", "description": "Set the recreated clip's playback tempo (40-240 BPM).",
     "input_schema": {"type": "object", "properties": {"bpm": {"type": "number"}}, "required": ["bpm"]}},
    {"name": "adjust_param",
     "description": "Adjust one whitelisted synth parameter of a score track, relative (percent) or absolute. "
                    "'Make the bass brighter' -> cutoff_hz +40 %.",
     "input_schema": {"type": "object", "properties": {"track": {"type": "string"}, "param": {"type": "string"},
                                                       "relative_pct": {"type": "number"}, "absolute": {"type": "number"}},
                      "required": ["track", "param"]}},
]
