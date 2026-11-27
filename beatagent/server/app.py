"""FastAPI app (PLAN 7). Serves the static UI and the JSON/audio API around the single BeatAgent."""
from __future__ import annotations

import io
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from beatagent import audio_io
from beatagent.agent.edit_agent import BeatAgent
from beatagent.agent.library import Library
from beatagent.agent.llm import default_llm
from beatagent.click import render_click_audition

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data"))
STATIC = Path(__file__).parent / "static"
TESTPACK = ROOT / "testpack"

app = FastAPI(title="Beat Agent")
SESSIONS: dict[str, dict] = {}
JOBS: dict[str, dict] = {}
_lock = threading.Lock()


def get_session(sid: str) -> dict:
    with _lock:
        if sid not in SESSIONS:
            lib = Library(DATA, sid)
            llm = default_llm(ledger_path=DATA / "llm_ledger.jsonl")
            recreate = None
            try:
                from beatagent.recreate.service import RecreateService
                recreate = RecreateService(lib, DATA / "sessions" / sid / "recreate")
            except Exception:
                recreate = None
            SESSIONS[sid] = {"lib": lib, "agent": BeatAgent(lib, llm, recreate=recreate), "recreate": recreate,
                             "llm": llm}
        return SESSIONS[sid]


def _entry(s, tid):
    try:
        return s["lib"].get(tid)
    except KeyError as ex:
        raise HTTPException(404, str(ex))


def _state_payload(s) -> dict:
    lib = s["lib"]
    out = {"library": lib.summary(), "active": lib.active, "provider": s["llm"].provider_name, "provider_model": str(getattr(s["llm"].provider, "model", "") or "")}
    if lib.active:
        e = lib.tracks[lib.active]
        h = e.history
        out.update({"grid": e.history.state.grid.summary(), "version": h.pointer, "can_undo": h.can_undo,
                    "can_redo": h.can_redo, "history": h.listing()})
    return out


# ------------------------------------------------------------------ jobs (SSE progress)
def _start_job(fn) -> str:
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"stage": "Queued", "progress": 0.0, "done": False, "error": None, "result": None}

    def run():
        j = JOBS[jid]
        try:
            j["result"] = fn(lambda label, frac: j.update(stage=label, progress=float(frac)))
        except Exception as ex:
            j["error"] = f"{type(ex).__name__}: {ex}"
        j["done"] = True

    threading.Thread(target=run, daemon=True).start()
    return jid


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in JOBS:
        raise HTTPException(404, "unknown job")
    return JOBS[jid]


@app.get("/api/jobs/{jid}/events")
def job_events(jid: str):
    if jid not in JOBS:
        raise HTTPException(404, "unknown job")

    def gen():
        last = None
        while True:
            j = JOBS[jid]
            cur = json.dumps({k: j[k] for k in ("stage", "progress", "done", "error")})
            if cur != last:
                yield f"data: {cur}\n\n"
                last = cur
            if j["done"]:
                break
            time.sleep(0.25)

    return StreamingResponse(gen(), media_type="text/event-stream")


# ------------------------------------------------------------------ sessions & tracks
@app.post("/api/sessions")
def new_session():
    sid = uuid.uuid4().hex[:8]
    s = get_session(sid)
    return {"session_id": sid, **_state_payload(s)}


@app.get("/api/sessions/{sid}")
def session_state(sid: str):
    return _state_payload(get_session(sid))


@app.get("/api/testpack")
def testpack_list():
    f = TESTPACK / "manifest.yaml"
    if not f.exists():
        return {"clips": []}
    man = yaml.safe_load(f.read_text())
    return {"clips": [{"id": k, "origin": v.get("origin"), "notes": v.get("notes", "")} for k, v in man.items()]}


@app.post("/api/sessions/{sid}/tracks/testpack/{cid}")
def add_testpack(sid: str, cid: str):
    s = get_session(sid)
    man = yaml.safe_load((TESTPACK / "manifest.yaml").read_text())
    if cid not in man:
        raise HTTPException(404, f"No test-pack clip {cid}")
    path = TESTPACK / man[cid]["file"]
    jid = _start_job(lambda stage: (s["lib"].add(cid, path, origin=man[cid].get("origin", "SYNTHETIC"), on_stage=stage),
                                    {"track_id": cid})[1])
    return {"job_id": jid}


@app.post("/api/sessions/{sid}/tracks")
async def upload_track(sid: str, file: UploadFile = File(...), track_id: str = Form("")):
    s = get_session(sid)
    ext = Path(file.filename or "x.wav").suffix.lower()
    if ext not in (".wav", ".flac", ".mp3"):
        raise HTTPException(400, "Supported formats: WAV, FLAC, MP3.")
    tid = track_id.strip() or re.sub(r"[^A-Za-z0-9_-]", "_", Path(file.filename).stem)[:24]
    up = DATA / "uploads"
    up.mkdir(parents=True, exist_ok=True)
    dst = up / f"{sid}_{tid}{ext}"
    dst.write_bytes(await file.read())
    jid = _start_job(lambda stage: (s["lib"].add(tid, dst, origin="UPLOAD", on_stage=stage), {"track_id": tid})[1])
    return {"job_id": jid, "track_id": tid}


@app.post("/api/sessions/{sid}/active/{tid}")
def set_active(sid: str, tid: str):
    s = get_session(sid)
    s["lib"].active = _entry(s, tid).id
    return _state_payload(s)


def _current_file(e) -> Path:
    d = e.history._dir(e.history.pointer)
    return next(d.glob("audio.*"))


@app.get("/api/sessions/{sid}/tracks/{tid}/grid")
def get_grid(sid: str, tid: str):
    e = _entry(get_session(sid), tid)
    return JSONResponse(json.loads(e.history.state.grid.model_dump_json()))


@app.get("/api/sessions/{sid}/tracks/{tid}/peaks")
def get_peaks(sid: str, tid: str, px: int = 2000):
    e = _entry(get_session(sid), tid)
    st = e.history.state
    px = max(200, min(px, 6000))
    x = st.audio.samples.mean(axis=1)
    chunks = np.array_split(x, px)
    g = st.grid
    return {"duration_s": st.audio.duration_s, "min": [round(float(c.min()), 4) if len(c) else 0 for c in chunks],
            "max": [round(float(c.max()), 4) if len(c) else 0 for c in chunks],
            "beats": [{"t": b.time, "d": b.is_downbeat, "bar": b.bar, "i": b.index} for b in g.beats],
            "tempo_changes": [{"t": c.time, "bar": c.bar, "from": c.from_bpm, "to": c.to_bpm} for c in g.tempo_changes],
            "segments": [{"s": sg.start_s, "e": sg.end_s, "bpm": sg.tempo_bpm} for sg in g.segments],
            "version": e.history.pointer, "extrapolated": g.extrapolated_beats}


@app.get("/api/sessions/{sid}/tracks/{tid}/audio")
def get_audio(sid: str, tid: str, v: int = 0):
    e = _entry(get_session(sid), tid)
    f = _current_file(e)
    return FileResponse(f, media_type="audio/flac" if f.suffix == ".flac" else "audio/wav")


@app.get("/api/sessions/{sid}/tracks/{tid}/click")
def get_click(sid: str, tid: str, v: int = 0):
    e = _entry(get_session(sid), tid)
    f = e.history._dir(e.history.pointer) / "click.wav"
    if not f.exists():
        st = e.history.state
        mix, _ = render_click_audition(st.audio, st.grid)
        audio_io.save(mix, f, subtype="PCM_16")
    return FileResponse(f, media_type="audio/wav")


@app.get("/api/sessions/{sid}/tracks/{tid}/download")
def download(sid: str, tid: str):
    e = _entry(get_session(sid), tid)
    f = _current_file(e)
    return FileResponse(f, filename=f"{e.id}_v{e.history.pointer}{f.suffix}")


class Chat(BaseModel):
    text: str


@app.post("/api/sessions/{sid}/chat")
def chat(sid: str, body: Chat):
    s = get_session(sid)
    out = s["agent"].chat(body.text)
    out["state"] = _state_payload(s)
    return JSONResponse(json.loads(json.dumps(out, default=float)))


@app.post("/api/sessions/{sid}/undo")
def undo(sid: str):
    s = get_session(sid)
    out = s["agent"].chat("undo")
    out["state"] = _state_payload(s)
    return JSONResponse(json.loads(json.dumps(out, default=float)))


@app.post("/api/sessions/{sid}/redo")
def redo(sid: str):
    s = get_session(sid)
    out = s["agent"].chat("redo")
    out["state"] = _state_payload(s)
    return JSONResponse(json.loads(json.dumps(out, default=float)))


@app.get("/api/sessions/{sid}/history")
def history(sid: str):
    s = get_session(sid)
    return _state_payload(s).get("history", [])


class SyncReq(BaseModel):
    a: str
    b: str
    a_start_bar: int
    b_start_bar: int = 1


@app.post("/api/sessions/{sid}/sync")
def sync(sid: str, req: SyncReq):
    s = get_session(sid)
    out = s["agent"]._sync({"master_id": req.a, "slave_id": req.b, "a_start_bar": req.a_start_bar,
                            "b_start_bar": req.b_start_bar})
    out["state"] = _state_payload(s)
    if out.get("sync"):
        out["files"] = {k: f"/api/sessions/{sid}/sync_file?path={Path(v).name}&dir={Path(v).parent.name}"
                        for k, v in out["sync"]["files"].items()}
    return JSONResponse(json.loads(json.dumps(out, default=float)))


@app.get("/api/sessions/{sid}/sync_file")
def sync_file(sid: str, path: str, dir: str):
    s = get_session(sid)
    f = s["agent"].sync_dir / Path(dir).name / Path(path).name
    if not f.exists():
        raise HTTPException(404, "not found")
    return FileResponse(f, media_type="audio/flac")


@app.get("/api/sessions/{sid}/recreate/page")
def recreate_page(sid: str):
    s = get_session(sid)
    if not s["recreate"] or not s["recreate"].active:
        raise HTTPException(404, "No recreated clip yet.")
    return FileResponse(s["recreate"].page_path(), media_type="text/html")


@app.get("/api/sessions/{sid}/recreate/score")
def recreate_score(sid: str):
    s = get_session(sid)
    if not s["recreate"] or not s["recreate"].active:
        raise HTTPException(404, "No recreated clip yet.")
    return JSONResponse(s["recreate"].score_json())


app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="static")
