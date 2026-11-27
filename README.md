# Beat Agent

Beat-grid audio editing where **the LLM interprets and code measures**: audio → analysis (Beat This! + own grid fitter) → Grid JSON → {click audition, two-track sync, edit engine}; chat → agent → typed ops → resolver/validator → engine → code-generated echo; clip → Demucs / Basic Pitch / drum detector → `score.json` → fixed Web Audio engine → self-contained HTML → headless render → evals.

> Everything was built and tested without an LLM API key: the agent runs on an offline **rule-based stand-in** behind the same tool-use interface. All data are **synthetic** (the brief's test pack was not attached). Details and every measured number: [`evals/RESULTS.md`](evals/RESULTS.md). Decisions and deviations: [`DECISIONS.md`](DECISIONS.md). `LISTENING_NOTES.md` is an empty template for a human.

## Run it

Python 3.12 on Windows was used (Docker files exist but were **not built or tested**).
```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -e . ; pip install -r requirements.txt ; pip install --no-deps basic-pitch==0.4.0
python -m playwright install chromium
python testpack/build_synthetic.py          # ~2.5 min, deterministic
python -m uvicorn beatagent.server.app:app --port 8000   # UI at http://localhost:8000
python -m evals.run_all                      # full evaluation -> evals/RESULTS.md
python -m pytest -q
```
Set `ANTHROPIC_API_KEY` (and `LLM_MODEL`) in `.env` to use a real model instead of the stand-in; calls are cached in `evals/llm_cache` and capped by `LLM_MAX_USD`.

## Conventions
Beats are **0-based**, ranges **half-open** ("beat 16–32" = 16 beats). Bars are **1-based and inclusive**; beats before the first downbeat are bar 0 (pickup). Position in bar is 1-based. Times are seconds on the original file's timeline.

## Where the LLM stops
```
chat text ──► LLM (tool use, ≤3 calls/turn) ──► EditPlan JSON  ═══ boundary ═══►  resolver/validator ► engine ► echo (code)
                 reads wording only; never outputs times, tempos, notes or code
```

## Status (✅ works · 🟡 partial · ❌ missing) — numbers in RESULTS.md
| Feature | Status | Notes |
|---|---|---|
| Beat grid, 7 synthetic clips | ✅ / 🟡 | targets met on synthetic data (A2 now 192/192 beats); A3 (live feel) is ~6 ms median, 27 ms max (jitter in the reference itself); **no real recordings tested** |
| Click audition (mix + L/R split) | ✅ | files under `evals/results/part1/` — **not listened to** |
| Two-track sync | 🟡 | ✅ median 1.3 ms, max 8.75 ms over the 62 beats that contain a kick (the earlier 26 ms was a detector artifact on a kick-less breakdown) |
| Chat editing, 6 sessions + 9 robustness turns | 🟡 | 19/19 pass **with the rule-based stand-in only** |
| Preview UI (waveform, grid, history, undo/redo, sync, recreate) | ✅ | smoke-tested in a browser; no automated UI tests |
| Audio → Web Audio page (P1–P4) | 🟡 | pitched ✅ on clean synthetic input (denser held-out melodic parts F ≈ 0.75); drums F 0.86; loops repeat (−28…−71 dB steady state); render sounds not checked by ear |
| Docker one-command run | ❌ | files written, never built |
| Real-LLM evaluation | ❌ | no API key |

## Known problems (top 3)
1. Everything is measured on synthetic audio; real music (vocals, room, polyphony) will be harder, especially drums and separation.
2. Drum transcription tops out at F ≈ 0.86 (ghost notes missed); dense melodic parts ≈ 0.75 on held-out synthetic clips.
3. The language layer is a rule-based stand-in, so free-form wording is untested.

## Test data provenance
`testpack/build_synthetic.py` (seeded numpy synthesis + `pretty_midi`); `testpack/manifest.yaml` lists every clip, its origin (SYNTHETIC) and its reference. Hashes in `testpack/HASHES.txt`.

## Cost
LLM spend during the full eval: $0.00 (no API calls were made).
