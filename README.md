# Beat Agent

Beat-grid audio editing where **the LLM interprets and code measures**: audio → analysis (Beat This! + own grid fitter) → Grid JSON → {click audition, two-track sync, edit engine}; chat → agent → typed ops → resolver/validator → engine → code-generated echo; clip → Demucs / Basic Pitch / drum detector → `score.json` → fixed Web Audio engine → self-contained HTML → headless render → evals.

> The agent's language layer was evaluated with a **real LLM (Gemini `gemini-flash-lite-latest`, free tier)**: 16/19 chat turns pass (15 of the other 18 turns pass on Gemini; S4's last step was answered by a fallback provider, see below) and the failures are reported below. An offline **rule-based stand-in** (19/19, same tool-use interface) and a local Ollama model are kept as fallbacks. All data are **synthetic** (the brief's test pack was not attached). Details and every measured number: [`evals/RESULTS.md`](evals/RESULTS.md). Decisions and deviations: [`DECISIONS.md`](DECISIONS.md). `LISTENING_NOTES.md` is an empty template for a human.

## Run it

**One command (Docker):** `docker compose up --build` starts the app at http://localhost:8000; `docker compose run --rm --build evals` runs every eval and writes `evals/RESULTS.md`. `.env` is optional (without it the offline stand-in answers chat turns). The first start builds the synthetic test pack (~2-3 min). The image bakes in the Beat This! and Demucs weights. The Docker VM needs about 6 GB of RAM.

**One command (make):** `make demo` builds the test pack if missing, runs every eval (writes `evals/RESULTS.md`) and then serves the UI at http://localhost:8000. `make app` serves the UI only, `make test` runs the 47 tests, `make install` installs dependencies, `make docker` / `make docker-eval` wrap the Docker commands. On Windows with a venv: `make PY=.venv/Scripts/python.exe demo` (plain `make` is not on PATH by default; `mingw32-make` works the same). Verified here: `make test` (47 pass), `make app` (UI HTTP 200), `make -n demo` (plan); the full `make demo` was not run end to end.

Without Docker or make (Python 3.12 on Windows was used for the recorded results):
```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -e . ; pip install -r requirements.txt ; pip install --no-deps basic-pitch==0.4.0
python -m playwright install chromium
python testpack/build_synthetic.py          # ~2.5 min, deterministic
python -m uvicorn beatagent.server.app:app --port 8000   # UI at http://localhost:8000
python -m evals.run_all                      # full evaluation -> evals/RESULTS.md
python -m pytest -q
```
Set `LLM_REPLAY=0` and `LLM_PROVIDERS` (priority list, default `anthropic,gemini,ollama,rules`) in `.env`; providers without a key are skipped, and a provider that errors falls through to the next. Keys: `GEMINI_API_KEY` (free, aistudio.google.com) or `ANTHROPIC_API_KEY`; local model via Ollama (`OLLAMA_MODEL`, default `qwen3:8b`, `OLLAMA_NUM_CTX` 8192). Calls are cached in `evals/llm_cache`; the Anthropic cap is `LLM_MAX_USD`. Every turn records which provider answered.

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
| Chat editing, 6 sessions + 9 robustness turns | 🟡 | **16/19 pass** (container run, Gemini-first chain). Caveat: S4 "boring part" passes only because Gemini returned HTTP 400 (`thought_signature`, unfixed) on its follow-up call after `get_sections`, local Ollama crashed, and the **rule-based stand-in** answered that step; excluding S4, 15 of 18 turns pass on Gemini (Undo is a regex). Failures: S2 misread "first 4 bars" as 1 bar; S5.2 and R2 refused in chat so the validator was never reached (state unchanged). The stand-in alone passes 19/19 |
| Preview UI (waveform, grid, history, undo/redo, sync, recreate) | ✅ | smoke-tested in a browser; no automated UI tests |
| Audio → Web Audio page (P1–P4) | 🟡 | pitched ✅ on clean synthetic input (denser held-out melodic parts F ≈ 0.75); drums F 0.86; loops repeat (−28…−71 dB steady state); render sounds not checked by ear |
| Docker one-command run | 🟡 | image builds, app serves the UI, 47 tests pass in the container. A full `docker compose run --rm evals` completed Part 1, Sync, Part 3 and Schemas; Part 2 first crashed on a missing `httpx` (fixed), then was rerun **separately** in the container (16/19). One clean end-to-end run was **not** repeated after the fix |
| Real-LLM evaluation | 🟡 | Gemini free tier, one run, temperature 0, **not repeated**; local qwen3:8b only spot-checked (2 prompts, one added a destructive `keep_only`); Anthropic not run (no credit) |

## Known problems (top 3)
1. Everything is measured on synthetic audio; real music (vocals, room, polyphony) will be harder, especially drums and separation.
2. Drum transcription tops out at F ≈ 0.86 (ghost notes missed); dense melodic parts ≈ 0.75 on held-out synthetic clips.
3. Real-LLM evidence is thin: two Gemini runs (15/19 local, 16/19 container), turns that call `get_sections` fall back to another provider after Gemini rejected a missing `thought_signature` after `get_sections` (unfixed), and the local 8B model is less accurate than Gemini.

## Test data provenance
`testpack/build_synthetic.py` (seeded numpy synthesis + `pretty_midi`); `testpack/manifest.yaml` lists every clip, its origin (SYNTHETIC) and its reference. Hashes in `testpack/HASHES.txt`.

## Cost
LLM spend during the full eval: $0.00 (Gemini free tier; no paid API calls).
