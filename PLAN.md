# Beat Agent: End-to-End Implementation Plan

Source brief: *Soundverse AI, Applied AI Engineer Assignment: Beat Agent* (`Soundverse try.docx`).
This plan is written so an implementing agent can work through it phase by phase without going back to the brief. Every place the brief is unclear is resolved below, and each one has a matching entry for `DECISIONS.md`.

> **Core rule (from the brief, non-negotiable):** the LLM *interprets*; code *measures and executes*. Tempo, beat times, downbeats, notes and onsets come only from DSP and models. The LLM never outputs a time in seconds, a tempo, a note, or JavaScript.

---

## 0. How the work is graded, and what that means for the build

| Area | Weight | What it means for this build |
|---|---|---|
| Judgment | 25% | An explicit ambiguity register (Section 2), scope cuts written down, the agent pushes back when it should, an honest status table |
| Correctness and detail | 25% | Measured numbers, sample-accurate edits, no clicks, no overclaiming. Every number in the README is produced by `make eval` |
| Architecture | 20% | Typed edit ops (Pydantic), a hard line between the LLM and the DSP, and a score JSON that decouples analysis from playback |
| Agent quality | 15% | Code-generated echoes, clarifying questions, errors that never crash |
| Evals | 10% | mir_eval metrics, per-clip failure analysis, and listening notes written by a human |
| UX and demo | 5% | Waveform with the grid drawn on it, a visible history, readable errors |

**Priority order if time runs short** (the brief says so explicitly): finish Part 1 and Part 2 properly, then do Part 3, and say in the README how far Part 3 got.

---

## 1. Tech stack (decided)

| Concern | Choice | Why |
|---|---|---|
| Language | Python 3.11 | Every model (Beat This!, Demucs, Basic Pitch) works on 3.11. 3.12+ still has gaps for TF/ONNX wheels |
| Beat/downbeat tracking | **Beat This!** (`beat_this`, CPJKU), checkpoint `final0`, CPU, `dbn=False` | State of the art, no madmom dependency (madmom is hard to install on modern numpy). librosa `beat_track` is kept only as a **baseline row** in the report |
| Grid post-processing | Our own code (numpy/scipy): robust linear fit, change-point segmentation, onset-based phase refinement | This is where the drift target (10 ms) is won. Beat This! outputs at 50 fps (20 ms frames), which is too coarse on its own |
| Onset envelope | librosa `onset_strength` at hop 128 (44.1 kHz, about 2.9 ms) plus band-limited envelopes | Fine time resolution for phase refinement and kick timing |
| Time-stretch | Rubber Band CLI v3 through **pyrubberband `timemap_stretch`**, `--fine` (R3 engine) | Preserves pitch. A **time map** lands every B beat exactly on an A beat, which handles drift and variable tempo, not only a constant ratio |
| Separation | Demucs `htdemucs` (CPU) | Gives the drums/bass/other stems that Part 3 needs |
| Pitched transcription | Basic Pitch (`basic-pitch[onnx]`, ONNX runtime) | CPU friendly and avoids TF install pain |
| Drum transcription | Our own band-split onset detector plus a rule-based classifier (kick/snare/hat open-closed) | No heavy dependency, multi-label by construction. Calibrated on rendered references |
| LLM | Anthropic Claude via the official SDK, tool use / structured output. Model ID from env `LLM_MODEL` (default a current Sonnet-class model; verify the current ID and price when implementing) | Tool calling with strict schemas. A thin provider interface keeps others possible |
| Schemas | Pydantic v2 (edit ops, grid, score, sync); JSON Schema exported to `schemas/` | Typed ops are graded |
| Backend | FastAPI + Uvicorn | Simple; the eval harness reuses the same service layer |
| Frontend | Static vanilla JS (ES modules) plus canvas, served by FastAPI, no build step, no CDN (vendored) | Nothing to compile; works offline |
| Offline render of recreations | Playwright (Chromium, headless) driving `OfflineAudioContext` inside the generated page | Required by the brief |
| Evaluation | `mir_eval` (beat, onset, transcription) | Required by the brief |
| Test-pack synthesis | numpy synth (Part 1/2 clips) plus `pretty_midi` + FluidSynth + a GM SoundFont (Part 3 refs) | Exact ground truth; see Section 3 |
| Packaging | Docker (base `mcr.microsoft.com/playwright/python:<pinned>-jammy` + apt `ffmpeg rubberband-cli libsndfile1 fluidsynth`), `docker compose`, `Makefile` | One command; Rubber Band and Chromium come preinstalled |
| Tests | pytest | Unit tests on the edit engine and the grid fitter |

Pin every version in `requirements.txt` / `pyproject.toml` after confirming it installs. Install **CPU-only torch** from the PyTorch CPU index so the image stays small.

---

## 2. Ambiguity register (copy into DECISIONS.md "Assumptions")

Each item: the gap → what we chose → how the agent shows it to the user.

| # | Ambiguity | Decision | Surfaced how |
|---|---|---|---|
| A1 | **The test pack is referenced but not attached.** No audio, no annotations, no MIDI | Build a substitute pack with exact ground truth (Section 3), designed so the real pack drops in through `testpack/manifest.yaml`. Email Soundverse asking for the pack, but don't wait on the answer | README "Test data" section; every result is marked SYNTHETIC/REAL |
| A2 | Beat indexing | **Beats are 0-based**: beat 0 is the first grid beat. The brief's own command "Cut beat 0 to beat 8" implies 0-based beats | Grid JSON `conventions` block, plus every echo |
| A3 | Bar indexing | **Bars are 1-based**: bar 1 starts at the first downbeat. Beats before it are **bar 0 (pickup)** | Same |
| A4 | Position in bar | 1-based (1 = downbeat) | Same |
| A5 | Beat range inclusivity, e.g. "beat 16–32" | **Beat ranges are half-open in time**: from the start of beat 16 to the start of beat 32 = 16 beats = 4 bars of 4/4. "beat 0 to beat 8" = 8 beats | Echo: "beats 16–31 (16 beats, the start of beat 32 is excluded)" |
| A6 | Bar range inclusivity, e.g. "bars 200–210" | **Bar ranges are inclusive** (bars are spans): 11 bars. "bar 5" = all of bar 5 | Echo states the beat range and the seconds |
| A7 | "Cut X" means remove, or select? | "Cut X" **alone** = remove. "Cut X **and** repeat/loop/move/copy it" = select X as the clip for the follow-up verb (removing and then repeating makes no sense) | The echo's interpretation note names the reading and the alternative |
| A8 | "Repeat it twice" / "loop four times": total plays or extra copies? | **N = total plays** for both "repeat" and "loop", consistently ("loop 4 bars four times" = you hear it 4 times). So "repeat twice" = original + 1 copy | Echo: "plays 2× in total (1 added copy, +16 beats, +7.742 s). If you meant 2 extra copies, say 'repeat it once more'" |
| A9 | Several ops in one message: resolve against which grid? | Ops are applied **in order**; each one is resolved against the grid **after** the previous op. The echo lists each step's resolved numbers | Echo per op |
| A10 | Ranges that touch the edges of the file | A range starting at the first beat also takes the pre-roll audio (from 0.0 s); a range ending at the last beat runs to the end of the file | Echo shows the exact seconds, including "includes 0.21 s pre-roll" |
| A11 | Fade-out not at the end of the track | Fade-out ramps 1→0 over the range; **audio after the range is silenced**. If the range doesn't end at the track end, the agent asks before applying | Clarification turn |
| A12 | Gain that would clip | **Refuse** and report the maximum safe gain ("+4 dB would clip 1,203 samples; max safe is +2.3 dB"). No silent limiting | Pushback example for the demo |
| A13 | Subjective requests ("chop out the boring part") | **Never guess.** Code computes candidate sections (energy/novelty per bar); the agent lists them with bar numbers and asks which one to remove. No edit is applied | Clarification with measured candidates |
| A14 | Out-of-range requests ("bars 200–210" on a short track) | Clear error naming the valid range for the current state; state unchanged | Error turn |
| A15 | Test sessions: "run in order" — is each bullet a new session? | Each bullet = a **fresh session** on the original file (so the A1 "boring part" session starts from the unedited A1). Turns inside a bullet share state | DECISIONS.md |
| A16 | Ambient intro (A4): should the grid extend into the drumless intro? | `beats` starts at the first confident beat (`grid_start_s`). Back-extrapolated beats go into a separate `extrapolated_beats` list, are **not** scored, and are marked as such | Grid JSON field plus report note |
| A17 | Metrical level (A2 half-time; A6 6/8) | Report the level the tracker chooses; never "fix" it toward the reference after looking at the reference. Report CMLt/AMLt next to F so level errors are visible. If tempo > 200 BPM, fold by 2 (rule fixed in advance) | Per-clip failure analysis |
| A18 | Time signature 6/8 representation | Output `beats_per_bar` (measured from downbeat spacing) and a best-guess `time_signature` string with `meter_note`. 2 beats per bar with ternary subdivision → "6/8 (beat = dotted quarter)" | Grid JSON |
| A19 | mir_eval trims the first 5 s by default (`trim_beats`) | Report **untrimmed** (primary, matches the brief literally) and **trimmed** (standard) side by side | Results table columns |
| A20 | Sync: which B bar goes on A's bar 33? | Default: B's bar 1 (first downbeat) on A bar 33; configurable `b_start_bar`. If B has a long intro, the agent says so | Sync JSON plus echo |
| A21 | Sync: "time-stretch ratio" direction | Report both: `playback_rate = tempo_A/tempo_B` and `stretch_ratio = duration_out/duration_in = tempo_B/tempo_A` | Sync JSON |
| A22 | Bit depth for MP3 input (it has none) | MP3 in → 16-bit PCM WAV out at the same sample rate; WAV/FLAC keep their subtype (PCM_16/24/32/FLOAT) | Echo footer plus DECISIONS |
| A23 | 16-bit output after gain/fade | TPDF dither when requantizing to 16-bit; none for 24-bit/float | DECISIONS |
| A24 | Can the LLM write the JS for Part 3? | **No.** The LLM only edits *data* (score params) through whitelisted tools; a fixed, reviewed JS engine plays the score. Reasons: determinism, no XSS/network exfiltration, offline renders are reproducible, testable | DECISIONS |
| A25 | Part 3 clip start / length | Loop starts at the clip's first downbeat (usually 0.0). `bars = round((duration − t0)/bar_duration)`, clamped to 2–16 | Score JSON `source` |
| A26 | Two submission emails in the brief (named addresses vs "[hiring email]") | Send to the named addresses (sourabh@, career@); subject per the brief | Submission checklist |
| A27 | Deadline date in the brief (11 Oct) vs actual receipt | Follow the "2 calendar days from receipt" rule | — |

---

## 3. Test pack (substitute for the missing one)

The brief's IDs are reused so the eval code doesn't change if the real pack arrives.

### 3.1 Layout and manifest
```
testpack/
  manifest.yaml        # id, file, kind (beats|midi|none), reference paths, origin: SYNTHETIC|REAL, notes
  audio/A1.wav ...
  refs/A1.beats        # "time<TAB>position_in_bar" per line (Ballroom/GTZAN style; position 1 = downbeat)
  refs/P1.mid ...
  build_synthetic.py   # deterministic (fixed seeds); `make testpack`
  SOURCES.md           # what each clip is, how it was made, license
```
If the real pack shows up, drop the files in and edit `manifest.yaml`; nothing else changes.

### 3.2 Part 1/2 clips: numpy synth with exact annotations
`build_synthetic.py` places drum and tonal events on a known beat timeline and writes the annotation from that same timeline, so the ground truth is exact. Add realism so the tracker is actually tested: humanization (per-hit timing jitter σ in ms), swing, reverb (convolution with a synthetic decaying-noise IR), a pad/chords layer, a sidechain-style pump, noise floor, mastering limiter.

| ID | Recipe | Format (to test I/O) |
|---|---|---|
| A1 | House 4-on-the-floor, **124.000 BPM constant, 6:00**, 16-bar intro/breakdown sections with energy changes (gives "boring part" candidates), jitter 0 | WAV 44.1 kHz **24-bit** stereo |
| A2 | Hip-hop **90 BPM, half-time snare on beat 3**, 16th/32nd hi-hat rolls, swing 55% | WAV 44.1 kHz 16-bit |
| A3 | "Live band": tempo random walk 96 ± 4 BPM, per-hit jitter σ = 12 ms, no click, ~3:30 (≈ 84 bars, so "bars 200–210" is out of range) | **MP3** 192 kbps (beats only, no downbeats in ref, per the brief) |
| A4 | 45 s ambient pad (no transients), then a full beat at 100 BPM; annotations start where the beat starts | **FLAC** 48 kHz 24-bit |
| A5 | Electronic **120 → 128 BPM, abrupt change at bar 33** (also a variant with a 4-bar ramp, used in unit tests) | WAV 48 kHz 24-bit |
| A6 | 6/8 folk-pop, dotted-quarter = 70 (eighth = 210), dholak-like drum sounds (pitched membrane: sine + noise, pitch bend), annotations at dotted-quarter level, 2 beats per bar | WAV 44.1 kHz 16-bit |
| A7 | House **128.000 BPM**, ~3:00, a different kick from A1's | WAV 44.1 kHz 24-bit |

**Honesty note for README:** synthetic clips are easier than real music. Add **at least 2–3 real clips** if feasible, e.g. tracks with public beat/downbeat annotations from Ballroom or GTZAN (annotations on GitHub; audio obtained separately, license permitting). The user must approve downloads. Report REAL and SYNTHETIC rows separately and never average them together.

### 3.3 Part 3 clips: MIDI → FluidSynth render
Write MIDI with `pretty_midi`, render with FluidSynth and a GM SoundFont (e.g. GeneralUser GS or FluidR3_GM, license permitting) at 44.1 kHz. The reference **is** the MIDI, so it is exactly aligned. The timbres are GM samples, so our synth can't win by matching itself.

| ID | Content |
|---|---|
| P1 | 2-bar drum loop, 120 BPM, kick/snare/closed+open hats, ghost notes (or one Groove MIDI Dataset pattern, CC BY 4.0, rendered) |
| P2 | 4-bar drums + bass (fingered bass GM 34), 100 BPM, syncopated bassline |
| P3 | 8-bar piano (GM 1) melody + block chords, 90 BPM |
| P4 | 8-bar dense mix: drums, bass, pad, lead, arp, plus reverb/chorus, 124 BPM. **No reference used** (per the brief) |

Include a 0.0 s start on a downbeat, and render a ~1 s reverb tail that is cut off at the loop length.

---

## 4. Repository layout

```
beat-agent/
  README.md  DECISIONS.md  LISTENING_NOTES.md  PLAN.md
  Makefile  Dockerfile  docker-compose.yml  .env.example  .gitignore  .gitattributes (LFS)
  pyproject.toml / requirements.txt
  schemas/                       # exported JSON Schemas: grid, edit_ops, score, sync
  beatagent/
    __init__.py  config.py  cli.py
    audio_io.py                  # load/save keeping sr + subtype, dither, mono-mix for analysis
    analysis/
      beats.py                   # Beat This! wrapper (+ librosa baseline)
      onsets.py                  # high-res onset envelopes (full-band, low-band, etc.)
      grid.py                    # index assignment, robust fit, change points, refinement, positions
      meter.py                   # beats_per_bar, downbeat phase, time-signature string
      confidence.py
      sections.py                # per-bar energy/novelty, section candidates ("boring part")
      grid_model.py              # Pydantic Grid, Beat, Segment
    click.py                     # click audition renderer
    sync.py                      # ratio/offset, time map, render, kick metric hooks
    edit/
      ops.py                     # Pydantic discriminated union of edit ops + RangeRef
      resolve.py                 # RangeRef → concrete half-open beat interval + samples (+ validation)
      engine.py                  # pure (audio, grid) -> (audio, grid) for each op
      splice.py                  # crossfaded concatenation, sample-exact
      history.py                 # per-turn snapshots, undo/redo
      echo.py                    # deterministic human-readable restatement
      checks.py                  # click detector, format-preservation check
    agent/
      llm.py                     # provider client, JSON-tool calls, disk cache, cost ledger
      prompts.py                 # system prompts (edit agent, recreate agent)
      tools.py                   # tool schemas exposed to the LLM
      edit_agent.py              # one chat turn: pre-parse → LLM → validate → apply → echo
      recreate_agent.py          # chat changes to a score
    recreate/
      separate.py  drums.py  pitched.py  timbre.py
      score_model.py             # Pydantic Score
      build_score.py             # orchestrates analysis → score.json
      page.py                    # renders the self-contained HTML from template + score
      templates/player.html.j2
      engine/synth-engine.js     # fixed engine inlined into each page
    render/offline.py            # Playwright: page → WAV
    server/
      app.py                     # FastAPI routes
      sessions.py                # session store on disk
      static/index.html app.js waveform.js styles.css
  evals/
    run_all.py  part1.py  part2.py  part3.py  metrics.py  report.py
    sessions.yaml                # the 6 test sessions + machine-checkable expectations
    llm_cache/                   # committed: recorded LLM responses so reviewers can replay at $0
    results/                     # generated artifacts (Git LFS), per clip / per session
    RESULTS.md                   # generated table
  testpack/ (see Section 3)
  tests/
    test_grid.py test_ops_resolve.py test_engine.py test_splice.py test_history.py test_score.py
```

---

## 5. Part 1: Beat grid, click audition, sync

### 5.1 Audio I/O (`audio_io.py`)
- `load(path) -> AudioDoc{samples: float32 [n, ch], sr, subtype, format, channels, path}` using `soundfile` (WAV/FLAC); MP3 through `soundfile` (libsndfile ≥ 1.1 reads MP3) or an ffmpeg fallback; record `subtype="MP3"`.
- `save(doc, path, subtype=None)` writes at **the input sr and subtype**. MP3 input → `PCM_16`. TPDF dither when the target is PCM_16 and the samples were modified.
- `analysis_mono(doc, sr=22050)` for trackers; **all times are reported against the original file's timeline** (resampling never shifts time; check this with a test that uses a known impulse).
- MP3 decoder delay: compare the soundfile and ffmpeg decodes once on A3; if they differ, document which one is used (the annotations are made against the decoded PCM we ship).

### 5.2 Beat detection (`analysis/beats.py`)
- `beat_this.inference.File2Beats(checkpoint_path="final0", device="cpu", dbn=False)` → raw `beats`, `downbeats` arrays (s). Also keep the frame activations, for confidence, if the API exposes them (otherwise use `Audio2Frames`). **Verify the API names against the installed package.**
- Baseline: `librosa.beat.beat_track` (beats only) → baseline row in the report.
- Time how long each stage takes and log it.

### 5.3 Grid construction (`analysis/grid.py`), the core of the drift target
Inputs: raw beats `b_k`, raw downbeats `d_m`, onset envelope `O(t)` (hop 128 @ 44.1 kHz).

1. **Clean**: drop beats closer than 0.4 × the median IBI (duplicates); find gaps > 1.6 × the local IBI (missed beats).
2. **Integer indices**: `P0 = median(IBI)`; `i_k = round((b_k − b_0)/P0)` computed locally (re-anchored every 16 beats so slow drift doesn't misnumber beats).
3. **Constant-tempo test**: robust linear fit `b_k ≈ t0 + i_k·P` (Huber or RANSAC + least-squares refit). Residuals `r_k`.
   *Constant* if `p95(|r|) ≤ 15 ms` **and** no change point is found (step 4) **and** the fit spans ≥ 90% of beats.
4. **Change points** (if not constant): piecewise-linear segmentation of `(i_k, b_k)` by dynamic programming with a penalty (BIC-like), min segment = 16 beats. If every segment passes the constant test, it is **variable, piecewise-constant**: `segments[]`, each with its own tempo, `tempo_changes[]` with the beat/bar where they happen.
5. **Otherwise free variable** (live music): keep the detected beats, fill missed beats by local interpolation, no smoothing beyond a 3-tap median on IBIs to reject outliers (smoothing can move true beats; measure it).
6. **Grid beats**: constant → `t0 + i·P` for every integer `i` between the first and last confident beat (this removes jitter and gives sub-ms period precision over 700+ beats). Piecewise → the same per segment, joined at the boundary beat.
7. **Phase refinement** (because the model's 20 ms frames bias the phase):
   - Constant/segment: find δ ∈ [−25, +25] ms (0.5 ms steps) that maximizes Σ O(t_i + δ) (low-band envelope for kick-driven music, full-band otherwise). Apply δ, minus a **calibrated bias** `β` (onset-envelope peaks fall a few ms after the perceptual onset). Calibrate β on synthetic clips **other than** the eval clip being scored (or on a separate calibration set) and write down the value.
   - Free variable: per-beat local search ±15 ms, then median-smooth the δ sequence over 5 beats.
   - **Keep refinement only if it improves the metrics on the dev clips**; report with/without in the results (an ablation, which also shows judgment).
8. **Grid start/end** (A16): `grid_start` = first beat where the activation (or onset energy) passes a threshold for 4 consecutive beats; beats before it go to `extrapolated_beats`.

### 5.4 Meter and downbeats (`analysis/meter.py`)
- `beats_per_bar` = mode of the beat counts between consecutive raw downbeats (candidates 2, 3, 4, 6; tie → 4).
- **Downbeat phase**: choose φ ∈ [0, bpb) that maximizes agreement between grid beats with `(i − φ) mod bpb == 0` and raw downbeats (within ±70 ms). Per segment for piecewise grids.
- Allow phase resets only at change points or after irregular bars (no flip-flopping).
- Time-signature string: bpb 4 → "4/4", 3 → "3/4" (or "6/8" if ternary subdivision is strong at 3× beat rate and the tempo is slow), 2 → "6/8"/"2/4" chosen by subdivision (autocorrelation of the onset envelope at IBI/3 vs IBI/2), 6 → "6/8 (beat = eighth)".
- Bars: bar 1 starts at the first downbeat; earlier beats are bar 0 with positions counted backward (`position = bpb − k + 1`).

### 5.5 Confidence (`analysis/confidence.py`)
A documented scalar in [0, 1]: `conf = 0.4·peak + 0.4·fit + 0.2·downbeat`
- `peak` = mean beat activation at the grid beats (or normalized onset strength),
- `fit` = `exp(−median|r| / 10 ms)`,
- `downbeat` = fraction of raw downbeats that agree with the chosen phase.
Also return the components. **Report the correlation between conf and F-measure over clips**, and say honestly whether conf predicts errors.

### 5.6 Grid JSON (`schemas/grid.schema.json`)
```json
{
  "schema_version": "1.0",
  "track": {"file": "A1.wav", "duration_s": 360.0, "sample_rate": 44100, "channels": 2, "subtype": "PCM_24"},
  "conventions": {
    "time": "seconds from file start (float)",
    "beat_index": "0-based; beat 0 = first grid beat",
    "bar_number": "1-based; bar 1 starts at first downbeat; earlier beats are bar 0 (pickup)",
    "position_in_bar": "1-based; 1 = downbeat",
    "beat_ranges": "half-open [start beat, end beat)",
    "bar_ranges": "inclusive"
  },
  "tempo_bpm": 124.0003,
  "tempo_type": "constant",
  "segments": [{"start_beat": 0, "end_beat": 743, "start_s": 0.1123, "end_s": 359.6, "tempo_bpm": 124.0003}],
  "tempo_changes": [],
  "time_signature": {"string": "4/4", "beats_per_bar": 4, "meter_note": "", "confidence": 0.98},
  "confidence": 0.93,
  "confidence_components": {"peak": 0.91, "fit": 0.97, "downbeat": 0.95},
  "grid_start_s": 0.1123, "grid_end_s": 359.6,
  "beats": [{"index": 0, "time": 0.1123, "bar": 1, "position": 1, "is_downbeat": true, "local_tempo_bpm": 124.0}],
  "downbeats": [0.1123, 2.0478],
  "extrapolated_beats": [],
  "irregular_bars": [],
  "warnings": [],
  "analysis": {"tracker": "beat_this final0 (cpu)", "refinement": {"applied": true, "delta_ms": -6.5, "bias_ms": 3.0}, "runtime_s": 21.4, "code_version": "<git sha>"}
}
```
Write a Markdown `GRID_CONVENTIONS.md` (or a README section) that explains these.

### 5.7 Click audition (`click.py`)
- Clicks: beats = 1 kHz sine, 25 ms, exponential decay; downbeats = 2 kHz, 35 ms, +6 dB. Each click starts **exactly** at the beat sample.
- Output 1: `*_click.wav` = original × 0.7 + clicks, peak-normalized to −1 dBFS if needed (same sr/subtype).
- Output 2: `*_click_stereo.wav` = original mono-summed left, clicks right (fast to check by ear).
- Extrapolated beats get a softer, different click (500 Hz) so the A4 intro is audibly marked as "guessed".

### 5.8 Two-track sync (`sync.py`)
Input: A (master) grid+audio, B grid+audio, `a_start_bar` (e.g. 33), `b_start_bar` (default 1), `duration_s = 60`.
1. **Tempo relation**: `rate = TA/TB`; also try `2·TA/TB` and `TA/(2·TB)`; pick the one closest to 1. If `|rate − 1| > 0.12`, warn (artifacts); refuse if > 0.25 (state why).
2. **Anchors**: `tA0` = time of A's bar `a_start_bar` downbeat; `tB0` = B's bar `b_start_bar` downbeat. Validate that both exist and that A has ≥ 60 s left (otherwise shorten and say so).
3. **Time map**: pair B beats from `tB0` onward with A beats from `tA0` onward, one by one (B beat j ↔ A beat j, scaled ×2 or ÷2 if octave matched), up to 60 s plus a margin. Map B samples → output samples, where output time = A time − tA0. Feed to `pyrubberband.timemap_stretch(yB_segment, sr, time_map, rbargs={"--fine": ""})`. (If `timemap_stretch` isn't available in the installed version, call the `rubberband` CLI with `--timemap` directly.) Fallback: constant `time_stretch` + offset.
4. **Offset** reported as a formula for the constant case: `t_out = (t_B − tB0) · (TB/TA)`, placed at `tA0` in A's timeline; plus `offset_s = tA0 − tB0·(TB/TA)` (B's stretched timeline position relative to A).
5. **Render** 60.000 s starting at `tA0`:
   - `sync_A.wav` (A segment), `sync_B_stretched.wav`, `sync_mix.wav` (A + B each −3 dB, B RMS-matched to A, plus a short 2-bar equal-power fade-in on B), `sync_split.wav` (A left, B right).
   - B resampled to A's sr if they differ (before stretching, `soxr` high quality).
6. **Sync JSON**: `{a_file, b_file, tempo_a, tempo_b, playback_rate, stretch_ratio, octave_relation, a_start_bar, b_start_bar, a_start_s, b_start_s, offset_s, method: "rubberband timemap R3", warnings}`.

### 5.9 Part 1 metrics (`evals/part1.py`)
Per clip:
- Beat F (±70 ms) **untrimmed** (`mir_eval.beat.f_measure` on raw arrays, no trimming) and **trimmed** (`mir_eval.beat.evaluate` default). Also CMLt, AMLt, P-score.
- Downbeat F (±70 ms) the same way, where downbeat refs exist.
- Tempo error vs the reference median tempo.
- Runtime (wall clock, with the CPU model recorded from `platform.processor()`/`lscpu`).
- **Drift (A1)**: for each reference beat, the signed error to the nearest grid beat; report max |err|, p95, and the % within 10 ms; save `A1_drift.png` (error vs time). Target: all within 10 ms.
- **Sync (A7→A1)**: kick onsets in `sync_A.wav` and `sync_B_stretched.wav` separately: low-pass 150 Hz → envelope (Hilbert or rectify + 2 ms smoothing) → onset = time the envelope first crosses 50% of the local peak on its rise (the same definition for both, so the bias cancels). Pair each A kick with the nearest B kick within ±half a beat; report median |Δ| and max |Δ|, and save a histogram plus a Δ-vs-time plot. Targets: median ≤ 5 ms, max ≤ 15 ms.
- Also: re-run Beat This! on `sync_B_stretched.wav` and measure its downbeats vs A's downbeats (independent check).
- Targets table with ✅/❌ against the brief, and an explanation for every ❌.

---

## 6. Part 2: Chat editing on the beat grid

### 6.1 Data model
- **State** = `(audio: AudioDoc, grid: Grid)`.
- **Beat identity**: each grid beat carries `is_downbeat` and `src` (where it came from) so the grid can be rebuilt after edits.
- **History** (`history.py`): a list of `Turn{user_text, ops[], resolved[], echo, state_ref}`; states are cached on disk as `data/sessions/<id>/turn_<n>/audio.wav, grid.json`. Undo = move the pointer back; redo = move it forward; a new turn after undo drops the redo stack. **Undo/redo is per turn** (all ops of a turn go together).
- Every op is a **pure function** `apply(op, state) -> state`. The current state can be recomputed from the original plus the op list (used by a test that checks the cache is deterministic).

### 6.2 Edit ops (`edit/ops.py`, Pydantic discriminated union)
```python
class Absolute(BaseModel):  kind: Literal["absolute"]; unit: Literal["beat","bar"]; start: int; end: int | None = None
                            # end None = single unit; bar ranges inclusive, beat ranges half-open (code applies the convention)
class FromStart(BaseModel): kind: Literal["from_start"]; unit: Literal["beat","bar"]; count: int
class FromEnd(BaseModel):   kind: Literal["from_end"];   unit: Literal["beat","bar"]; count: int
class AtEvent(BaseModel):   kind: Literal["at_event"]; event: Literal["tempo_change"]; event_index: int = 0
                            side: Literal["before","after"]; unit: Literal["beat","bar"]; count: int
class WholeTrack(BaseModel): kind: Literal["whole"]
RangeRef = Annotated[Absolute | FromStart | FromEnd | AtEvent | WholeTrack, Field(discriminator="kind")]

class Position(BaseModel):  # insertion point, always on a grid line
    unit: Literal["beat","bar"]; index: int; side: Literal["before","after"] = "before"   # "end_of_track" allowed via index=-1

class Remove(BaseModel):   op: Literal["remove"];   range: RangeRef
class KeepOnly(BaseModel): op: Literal["keep_only"]; range: RangeRef
class Repeat(BaseModel):   op: Literal["repeat"];   range: RangeRef; total_plays: conint(ge=2, le=64)
class Move(BaseModel):     op: Literal["move"];     range: RangeRef; to: Position
class Copy(BaseModel):     op: Literal["copy"];     range: RangeRef; to: Position      # "insert a copy of"
class Fade(BaseModel):     op: Literal["fade"];     range: RangeRef; direction: Literal["in","out"]; curve: Literal["equal_power","linear","exponential"] = "equal_power"
class Gain(BaseModel):     op: Literal["gain"];     range: RangeRef; db: confloat(ge=-60, le=24)
EditOp = Annotated[Remove|KeepOnly|Repeat|Move|Copy|Fade|Gain, Field(discriminator="op")]
```
The LLM fills these. **Code** resolves them (`resolve.py`) into `Resolved{beat_start, beat_end (half-open), bar_start, bar_end, t_start, t_end, s_start, s_end, notes[]}`.

### 6.3 Resolution and validation rules (`resolve.py`)
- Bar b → beats `[first beat of bar b, first beat of bar b+1)`; the last bar ends at the last beat + 1 (or the end of the file).
- Beat index → time = `grid.beats[i].time`; beat index == n_beats (one past the end) → end of file.
- Validation errors (each a typed `EditError` with a user-facing message that names the valid range):
  out of range; empty range; `start > end`; Move target inside the moved range; resulting duration > 30 min; total_plays > 64; event missing ("this track has no tempo change; its tempo is a constant 124.0 BPM"); fade-out not at the end (→ clarification); gain clipping (→ refusal with the max safe gain); a bar range that hits an irregular/partial bar (warning, proceed).
- **Bar-alignment warning**: a beat-range edit that is not a multiple of `beats_per_bar` or doesn't start on a downbeat → applied, but the echo warns "this shifts the downbeat phase; bar numbers after beat X will move".

### 6.4 Engine (`engine.py`, `splice.py`)
- **Sample positions**: `s = round(t·sr)` with **one** rounding per beat (stored in the grid as `sample` too) so repeated segments have exactly identical lengths.
- **Cut pre-roll**: every splice point = beat sample − `pre` where `pre = 7 ms` (configurable). Both ends of a region move by the same amount, so lengths and grid math don't change, and the crossfade finishes **before** the transient instead of smearing the kick.
- **Splice crossfade**: equal-power (cos/sin) crossfade of `L = 10 ms` centered on the splice point, using the audio that extends past each segment's boundary (taken from the source on both sides) so the **total length is exactly the sum of the segment lengths**. At the file start/end, use a 2 ms fade instead.
- **Ops** as segment lists over the current audio: Remove = [0,s0) + [s1,end); KeepOnly = [s0,s1) (plus a 2 ms fade at both ends); Repeat = [0,s1) + (total−1)×[s0,s1) + [s1,end); Move/Copy = re-ordered segment lists.
- **Fade**: gain curve over `[s0,s1)`; fade-out → zeros after `s1` (only allowed at the end, see A11); fade-in → zeros before `s0` if `s0 > 0` (same rule).
- **Gain**: dB over the range with 5 ms ramps at the edges to prevent clicks; pre-check the clipping (A12).
- **Grid update**: build the new beat list from the segment list: for each output segment, copy the beats whose time falls in `[seg_src_start, seg_src_end)`, shift to the output position, keep `is_downbeat`; then recompute index, bar, position, local tempo, segments (re-run the constant/piecewise classifier on the new beat times), `irregular_bars` (bars whose beat count ≠ bpb). Fade/Gain: the grid is unchanged.
- **Format**: output keeps the input's sr and subtype (A22/A23).

### 6.5 Quality checks (`checks.py`), run after every turn and recorded in evals
- **Click detector** at each splice: `k = max|Δ²x|` in ±1 ms around the splice divided by the p99 of `|Δ²x|` in the surrounding ±50 ms (transients excluded). Flag if k > 3. Report per splice.
- **Format check**: sr and subtype equal to the input (or the MP3 rule).
- **Grid-truth check**: run Beat This! again on the edited audio; beat F (±70 ms) between the exported grid and the re-tracked beats should be ≥ 0.95 (constant clips). This is the evidence that "the grid stays true".
- **Length check**: output samples == Σ segment samples (exact).

### 6.6 The agent turn (`edit_agent.py`)
**One agent, not three.** The brief says "one chat-driven agent". There is a single `BeatAgent` conversation per session. The session holds a **track library** (every uploaded/test-pack track with its grid) and an **active track**. One tool set covers all three capabilities: analysis, sync, edits and recreation. In the UI, the tabs are only *views* of the same session; the same chat box drives everything (e.g. "analyze A7", "sync it to A1 at bar 33", "now remove bar 5 from A1", "turn P2 into a web page", "mute the drums"). `recreate_agent.py` becomes a tool module inside this agent, not a separate agent. Every turn sends the LLM the library summary (track IDs, tempo, bars) and the active track's grid summary.

1. **Deterministic pre-parser**: `^(undo|redo)\b` (and "undo that", "go back") → handled without the LLM. Cheaper and impossible to get wrong.
2. **Context to the LLM** (rebuilt every turn): conventions (A2–A13), grid summary (duration, tempo or segments with tempo changes and the bars where they happen, bpb, n_beats, n_bars, valid index ranges), history summary (the last 5 echoes), allowed tools. **No raw beat lists.**
3. **Tools** (one call per turn, forced tool choice):
   - `apply_edits(ops: EditOp[], interpretation: str, alternative_readings: str[])`
   - `ask_clarification(question: str, options: str[])`
   - `get_sections()` → returns **code-computed** section candidates (per-bar RMS, spectral flux novelty, onset density; contiguous low-energy/low-novelty runs ≥ 8 bars, bar-aligned to 8/16-bar phrases). The LLM may call this and then must call `ask_clarification` with these candidates (two-step tool loop, max 3 LLM calls per turn).
   - `reply(text)` for non-edit chat ("what's the tempo?" answered from grid numbers given in context).
   - `undo()`, `redo()` (in case the pre-parser misses one).
   - `select_track(track_id)` / `analyze_track(track_id)` → switch the active track, or (re)run Part 1 analysis and return the grid summary + click-audition link.
   - `sync_tracks(master_id, slave_id, a_start_bar, b_start_bar?)` → runs Section 5.8 and returns ratio, offset and render links (session S6 goes through this).
   - `recreate_clip(track_id)` → runs Section 8 and returns the score summary + page link; after that, the score tools in 8.5 (`set_mute`, `set_gain`, `set_tempo`, `adjust_param`) are active for that clip.
   The LLM only passes IDs and bar/beat numbers; every number in the reply comes from code.
4. **Validate** with Pydantic. On a schema error, one retry with the error message; on a second failure, a polite failure message (no crash).
5. **Resolve + validate** (6.3). An error/clarification → reply; the state doesn't change.
6. **Apply** → new state → checks → save turn.
7. **Echo** (`echo.py`, generated **by code**, not the LLM), e.g.
   > **Understood as:** repeat beats 16–31 (bars 5–8, 0:07.854–0:15.596) so the section plays **2× in total** (+16 beats, +7.742 s).
   > *Reading:* "cut … and repeat" = select the section, then repeat it in place. Alternative: if you meant 2 extra copies, say "repeat it once more".
   > **Result:** 6:07.742 long, 760 beats, 190 bars, 124.000 BPM constant. Splices: 2, no clicks detected. Format: 44.1 kHz / 24-bit kept.
   The LLM's `interpretation` sentence is shown under "Reading"; all numbers come from code.
8. **Cost ledger**: tokens and $ per call → `data/llm_ledger.jsonl`; the README reports the total eval spend (target ≪ $10).
9. **Disk cache** keyed by hash(model, system prompt, messages, tools): reruns are free and deterministic; `evals/llm_cache/` is committed so reviewers can replay without keys (`LLM_REPLAY=1`), and with their own key they get live calls (`LLM_REPLAY=0`).

### 6.7 System prompt essentials (`prompts.py`)
- "You translate the user's request into edit operations. Never invent times, tempos or beat positions; use only unit indices and the relative references in the schema."
- The conventions table (A2–A11), with the exact phrases → ops examples:
  - "cut beat 16–32 and repeat it twice" → `Repeat(Absolute(beat,16,32), total_plays=2)`
  - "fade out the last 8 beats" → `Fade(FromEnd(beat,8), out)`
  - "remove bar 5" → `Remove(Absolute(bar,5))`
  - "loop the first 4 bars four times, then let the track play on" → `Repeat(FromStart(bar,4), total_plays=4)`
  - "repeat the last bar before the tempo change twice" → `Repeat(AtEvent(tempo_change,0,before,bar,1), total_plays=2)`
  - "cut beat 0 to beat 8" → `Remove(Absolute(beat,0,8))`
  - "chop out the boring part" → `get_sections` then `ask_clarification`
- "If a request is subjective, ambiguous in a way the conventions don't settle, or destructive beyond what was said: ask."
- "Few-shot examples must not reuse the eval sessions word for word" (to avoid overfitting; use paraphrases in the prompt and keep the exact eval phrasing for the evals).

### 6.8 Test sessions (`evals/sessions.yaml`): expectations as assertions
| Session | Turn | Expected (machine-checked) |
|---|---|---|
| S1 (A1) | "Cut beat 16–32 and repeat it twice." | 1 Repeat op; Δduration = +16 beats (±1 sample); grid has +16 beats; bar count +4; checks pass |
| | "Now fade out the last 8 beats." | Fade out over the last 8 beats; length unchanged; the final sample is ≈ 0 |
| | "Undo." | audio hash == state after turn 1 |
| | "Remove bar 5." | resolved against the turn-1 grid: beats 16–19 removed; Δ = −4 beats |
| S2 (A2) | "Loop the first 4 bars four times, then let the track play on." | Repeat(first 4 bars, total 4) → +12 bars; note the half-time level choice in the echo (tempo stated) |
| S3 (A5) | "Repeat the last bar before the tempo change twice." | grid has 2 segments and a tempo change at bar ~33; Repeat(bar 32, total 2); the new grid still has 2 segments; the echo names the tempo values |
| S4 (A1) | "Chop out the boring part." | **No state change**; reply contains ≥ 1 candidate with bar numbers from `get_sections`; is a question |
| S5 (A3) | "Cut beat 0 to beat 8." | Remove [0,8) (variable grid); Δ = −8 beats; bar numbers shift (the echo warns if not bar-aligned) |
| | "Delete bars 200–210." | Error naming the real bar count; state unchanged |
| S6 | "Sync A7 to A1, starting the overlap at A1's bar 33." | Routed to the sync tool (the LLM extracts `a=A1, b=A7, a_start_bar=33`); metrics per 5.9 |

For each session/turn the harness saves: transcript (JSON + MD), ops, resolved ops, echo, audio (FLAC, same bit depth), grid JSON, click audition of the edited audio, waveform PNG with the grid drawn on it, the check results.

Also add **extra robustness turns** (not in the brief, reported separately): "remove bar 0" (pickup exists/doesn't), "repeat beat 10–5", "gain +30 dB", "make it sound better", "fade in the first 2 bars", "move bars 9–12 to the start", "copy bar 3 to the end". These are the demo's pushback material.

### 6.9 Variable-tempo behaviour (should-have)
This needs no special-casing because every edit works on real beat times, not `index × period`. Unit test: on the 120→128 ramp clip, a repeat across the change keeps every beat within 1 sample of the expected position.

---

## 7. Preview UI (`server/`)

**Routes**
- `POST /api/tracks` (upload) → analyze → `{track_id, grid}`; `GET /api/tracks/{id}/peaks?px=2000` (min/max per bucket, server-side)
- `GET /api/tracks/{id}/audio`, `/click`, `/grid`
- `POST /api/sessions {track_id}`; `POST /api/sessions/{id}/chat {text}` → `{reply, echo, state_changed, ops, errors, grid, version}`
- `POST /api/sessions/{id}/undo|redo`; `GET /api/sessions/{id}/history`; downloads per turn
- `POST /api/sync {a, b, a_start_bar, b_start_bar}` → files + metrics
- `POST /api/recreate {track_id}` → score + page URL; `POST /api/recreate/{id}/chat`
- A progress channel: SSE `GET /api/jobs/{id}/events` for long jobs (analysis, Demucs) so the UI shows the stage and a % (UX score: "follow state, progress and errors without reading logs").

**UI (vanilla JS)**: **one persistent chat panel** (the single agent, Section 6.6) plus three view tabs, *Edit*, *Sync*, *Recreate*. The view switches automatically to whatever the last tool call produced; buttons and forms are shortcuts that send the same tool calls.
- Edit: waveform canvas (peaks), beat lines (thin), downbeats (thick + bar number every 4 bars), tempo-segment shading, a playhead synced to the `<audio>` element, click-to-seek, a toggle for "play with clicks", the chat panel, the history list with undo/redo buttons, the selected range highlighted after each echo, error toasts.
- Sync: choose A/B, bar inputs, render, players for the mix and the split version, the metrics table.
- Recreate: the original player and the generated page (iframe, sandboxed `allow-scripts` only) side by side, the per-track mixer lives inside the page, the score chat box, a download link for the HTML.

---

## 8. Part 3: Audio → playable Web Audio

### 8.1 Pipeline (`recreate/build_score.py`)
1. **Grid** from Part 1 → tempo `T`, bpb, first downbeat `t0`, bars `N` (A25). Loop length `L = N·bpb` beats.
2. **Separation**: Demucs `htdemucs` → drums/bass/other/vocals. Skip for clips detected as drums-only (bass+other stem energy < −30 dB relative) and note it.
3. **Drums** (`drums.py`): band envelopes from the drum stem:
   - kick: 30–150 Hz; snare: 150–400 Hz body plus 1.5–5 kHz noise (both required); hat: > 7 kHz.
   - Onset peak-picking per band (adaptive threshold, min gap 40 ms) → multi-label hits by construction.
   - Cross-band leakage suppression: a high-band onset counts as a snare only if the mid band also fires; a low-band onset co-occurring with a snare counts as a kick only if the low/mid energy ratio passes a threshold (calibrated on P1/P2 *dev renders*, documented).
   - Open vs closed hat: decay time (−20 dB) > 120 ms → open (46), else closed (42).
   - GM pitches: kick 36, snare 38, closed hat 42, open hat 46 (others optional: clap 39, toms 45/48/50).
   - Velocity: peak band amplitude mapped to 1–127 (log).
4. **Pitched** (`pitched.py`): Basic Pitch on the bass stem and the other stem (or the full mix for P3 if separation hurts: compare both on the dev render, pick one rule, write it down).
   - Bass: force monophonic (keep the strongest note per time), pitch range E1–G3, min duration 60 ms.
   - Melody/chords: polyphonic, min duration 50 ms, onset threshold tuned once on dev.
   - **Quantization**: compute timing in beats via the grid; snap to the 1/16 grid **only if** within 30% of a sixteenth, else keep the raw time; store both `start_beat` and `start_s_measured`. Report F with and without quantization (ablation).
5. **Timbre estimation** (`timbre.py`), simple and measured:
   - Kick: low-band peak frequency of the decay (fundamental) → `base_hz`; pitch-drop start ≈ 3× base; amplitude decay time.
   - Snare: spectral centroid of the noise part → band-pass center; decay.
   - Hats: centroid → high-pass cutoff; decay per type.
   - Bass: spectral centroid / fundamental ratio → low-pass cutoff; a brightness and decay estimate; oscillator saw vs square from the odd/even harmonic ratio.
   - Lead/piano: average harmonic amplitudes (first 16 partials) at note onsets → a `PeriodicWave` table; decay time.
6. **Write `score.json`** + `provenance` (which model/stem/threshold produced each track).

### 8.2 Score JSON (`schemas/score.schema.json`)
```json
{
  "schema_version": "1.0",
  "source": {"file": "P2.wav", "clip_start_s": 0.0, "bars": 4, "analysis": {"grid_tempo_bpm": 100.02, "separation": "htdemucs"}},
  "tempo_bpm": 100.0,
  "time_signature": [4, 4],
  "loop_beats": 16,
  "master": {"gain_db": -3.0},
  "tracks": [
    {"id": "drums", "kind": "drums", "gain_db": 0, "mute": false,
     "instruments": {
       "kick":  {"synth": "kick",  "params": {"base_hz": 52, "start_hz": 160, "pitch_decay_s": 0.045, "amp_decay_s": 0.35}},
       "snare": {"synth": "snare", "params": {"tone_hz": 190, "noise_bp_hz": 2400, "decay_s": 0.18}},
       "hat_closed": {"synth": "hat", "params": {"hp_hz": 8000, "decay_s": 0.04}},
       "hat_open":   {"synth": "hat", "params": {"hp_hz": 7500, "decay_s": 0.28}}},
     "notes": [{"start_beat": 0.0, "duration_beats": 0.25, "pitch": 36, "instrument": "kick", "velocity": 110, "start_s_measured": 0.003}]},
    {"id": "bass", "kind": "pitched", "gain_db": -2, "mute": false,
     "synth": {"type": "subtractive", "osc": "sawtooth", "cutoff_hz": 700, "resonance": 4, "env_amount_hz": 900, "attack_s": 0.005, "decay_s": 0.2, "sustain": 0.6, "release_s": 0.08},
     "notes": [{"start_beat": 0.5, "duration_beats": 0.5, "pitch": 36, "velocity": 96, "start_s_measured": 0.301}]}
  ],
  "provenance": {"drums": "band-onset v1 on htdemucs drums", "bass": "basic-pitch 0.x on htdemucs bass, mono, quantize<=30%"}
}
```
Notes are in **beats** (so changing the tempo is trivial and analysis is decoupled from playback); measured seconds are kept for evals.

### 8.3 The page (`page.py`, `templates/player.html.j2`, `engine/synth-engine.js`)
- One self-contained HTML file: inline CSS, the inlined engine JS, the score embedded as `<script type="application/json" id="score">` with `<`, `>`, `&` escaped (`<` …) so it can't break out.
- **CSP**: `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src 'none'; connect-src 'none'">` → **no network requests** are possible.
- **Web Audio API nodes used (synthesis only, per the brief):** `AudioContext` (live) / `OfflineAudioContext` (renders), `OscillatorNode` (sine/saw/square/triangle + custom `PeriodicWave` wavetables), `AudioBuffer` + `AudioBufferSourceNode` (seeded white noise *generated in JS*, never samples of the original), `BiquadFilterNode` (lowpass/highpass/bandpass), `GainNode` (envelopes via `setValueAtTime` / `linearRampToValueAtTime` / `exponentialRampToValueAtTime` / `setTargetAtTime`), FM = an oscillator → gain → another oscillator's `.frequency`, `DynamicsCompressorNode` on the master, `StereoPannerNode` (optional). No `MediaElementSource`, no `decodeAudioData`, no `fetch`, no `<audio>` tags.
- **Browser autoplay policy:** Chrome/Safari keep an `AudioContext` suspended until a user gesture. The page creates the context (or calls `ctx.resume()`) **inside the Play button's click handler**, and shows a "click Play to start" state. Offline rendering needs no gesture (`OfflineAudioContext`).
- **Stop/Play:** Stop cancels the scheduler, ramps master gain to 0 over 20 ms (no click), then disconnects the active voices; Play restarts from loop position 0 on the next scheduler tick.
- **Engine** (hand-written, fixed, unit-checked):
  - `buildVoice(ctx, track, note, when)` works on any `BaseAudioContext` (the same code for realtime and offline).
  - Kick: sine osc + exponential frequency ramp start_hz→base_hz + amp env. Snare: seeded-noise buffer → band-pass + triangle tone. Hats: noise → high-pass (+ band-pass) + short env. Bass: osc → BiquadFilter low-pass with a filter envelope (ADSR). Lead/piano: `PeriodicWave` from the score harmonics (or FM: carrier + modulator with a decaying index) + amp env, polyphonic.
  - **Seeded PRNG** (mulberry32) for the noise buffers → offline renders are bit-reproducible.
  - Master: per-track GainNode → master gain → DynamicsCompressor (gentle limiting).
  - **Scheduler**: a lookahead scheduler (setInterval 25 ms, schedule 120 ms ahead) over an absolute loop timeline `loopStart + k·loopDur + start_beat·60/T` → loops seamlessly with no drift; notes past the loop end are truncated with a 5 ms release.
  - UI: Play/Stop, BPM field, per-track mute/solo/gain sliders (the mixer, a should-have), loop counter.
  - `window.BeatAgent = { score, renderOffline({loops, sampleRate}) → Promise<{wavBase64}> }` — builds an `OfflineAudioContext(2, frames, sr)`, schedules `loops` iterations, renders, encodes 16-bit WAV in JS.

### 8.4 Offline render (`render/offline.py`)
- Playwright Chromium headless; `page.route("**/*", abort unless file:// or data:)`; count requests with `page.on("request")` and **assert 0 non-file requests** (logged in the results).
- `await page.evaluate("BeatAgent.renderOffline({loops: N, sampleRate: 44100})")` → save `P*_render.wav`.

### 8.5 Recreate chat (`recreate_agent.py` = tool module of the single agent, Section 6.6), should-have
Whitelisted tools only: `set_mute(track, bool)`, `set_solo`, `set_gain(track, db)`, `set_tempo(bpm 40–240)`, `adjust_param(track, param ∈ whitelist, relative_pct | absolute)` with clamps. "Make the bass brighter" → `adjust_param(bass, cutoff_hz, +40%)`; the echo restates the exact before→after values. The page is re-rendered from the template. The LLM never emits JS/HTML.

### 8.6 Part 3 metrics (`evals/part3.py`)
- **Note F** (onset-only, ±50 ms, `mir_eval.transcription.precision_recall_f1_overlap(..., offset_ratio=None, onset_tolerance=0.05)`), score notes (seconds = t0 + start_beat·60/T, using the **measured** times and the quantized times as two rows) vs the reference MIDI. Reported per track and overall. Drums: compare per instrument class (pitches mapped to class IDs → fake Hz for mir_eval), plus a class-agnostic "any drum onset" F.
- **Rendered onset timing**: onsets in `P*_render.wav` vs the original clip (librosa `onset_detect` with backtrack, the same parameters for both), `mir_eval.onset.f_measure(window=0.05)` plus the median |Δ| of matched pairs. Per stem where possible (render with only the drum track vs the Demucs drum stem) as well as for the full mix.
- **Seamless loop check**: render 2 loops; there is an onset at the loop boundary iff there is one at t=0; the inter-onset interval across the boundary matches the in-loop one within 1 ms.
- P4: no note F (no ref); report the onset F vs the original and a qualitative "what it got right / missed" written after listening.

---

## 9. Eval harness and report

- `make eval` → `python -m evals.run_all` runs: build/verify the test pack → Part 1 (all A clips) → sync → Part 2 sessions (+ robustness turns) → Part 3 (P1–P4) → `evals/RESULTS.md` + `evals/results/**`.
- Each part also runs alone: `make eval-part1|part2|part3`.
- `RESULTS.md` (generated, nothing typed by hand):
  1. Environment: CPU, RAM, OS, versions, git SHA, date, LLM model, total LLM $.
  2. Part 1 table: clip | origin | tempo ref/est | grid type | beat F (untrim/trim) | CMLt | AMLt | downbeat F | conf | runtime | target ✅/❌.
  3. Drift plot and stats for A1; sync stats + plots.
  4. Part 2: per session/turn: user text | ops | echo (short) | expected | pass/fail | splice clicks | format kept | grid-truth F.
  5. Part 3: per clip/track: P/R/F (measured/quantized) | render onset F | median Δ | network requests | loop seamless.
  6. Ablations: refinement on/off; quantize on/off; librosa baseline.
  7. **Failure analysis per clip**, written by hand after looking at the numbers and listening (marked as human-written).
- `LISTENING_NOTES.md`: a template the human fills in while listening to every click audition, edit, sync render and recreation. The plan can't automate this, and the brief grades "evidence you listened". **The implementing agent must not fill it in.**
- Artifacts: FLAC (lossless, keeps bit depth, about half the size of WAV); **never MP3 for timing-critical outputs** (encoder delay). Track `evals/results/**/*.flac|wav` with Git LFS; if LFS is a problem, attach a release zip and say so in the README.

---

## 10. Packaging and run commands

- `.env.example`: `ANTHROPIC_API_KEY=`, `LLM_MODEL=`, `LLM_REPLAY=1`, `LLM_MAX_USD=5`, `DATA_DIR=/data`.
- `Dockerfile`: the Playwright Python base image (pinned) → apt `ffmpeg rubberband-cli libsndfile1 fluidsynth` → CPU torch → `pip install -r requirements.txt` → **pre-download** the Beat This!, Demucs and Basic Pitch weights at build time (so runs work offline and the first run is fast) → copy the SoundFont (if its license allows; otherwise download it in `make testpack`).
- `docker-compose.yml`: service `app` (port 8000, `.env`, volume `./data`, `./evals/results`); service `evals` (`command: make eval`, profile `eval`).
- **One command**: `docker compose up` → app at http://localhost:8000 with the test pack preloaded; `docker compose run --rm evals` → the full eval. `make demo` = testpack + eval + app (for non-Docker users with Python 3.11 + rubberband on PATH).
- `LLM_MAX_USD` guard: the ledger aborts with a clear message before passing the cap.
- Windows note in the README: use Docker Desktop (Rubber Band and Chromium are inside the image).

---

## 11. Implementation phases (order, outputs, done-when)

Do the phases in order; each ends with green tests and a commit. Hour figures are rough focus time.

| Phase | Scope | Done when |
|---|---|---|
| **P0 Scaffold** (1 h) | repo, pyproject, Dockerfile builds, Makefile, `.env.example`, CI-less `make test`, `audio_io` + tests | `docker compose build` OK; load/save round-trip keeps sr/subtype for WAV16/WAV24/FLAC/MP3 |
| **P1 Test pack** (2 h) | `build_synthetic.py` A1–A7, P1–P4 + MIDI + FluidSynth, manifest | `make testpack` is deterministic (same hashes twice); annotations validated by playing clicks over them |
| **P2 Grid** (4 h) | beats.py, grid.py, meter.py, confidence.py, grid JSON, click audition, part1 eval | A1 beat F ≥ 0.9, drift within 10 ms (or an honest ❌ with a cause); a 6-min track < 60 s on CPU; unit tests for the fitter (synthetic beat lists with jitter, missing beats, tempo step) |
| **P3 Sync** (2 h) | sync.py + metrics + plots | A7→A1 kick median ≤ 5 ms / max ≤ 15 ms, or a documented miss |
| **P4 Edit engine** (4 h) | ops, resolve, engine, splice, history, echo, checks, unit tests | All op types pass on synthetic click-tracks: exact sample counts, grid consistency, click score < 3, undo/redo identity |
| **P5 Agent** (3 h) | llm.py (cache, ledger, replay), prompts, tools, edit_agent, sessions.yaml, part2 eval | All 6 sessions pass their assertions; the S4/S5-turn-2 pushbacks work; the cache is committed |
| **P6 UI** (3 h) | FastAPI routes, SSE progress, waveform/grid canvas, chat, history, sync tab | Upload → analyze → chat edit → hear the result with the grid redrawn, all without reading logs |
| **P7 Part 3** (6 h) | separate, drums, pitched, timbre, score, page/engine, offline render, part3 eval, recreate tab + chat | P1–P3 pages play/loop; renders measured; zero network requests asserted |
| **P8 Docs & demo** (2 h) | README (status table filled from RESULTS.md), DECISIONS.md, LISTENING_NOTES (by the human), demo script | A fresh clone + `docker compose up` works on a second machine/VM |

**Cut line if behind:** drop the recreate chat → drop the mixer → drop the P3/P4 polish → keep P1/P2 + drums+bass for P2. Write down every cut in the README status table.

---

## 12. Testing strategy (unit level, `tests/`)

- `test_grid.py`: beat lists with known truth (constant, jittered σ = 5/15 ms, 5% missed, 3% extra, tempo step, ramp, live random walk) → classification correct; constant-fit max error < 2 ms on jitter 5 ms; change point within ±1 beat.
- `test_ops_resolve.py`: every RangeRef kind; inclusivity conventions; pickup bar 0; errors for out-of-range/empty/event missing; bar-alignment warning.
- `test_engine.py`: on a click-track with one impulse per beat: after each op, impulses land exactly at the new grid beat samples (±0 samples); lengths exact; repeat ×N; move/copy order; fade curve endpoints; gain clipping refusal.
- `test_splice.py`: splicing two uncorrelated sines → click score < 3; total length exact.
- `test_history.py`: undo/redo/branching; recompute-from-original == cached.
- `test_score.py`: schema round-trip; seconds↔beats; quantization rule.
- JS engine: a Playwright smoke test renders a 1-note score and checks the peak time of the kick == expected ±1 ms.

---

## 13. DECISIONS.md: the entries to write (5–10 main + the assumptions list)

1. **Beat This! + our own grid fitter instead of madmom DBN or librosa** — options, the frame-resolution issue, phase refinement, what would change my mind (if refinement doesn't help on real data).
2. **Constant / piecewise / free-variable grid classification** — thresholds, why not always variable (DJ grids need a constant period to stop drift).
3. **Rubber Band time-map sync instead of a constant ratio** — handles variable tempo and residual drift; cost: dependency on the CLI binary.
4. **Typed edit ops with code-resolved relative references (FromEnd, AtEvent)** — the LLM never computes indices from durations; why that matters (A5 "before the tempo change").
5. **Code-generated echoes, LLM only provides the "reading" sentence** — trust and auditability.
6. **Splice design (7 ms pre-roll + 10 ms equal-power crossfade, exact-length)** — the alternatives (zero-crossing snapping fails on stereo and moves the grid), measured click scores.
7. **Fixed JS engine + data-only score; the LLM never writes JS** — security (CSP, no exfiltration), determinism, testability.
8. **Substitute test pack** — synthetic exactness vs realism; how REAL clips are reported separately; the drop-in manifest.
9. **LLM cache + replay** — reproducible evals at $0 for reviewers; the budget guard.
10. **Scope cuts** — what wasn't built (e.g. real-time stretching in the UI, swing-aware quantization, a learned drum classifier).

Plus the **assumptions list** = Section 2, and **what I chose not to build**.

---

## 14. README skeleton

1. What it is (3 lines) + the demo video link.
2. **One command** (Docker) + the non-Docker path.
3. Architecture diagram: `audio → analysis (Beat This!, grid fitter) → Grid JSON → {click, sync, edit engine} ; chat → LLM (tools, typed ops) → resolver/validator → engine → echo ; clip → Demucs/Basic Pitch/drum detector → score.json → fixed engine → HTML → Playwright render → evals`. Mark the LLM boundary visibly.
4. Conventions (the indexing rules).
5. **Honest status table**: Feature | Status (✅ works / 🟡 partial / ❌ missing) | Evidence (link into evals/results) | Notes. Every number links to `RESULTS.md`.
6. Results summary (copied from RESULTS.md by the report script, not typed).
7. Known problems — the top 3 (also in the video).
8. Test data provenance.
9. Cost: LLM $ spent during the full eval.

---

## 15. Demo video script (≤ 10 min, face cam + screen + voiceover, Loom)

| Time | Show |
|---|---|
| 0:00–0:45 | Who/what; the core rule (LLM interprets, code measures); the architecture diagram with the LLM boundary |
| 0:45–2:00 | Upload A1 → progress → grid on the waveform; **play the click audition**; show the grid JSON conventions + A1 drift numbers |
| 2:00–3:15 | **Sync A7→A1 at bar 33**: play the mix, then the split L/R; show the kick-offset histogram and median/max |
| 3:15–5:30 | Chat edits on A1: "cut beat 16–32 and repeat it twice" (read the echo aloud), fade, undo, remove bar 5 (the grid redraws). **Pushback**: "chop out the boring part" → candidates; "delete bars 200–210" on A3 → error; "gain +30 dB" → refusal with the max safe gain |
| 5:30–7:15 | Recreation: P2 original vs the generated page side by side; mute drums / make the bass brighter / play at 140 via chat; show `score.json` and that the page makes no network requests; play P4 and say honestly what fails |
| 7:15–8:45 | Code walkthrough: `edit/ops.py` → `resolve.py` → `engine.py`; `analysis/grid.py`; `recreate/score_model.py` + `synth-engine.js`; `evals/` + RESULTS.md |
| 8:45–10:00 | **Top three known problems** (taken from the real results, e.g. 6/8 metrical level, synthetic-vs-real test gap, drum classifier confusions on dense mixes) + what I'd do next |

---

## 16. Risk register

| Risk | Mitigation |
|---|---|
| Beat This!/torch install size or API mismatch | CPU wheel index; verify the API on install; fallback: the `small0` checkpoint; last resort: madmom in a separate env (document) |
| Beat This! too slow on CPU (> 60 s / 6 min) | `small0` checkpoint; analysis at 22.05 kHz; measure and report honestly |
| Basic Pitch TF conflicts | `basic-pitch[onnx]`; pin; isolate in the Docker image |
| Demucs CPU time on 16 bars | Fine (~tens of s); cache stems per clip hash |
| pyrubberband lacks `timemap_stretch` | Call the `rubberband --timemap` CLI directly |
| Synthetic pack too easy → numbers that look good but mean little | Add real clips if approved; report SYNTHETIC/REAL separately; say so in the README and the video |
| LLM picks the wrong op type | Forced tool schema, few-shot paraphrases, validation + one retry, echo + undo; session assertions catch regressions |
| Overclaiming | RESULTS.md generated; the README status table links to the evidence; LISTENING_NOTES written by a human |
| Repo size from audio | FLAC + Git LFS or a release zip |

---

## 17. Submission checklist

- [ ] Public GitHub repo with README, DECISIONS.md, evals/ (harness + RESULTS.md + artifacts), LISTENING_NOTES.md (human), .env.example, no secrets (run `git log -p | grep -i key` as a check)
- [ ] `docker compose up` and `docker compose run --rm evals` verified from a fresh clone
- [ ] Loom video ≤ 10 min, cam + mic on, voiceover, covers everything in Section 15
- [ ] Email to the addresses in the brief, subject: "Applied AI Engineer Assignment Submission – (Your Name)", with the repo link, video link, deployed URL (optional), and a 3-line honest summary

---

## 18. How to drive the implementing agent with this plan

Give it **one phase at a time** (Section 11), e.g.:

> "Read PLAN.md fully. Implement Phase P2 (Grid) exactly as specified in Sections 5.1–5.7 and 5.9 (Part 1 metrics only). Follow the conventions in Section 2. Write the unit tests in Section 12 for the grid. Do not change schemas without updating PLAN.md and DECISIONS.md. When done, run `make test` and `make eval-part1`, paste the results table, and list anything that misses a target with your diagnosis. Do not tune thresholds by looking at the eval references of the clip being scored."

Rules to repeat to it every phase:
1. The LLM never outputs times, tempos, notes or code.
2. Never claim a number that wasn't produced by a script in this repo.
3. Never fill in LISTENING_NOTES.md.
4. Keep the ambiguity decisions in Section 2 unless the user changes them; any new ambiguity → add it to DECISIONS.md.
