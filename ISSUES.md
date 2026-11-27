# ISSUES — open problems, missed targets, and things I could not obtain

Written by the agent from the numbers in `evals/RESULTS.md`, `evals/FAILURE_ANALYSIS.md` and `DECISIONS.md`. Nothing here comes from listening. For each item: what happened, what I know, what I need from you.

---

## A. Targets missed

### A1. Sync worst-case kick offset: 26.5 ms vs target ≤ 15 ms ❌
- Setup: A7 → A1, bar 33 ↔ bar 1. Median (bias-corrected) 4.47 ms passes the ≤ 5 ms target; the maximum fails.
- Known: the stretch engine alone has median 1.55 ms and max 12.6 ms. So most of the error comes from the kick detector's bias and the Beat This! 20 ms frame resolution (re-tracked downbeats), not from Rubber Band.
- Not known: which kicks are the 26 ms outliers. Suspects: segment seams (8 ms) and per-segment grid refinement.
- **Need from you:** a fix or direction (e.g. align on sub-frame refined downbeats; per-segment re-measurement; a different kick detector).

---

## B. Passed, but with weaknesses

### B1. Part 1, A2: one beat dropped (191 of 192)
- Beat F 0.997 passes, but the last beat is missing, so max error is 666 ms.
- Cause: Beat This! misses a beat; my grid fitter does not recover the final beat.
- **Need:** whether to add tail extrapolation/recovery like the head one (`extended_beats`).

### B2. Part 1, A3 (variable tempo): max error 27 ms (median 6.4, p95 19)
- Passes its target, but the worst case is large.

### B3. Confidence score is barely informative
- Pearson r = 0.22 with trimmed-F over 7 clips; every clip passes, so the F range is narrow. Not validated as a failure signal.
- **Need:** data with failures, or a different confidence definition.

### B4. Beat This! misses a beat at t = 0
- Rotated the P2 loop by a bar. Workaround: back-extrapolate beats to −20 ms (`BACK_TOL_S = 0.02`). A workaround, not a fix of the tracker.

---

## C. Part 3 (audio → Web Audio page)

### C1. Drum detection is the weakest part
- Note F: P1 per-class 0.857, P2 0.789. Ghost notes are missed.
- Thresholds hit the edge of the calibration grid (k = 1.5 for all classes), so the true optimum may be outside it. Best dev F was only 0.78 after bias/decay fixes.
- **Need:** a better detector approach, or permission to widen the search / use a learned model.

### C2. Loop-2 waveform differs from loop 1 on drum clips (−1.7 to −3 dB error, < 1 kHz)
- Onsets match within 2 ms and frame counts are exact; cause of the waveform difference not isolated (not a sample-alignment problem; noise seed already made per-loop identical).
- P3 is −24 dB (fine).

### C3. Melody-source choice unverified
- Rule: use the "other" stem as melody source when it dominates (P3, P4); P1 is drums-only; P2 has no melody source. I never ran the mix-vs-other-stem comparison.

### C4. P4 melodic parts merged into one `keys` track
- No separation of lead/pad/etc.

### C5. Thresholds tuned on dev renders from the same generator
- Basic Pitch thresholds (onset 0.65, frame 0.3, min amp 0.55) and drum params were calibrated on synthetic dev clips. Note F = 1.0 (P2 bass, P3 keys) will not transfer to real music.

### C6. P4 has no reference
- Only the loop/network/render checks apply.

---

## D. Things I could not obtain or do

### D1. Real test pack
- PLAN.md's clips were not attached; **all data is synthetic** (`testpack/build_synthetic.py`). No real-music results exist.
- **Need:** the real clips (or confirmation to proceed without).

### D2. LLM API key
- No key available, so Part 2 and the agent evals ran on the offline `RuleBasedProvider`. 19/19 turns pass, but this tests resolver/engine/echo, **not** a language model's interpretation of free-form wording. LLM spend: $0.
- **Need:** an API key (or a decision on provider/model) to rerun Part 2 with a real model.

### D3. Listening
- `LISTENING_NOTES.md` is a blank human template (by the plan's rules, I do not fill it). Splice quality, sync feel and the generated pages have not been listened to.

### D4. Docker
- Dockerfile written, **never built**; the Playwright base-image tag is unverified.

### D5. Git
- The directory is not a git repository; no commits and no SHA in RESULTS.md.

---

## E. Smaller things

- `tests/test_engine.py::test_gain_clip_refusal_and_ok` has a leftover `or True` assertion (weakens the test).
- UI: the P2 chip shows 3 bars (Part 1 grid gap from the missing t=0 beat).
- Static files are browser-cached; UI changes need a cache reload.
- Sandboxed iframe `src` rendered blank in the pane; I use `srcdoc` instead.

---

## Where to find evidence
- `evals/RESULTS.md` — all numbers (generated; do not edit)
- `evals/FAILURE_ANALYSIS.md` — per-clip analysis
- `DECISIONS.md` — decisions, deviations, ambiguities A1–A27, N1–N4
- `README.md` — run instructions and status table
