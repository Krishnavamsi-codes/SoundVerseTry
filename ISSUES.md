# ISSUES — status after applying the proposed fixes

Numbers come from `evals/RESULTS.md` (regenerated). ✅ resolved · 🟡 partly · ❌ open · ⛔ needs something only you can provide.
Note: the fix list I received was cut off partway through item 16, so items 17–20 had no supplied solution; I handled 17 myself.

## Targets
| # | Issue | Status | What happened |
|---|---|---|---|
| 1 | Sync worst-case 26.5 ms vs ≤ 15 ms | ✅ | It was a **measurement artifact**: A1 has a kick-less breakdown (beats ~64–102 of the window) and the old detector timed bass notes there. Stretch map, grids and seams were fine (disabling the 30 s split changed nothing). New matched-filter detector is within 0.03 ms of the references on unstretched audio, A-vs-A = 0; **62 kicks scored of 120 beats, median 1.30 ms, p95 6.5 ms, max 8.75 ms**. Caveat: the template is built from reference-aligned audio. |

## Passed but weak
| # | Issue | Status | What happened |
|---|---|---|---|
| 2 | A2 last beat missing | ✅ | Grid extension past the last detected beat while onset-supported: 192/192, max error 1.3 ms. |
| 3 | A3 max 27 ms | 🟡 | Local-linear smoothing tried: only window ±2 helps (max 23.9 ms), ±3 and wider are worse; not adopted. The reference itself deviates up to 31 ms from its own smooth fit, so most of it is irreducible jitter. |
| 4 | Confidence barely informative (r = 0.22) | ❌ | Degraded-variant study not done. |
| 5 | Beat This! misses t = 0 | 🟡 | The proposed 1 s edge padding was implemented and **reverted**: it turned A1 into `variable` (F 0.907) and lost 5 beats on A6. The −20 ms back-extrapolation workaround stays (Part 3 loop tiling was not tried). |

## Part 3
| # | Issue | Status | What happened |
|---|---|---|---|
| 6 | Drums weak | 🟡 | Floor 0.08→0.12 and hat/snare ratio 1.2→0.8: dev F 0.78→0.8375, P2 0.789→**0.862**, P1 unchanged 0.857. k down to 0.5 and local windows gave no gain; the optimum is interior now. Ghost notes still missed. Per-band k-sweeps beyond this and a learned model not tried. |
| 7 | Loop 2 ≠ loop 1 (−2…−3 dB) | ✅ | Cause: the loop length wasn't a whole number of 128-frame Web Audio blocks (a lone kick: +0.7 dB before, −33.8 dB after block-aligning). Not the compressor, not noise seeding. Engine now snaps loop length (< 0.02 % tempo change) and note starts to whole samples. Steady state loop 3 vs 2: −28 (P1), −37 (P2), −71 (P3), −41 dB (P4). Loop 2 vs 1 is −19…−25 dB (loop 1 has no tails from a previous loop). |
| 8 | Melody source never compared | ✅ | Held-out renders (seeds 7000/8000): `other` stem mean F 0.877 vs mix 0.735 (P4-style 0.75 vs 0.46–0.48; P3-style tie 1.0). |
| 9 | P4 melodic parts merged | ❌ | Track splitting not done. |
| 10 | Thresholds tuned on same generator | 🟡 | Held-out numbers now reported: piano-style F 1.0, but dense P4-style melodic material only **0.75–0.76**. So F = 1.0 does not generalise even within the generator. No separate frozen held-out *drum* set beyond P1/P2. |
| 11 | P4 has no reference | ❌ | Proxy metrics (chroma similarity, cycle consistency) not added. |

## Could not obtain / do
| # | Issue | Status | What happened |
|---|---|---|---|
| 12 | No real test pack | ⛔ | Still all synthetic. Send real clips (same names/annotation format) to rerun. |
| 13 | No LLM key | ⛔ | Part 2 still ran on the rule-based stand-in (19/19, $0). Ollama provider not written (no local Ollama to verify against). Needs an API key or a local model. |
| 14 | Listening | ⛔ | `evals/listening_checklist.py` now generates `evals/LISTENING_CHECKLIST.md` (58 timestamped rows, verdict columns blank). A human still has to listen. |
| 15 | Docker | 🟡 | `Dockerfile` rewritten (`python:3.12-slim`, no pinned Playwright tag, `playwright install --with-deps chromium`). **Still never built.** |
| 16 | Not a git repo | ✅ | Initialised and committed (`5a69820`); large regenerable audio is git-ignored. |

## Minor
| # | Issue | Status |
|---|---|---|
| 17 | `or True` in `test_gain_clip_refusal_and_ok` | ✅ replaced with a −6 dB RMS check and an "outside the range unchanged" check |
| 18 | UI P2 chip shows 3 bars | ❌ Part 1 grid for P2 still lacks the t = 0 beat |
| 19 | Static files cached by browser | ❌ |
| 20 | Sandboxed iframe `src` blank | ❌ (using `srcdoc`) |

## State
47 tests pass. All evals rerun after the changes (`python -m evals.run_all`; melody comparison via `python -m evals.melody_source`).
