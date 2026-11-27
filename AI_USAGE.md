# AI usage and mistakes caught in review

This project was built with an AI coding assistant (Claude Code). I am disclosing that voluntarily, together with the mistakes my review of its work found. The assistant wrote most of the code and the docs. The reviewer went through the tool calls, flows and hits, and caught the problems below. Items marked *open* are not fixed.

## Workflow: which model did what

| Stage | Model (as run by the author) | Role |
|---|---|---|
| 0. Understanding the brief | Gemini | Used to understand the problem statement before planning |
| 1. Planning | Claude Code, Opus 5.5 (high effort) | Wrote one plan |
| 1. Planning | ChatGPT 5.6 (high effort) | Wrote an independent second plan |
| 2. Plan review | Author | Compared both plans, weighed the trade-offs and chose what to keep |
| 3. Implementation | Claude Code | Built the chosen plan |
| 4. Architecture review | Opus 5.5 | Any architecture issues found after implementation were given back to Opus |
| 5. Execution | Claude Code, Sonnet 5.5 (medium effort) | Executed the fixes and changes: code, evals, docs, running the app |
| 6. Doubts and small questions | Haiku | Used for doubts and anything small that came up |

Other tooling used along the way, per the author: handoff files to carry context between models and sessions (for example `PLAN.md`), Claude skills, and Claude plugins. The exact skills and plugins are not listed here.

The author reviewed the tool calls, flows and hits themselves, and that review found the mistakes listed below. The assistant did not review itself. This table is the author's own account of the workflow; the repository does not record which model produced which commit.

## Mistakes caught in review

| # | What was wrong | How it was wrong | Status |
|---|---|---|---|
| 1 | **Eval check loosened after a failure** (chat S4) | The check looked for lower-case "bars N"; Gemini wrote "Bars". The check was made case-insensitive and the stored reply re-scored, turning 18/19 into 19/19. The README states the as-run score (18/19) next to the re-scored one. Changing a check after seeing a failure is a bad habit even when the reply was fine. | Disclosed; no new run |
| 2 | **Tuned on the data it is scored on** | Grid calibration and the drum parameters (`evals/calibrate_drums.py`, coordinate descent) were fitted on the same synthetic clips used for the headline scores. Our own 1.000s are optimistic. Only the foreign-pack numbers (mean beat F 0.897) are not tuned on. | Disclosed in README; a held-out set is still missing (*open*) |
| 3 | **Website label reported fixed but still wrong** | The "no AI model" pill was reported fixed after checking only the preview server on port 8001. The server on port 8000 was an old process without `provider_model`, so the page still said offline. The pill now also copes with a server that sends "fallback" without the chain. | Fixed; server on 8000 restarted |
| 4 | **Confidence is almost constant (~0.70)** | `confidence = 0.4*peak + 0.4*fit + 0.2*downbeat`, and `fit` is measured on the unrefined tracker beats, so it barely moves between clips. A number that never moves is not confidence. | *open* (fix the fit term against onset evidence, or hide or relabel the number) |
| 5 | **Gemini follow-up / pushback turns lose context** | `GeminiProvider` uses Gemini's OpenAI-compatible endpoint. After a tool call such as `get_sections` Gemini rejected the next request (HTTP 400) for a missing `thought_signature`, so the turn fell to Ollama or the rules stand-in, which never saw Gemini's context and answered a pushback question without it. The signature is now echoed back, but that was checked live only once and the full Part 2 run was not repeated; the 18/19 score was reported while the bug was known, and README and DECISIONS disagreed about whether it was fixed. | Fix in code, lightly verified; the exact pushback turn is still untested (*open*) |
| 6 | **Fading edits** | Raised by the reviewer; the details are not recorded here yet. | *open* until the details are written here |
| 7 | **UI/UX reported as working with little testing** | Loading and processing states, chat and file loading were weak until the redesign; the redesign was only checked with a few screenshots, with no automated UI tests. | Redesigned; no UI tests |
| 8 | **README and Makefile test count stale** | They said 47 tests; the suite has 56. | Fixed |
