# Output audio excerpts

Short Ogg Vorbis (lossy, ~10x smaller) excerpts of the evaluation outputs (the full files are ~900 MB and git-ignored; `make eval` regenerates them under `evals/results/`).

- `part1_click/`: click audition (original mixed with a click on the detected grid), 8 s at start / middle / end of each clip
- `sync_A7_to_A1/`: the 60 s overlap (A7 stretched to A1, downbeats aligned at A1 bar 33); `sync_split` has A on the left, B on the right
- `part2_edits/`: ~14 s around the first edited region of every chat turn, with the agent's reply next to it
- `part3_renders/`: the offline headless-browser renders of the recreated P1-P4 pages

These excerpts were generated, **not listened to** by the author; see `LISTENING_NOTES.md`.
