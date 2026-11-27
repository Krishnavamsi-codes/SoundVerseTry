"""Generate evals/LISTENING_CHECKLIST.md: specific timestamps for a human to listen to. The verdict columns are left
blank on purpose; this script never fills them in (and LISTENING_NOTES.md stays a human-only template).

Run: python -m evals.listening_checklist
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

R = Path("evals/results")
OUT = Path("evals/LISTENING_CHECKLIST.md")


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:06.3f}"


def main():
    rng = np.random.default_rng(0)
    L = ["# LISTENING CHECKLIST (generated; verdict columns are for a human)\n",
         "Headphones. For `*_click_stereo.flac` the original is on the left and the clicks on the right.\n",
         "| artifact | file | time | what to check | heard OK? | note |", "|---|---|---|---|---|---|"]
    for gj in sorted((R / "part1").glob("A*/grid.json")):
        cid = gj.parent.name
        g = json.loads(gj.read_text())
        beats = g["beats"]
        downs = [b["time"] for b in beats if b["is_downbeat"]]
        if not downs:
            continue
        picks = sorted({downs[0], downs[-1], *[downs[i] for i in rng.choice(len(downs), min(4, len(downs)), replace=False)]})
        for t in picks:
            L.append(f"| {cid} click audition | `evals/results/part1/{cid}/{cid}_click_stereo.flac` | {mmss(t)} | click on the downbeat? | | |")
        for ch in g.get("tempo_changes", []):
            L.append(f"| {cid} tempo change | same | {mmss(ch['time'] - 4)}-{mmss(ch['time'] + 4)} | clicks follow the change? | | |")
    sj = R / "sync_A7_to_A1" / "sync.json"
    if sj.exists():
        d = json.loads(sj.read_text())
        for t in (0.0, 30.0, d["duration_s"] - 1.0):
            L.append(f"| Sync A7→A1 | `evals/results/sync_A7_to_A1/sync_split.flac` and `sync_mix.flac` | {mmss(t)} | kicks locked? stretch artifacts? | | |")
    p3 = R / "part3" / "part3.json"
    if p3.exists():
        for cid, r in json.loads(p3.read_text()).items():
            Ls = r["loop_check"]["loop_s"]
            L.append(f"| {cid} recreate | `evals/results/part3/{cid}/{cid}_render_2loops.wav` | {mmss(Ls - 1)}-{mmss(Ls + 1)} | loop point seamless? | | |")
            L.append(f"| {cid} recreate vs original | `{cid}_render.wav` vs the source clip | 0:00-{mmss(Ls)} | same groove / parts? what is missing? | | |")
    for sdir in sorted((R / "part2").glob("S*")):
        L.append(f"| Part 2 {sdir.name} | `{sdir.as_posix()}` | each splice (see the echo in part2.json) | click or glitch at splices? | | |")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT, f"({len(L) - 4} rows)")


if __name__ == "__main__":
    main()
