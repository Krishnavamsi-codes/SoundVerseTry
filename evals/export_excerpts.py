"""Copy short excerpts of the (git-ignored, ~900 MB) output audio into outputs/ so reviewers can listen without running anything.

Excerpts are Ogg Vorbis (lossy, ~10x smaller), so they are NOT bit-exact copies of the 24-bit originals; the full files come from `make eval`.
  python -m evals.export_excerpts
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "evals" / "results"
OUT = ROOT / "outputs"


def cut(src: Path, dst: Path, t0: float, dur: float):
    info = sf.info(str(src))
    sr = info.samplerate
    a = max(0, int(t0 * sr))
    n = min(int(dur * sr), info.frames - a)
    x, _ = sf.read(str(src), start=a, frames=n, dtype="float32", always_2d=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with sf.SoundFile(str(dst), "w", samplerate=sr, channels=x.shape[1], subtype="VORBIS", format="OGG") as f:
        for i in range(0, len(x), 16384):  # chunked: one big write overflows libsndfile's stack for Vorbis on Windows
            f.write(x[i:i + 16384])


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    # Part 1: click audition, 8 s at start / middle / end
    for f in sorted((RES / "part1").glob("A*/A*_click.flac")):
        cid = f.parent.name
        total = sf.info(str(f)).duration
        for tag, frac in (("start", 0.0), ("middle", 0.5), ("end", 1.0)):
            t0 = 0.0 if frac == 0 else (total - 8.0 if frac == 1 else total * frac - 4.0)
            cut(f, OUT / "part1_click" / f"{cid}_click_{tag}.ogg", t0, 8.0)
    # Sync: the full 60 s overlap renders (already short)
    for name in ("sync_mix.flac", "sync_split.flac"):
        s = RES / "sync_A7_to_A1" / name
        if s.exists():
            cut(s, OUT / "sync_A7_to_A1" / name.replace(".flac", ".ogg"), 0, 60.0)
    # Part 2: ~14 s window around the first edited region of every turn that has audio
    for a in sorted((RES / "part2").glob("**/turn_*/audio.flac")):
        r = a.parent / "resolved.json"
        t0 = 0.0
        if r.exists():
            try:
                ops = json.loads(r.read_text())
                t0 = max(0.0, float(ops[0]["t_start"]) - 4.0)
            except Exception:
                pass
        tag = "_".join(a.parent.relative_to(RES / "part2").parts)
        cut(a, OUT / "part2_edits" / f"{tag}.ogg", t0, 14.0)
        for extra in ("reply.md",):
            if (a.parent / extra).exists():
                shutil.copy(a.parent / extra, OUT / "part2_edits" / f"{tag}.reply.md")
    # Part 3: offline renders, single loop
    for f in sorted((RES / "part3").glob("P*/P*_render*.wav")):
        if "loops" in f.name:
            continue
        cut(f, OUT / "part3_renders" / (f.stem + ".ogg"), 0, 60.0)
    (OUT / "README.md").write_text(
        "# Output audio excerpts\n\nShort Ogg Vorbis (lossy, ~10x smaller) excerpts of the evaluation outputs (the full files are ~900 MB and git-ignored; "
        "`make eval` regenerates them under `evals/results/`).\n\n"
        "- `part1_click/`: click audition (original mixed with a click on the detected grid), 8 s at start / middle / end of each clip\n"
        "- `sync_A7_to_A1/`: the 60 s overlap (A7 stretched to A1, downbeats aligned at A1 bar 33); `sync_split` has A on the left, B on the right\n"
        "- `part2_edits/`: ~14 s around the first edited region of every chat turn, with the agent's reply next to it\n"
        "- `part3_renders/`: the offline headless-browser renders of the recreated P1-P4 pages\n\n"
        "These excerpts were generated, **not listened to** by the author; see `LISTENING_NOTES.md`.\n", encoding="utf-8")
    tot = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"{sum(1 for p in OUT.rglob('*') if p.is_file())} files, {tot/1e6:.1f} MB")


if __name__ == "__main__":
    main()
