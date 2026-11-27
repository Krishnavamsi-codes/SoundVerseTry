"""Part 2 eval: chat editing sessions (PLAN 6.8). Run: python -m evals.part2"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beatagent import audio_io  # noqa: E402
from beatagent.agent.edit_agent import BeatAgent  # noqa: E402
from beatagent.agent.library import Library  # noqa: E402
from beatagent.agent.llm import default_llm  # noqa: E402
from beatagent.analysis.sections import find_sections  # noqa: E402
from beatagent.edit.history import audio_hash  # noqa: E402

OUT = ROOT / "evals" / "results" / "part2"
DATA = ROOT / "data" / "eval"
SR_GT_F = 0.95


def waveform_png(state, path, highlight=None, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = state.audio.samples.mean(axis=1)
    n = 2400
    b = np.array_split(x, n)
    mn, mx = np.array([s.min() for s in b]), np.array([s.max() for s in b])
    t = np.linspace(0, state.audio.duration_s, n)
    fig, ax = plt.subplots(figsize=(13, 2.6))
    ax.fill_between(t, mn, mx, color="#4c78a8", lw=0)
    g = state.grid
    for bt in g.beats:
        ax.axvline(bt.time, color="#e45756" if bt.is_downbeat else "#bbbbbb", lw=0.9 if bt.is_downbeat else 0.3,
                   alpha=0.8 if bt.is_downbeat else 0.5)
    for c in g.tempo_changes:
        ax.axvline(c.time, color="#54a24b", lw=2)
    if highlight and highlight.get("beat_start") is not None:
        lo, hi = highlight["beat_start"], min(highlight["beat_end"], g.n_beats - 1)
        if lo < g.n_beats:
            ax.axvspan(g.beats[lo].time, g.beats[hi].time, color="#f58518", alpha=0.25)
    ax.set_xlim(0, state.audio.duration_s)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def baseline_f(entry, cache_dir: Path):
    """F between the ORIGINAL grid and a fresh Beat This! run on the ORIGINAL audio (tracker's own error floor)."""
    import mir_eval
    from beatagent.agent.library import file_key
    z = np.load(cache_dir / f"raw_{file_key(entry.path)}.npz")
    return float(mir_eval.beat.f_measure(np.array(entry.original.grid.beat_times()), z["beats"]))


def grid_truth_f(state):
    """Re-track the edited audio with Beat This! and compare with the exported grid (PLAN 6.5)."""
    import mir_eval
    from beatagent.analysis.beats import track_beats
    raw = track_beats(state.audio)
    return float(mir_eval.beat.f_measure(np.array(state.grid.beat_times()), raw.beats))


def evaluate(exp, out, before, after, agent, hashes, step_ctx):
    res = []

    def chk(name, ok, detail=""):
        res.append({"check": name, "pass": bool(ok), "detail": str(detail)})

    chk("kind", out["kind"] == exp["kind"], f"got {out['kind']}, want {exp['kind']}")
    if "state_unchanged" in exp:
        same = audio_hash(before) == audio_hash(after) and before.grid.n_beats == after.grid.n_beats
        chk("state_unchanged", same == exp["state_unchanged"])
    if "op_names" in exp:
        chk("op_names", [o["op"] for o in out.get("ops", [])] == exp["op_names"], [o["op"] for o in out.get("ops", [])])
    if "op0" in exp:
        o = out["ops"][0]
        want = exp["op0"]
        ok = o.get("total_plays") == want.get("total_plays") and o["range"].get("start") == want.get("start") \
            and o["range"].get("end") == want.get("end") and o["range"].get("unit") == want.get("unit")
        chk("op0", ok, o)
    if "d_beats" in exp:
        chk("d_beats", after.grid.n_beats - before.grid.n_beats == exp["d_beats"],
            after.grid.n_beats - before.grid.n_beats)
    if "d_bars" in exp:
        chk("d_bars", after.grid.n_bars - before.grid.n_bars == exp["d_bars"], after.grid.n_bars - before.grid.n_bars)
    if exp.get("exact_extra_samples"):
        r = out["resolved"][0]
        chk("exact_extra_samples", after.audio.n_samples - before.audio.n_samples == r["s_end"] - r["s_start"],
            f"{after.audio.n_samples - before.audio.n_samples} vs {r['s_end'] - r['s_start']}")
    if exp.get("same_length"):
        chk("same_length", after.audio.n_samples == before.audio.n_samples)
    if exp.get("beats_unchanged"):
        chk("beats_unchanged", after.grid.beat_times() == before.grid.beat_times())
    if exp.get("last_sample_silent"):
        chk("last_sample_silent", float(np.abs(after.audio.samples[-1]).max()) < 1e-6)
    if "fade_range_is_last_beats" in exp:
        r = out["resolved"][0]
        chk("fade_range", r["beat_end"] == before.grid.n_beats and r["beat_end"] - r["beat_start"] == exp["fade_range_is_last_beats"], r)
    if exp.get("checks_pass"):
        c = out.get("checks", {})
        chk("checks_pass", c.get("clicks_flagged", 1) == 0 and c.get("format_ok") and c.get("length_ok"), c)
    if "removed_beats" in exp:
        r = out["resolved"][0]
        chk("removed_beats", [r["beat_start"], r["beat_end"]] == exp["removed_beats"], [r["beat_start"], r["beat_end"]])
    if "hash_equals_version" in exp:
        chk("hash_equals_version", audio_hash(after) == hashes[exp["hash_equals_version"]], audio_hash(after))
    if exp.get("echo_mentions_tempo"):
        chk("echo_mentions_tempo", re.search(r"\d+(\.\d+)? BPM", out["echo"]) is not None)
    if "grid_before_segments" in exp:
        chk("grid_before_segments", len(before.grid.segments) == exp["grid_before_segments"] and before.grid.tempo_type == "piecewise")
    if "tempo_change_bar_before" in exp:
        chk("tempo_change_bar_before", [c.bar for c in before.grid.tempo_changes] == [exp["tempo_change_bar_before"]],
            [c.bar for c in before.grid.tempo_changes])
    if "resolved_bars" in exp:
        r = out["resolved"][0]
        chk("resolved_bars", [r["bar_start"], r["bar_end"]] == exp["resolved_bars"], [r["bar_start"], r["bar_end"]])
    if "grid_after_segments" in exp:
        chk("grid_after_segments", len(after.grid.segments) == exp["grid_after_segments"] and after.grid.tempo_type == "piecewise")
    if exp.get("echo_names_both_tempos"):
        tempos = [f"{s.tempo_bpm:.2f}" for s in after.grid.segments]
        chk("echo_names_both_tempos", all(t in out["echo"] for t in tempos), tempos)
    if exp.get("reply_has_candidate_bars"):
        c = find_sections(before.audio, before.grid)
        chk("reply_has_candidate_bars", bool(c) and all(f"bars {x['start_bar']}" in out["reply"].lower() for x in c[:1]),
            [(x["start_bar"], x["end_bar"]) for x in c])
    if exp.get("reply_mentions_bar_count"):
        chk("reply_mentions_bar_count", f"1-{before.grid.n_bars}" in out["reply"], out["reply"])
    if "error_kind" in exp:
        chk("error_kind", out.get("error_kind") == exp["error_kind"], out.get("error_kind"))
    if "tool" in exp:
        tc = [t for t in out["tool_calls"] if t["tool"] == exp["tool"]]
        chk("tool", bool(tc), [t["tool"] for t in out["tool_calls"]])
        if tc and "tool_args" in exp:
            chk("tool_args", all(tc[0]["args"].get(k) == v for k, v in exp["tool_args"].items()), tc[0]["args"])
    return res


def run_session(sid, track, turns, lib: Library, agent: BeatAgent, out_dir: Path, do_truth=True):
    lib.reset(track)
    lib.active = track
    e = lib.tracks[track]
    hashes = {0: audio_hash(e.history.state)}
    rows, transcript = [], []
    for k, t in enumerate(turns, 1):
        before = e.history.state
        gb = before.grid
        out = agent.chat(t["text"])
        after = e.history.state
        if out.get("state_changed") and out["kind"] == "edit":
            hashes[e.history.pointer] = audio_hash(after)
        res = evaluate(t["expect"], out, before, after, agent, hashes, {})
        row = {"session": sid, "turn": k, "track": track, "text": t["text"], "kind": out["kind"],
               "ops": out.get("ops", []), "echo": out.get("echo") or out["reply"], "checks": out.get("checks", {}),
               "assertions": res, "passed": all(r["pass"] for r in res), "version": e.history.pointer,
               "provider": out["tool_calls"][0]["provider"] if out.get("tool_calls") else ""}
        td = out_dir / f"turn_{k}"
        td.mkdir(parents=True, exist_ok=True)
        (td / "reply.md").write_text(row["echo"], encoding="utf-8")
        (td / "ops.json").write_text(json.dumps(out.get("ops", []), indent=1))
        (td / "resolved.json").write_text(json.dumps(out.get("resolved", []), indent=1, default=float))
        (td / "tool_calls.json").write_text(json.dumps(out.get("tool_calls", []), indent=1, default=str))
        if out["kind"] in ("edit", "undo", "redo"):
            (td / "grid.json").write_text(after.grid.model_dump_json(indent=1))
            waveform_png(after, td / "waveform.png", out.get("highlight"), f"{sid} turn {k}: {t['text']}")
            if out["kind"] == "edit":
                audio_io.save(after.audio, td / "audio.flac")
                if t.get("grid_truth") and do_truth:
                    f = grid_truth_f(after)
                    row["grid_truth_F"] = f
                    base = baseline_f(e, lib.cache_dir)
                    row["grid_truth_baseline_F"] = base
                    # pass: F >= 0.95, or not worse than the tracker's own F on the unedited audio (minus 0.03)
                    row["grid_truth_pass"] = bool(f >= SR_GT_F or f >= base - 0.03)
        rows.append(row)
        transcript.append({"user": t["text"], "assistant": row["echo"], "kind": out["kind"], "ops": out.get("ops", [])})
    (out_dir / "transcript.json").write_text(json.dumps(transcript, indent=1))
    md = [f"# Session {sid} ({track})\n"]
    for k, tr in enumerate(transcript, 1):
        md += [f"**User:** {tr['user']}\n", f"**Agent ({tr['kind']}):**\n\n{tr['assistant']}\n"]
    (out_dir / "transcript.md").write_text("\n".join(md), encoding="utf-8")
    return rows


def main():
    spec = yaml.safe_load((ROOT / "evals" / "sessions.yaml").read_text(encoding="utf-8"))
    man = yaml.safe_load((ROOT / "testpack" / "manifest.yaml").read_text())
    if (DATA / "sessions").exists():
        shutil.rmtree(DATA / "sessions")
    lib = Library(DATA, "part2")
    for tid in {s["track"] for s in spec["sessions"]} | {r["track"] for r in spec["robustness"]} | {"A7"}:
        print("loading", tid, flush=True)
        lib.add(tid, ROOT / "testpack" / man[tid]["file"], origin=man[tid]["origin"], activate=False)
    llm = default_llm(ledger_path=ROOT / "data" / "llm_ledger.jsonl")
    agent = BeatAgent(lib, llm, sync_dir=OUT / "sync")
    all_rows, rob_rows = [], []
    for s in spec["sessions"]:
        print("session", s["id"], flush=True)
        all_rows += run_session(s["id"], s["track"], s["turns"], lib, agent, OUT / s["id"])
    for i, r in enumerate(spec["robustness"], 1):
        print("robustness", i, r["text"], flush=True)
        rob_rows += run_session(f"R{i}", r["track"], [{"text": r["text"], "expect": r["expect"],
                                                       "grid_truth": r.get("grid_truth", False)}], lib, agent,
                                OUT / "robustness" / f"R{i}", do_truth=r.get("grid_truth", False))
    for row in all_rows + rob_rows:
        print(("PASS" if row["passed"] else "FAIL"), row["session"], row["turn"], row["text"], "|",
              [a["check"] for a in row["assertions"] if not a["pass"]], row.get("grid_truth_F"), row.get("grid_truth_baseline_F"), row.get("grid_truth_pass"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "part2.json").write_text(json.dumps({"provider": llm.provider_name, "model": getattr(llm.provider, "model", None),
                                                "llm_spent_usd": llm.spent, "sessions": all_rows, "robustness": rob_rows},
                                               indent=1, default=float))


if __name__ == "__main__":
    main()
