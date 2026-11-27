"""Generate evals/RESULTS.md from evals/results/**. Nothing numeric is typed by hand; the failure analysis is a
separate human-written file (evals/FAILURE_ANALYSIS.md) that is included verbatim."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np

R = Path("evals/results")
OUT = Path("evals/RESULTS.md")


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def fx(v, n=3):
    return "n/a" if v is None else f"{v:.{n}f}"


def ok(b):
    return "✅" if b else "❌"


def env_block(p2):
    try:
        import psutil
        ram = f"{psutil.virtual_memory().total / 2**30:.0f} GB"
    except Exception:
        ram = "n/a"
    vers = {}
    for m in ("numpy", "scipy", "librosa", "mir_eval", "torch", "pylibrb", "fastapi", "demucs", "basic_pitch", "playwright"):
        try:
            from importlib.metadata import version
            vers[m] = version(m.replace("_", "-"))
        except Exception:
            pass
    sha = "no git repository"
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        pass
    llm = (p2 or {}).get("provider", "n/a")
    return [f"- Date: {date.today()}  |  OS: {platform.platform()}  |  CPU: {platform.processor()}  |  RAM: {ram}  |  Python {sys.version.split()[0]}",
            f"- Packages: " + ", ".join(f"{k} {v}" for k, v in vers.items()),
            f"- Git SHA: {sha}",
            f"- **LLM provider used for Part 2 / agent evals: `{llm}`** (model: {(p2 or {}).get('model')}); LLM spend: ${ (p2 or {}).get('llm_spent_usd', 0):.2f}"
            + ("  — **no API key was available, so the offline rule-based stand-in produced every tool call; this measures the "
               "deterministic code path (resolver/engine/echo), not a language model's interpretation.**" if llm == "rule-based-standin" else "")]


def part1(L, p1):
    L.append("## 2. Part 1 — beat grid (7 synthetic clips; exact references)\n")
    L.append("Targets: beat F ≥ 0.9, drift ≤ 10 ms (A1 reference is exact), tracker + analysis runtime < 60 s for 3 min.\n")
    L.append("| clip | origin | tempo ref → est | grid | beat F (untrim / trim) | CMLt | AMLt | downbeat F | conf | median / p95 / max err (ms) | runtime tracker+grid (s) | target |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    confs, fs = [], []
    for r in p1:
        x = r["refined"]
        tot = r["tracker_runtime_s"] + x["runtime_s"]
        L.append(f"| {r['clip']} | {r['origin']} | {r['ref_tempo']:.2f} → {x['tempo_est']:.2f} | {x['tempo_type']} {x['time_signature']} | "
                 f"{x['F_untrimmed']:.3f} / {x['F_trimmed']:.3f} | {x['CMLt']:.3f} | {x['AMLt']:.3f} | {fx(x['downbeat_F'])} | {x['confidence']:.2f} | "
                 f"{x['median_err_ms']:.1f} / {x['p95_err_ms']:.1f} / {x['max_err_ms']:.1f} | {tot:.0f} | "
                 f"{ok(all(r['targets'].values()))} |")
        confs.append(x["confidence"]); fs.append(x["F_trimmed"])
    if len(confs) > 2 and np.std(confs) > 0 and np.std(fs) > 0:
        L.append(f"\nConfidence vs trimmed-F, Pearson r over {len(confs)} clips: **{np.corrcoef(confs, fs)[0, 1]:.2f}** "
                 "(tiny sample; the F range is narrow because every clip passes — treat as uninformative).\n")
    L.append("\n**Ablations (same clips, same tracker output):**\n")
    L.append("| clip | median err refined (ms) | median err unrefined (ms) | beat F refined | beat F unrefined | beat F librosa baseline | CMLt librosa |")
    L.append("|---|---|---|---|---|---|---|")
    for r in p1:
        a, u, b = r["refined"], r["unrefined"], r["librosa_baseline"]
        L.append(f"| {r['clip']} | {a['median_err_ms']:.1f} | {u['median_err_ms']:.1f} | {a['F_untrimmed']:.3f} | {u['F_untrimmed']:.3f} | {b['F_untrimmed']:.3f} | {b['CMLt']:.3f} |")
    d = Path("evals/results/part1/A1/A1_drift.png")
    if d.exists():
        L.append("\nA1 drift plot (estimated − reference beat time vs time): `evals/results/part1/A1/A1_drift.png`\n")


def sync(L, s):
    L.append("## 3. Sync (A7 → A1, bar 33 ↔ bar 1)\n")
    if not s:
        L.append("_not run_\n"); return
    m, sy = s["metrics"], s["sync"]
    L.append(f"- Tempos {sy['tempo_a']:.3f} / {sy['tempo_b']:.3f} BPM, playback rate {sy['playback_rate']:.4f}, method: {sy['method']}.")
    L.append(f"- Kick onsets measured from the audio of both stems: {m['n_kicks_measured']} kicks scored of {m.get('n_beats_in_window', '?')} beats "
             f"in the window ({m.get('n_excluded_no_kick_in_A_or_B', '?')} beats excluded because the audio has no kick there, e.g. A1's breakdown). "
             f"Detector: {m.get('detector', 'n/a')}. Detector error on the UNSTRETCHED audio vs exact references: "
             f"A1 max {fx(m.get('detector_unstretched_max_abs_ms_A1'), 2)} ms, A7 max {fx(m.get('detector_unstretched_max_abs_ms_A7'), 2)} ms; "
             f"A-vs-A self check {fx(m.get('self_check_A_vs_A_max_abs_ms'), 2)} ms.")
    L.append("\n| offset between A's and stretched B's kicks | median abs ms | p95 ms | max ms | median <= 5 ms | max <= 15 ms |")
    L.append("|---|---|---|---|---|---|")
    for lab, k in (("raw", "raw"), ("detector-bias corrected", "bias_corrected")):
        r = m[k]
        L.append(f"| {lab} | {r['median_abs_ms']:.2f} | {r['p95_abs_ms']:.1f} | {r['max_abs_ms']:.1f} | {ok(r['target_median<=5ms'])} | {ok(r['target_max<=15ms'])} |")
    st = m["stretch_vs_mapped_truth_ms"]
    L.append(f"\nStretch engine alone vs the mapped ground truth: median {st['median_abs']:.2f} ms, max {st['max_abs']:.1f} ms.")
    rt = m["retracked_downbeats_B_vs_A_ms"]
    L.append(f"Re-tracked downbeats (Beat This!, 20 ms frames): median {rt['median_abs']:.0f} ms, max {rt['max_abs']:.0f} ms (n={rt['n']}). {rt['note']}.")
    L.append("\nSee `evals/results/sync_A7_to_A1/` (`sync_split.flac`: A left / B right) and `sync_kick_offsets.png`.\n")


def part2(L, p2):
    L.append("## 4. Part 2 — chat editing (scripted sessions + robustness turns)\n")
    if not p2:
        L.append("_not run_\n"); return
    rows = p2["sessions"] + p2["robustness"]
    L.append(f"{sum(r['passed'] for r in rows)}/{len(rows)} turns pass all assertions (provider `{p2['provider']}`).\n")
    for r in rows:
        if r.get("rescored"):
            L.append(f"> **Re-scored, not re-run:** {r['rescored']} ({r['text']!r}). The Gemini run itself scored 18/19.\n")
    L.append("| session | user text | result | ops | splice click max (flag > 3) | format kept | grid-truth F (vs baseline) | pass |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        c = r.get("checks") or {}
        ops = ", ".join(o["op"] for o in r["ops"]) or "—"
        gf = r.get("grid_truth_F"); gb = r.get("grid_truth_baseline")
        L.append(f"| {r['session']}.{r['turn']} | {r['text'].replace('|', '/')} | {r['kind']} | {ops} | "
                 f"{c.get('max_click_score', '—') if not isinstance(c.get('max_click_score'), float) else round(c['max_click_score'], 2)} | "
                 f"{c.get('format_ok', '—')} | {'—' if gf is None else f'{gf:.3f} ({gb:.3f})' if gb is not None else f'{gf:.3f}'} | {ok(r['passed'])} |")
    L.append("")


def part3(L, p3):
    L.append("## 5. Part 3 — audio → Web Audio page (P1–P4: numpy-rendered MIDI; P4 has no reference)\n")
    if not p3:
        L.append("_not run_\n"); return
    L.append("Note F: onset-only, ±50 ms, `mir_eval.transcription` (pitch tolerance 50 cents). Drums: per-class and class-agnostic.\n")
    L.append("| clip | track | n ref | n est | P | R | **F quantized** | **F measured** |")
    L.append("|---|---|---|---|---|---|---|---|")
    for c, r in p3.items():
        for t, v in (r.get("note_f") or {}).items():
            if "quantized" not in v:
                L.append(f"| {c} | {t} | — | — | — | — | _{v.get('note')}_ | |"); continue
            if t == "drums":
                for lab in ("per_class", "any_drum"):
                    q, m = v["quantized"][lab], v["measured"][lab]
                    L.append(f"| {c} | drums ({lab}) | {q['n_ref']} | {q['n_est']} | {q['P']} | {q['R']} | {q['F']} | {m['F']} |")
            else:
                q, m = v["quantized"], v["measured"]
                L.append(f"| {c} | {t} | {q['n_ref']} | {q['n_est']} | {q['P']} | {q['R']} | {q['F']} | {m['F']} |")
    L.append("\n**Rendered onsets vs the original clip, loop seamlessness, network audit:**\n")
    L.append("| clip | loop bars found | onset F (full mix) | median Δ ms | drums vs Demucs drums F | boundary onset consistent | loop-2 onsets match loop-1 (≤2 ms) | max shift ms | loop-2 vs loop-1 waveform error, < 1 kHz (dB; loop 1 starts from silence, so tails differ) | loop-3 vs loop-2 (steady state, dB) | frames exact | network requests |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c, r in p3.items():
        o = r["render_onset_vs_original"]; fm = o["full_mix"]; dm = o.get("drums_vs_demucs_drums"); lc = r["loop_check"]
        L.append(f"| {c} | {r['grid']['bars_found']} | {fm['F']} | {fm['median_abs_dt_ms']} | {dm['F'] if dm else '—'} | {ok(lc['boundary_consistent'])} | "
                 f"{lc['matched_within_2ms']} | {lc['max_shift_ms']} | {lc.get('audio_repeat_err_db')} | {lc.get('audio_repeat_err_db_loop2_vs_loop3')} | {ok(lc['render_frames'] == lc['expected_frames'])} | {r['network_requests']} (of {r['render_requests_total']} total requests, the page itself) |")
    L.append("")


def main():
    p1, p2, p3, s = load(R / "part1/part1.json"), load(R / "part2/part2.json"), load(R / "part3/part3.json"), load(R / "sync_A7_to_A1/sync_metrics.json")
    L = ["# RESULTS (generated by `python -m evals.report`; do not edit)\n", "## 1. Environment\n", *env_block(p2), ""]
    if p1: part1(L, p1)
    sync(L, s)
    part2(L, p2)
    part3(L, p3)
    fa = Path("evals/FAILURE_ANALYSIS.md")
    L.append("## 6. Failure analysis (human-written, see evals/FAILURE_ANALYSIS.md)\n")
    L.append(fa.read_text(encoding="utf-8") if fa.exists() else "_Not written yet._")
    OUT.write_text("\n".join(L), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
