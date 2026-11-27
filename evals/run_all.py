"""One command for the whole evaluation: pack -> Part 1 -> sync -> Part 2 -> Part 3 -> RESULTS.md."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ENV = {**os.environ, "PYTHONPATH": "."}


def step(name, *cmd):
    t = time.time()
    print(f"\n=== {name}: {' '.join(cmd)}", flush=True)
    r = subprocess.run([sys.executable, *cmd], env=ENV)
    print(f"=== {name}: exit {r.returncode} in {time.time() - t:.0f}s", flush=True)
    return r.returncode


def main():
    if not Path("testpack/manifest.yaml").exists() or not any(Path("testpack/audio").glob("*")):
        step("build test pack", "testpack/build_synthetic.py")
    rc = 0
    for name, cmd in (("Part 1", ["-m", "evals.part1"]), ("Sync", ["-m", "evals.sync_eval"]), ("Part 2", ["-m", "evals.part2"]),
                      ("Part 3", ["-m", "evals.part3"]), ("Schemas", ["-m", "beatagent.export_schemas"]),
                      ("Report", ["-m", "evals.report"])):
        rc |= step(name, *cmd)
    sys.exit(1 if rc else 0)


if __name__ == "__main__":
    main()
