"""Write JSON Schemas for the four data contracts into schemas/ (grid, edit_ops, score, sync)."""
from __future__ import annotations

import json
from pathlib import Path

from beatagent.analysis.grid_model import Grid
from beatagent.edit.ops import EditPlan
from beatagent.recreate.score_model import Score
from beatagent.sync import SyncResult


def main(out: str = "schemas"):
    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    for name, model in (("grid", Grid), ("edit_ops", EditPlan), ("score", Score), ("sync", SyncResult)):
        (d / f"{name}.schema.json").write_text(json.dumps(model.model_json_schema(), indent=2))
        print("wrote", d / f"{name}.schema.json")


if __name__ == "__main__":
    main()
