"""Locations and immutable experiment configuration audit."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/course_dynamics_repair"
CONFIG = ROOT / "configs/course_dynamics_repair/pilot_v2.json"


def main():
    cfg = json.loads(CONFIG.read_text())
    groups = cfg["groups"]
    assert len({g["id"] for g in groups}) == len(groups)
    assert {g["split"] for g in groups} == {"train", "validation", "test"}
    receipt = {
        "configuration": str(CONFIG.relative_to(ROOT)),
        "sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "groups": len(groups),
        "planned_executions": len(groups) * len(cfg["policies"]) * len(cfg["queries"]),
        "source_commit_before_course_work": cfg["source_commit"],
        "scope": cfg["scope"],
    }
    BASE.mkdir(parents=True, exist_ok=True)
    out = BASE / "FROZEN_CONFIGURATION.json"
    if out.exists():
        assert json.loads(out.read_text()) == receipt, "Frozen configuration changed"
    else:
        out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
