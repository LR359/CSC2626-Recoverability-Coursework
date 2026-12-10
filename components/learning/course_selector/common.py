import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/course_selector"
SOURCE = ROOT / "reports/course_comparison"
CONFIG = ROOT / "configs/course_selector/protocol_v1.json"
OPTIONS = ["B", "R", "BR"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(Path(path).read_text())


def immutable(path, value):
    if Path(path).exists():
        assert read(path) == value, "Frozen artifact drift: " + str(path)
    else:
        write(path, value)
