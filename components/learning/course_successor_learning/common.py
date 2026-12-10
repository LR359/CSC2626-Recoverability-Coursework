"""Separate version and append-only evidence for the Stage 2 engineering pilot."""
from pathlib import Path
from course_transfer.common import read, write, sha, trace
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'reports/course_successor_learning_v1'
CONFIG = ROOT / 'configs/course_successor_learning/pilot_v1.json'
FREEZE = BASE / 'PILOT_REGISTRATION.json'


def verify():
    frozen = read(FREEZE)
    assert sha(CONFIG) == frozen['protocol_sha256']
    for name, digest in frozen['physical_sources'].items():
        assert sha(ROOT / name) == digest, name
    return frozen
