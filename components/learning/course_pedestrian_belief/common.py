"""Separate storage, immutable registrations and source identities."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'reports/course_pedestrian_belief_v1'
CONFIG = ROOT / 'configs/course_pedestrian_belief'
SSD = Path('/mnt/recoverability/Recoverability_Project/coursework/course_pedestrian_belief_v1')
OPTIONS = ('immediate', 'nominal', 'conditioned')
MODES = ('cross_then_pause', 'wait_on_sidewalk')

def read(p):
    return json.loads(Path(p).read_text())

def write(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def immutable(p, value):
    p = Path(p)
    if p.exists():
        assert read(p) == value, 'Frozen file changed: ' + str(p)
    else:
        write(p, value)

def sources():
    return {str(p.relative_to(ROOT)): sha(p) for d in
            ('course_pedestrian_belief', 'course_pedestrian', 'course_pedestrian_timing',
             'base_scenes', 'motorway_recovery_search') for p in (ROOT/d).glob('*.py')}
