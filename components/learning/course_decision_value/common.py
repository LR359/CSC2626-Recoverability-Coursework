from pathlib import Path
from course_transfer.common import read, write, sha, trace
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'reports/course_decision_value_v1'
CONFIG = ROOT / 'configs/course_decision_value/pilot_v1.json'
SSD = Path('/mnt/recoverability/Recoverability_Project/coursework/course_decision_value_v1')


def verify():
    registration = read(BASE / 'REGISTRATION.json')
    assert sha(CONFIG) == registration['config_sha256']
    assert sha(BASE / 'JOBS.json') == registration['jobs_sha256']
    for p, digest in registration['sources'].items():
        assert sha(ROOT / p) == digest, p
    return read(CONFIG)


def immutable(path, value):
    if path.exists():
        assert read(path) == value, str(path)
    else:
        write(path, value)
