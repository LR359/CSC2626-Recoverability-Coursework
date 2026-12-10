from pathlib import Path
from course_transfer.common import read, write, sha, trace
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'reports/course_structured_targets_v1'
OLD=ROOT/'reports/course_decision_value_v1'
CONFIG=ROOT/'configs/course_structured_targets/audit_v1.json'

def verify():
    r=read(BASE/'REGISTRATION.json')
    assert sha(CONFIG)==r['config_sha256']
    for name,value in r['sources'].items():assert sha(ROOT/name)==value,name
    for name,value in r['evidence'].items():assert sha(ROOT/name)==value,name
    return read(CONFIG)
