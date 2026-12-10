from pathlib import Path
from course_transfer.common import read,write,sha,trace
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'reports/course_structured_headroom_v1'
CONFIG=ROOT/'configs/course_structured_targets/headroom_v1.json'
SSD=Path('/mnt/recoverability/Recoverability_Project/coursework/course_structured_headroom_v1')

def verify():
    r=read(BASE/'REGISTRATION.json')
    assert sha(CONFIG)==r['config_sha256'] and sha(BASE/'JOBS.json')==r['jobs_sha256']
    for name,value in r['sources'].items():assert sha(ROOT/name)==value,name
    return read(CONFIG)
