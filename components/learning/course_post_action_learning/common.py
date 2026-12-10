from pathlib import Path
from course_transfer.common import read, write, sha, trace
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'reports/course_post_action_learning_v1'
CONFIG=ROOT/'configs/course_post_action_learning/study_v1.json'
SSD=Path('/mnt/recoverability/Recoverability_Project/coursework/course_post_action_learning_v1')

def immutable(path,value):
    if path.exists():assert read(path)==value,str(path)
    else:write(path,value)

def verify():
    f=read(BASE/'REGISTRATION.json')
    assert sha(CONFIG)==f['protocol_sha256']
    assert sha(BASE/'JOBS.json')==f['jobs_sha256']
    for p,h in f['physical_sources'].items():assert sha(ROOT/p)==h,p
    return read(CONFIG)
