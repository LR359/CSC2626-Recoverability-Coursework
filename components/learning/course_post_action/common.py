from course_successor_learning.common import ROOT, read, write, sha, trace
BASE = ROOT / 'reports/course_post_action_v1'
CONFIG = ROOT / 'configs/course_post_action/pilot_v1.json'


def verify():
    freeze = read(BASE / 'REGISTRATION.json')
    assert sha(CONFIG) == freeze['protocol_sha256']
    assert sha(BASE / 'JOBS.json') == freeze['jobs_sha256']
    for path, value in freeze['sources'].items():
        assert sha(ROOT / path) == value, path
    return read(CONFIG)
