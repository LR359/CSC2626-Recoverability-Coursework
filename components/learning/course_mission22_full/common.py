import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/teammate_wm_dataset_v3'
REPORT = ROOT / 'reports/course_mission22_full_v1'
BULK = Path(os.environ.get('COURSEWORK_DATA_ROOT', str(ROOT / 'external_data' / 'mission22')))
RAW = Path(os.environ.get('COURSEWORK_RAW_ROOT', str(ROOT / 'external_data' / 'raw')))


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.writing')
    with open(tmp, 'w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
