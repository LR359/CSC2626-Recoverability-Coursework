import gzip,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'reports/course_transfer'
SOURCE=ROOT/'reports/course_comparison'
CONFIG=ROOT/'configs/course_transfer/protocol_v1.json'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def trace(p):
 with gzip.open(str(Path(p)/'trace.jsonl.gz'),'rt') as f:return [json.loads(s) for s in f]
