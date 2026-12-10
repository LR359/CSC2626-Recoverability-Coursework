import json,hashlib,time,fcntl
import gzip,lzma
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/'reports/mission13'
G=9.80665

def write(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def resolve_run(tag):
 p=BASE/'execution_aliases.json'
 return json.loads(p.read_text()).get(tag,tag) if p.exists() else tag
def open_trace(path,mode='rt'):
 p=Path(path)
 if p.exists():
  try:return gzip.open(str(p),'rb' if mode=='rb' else 'rt')
  except FileNotFoundError:pass
 if p.with_suffix('.xz').exists():return lzma.open(str(p.with_suffix('.xz')),mode)
 if p.with_suffix('').exists():return p.with_suffix('').open(mode)
 from .zstd_codec import open_file
 return open_file(p.with_suffix('.zst'),mode)
def attempt(tag,kind,status,**kwargs):
 p=BASE/'attempts.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);f.seek(0);rows=[json.loads(s) for s in f if s.strip()]
  ids={r['id'] for r in rows}
  if status=='STARTED':
   assert tag not in ids,'Unique attempt required: '+tag
   assert len(ids)<12000,'Physical attempt ceiling reached'
  f.seek(0,2);f.write(json.dumps(dict(id=tag,kind=kind,status=status,wall_time=time.time(),**kwargs))+'\n');f.flush()
