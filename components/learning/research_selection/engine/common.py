"""Mission-specific immutable evidence and globally locked physical cost ledger."""
import json,time,hashlib,fcntl,shutil,zipfile,os
from pathlib import Path
BASE=Path(os.environ.get('M07_OUTPUT_ROOT','reports/mission07'))
CAPS={'diagnostic':1800,'adaptive':6200,'final':3000,'integrity':1000}
def write(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.%d.tmp'%os.getpid());q.write_text(json.dumps(value,indent=2,allow_nan=False));q.replace(p)
def read(p):return json.load(open(p))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def append(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);f.write(json.dumps(value,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def reserve(kind,detail):
 assert kind in CAPS,kind
 with (BASE/'resource.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);p=BASE/'attempts.jsonl';rows=[json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
  assert len(rows)<12000 and sum(r['kind']==kind for r in rows)<CAPS[kind],'Physical attempt allocation exhausted'
  assert shutil.disk_usage(BASE).free>=30*2**30,'30 GiB free-disk floor'
  item=dict(id='m07-%05d'%(len(rows)+1),kind=kind,detail=detail,time=time.time(),free_bytes=shutil.disk_usage(BASE).free);append(p,item)
 return item['id']
def snapshot(label):
 with (BASE/'snapshot.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  ps=sorted(p for p in Path('research_selection').rglob('*.py'));manifest={str(p):sha(p) for p in ps};rev=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest();out=BASE/'source'/rev;out.mkdir(parents=True,exist_ok=True)
  if not (out/'source.zip').exists():
   with zipfile.ZipFile(out/'source.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in ps:z.write(p,str(p))
   write(out/'manifest.json',manifest)
  return rev
