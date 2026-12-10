"""Read-only content verification of every protected historical artifact."""
import time
from pathlib import Path
from .common import BASE,read,write,sha
def main():
 source=read(BASE/'preservation_manifest.json');failures=[];begun=time.time()
 for i,(path,expected) in enumerate(source['files'].items(),1):
  p=Path(path)
  if not p.exists() or sha(p)!=expected:failures.append(path)
  if i%10000==0:print('PRESERVATION',i,'checked',len(failures),'mismatches',flush=True)
 write(BASE/'preservation_verification.json',dict(passed=not failures,files=len(source['files']),failures=failures,wall_s=time.time()-begun,time=time.time(),scope=source['exclusion']));assert not failures,failures
if __name__=='__main__':main()
