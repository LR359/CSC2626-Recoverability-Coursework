"""One cleaned, scored live episode per native CARLA client process."""
import subprocess,time,uuid,sys,os,gc,traceback
from pathlib import Path
from .common import BASE,read,write

def execute(request):
 folder=BASE/'runtime/live_jobs'/uuid.uuid4().hex;folder.mkdir(parents=True);path=folder/'request.json';write(path,request);begun=time.time()
 with (folder/'stdout.log').open('w') as log:
  p=subprocess.Popen(['.venv/bin/python','-m','research_selection.engine.isolated_live',str(path)],stdout=log,stderr=subprocess.STDOUT)
  try:code=p.wait(timeout=600)
  except subprocess.TimeoutExpired:
   p.kill();p.wait();write(folder/'parent_receipt.json',dict(complete=False,timeout=True,pid=p.pid,wall_s=time.time()-begun));raise RuntimeError('Isolated CARLA episode timed out: '+str(folder))
 result_path=folder/'result.json';write(folder/'parent_receipt.json',dict(complete=code==0,exit=code,pid=p.pid,wall_s=time.time()-begun))
 if code or not result_path.exists():raise RuntimeError('Isolated CARLA episode failed; inspect '+str(folder))
 result=read(result_path);assert not read(Path(result['run'])/'cleanup.json')['remaining'];return result

def child(path):
 # Native CARLA client destructors can deadlock cyclic garbage collection. A
 # single episode bounds memory, and the explicit runner cleanup destroys all
 # actors/sensors and flushes traces before we bypass interpreter finalization.
 gc.disable();folder=Path(path).parent;code=0
 try:
  request=read(path);mode=request.pop('_execution_mode','live')
  if mode=='live':
   from .live import run_system
   result=run_system(**request,_in_process=True)
  elif mode=='reference':
   from .runner import run
   from .evidence_v2 import rescore
   result=rescore(run(**request));write(Path(result['run'])/'evidence_v2.json',result)
  elif mode=='replay':
   from .replay import run_with_memory
   result=run_with_memory(**request,_in_process=True)
  else:raise ValueError(mode)
  assert not read(Path(result['run'])/'cleanup.json')['remaining'];write(folder/'result.json',result)
 except BaseException as exc:
  code=1;write(folder/'error.json',dict(error=repr(exc),traceback=traceback.format_exc()));traceback.print_exc()
 sys.stdout.flush();sys.stderr.flush();os._exit(code)
if __name__=='__main__':child(sys.argv[1])
