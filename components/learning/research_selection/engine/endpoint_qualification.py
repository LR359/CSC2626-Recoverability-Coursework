"""Complete per-endpoint brake/contact fixtures using the unchanged physics profile."""
import subprocess,concurrent.futures,time,sys
from .common import BASE,read,write
def qualify(worker):
 logpath=BASE/'runtime'/('endpoint%d_final_qualification.log'%worker)
 with logpath.open('a') as log:
  boot=subprocess.run([sys.executable,'-c','from research_selection.engine.runtime import boot_map; boot_map("Town04",%d)'%worker],stdout=log,stderr=subprocess.STDOUT);assert boot.returncode==0
  try:
   result=subprocess.run([sys.executable,'-m','research_selection.engine.runtime','qualify',str(worker)],stdout=log,stderr=subprocess.STDOUT);assert result.returncode==0
  finally:
   stopped=subprocess.run([sys.executable,'-m','research_selection.engine.runtime','stop',str(worker)],stdout=log,stderr=subprocess.STDOUT);assert stopped.returncode==0
 return worker
def main():
 # Workers 0 and 1 have prospective measured brake/contact qualification. The
 # other endpoints already passed semantic repeat/tick/cleanup qualification;
 # these fixtures additionally confirm the shared brake/contact profile.
 todo=[w for w in range(8) if not (BASE/'runtime'/('worker%d_calibration.json'%w)).exists() or not read(BASE/'runtime'/('worker%d_calibration.json'%w)).get('qualified')]
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  for result in pool.map(qualify,todo):print('ENDPOINT QUALIFIED',result,flush=True)
 receipts={str(w):read(BASE/'runtime'/('worker%d_calibration.json'%w)) for w in range(8)};assert all(r['qualified'] and r['collision_fixture'] for r in receipts.values());write(BASE/'runtime/endpoint_qualification_complete.json',dict(time=time.time(),receipts=receipts,additional_release_stage_endpoints=todo,scope='Three independent brake trials and a positive contact/footprint fixture per endpoint, unchanged Tesla/engine physics; semantic steering/route tracking and exact clock checks are separately measured on the campaign routes. Release-stage fixtures do not change any campaign labels or controller.'))
if __name__=='__main__':main()
