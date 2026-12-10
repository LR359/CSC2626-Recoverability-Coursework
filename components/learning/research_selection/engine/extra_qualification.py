"""Development-only memory replay and timing scans on a verified idle worker."""
import os,signal
from .common import BASE,read,write
from .campaign import MAIN_SITES
from .development import parent
from .runner import run
from .replay import run_with_memory
from .audit import rows,compare_initial
from .successors import reference_boundary
from .evidence_v2 import rescore

def main():
 import psutil
 from .runtime import config
 from recovery_benchmark.carla_adapter.runtime import bootstrap,connect
 coordinators=[p for p in psutil.process_iter(['cmdline']) if 'research_selection.engine.orchestrate_eight' in (p.info['cmdline'] or [])];assert len(coordinators)==1;coordinator=coordinators[0];os.kill(coordinator.pid,signal.SIGSTOP)
 try:
  # Recheck AFTER pausing the launcher, so a new acquisition child cannot race this check.
  active=[]
  for proc in psutil.process_iter(['cmdline','status']):
   args=proc.info['cmdline'] or []
   if 'research_selection.engine.campaign' in args and '--worker' in args and args[args.index('--worker')+1]=='0' and proc.info['status']!='zombie':active.append(proc.pid)
  assert not active,('Worker 0 acquisition still active',active)
  runtime=config(0);bootstrap(runtime);client=connect(runtime,owned=True);assert not any(a.type_id.startswith(('vehicle.','sensor.')) for a in client.get_world().get_actors()),'Worker 0 is not actor-free'
  write(BASE/'runtime/worker0_borrow_receipt.json',dict(coordinator_paused=coordinator.pid,active_acquisition_children=[],actors=[],proof='Both process and actor state checked after pausing the only launcher. Existing other-worker acquisition children remain uninterrupted.'))
  sites={s['id']:s for s in read(BASE/'site_candidates.json')};p=parent('SF03','D','U',410);s=sites[MAIN_SITES['SF03'][0]];r=run(p,s,1,'present',worker=0,selector=lambda c:1 if c['event']=='initial' else 0,event_driven=True);tr=list(rows(r['run']));frame=120;ref=BASE/'runtime/mixed_policy_replay_reference';reference_boundary(r,frame,ref);future=run_with_memory(p,s,3,'present',tr[:frame],worker=0,kind='development_and_qualification');audit=compare_initial([str(ref),future['run']]);write(BASE/'runtime/mixed_policy_replay_qualification.json',dict(source=r,replay=future,audit=audit));assert audit['match'],audit
  from . import families
  original=families.library;records=[]
  for family in ['SF01','SF03','SF04']:
   p=parent(family,'C','U' if family=='SF03' else 'K',420);p['parameters'].update(phase_m=8. if family=='SF03' else 45.,actor_speed=4. if family=='SF03' else 3.,release_s=9. if family=='SF03' else 8.);s=sites[MAIN_SITES[family][0]]
   for delay in [0.,2.,6.,12.,20.,28.]:
    def policy_set(public,transfer=False,delay=delay):
     result=original(public,transfer);result[2]=dict(result[2],delay=delay);return result
    families.library=policy_set
    for world in p['worlds']:
     r=rescore(run(p,s,2,world,worker=0));records.append(dict(family=family,delay_s=delay,result=r));write(BASE/'development_timing_windows.json',records);print('WINDOW',family,delay,world,r['status'],flush=True)
  families.library=original
 finally:os.kill(coordinator.pid,signal.SIGCONT)
if __name__=='__main__':main()
