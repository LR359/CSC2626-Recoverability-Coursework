"""New continuous CARLA executions of frozen decision systems."""
import copy,sys,time
from pathlib import Path
from .common import BASE,read,write
from .bridge import Bridge

def run_system(spec,parent,site,world,worker,event=False,delay=0,capture=False,kind='live_and_latency',_in_process=False):
 if not _in_process:
  from .isolated_live import execute
  return execute(dict(spec=spec,parent=parent,site=site,world=world,worker=worker,event=event,delay=delay,capture=capture,kind=kind))
 from .runner import run
 from . import events
 from .policies import CausalPolicy
 from .live_events import LiveEvents
 responses=[];bridge=Bridge(spec);tracker_state={};original_step=CausalPolicy.step
 def tracked_step(policy,observation):
  result=original_step(policy,observation);tracker_state.clear();tracker_state.update(policy.state()['tracker']);return result
 CausalPolicy.step=tracked_step
 def choose(context):
  context['controller_state']=dict(tracker_state) if tracker_state else dict(integral=0.,previous_throttle=context['applied']['throttle'],previous_steer=context['applied']['steer'])
  result=bridge(context);responses.append(dict(elapsed=context['elapsed'],event=context['event'],result=result));return result
 original=events.Events
 if event:events.Events=LiveEvents
 try:
  r=run(parent,site,0,world,worker=worker,kind=kind,selector=choose,event_driven=event,inference_delay_ticks=delay,capture=capture);from .evidence_v2 import rescore
  r=rescore(r);write(Path(r['run'])/'evidence_v2.json',r);r.update(system=spec['name'],event_driven=event,injected_delay_ticks=delay);write(Path(r['run'])/'selector_responses.json',responses);write(Path(r['run'])/'deployment_spec.json',spec);return r
 finally:events.Events=original;CausalPolicy.step=original_step;bridge.close()

def acquire(worker,family,protocol='one_shot'):
 plan=read(BASE/'live_plan.json');m=read(BASE/'acquisition_manifest.json');parents={p['id']:p for p in m['parents']};sites={s['id']:s for s in read(BASE/'site_candidates.json')};out=BASE/'live'/protocol;out.mkdir(parents=True,exist_ok=True)
 ids=plan['parents'] if protocol=='one_shot' else plan['event_parents'] if protocol=='events' else plan['delay_parents'];systems=plan['systems'] if protocol=='one_shot' else plan['event_systems'];delays=[0,4,10] if protocol=='latency' else [0]
 for pid in ids:
  p=parents[pid]
  if p['family']!=family:continue
  for spec in systems:
   if spec.get('K_only') and p['regime']!='K':
    write(out/(pid+'__'+spec['name']+'__NOT_SUPPORTED.json'),dict(parent=pid,system=spec['name'],status='NOT_SUPPORTED',reason='Cross-reveal U imagination is outside this model scope.'));continue
   for delay in delays:
    path=out/(pid+'__'+spec['name']+'__d%d.json'%delay);group=read(path) if path.exists() else dict(parent=p,system=spec,records=[],protocol=protocol,delay_ticks=delay,complete=False)
    if group['complete']:continue
    for world in p['worlds']:
     if any(r['world']==world for r in group['records']):continue
     r=run_system(spec,p,sites[p['site_id']],world,worker,event=protocol!='one_shot',delay=delay);group['records'].append(r);write(path,group)
    from .audit import compare_initial
    from .evidence import aggregate
    group['initial_audit']=compare_initial([r['run'] for r in group['records']]);group['robust_status']=aggregate(p['worlds'],group['records']) if group['initial_audit']['match'] else 'UNRESOLVED';group['complete']=True;write(path,group);print('LIVE',protocol,pid,spec['name'],delay,'complete',flush=True)
if __name__=='__main__':acquire(int(sys.argv[1]),sys.argv[2],sys.argv[3] if len(sys.argv)>3 else 'one_shot')
