"""Observed behavior equivalence across complete required-world executions."""
import json
import numpy as np
from .common import BASE,write,open_trace
from .archive import build
# Fixed, physically scaled thresholds; actor/world IDs are never signatures.
SCALE=np.array([.05,.02,.05,.01,.01,.002,.1])
def signature(run):
 p=BASE/'runs'/run;cache=p/'behavior_signature.json'
 if cache.exists():return np.array(json.loads(cache.read_text())['samples'])
 initial=json.loads((p/'initial.json').read_text());s0=initial['actors']['ego']['s_m'];samples=[]
 with open_trace(p/'trace.jsonl.gz') as f:
  for i,line in enumerate(f):
   if i%10:continue
   r=json.loads(line);e=r['actors']['ego'];c=r['applied']['ego'];samples.append([e['s_m']-s0,e['d_m'],e['speed_mps'],c['throttle'],c['brake'],c['steer'],float(r['policy_state']['aborted'])])
 write(cache,dict(every_physics_samples=10,columns=['relative_s_m','d_m','speed_mps','applied_throttle','applied_brake','applied_steer','actual_abort_branch'],samples=samples));return np.array(samples)
def compute(split=None):
 archive=build(split);lineages={}
 for p in archive['parents']:
  if p['status']=='SUPPORTED':lineages.setdefault(p['lineage'],[]).append(p)
 result={}
 for lineage,parents in lineages.items():
  clusters=[]
  for p in parents:
   sig=np.concatenate([signature(e['run']) for e in p['evidence']]);which=None
   for i,c in enumerate(clusters):
    if sig.shape==c['signature'].shape and np.max(abs(sig-c['signature'])/SCALE)<=1.:which=i;break
   if which is None:which=len(clusters);clusters.append(dict(signature=sig,members=[]))
   clusters[which]['members'].append(dict(coordinate=p['coordinate'],family=p['descriptor']['family']))
  result[lineage]=dict(distinct_supported_behaviors=len(clusters),classes=[c['members'] for c in clusters])
 output=dict(scope='All required worlds; actual ego trajectories, applied controls and executed abort branches; not policy names',tolerances=SCALE.tolist(),lineages=result)
 write(BASE/'DEMONSTRATION_ARCHIVE'/('behavioral_diversity_'+(split or 'all')+'.json'),output);print('BEHAVIOR_CLASSES',split,len(result),flush=True);return output
if __name__=='__main__':
 import sys
 compute(sys.argv[1] if len(sys.argv)>1 else None)
