"""Independent checks from lossless traces, including every delivered prehistory packet."""
import gzip,json,math
from .common import BASE,read,write

def rows(run):
 with gzip.open(str(run)+'/trace.jsonl.gz','rt') as f:
  for line in f:yield json.loads(line)
def compare_initial(runs,position_tol=.05,speed_tol=.1,yaw_tol=.01,control_tol=.02):
 histories=[read(str(r)+'/initial.json') for r in runs];ref=histories[0];issues=[];maximum=dict(position=0.,speed=0.,yaw=0.,control=0.)
 def check(a,b,path):
  if isinstance(a,dict):
   if set(a)!=set(b):issues.append(path+': keys');return
   for k in a:check(a[k],b[k],path+'/'+k)
  elif isinstance(a,list):
   if len(a)!=len(b):issues.append(path+': cardinality');return
   for i,(x,y) in enumerate(zip(a,b)):check(x,y,path+'/'+str(i))
  elif isinstance(a,(int,float)) and not isinstance(a,bool):
   category='position' if any(k in path for k in ['position','route_s','route_d']) else 'speed' if any(k in path for k in ['speed','velocity']) else 'yaw' if 'yaw' in path else 'control' if any(k in path for k in ['applied','queue']) else None
   tol=dict(position=position_tol,speed=speed_tol,yaw=yaw_tol,control=control_tol).get(category,1e-6)
   if category:maximum[category]=max(maximum[category],abs(a-b))
   if abs(a-b)>tol:issues.append(path+': numeric mismatch')
  elif a!=b:issues.append(path+': value')
 for h in histories[1:]:
  check(ref['history'],h['history'],'history');check(ref['queue'],h['queue'],'queue');check(ref['applied'],h['applied'],'applied');check(ref['policy_state']['tracker'],h['policy_state']['tracker'],'tracker')
 return dict(match=not issues,maximum=maximum,issues=issues[:30],runs=len(runs),tolerances=dict(position_m=position_tol,speed_mps=speed_tol,yaw_rad=yaw_tol,control=control_tol),scope='Every retained delivered observation and prior applied control; no retrospective trimming')
def development_group(parent,site,policies=None,capture=False,worker=0):
 from .runner import run
 policies=list(range(6)) if policies is None else policies;records=[];path=BASE/'development_groups'/(parent['id']+'.json');assert not path.exists(),'Development group already exists; use a new explicit identifier'
 for pi in policies:
  for world in parent['worlds']:
   r=run(parent,site,pi,world,capture=capture and pi in [0,1],worker=worker);records.append(r);write(path,dict(parent=parent,site_id=site['id'],records=records));print('DEV',parent['id'],pi,world,r['status'],flush=True)
 audit=compare_initial([r['run'] for r in records]);write(path,dict(parent=parent,site_id=site['id'],records=records,initial_audit=audit));print('MATCH',audit,flush=True)
 return records
if __name__=='__main__':
 import sys
 from .development import parent
 site=next(s for s in read(BASE/'site_candidates.json') if s['id']==sys.argv[1]);p=parent(site['family'],sys.argv[2],sys.argv[3],int(sys.argv[4]));development_group(p,site)
