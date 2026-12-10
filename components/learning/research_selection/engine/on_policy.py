"""Bounded learner-visited training histories, independently checked exact-prefix futures."""
import copy,hashlib,pickle
from pathlib import Path
from .common import BASE,read,write
from .live import run_system
from .audit import rows,compare_initial
from .successors import reference_boundary
from .replay import run_with_memory
from .dataset import prepare_group

def planned_parents():
 m=read(BASE/'acquisition_manifest.json');out=[]
 for family in ['SF01','SF02','SF03','SF04']:
  ps=[p for p in m['parents'] if p['split']=='TRAIN' and p['family']==family];ps.sort(key=lambda p:hashlib.sha256(('onpolicy'+p['id']).encode()).hexdigest());out.extend(ps[:6])
 return out

def acquire(worker,family):
 plan=read(BASE/'live_plan.json');spec=next(s for s in plan['systems'] if s['name']=='student_REFERENCE_seed0');sites={s['id']:s for s in read(BASE/'site_candidates.json')};out=BASE/'on_policy';out.mkdir(exist_ok=True)
 for p in planned_parents():
  if p['family']!=family:continue
  path=out/(p['id']+'.json');data=read(path) if path.exists() else dict(parent=p,queries=[],complete=False)
  if data['complete']:continue
  world=p['worlds'][int(hashlib.sha256(p['id'].encode()).hexdigest()[:8],16)%len(p['worlds'])]
  if 'rollout' not in data:data['rollout']=run_system(spec,p,sites[p['site_id']],world,worker,event=True,kind='training_only_teacher_and_on_policy');write(path,data)
  rollout=data['rollout'];decisions=read(Path(rollout['run'])/'decisions.json');events=[d for d in decisions if d['event']!='initial'];evidence=[d for d in events if d['event'].startswith('evidence')];selected=[]
  if evidence:selected.append(evidence[0])
  for d in events:
   if d not in selected:selected.append(d)
   if len(selected)>=2:break
  selected=sorted(selected[:2],key=lambda d:d['frame']);trace=list(rows(rollout['run']))
  for number,event in enumerate(selected):
   if any(q['number']==number for q in data['queries']):continue
   frame=event['frame'];ref=out/'boundaries'/p['id']/str(number);reference_boundary(rollout,frame,ref);prefix=[t for t in trace if t['frame']<frame];entry=dict(number=number,event=event['event'],frame=frame,records=[],compatible_worlds=[],matching={})
   for alternative in p['worlds']:
    rs=[]
    for pi in read(BASE/'successor_protocol_addendum.json')['continuations'][family]:
     r=run_with_memory(p,sites[p['site_id']],pi,alternative,prefix,worker=worker);rs.append(r);entry['records'].append(r);write(out/'partial'/('%s_%d.json'%(p['id'],number)),entry)
    match=compare_initial([str(ref)]+[r['run'] for r in rs]);entry['matching'][alternative]=match
    if match['match']:entry['compatible_worlds'].append(alternative)
   data['queries'].append(entry);write(path,data)
  data['complete']=True;data['never_triggered']=2-len(selected);write(path,data);print('ON_POLICY',p['id'],'queries',len(data['queries']),flush=True)

def build():
 from .teachers import target
 items=[];targets={};cost=0
 for path in sorted((BASE/'on_policy').glob('*.json')):
  data=read(path)
  if not data.get('complete'):continue
  p=data['parent'];assert p['split']=='TRAIN'
  for q in data['queries']:
   cost+=len(q['records'])
   if not q['compatible_worlds']:continue
   pp=copy.deepcopy(p);pp['id']=p['id']+'_onpolicy_%d'%q['number'];pp['worlds']=q['compatible_worlds'];records=[r for r in q['records'] if r['world'] in pp['worlds']];g=dict(parent=pp,records=records,valid=all(r['valid'] for r in records));item=prepare_group(g,forecasts=False,query_time=(q['frame']-40)*.05,suffix=True);t=target(item,read(BASE/'successor_protocol_addendum.json')['continuations'][p['family']],4);items.append(item);targets[item['id']]=t
 with (BASE/'on_policy/items.pkl').open('wb') as f:pickle.dump(items,f,protocol=4)
 write(BASE/'on_policy/targets.json',targets);write(BASE/'on_policy/summary.json',dict(actual_queries=len(items),covered=sum(bool(t['targets']) for t in targets.values()),physical_future_checks=cost,root_parents=len(list((BASE/'on_policy').glob('m06_*train*.json'))),iterations=1,scope='One seed, 24 TRAIN roots maximum, at most two actually triggered queries per learner rollout. Shared controls and tracker memory replayed physically. Incompatible histories excluded by the same predeclared matching test. No test/validation queries.'))
 return items,targets
if __name__=='__main__':
 import sys
 acquire(int(sys.argv[1]),sys.argv[2]) if len(sys.argv)>1 else build()
