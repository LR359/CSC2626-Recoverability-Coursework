"""Prospective grouped split, staged acquisition and resumable atomic matrices."""
import copy,hashlib,json,random,time
from pathlib import Path
from .common import BASE,read,write,sha,snapshot
MAIN_SITES={'SF01':['SF01_Town01_r1_l-1','SF01_Town01_r4_l-1'],'SF02':['SF02_Town04_r6_l4','SF02_Town04_r22_l-3'],'SF03':['SF03_Town01_j54_r61_l1','SF03_Town01_j87_r93_l1'],'SF04':['SF04_Town01_j26_r41_l1','SF04_Town01_j143_r158_l1']}
TRANSFER_SITES={'SF01':'SF01_Town02_r16_l-1','SF02':'SF02_Town05_r12_l-3','SF03':'SF03_Town05_j207_r350_l-2','SF04':'SF04_Town05_j207_r350_l-2'}
DATA_FILES=['actors','observations','policies','families','geometry','evidence','semantic','runner','events','qualification','audit']
def data_hashes():return {f:sha('research_selection.engine/'+f+'.py') for f in DATA_FILES}
def make_manifest():
 from .development import parent
 order=list(range(27));random.Random(601926).shuffle(order);splits={n:('TRAIN' if i<12 else 'VALIDATION' if i<15 else 'CALIBRATION' if i<18 else 'TEST') for i,n in enumerate(order)};parents=[]
 for family in MAIN_SITES:
  counters={k:0 for k in ['TRAIN','VALIDATION','CALIBRATION','TEST']}
  for cluster in range(27):
   split=splits[cluster];g=cluster%9;v=cluster//9;choices=[(variant,site) for variant in 'ABCDE' for site in MAIN_SITES[family]];random.Random(601000+cluster).shuffle(choices);choices=choices[:10 if split=='TRAIN' else 8]
   for variant,site in choices:
    regime='U' if (family=='SF02' and variant=='E') or (family=='SF03' and variant in 'BCD') else 'K';p=parent(family,variant,regime,0);i=counters[split];counters[split]+=1
    p.update(id='m06_%s_%s_%03d'%(family,split.lower(),i),root_id='m06_%s_cluster%02d'%(family,cluster),site_id=site,split=split,panel='boundary_challenge' if split=='TEST' and order.index(cluster)>=24 else 'ordinary',cluster=cluster)
    if family=='SF01':params=dict(phase_m=25+8.5*g+({'A':4,'D':2}.get(variant,0)),actor_speed=3+1.5*v,obstruction_s=50.)
    elif family=='SF02':params=dict(phase_m=4+6*g+({'B':1.5,'C':3}.get(variant,0)),actor_speed=3+1.5*v,lane_end_s=80. if variant=='D' else 98.)
    elif family=='SF03':params=dict(phase_m=(20+8*v) if variant in 'AE' else 8.,actor_speed=2+.5*g,release_s=5+3*v+(.8 if variant=='C' else 0))
    else:params=dict(phase_m=(12+2.5*g) if variant=='D' else 10+3.5*g+(1. if variant=='E' else 0),actor_speed=3+1.5*v,release_s=5+.6*g)
    p['parameters']=params;parents.append(p)
  assert counters==dict(TRAIN=120,VALIDATION=24,CALIBRATION=24,TEST=72),counters
 # Interleave all strata before assigning immutable acquisition cohorts.
 rng=random.Random(606060);rng.shuffle(parents);parents.sort(key=lambda p: hashlib.sha256(p['id'].encode()).hexdigest())
 for i,p in enumerate(parents):p['cohort']=next(n for n in [32,128,384,960] if i<n)
 transfers=[]
 for family in MAIN_SITES:
  sources=[p for p in parents if p['family']==family and p['split']=='TEST'];sources.sort(key=lambda p:(p['variant']!='A',p['id']))
  for panel in ['site_transfer','actor_transfer','policy_transfer']:
   for i,source in enumerate(sources[:20]):
    p=copy.deepcopy(source);p.update(id='m06_%s_%s_%03d'%(family,panel,i),panel=panel,cohort=1200,source_parent=source['id'])
    if panel=='site_transfer':
     p['site_id']=TRANSFER_SITES[family];p['variant']='A';p['regime']='K';p['worlds']=['cruise']
     if family=='SF03':p['parameters']['phase_m']=20+8*(i%3)+.2*(i//3)
    if panel=='site_transfer' and family!='SF03':p['parameters']['phase_m']+=.15*i
    if panel=='actor_transfer':p['variant']='A';p['regime']='K';p['worlds']=['yield'];p['parameters']['reaction_s']=1.2
    transfers.append(p)
 # Counts are roots versus parents, never optimization seeds or camera frames.
 live=[];successor=[]
 for family in MAIN_SITES:
  test=[p for p in parents if p['family']==family and p['split']=='TEST'];test.sort(key=lambda p:p['id'])
  selected=[next(p for p in test if p['variant']==v) for v in 'ABCDE'];selected+=[next(p for p in test if p not in selected)];live += [p['id'] for p in selected]
  for split,n in [('TRAIN',15),('VALIDATION',3),('CALIBRATION',3),('TEST',9)]:
   items=sorted([p for p in parents if p['family']==family and p['split']==split],key=lambda p:hashlib.sha256(('successor'+p['id']).encode()).hexdigest());successor += [p['id'] for p in items[:n]]
 return dict(version='m06-prospective-v1',parents=parents,transfer=transfers,live=live,successors=successor,cluster_split=splits,split_buffer='All variants and main sites within one active-coordinate grid cell share a split. Adjacent grid cells have no within-cell jitter. Inactive coordinates do not determine grouping. Transfer descendants retain source TEST root.',active_coordinates={'SF01':['opposing phase','actor speed'],'SF02':['target rear/front phase','actor speed'],'SF03':['actor speed','release time B/C/D or approach phase A/E'],'SF04':['crossing phase','actor speed','queue release C']},boundary_rule='Three preassigned test grid clusters per family; no model or labels used. No guaranteed boundary class balance.',successor_rule='Proceed-policy continuous prefix, first two distinct observable Events guards; up to four continuations [0,1,3,5]. Never-triggered guards retained.',data_source_hashes=data_hashes())
def freeze():
 path=BASE/'acquisition_manifest.json';assert not path.exists(),'Frozen manifest already exists';m=make_manifest();write(path,m);write(BASE/'acquisition_freeze.json',dict(manifest_sha256=sha(path),data_source_hashes=m['data_source_hashes'],time=time.time(),source_revision=snapshot('acquisition_freeze'),test_outcomes_unlocked=False));return m

def execute(worker,family,cohort=960,transfer=False,shard=0,shards=1):
 from .runner import run
 from .audit import compare_initial
 m=read(BASE/'acquisition_manifest.json');assert data_hashes()==m['data_source_hashes'],'Frozen acquisition code changed; version/requalify first'
 sites={s['id']:s for s in read(BASE/'site_candidates.json')};items=m['transfer' if transfer else 'parents'];items=[p for p in items if p['family']==family and p['cohort']<=cohort]
 items=[p for p in items if int(hashlib.sha256(p['id'].encode()).hexdigest()[:8],16)%shards==shard]
 # Caller owns one map per process. Filter by optional map environment.
 import os
 if os.environ.get('M06_MAP'):items=[p for p in items if sites[p['site_id']]['map']==os.environ['M06_MAP']]
 for p in items:
  out=BASE/'matrices'/(p['id']+'.json');group=read(out) if out.exists() else dict(parent=p,records=[],complete=False)
  if group['complete']:continue
  done={(x['policy'],x['world']) for x in group['records']}
  for pi in range(6):
   for world in p['worlds']:
    if (pi,world) in done:continue
    try:
     r=run(p,sites[p['site_id']],pi,world,kind='transfer' if transfer else 'main',worker=worker)
     cleanup=read(Path(r['run'])/'cleanup.json');assert not cleanup['remaining']
    except Exception as exc:
     group.setdefault('interruptions',[]).append(dict(policy=pi,world=world,error=repr(exc),time=time.time()));write(out,group);raise
    group['records'].append(r);write(out,group)
  group['initial_audit']=compare_initial([r['run'] for r in group['records']]);group['complete']=True;group['valid']=group['initial_audit']['match'] and all(r['valid'] for r in group['records']);write(out,group)
  # Acquiring held-out results is allowed; progress output exposes validity only.
  print('ACQUIRED',p['id'],'VALID' if group['valid'] else 'INVALID',len(group['records']),flush=True)
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('action',choices=['draft','freeze','run']);a.add_argument('--worker',type=int,default=0);a.add_argument('--family');a.add_argument('--cohort',type=int,default=960);a.add_argument('--transfer',action='store_true');a.add_argument('--shard',type=int,default=0);a.add_argument('--shards',type=int,default=1);args=a.parse_args()
 if args.action=='draft':write(BASE/'acquisition_draft.json',make_manifest())
 elif args.action=='freeze':freeze()
 else:execute(args.worker,args.family,args.cohort,args.transfer,args.shard,args.shards)
