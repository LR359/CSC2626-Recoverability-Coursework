"""Prospective grouped generator. No outcomes are read by this module."""
import copy,json,random
from .common import ROOT,BASE,write,digest
from .policies import descriptors

def make_spec(anchor,coordinates,world=0):
 s=copy.deepcopy(anchor);c=coordinates
 for a in s['actors']:
  a['s_offset_m']+=c['traffic_shift_m']
  if a['role']=='revealed_slow_sedan':
   a['s_offset_m']+=c.get('sedan_delta_m',0.)
   a['speed_kmh']=[[t,v+c['sedan_speed_delta_kmh'] if .8<t<8 else v] for t,v in a['speed_kmh']]
  if a['role']=='right_lead_suv':
   a['s_offset_m']+=c.get('suv_delta_m',0.)
   knots=[[t+c['suv_onset_shift_s'] if 0<t<5.5 else t,v] for t,v in a['speed_kmh']]
   # Explicit identical knot at branch time prevents future interpolation leaking
   # into common history. All worlds share the complete mechanism before 4 s.
   branch=4.
   for (t0,v0),(t1,v1) in zip(knots,knots[1:]):
    if t0<=branch<t1:vbranch=v0+(v1-v0)*(branch-t0)/(t1-t0);break
   knots.append([branch,vbranch]);knots.sort()
   a['speed_kmh']=[[t,v+([-2.,0.,2.][world] if 4<t<8 else 0.)] for t,v in knots]
 return s

def coordinates(rng,index,split):
 panel=['same_gap','matched_slack','ample','boundary','benign'][index%5]
 speed=50. if panel=='benign' else rng.uniform(90.,120.)
 shift=0.
 if panel=='matched_slack':shift=(speed-112.)/3.6*1.5
 if panel=='ample':shift=rng.uniform(20.,30.)
 if panel=='boundary':shift=rng.uniform(-5.,-1.)
 # Reserved test conjunction, not outcome-selected replacement.
 heldout=split=='test' and index%4==0 and panel!='benign'
 if heldout:speed=rng.uniform(117.,120.);shift=rng.uniform(-5.,-3.)
 if split!='test' and speed>117. and shift<-3.:shift=-2.
 return dict(panel=panel,ego_speed_kmh=speed,traffic_shift_m=shift,
             sedan_delta_m=rng.uniform(-.25,.25),suv_delta_m=rng.uniform(-.5,.5),
             sedan_speed_delta_kmh=rng.uniform(-1.,1.),suv_onset_shift_s=rng.uniform(-.05,.05),
             heldout_conjunction=heldout)

def create_manifest(freeze=False):
 anchor=json.loads((ROOT/'configs/mission13/research_anchor.json').read_text());rng=random.Random(137013);lineages=[]
 for split,n,multi in [('train',64,16),('validation',16,4),('calibration',16,4),('test',32,8)]:
  assigned_multi=0
  for i in range(n):
   ident='m13_'+split+'_%03d'%i;c=coordinates(rng,i,split);is_multi=assigned_multi<multi and c['panel']!='benign';worlds=[0,1,2] if is_multi else [1];assigned_multi+=int(is_multi)
   lineages.append(dict(id=ident,split=split,coordinates=c,worlds=[dict(id=ident+'_w%d'%w,mode=w,spec=make_spec(anchor,c,w)) for w in worlds]))
 manifest=dict(schema='mission13.grouped.v1',seed=137013,status='FROZEN' if freeze else 'DEVELOPMENT',lineages=lineages,
  world_count=sum(len(l['worlds']) for l in lineages),references=descriptors(),branch_time_s=4.,
  common_history_tolerance=dict(position_m=.005,speed_mps=.005,controls=1e-6),
  retained_all_assigned=True,known_scope='One road/mechanism; narrow qualified actor variations; no broad AV generalization')
 if freeze:
  dest=ROOT/'configs/mission13/frozen_manifest.json';assert not dest.exists();write(dest,manifest);write(BASE/'freeze.json',dict(manifest_sha256=digest(dest)))
 return manifest

def jobs_for(manifest):
 jobs=[]
 for l in manifest['lineages']:
  for w in l['worlds']:
   for d in manifest['references']:
    jobs.append(dict(tag=w['id']+'_'+d['id'],kind='main_reference',lineage=l['id'],split=l['split'],world=w['id'],spec=w['spec'],ego_speed_kmh=l['coordinates']['ego_speed_kmh'],origin='cue',command_delay=.2,policy=d,evaluate=True))
 return jobs

if __name__=='__main__':
 import sys
 m=create_manifest('--freeze' in sys.argv)
 if '--freeze' in sys.argv:
  jobs=jobs_for(m)
  for i in range(4):write(ROOT/('configs/mission13/main_worker%d.json'%i),jobs[i::4])
 else:write(BASE/'proposed_manifest.json',m)
