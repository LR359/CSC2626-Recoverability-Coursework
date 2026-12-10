"""Full diagnostic continuation coverage; the teaching shortlist stays budget three."""
import argparse,copy
import numpy as np
from .common import ROOT,BASE,OLD,CONFIG,read,write,sha,immutable,parent,trace
from course_successor_students.aggregation import shortlist,prefix_flags
from course_successor_learning.audit import history_view
from course_successor_learning.prefix_validity import inspect_anchor
from course_successor_students.two_decision import history
from course_successor_learning.teacher_check import checked_teacher
from course_comparison.data import descriptor,features


def propose():
 import torch
 from course_dynamics_repair.model import WorldModel
 cfg=parent();jobs=read(BASE/'VALIDATION_ACQUISITION_JOBS.json')
 assert read(BASE/'VALIDATION_ACQUISITION_COMPLETE.json')['complete']
 assert not (BASE/'VALIDATION_PROPOSALS.json').exists()
 torch.set_num_threads(4);models={};records=[];checks=[];hashes={}
 descriptors=np.asarray([descriptor(dict(p,parameters=dict(p['parameters'],relative_lateral_start=True)),True) for p in cfg['library']],np.float32)
 for job in jobs:
  path=BASE/'runs'/job['tag'];ref=read(path/'reference.json');rows=trace(path);exp=job['student_experiment'];name='%s_seed%d'%(exp['arm'],exp['seed']);q=ref['original_query_s']
  item=dict(anchor=job['tag'],name=name,context=job['course_group']['context'],group=job['course_group']['id'],query_s=q,
    has_successor=q is not None and q+1.<28.,trace_sha256=sha(path/'trace.jsonl.gz'),predictions=[],teacher_shortlist=[])
  if item['has_successor']:
   end=q+1.;view,_=history_view(rows,q,end);arm=next(a for a in cfg['arms'] if a['id']==exp['arm'])['world_arm'];key=(arm,exp['seed'])
   if key not in models:
    file=ROOT/'reports/course_successor_stage2_v2/models'/('%s_seed%d'%key)/'model.pt';ck=torch.load(file,map_location='cuda',weights_only=False)
    m=WorldModel(99,8,64).cuda().eval();m.load_state_dict(ck['state_dict']);models[key]=m;hashes[str(file.relative_to(ROOT))]=sha(file)
   with torch.no_grad():
    m=models[key];h=m.encode(torch.tensor(view['obs'][None],device='cuda'),torch.tensor(view['action'][None],device='cuda'))[:,-1]
    values=m.margin(h[:,None,:].expand(-1,6,-1),torch.tensor(descriptors[None],device='cuda'))[0].cpu().tolist()
   item.update(predictions=[dict(plan=p['id'],prediction=float(v)) for p,v in zip(cfg['library'],values)],prefix=prefix_flags(inspect_anchor(path),end),successor_s=end)
   item['teacher_shortlist']=shortlist(item['predictions'])
   for policy in cfg['aggregation']['continuation_library']:
    child=copy.deepcopy(job);child['tag']=job['tag'].replace('sr1_val_','sr1_check_',1)+'_'+policy
    child['policy']['parameters']['continuation_override']=policy
    child['student_experiment'].update(phase='validation_checks',anchor=job['tag'],continuation=policy)
    checks.append(child)
  records.append(item)
 immutable(BASE/'VALIDATION_CHECKS_JOBS.json',checks)
 immutable(BASE/'VALIDATION_PROPOSALS.json',dict(records=records,world_hashes=hashes,source_sha256=sha(__file__),checks_manifest_sha256=sha(BASE/'VALIDATION_CHECKS_JOBS.json'),checks=len(checks),scope='All-six physical diagnostic coverage; teaching selects only its frozen three proposals.'))
 print('FROZEN',len(checks),'checks',flush=True)


def process():
 from course_transfer import data as matching
 from .physical import verify
 verify();assert read(BASE/'VALIDATION_CHECKS_COMPLETE.json')['complete']
 assert not (BASE/'VALIDATION_DATASET.json').exists()
 proposal=read(BASE/'VALIDATION_PROPOSALS.json');assert proposal['source_sha256']==sha(__file__)
 assert proposal['checks_manifest_sha256']==sha(BASE/'VALIDATION_CHECKS_JOBS.json')
 for name,h in proposal['world_hashes'].items():assert sha(ROOT/name)==h
 matching.CONFIG=ROOT/'configs/course_successor_learning/stage2_v1.json'
 jobs=read(BASE/'VALIDATION_CHECKS_JOBS.json');records=[];arrays={};details=[]
 for p in proposal['records']:
  rows=trace(BASE/'runs'/p['anchor']);assert sha(BASE/'runs'/p['anchor']/'trace.jsonl.gz')==p['trace_sha256'];key=p['anchor']+'_successor';outcomes={}
  if p['has_successor']:
   arrays[key],times=history(rows,p['query_s'],p['successor_s'])
   for job in [j for j in jobs if j['student_experiment']['anchor']==p['anchor']]:
    plan=job['student_experiment']['continuation'];path=BASE/'runs'/job['tag'];ref=read(path/'reference.json');proven=read(path/'student_provenance.json')
    alignment=matching.match(trace(path),rows,p['successor_s']);alignment['matched'] &= abs(ref['original_query_s']-p['query_s'])<1e-8
    events=[e for e in read(path/'events.json') if e['event']=='executed_prefix_successor' and e.get('trigger')=='student_observed_successor']
    exact=len(events)==1 and abs(events[0]['time_s']-p['successor_s'])<1e-8
    outcomes[plan]=dict(plan=plan,tag=job['tag'],resolved=bool(ref['resolved'] and alignment['matched'] and exact and p['prefix']['physical_valid'] and p['prefix']['safety_valid'] and proven['initial_acceleration_max']<=20.),
      margin=ref['margin'],progress_m=ref['progress_m'],physical_status=ref['status'],alignment=alignment,exact_successor_time=exact,reference_sha256=sha(path/'reference.json'),ego_contact=ref['ego_contact'],episode_seconds=28.)
   teacher=checked_teacher(p['predictions'],lambda plan:outcomes[plan],fallback='B');assert [r['plan'] for r in teacher['checked']]==p['teacher_shortlist']
  else:
   arrays[key]=np.r_[features(rows[0]['observation'],.65)[0],0.][None].astype(np.float32);times=[0.];teacher=dict(selected=None,checks=0)
  records.append(dict(id=key,context=p['context'],group=p['group'],split='validation',head=1,source='learner',targets={p['name']:teacher['selected']},teacher=teacher,
    sample_times=times,has_successor=p['has_successor'],prefix=p.get('prefix'),anchor=p['anchor'],outcomes=outcomes))
  details.append(dict(anchor=p['anchor'],outcomes=outcomes))
 np.savez_compressed(BASE/'validation_histories.npz',**arrays)
 write(BASE/'VALIDATION_DATASET.json',dict(records=records,arrays_sha256=sha(BASE/'validation_histories.npz'),source_sha256=sha(__file__),
  assigned=len(records),positive_targets=sum(next(iter(r['targets'].values())) is not None for r in records),
  charged_teacher_checks=sum(r['teacher']['checks'] for r in records),diagnostic_checks=len(jobs),
  scope='Validation only; never training. All-six diagnostics charged separately; teaching choices retain original three-check budget. Unresolved actions are unknown.'))
 print('VALIDATION DATASET',len(records),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['propose','process']);a=p.parse_args();propose() if a.action=='propose' else process()
