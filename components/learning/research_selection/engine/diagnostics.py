"""Predeclared privileged diagnostics, separated from deployable decisions."""
import copy,hashlib,pickle,collections
from pathlib import Path
import numpy as np
import torch
from .common import BASE,read,write
from .dataset import load_items,dynamics_examples
from .features import encode,collate,context_from_run
from .audit import rows
from .learning import load_model,make_batch,rank
from .evaluate import decision,summarize

def selected(items):
 out=[]
 for family in ['SF01','SF02','SF03','SF04']:
  xs=[x for x in items if x['parent']['family']==family and x['world_model_supported']]
  out+=sorted(xs,key=lambda x:hashlib.sha256(('dynamics'+x['id']).encode()).hexdigest())[:3]
 return out

def measured_future(record):
 c=context_from_run(record['run']);trace=list(rows(record['run']));start=read(Path(record['run'])/'initial.json')['frame'];frame=start+80
 observations=[t['observation'] for t in trace if t['observation']['availability_frame']<=frame]
 by={t['frame']:t for t in trace};now=by[frame];prior=by[frame-1]
 c=dict(c,history=observations,elapsed=c['elapsed']+4,queue=[dict(remaining_ticks=q['due']-now['carla_frame'],control=q['control']) for q in prior['pending_commands']],applied=prior['applied'],controller_state=prior['policy_memory']['tracker'])
 f=encode(c)
 for key in ['ego','objects','object_mask']:f[key]=f[key][-1:]
 f['lengths']=1
 return f

def state_errors(ego,objects,target,valid):
 e=np.asarray(ego);o=np.asarray(objects);et=target['ego'];ot=target['objects'];mask=np.asarray(valid)
 distances=np.linalg.norm((e[:,:2]-et[:,:2])*50,axis=-1);od=np.linalg.norm((o[:,:,:2]-ot[:,:,:2])*50,axis=-1)
 return dict(ego_position_rmse_m=float(np.sqrt(np.mean(distances**2))),ego_final_error_m=float(distances[-1]),object_position_rmse_m=float(np.sqrt(np.mean(od[mask]**2))) if mask.any() else None,object_observations=int(mask.sum()),ego_error_by_step_m=distances.tolist())

def dynamics_diagnostics(items):
 out=BASE/'evaluation';xs=selected(items);write(out/'dynamics_panel.json',dict(parents=[x['id'] for x in xs],selection=read(BASE/'evaluation_diagnostic_freeze.json')['dynamics_selection']))
 examples=[]
 for x in xs:
  g=read(BASE/'matrices'/(x['id']+'.json'))
  by_attempt={r['attempt']:r for r in g['records']}
  for example in dynamics_examples(g):
   example['policy']=by_attempt[example['run']]['policy'];example['item']=x;examples.append(example)
 metrics=[];measured=[];cal=read(BASE/'calibration.json')
 for name in [a+'_seed%d'%s for a in ['W6','W6-R','W6-R_head_only'] for s in [0,1,2]]:
  model,_=load_model(BASE/'models'/name/'best.pt')
  with torch.no_grad():
   for x in examples:
    b=collate([x['features']]);h=model.encoder(b);last=b['lengths']-1;initial_e=b['ego'][torch.arange(1),last];initial_o=b['objects'][torch.arange(1),last];mask=b['object_mask'][torch.arange(1),last]
    for mode in ['one_step_recorded','rollout_recorded','rollout_causal_nominal']:
     e=initial_e.clone();o=initial_o.clone();es=[];os=[]
     actions=x['controls'] if mode!='rollout_causal_nominal' else x['item']['forecast_controls'][x['policy']]
     for k in range(20):
      if mode=='one_step_recorded' and k:e=torch.from_numpy(x['ego'][k-1:k]);o=torch.from_numpy(x['objects'][k-1:k])
      e,o=model.dynamics(e,o,mask,h,torch.from_numpy(actions[k:k+1]));es.append(e[0].numpy());os.append(o[0].numpy())
     metrics.append(dict(system=name,mode=mode,parent=x['parent'],policy=x['policy'],**state_errors(es,os,x,x['mask'])))
  print('DYNAMICS DIAGNOSTIC',name,flush=True)
 # A calibrated-physics/CV residual-zero control has no fitted neural correction.
 model,_=load_model(BASE/'models/W6_seed0/best.pt')
 with torch.no_grad():
  for network in [model.dynamics.ego,model.dynamics.objects]:
   for parameter in network.parameters():parameter.zero_()
  for x in examples:
   b=collate([x['features']]);h=model.encoder(b);last=b['lengths']-1;e=b['ego'][torch.arange(1),last];o=b['objects'][torch.arange(1),last];mask=b['object_mask'][torch.arange(1),last];es=[];os=[]
   for k in range(20):
    e,o=model.dynamics(e,o,mask,h,torch.from_numpy(x['controls'][k:k+1]));es.append(e[0].numpy());os.append(o[0].numpy())
   metrics.append(dict(system='CALIBRATED_PHYSICS_CV',mode='rollout_recorded',parent=x['parent'],policy=x['policy'],**state_errors(es,os,x,x['mask'])))
 futures={}
 for x in xs:
  g=read(BASE/'matrices'/(x['id']+'.json'));futures[x['id']]=[measured_future(next(r for r in g['records'] if r['policy']==pi)) for pi in range(6)]
 for arm in ['K-D6','K-C6','W6','W6-R']:
  for seed in [0,1,2]:
   name=arm+'_seed%d'%seed;model,_=load_model(BASE/'models'/name/'best.pt')
   with torch.no_grad():
    for x in xs:
     b=make_batch([x]);h=model.encoder(b);future=model.encoder(collate(futures[x['id']])).reshape(1,6,-1);p=model.heads((h[:,None]+future)*.5,b['candidates']);scores=p['score'][0].tolist();progress=p['progress'][0].tolist();measured.append(decision(x,name+'__measured_successor',rank(scores,progress,cal[name]['0.9']['chosen']['threshold']),scores))
 write(out/'dynamics_diagnostics.json',dict(rows=metrics,scope='Known-regime observed-track prediction only. Recorded future commands and actual measured successor states are privileged offline diagnostics. Nominal commands use only initial permitted inputs. One-step state resets and continuous rollouts are separate.'))
 write(out/'measured_successor_decisions.json',dict(rows=measured,scope='Privileged measured +4-second observation, same frozen head and original calibration threshold; not a deployable algorithm or upper bound on all policies.'))

def successor_diagnostics(items):
 from .successor_data import load
 main={x['id']:x for x in items};result=[]
 for x in load(['TEST']):
  original=main[x['id'].split('_successor_')[0]];checked=np.flatnonzero(x['mask']).tolist();before={i for i in checked if original['statuses'][i]=='SUPPORTED'};after={i for i in checked if x['statuses'][i]=='SUPPORTED'}
  result.append(dict(query=x['id'],parent=original['id'],root_id=x['root_id'],family=x['parent']['family'],query_time_s=x['query_time_s'],checked=checked,initial_supported=sorted(before),suffix_supported=sorted(after),gained=sorted(after-before),lost=sorted(before-after),prefix_safe=x['prefix_safe'],compatible_worlds=x['matching_worlds'],composite_statuses=x['composite_statuses'],reference_events=x['reference_events']))
 write(BASE/'evaluation/successor_option_changes.json',dict(rows=result,scope='Four checked continuations. Suffix support is conditioned on the actual reached history and remaining horizon. Gains after a violated prefix do not repair the original maneuver; changed compatible-world support is not an initial-history feedback-necessity proof. Missing continuations remain unknown.'))

def student_diagnostics(items):
 decisions=read(BASE/'evaluation/decisions.json');students=sorted({r['system'] for r in decisions if r['system'].startswith('student_')});lookup={(r['system'],r['parent']):r for r in decisions};rows=[]
 for name in students:
  rs=[r for r in decisions if r['system']==name];covered=[r for r in rs if r['choice'] is not None];identical=[r for r in rs if r['choice']==lookup['REFERENCE_LIBRARY',r['parent']]['choice']];rows.append(dict(system=name,native=summarize(rs),native_covered=summarize(covered),reference_action_identical=summarize(identical),reference_action_identical_queries=len(identical)))
 pairs=[]
 for i,a in enumerate(students):
  for b in students[i+1:]:
   ids=[x['id'] for x in items if lookup[a,x['id']]['choice'] is not None and lookup[b,x['id']]['choice'] is not None];pairs.append(dict(a=a,b=b,matched_covered_queries=len(ids),a_metrics=summarize([lookup[a,p] for p in ids]),b_metrics=summarize([lookup[b,p] for p in ids]),same_actions=sum(lookup[a,p]['choice']==lookup[b,p]['choice'] for p in ids)))
 write(BASE/'evaluation/student_comparisons.json',dict(native=rows,matched_coverage=pairs,scope='Matched coverage is the intersection of admitted queries, not threshold tuning on test outcomes. Canonical action identity is exact; teacher-dataset equivalence is reported separately.'))

def privileged_world_oracle(items):
 from .evidence_v2 import rescore
 rows_out=[]
 for x in items:
  g=read(BASE/'matrices'/(x['id']+'.json'));records=[rescore(r) for r in g['records']];choices={}
  for world in x['parent']['worlds']:
   rs=[r for r in records if r['world']==world and r['status']=='SUPPORTED'];choices[world]=max(rs,key=lambda r:(r['progress_m'],-r['policy']))['policy'] if rs else None
  rows_out.append(dict(parent=x['id'],root_id=x['root_id'],family=x['parent']['family'],panel=x['parent']['panel'],per_world_choices=choices,all_worlds_have_individual_witness=all(v is not None for v in choices.values()),common_library_witness=any(s=='SUPPORTED' for s in x['statuses']),privileged=True))
 write(BASE/'evaluation/privileged_world_oracle.json',dict(rows=rows_out,scope='Per-world future-informed choice only. It is forbidden as a common causal policy or a teacher for indistinguishable histories.'))

def main():
 torch.set_num_threads(2);items=load_items(('TEST',),include_transfer=True);mainitems=[x for x in items if x['parent']['panel'] in ['ordinary','boundary_challenge']]
 dynamics_diagnostics(mainitems);successor_diagnostics(mainitems);student_diagnostics(items);privileged_world_oracle(items);write(BASE/'evaluation/diagnostics_complete.json',dict(complete=True))
if __name__=='__main__':main()
