"""Portable bridges to the preserved report implementations; no replacement learner."""
from pathlib import Path
import json,hashlib,copy
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tensors(d):
 import torch
 return {k:torch.from_numpy(np.array(v,copy=True)) for k,v in d.items()}
def frozen():
 import torch
 from course_mission22_full.networks import ModelConfig,RecoveryNetwork
 from course_mission22_full.observations import observed_history
 from course_mission22_full.data_loading import Normalizer,history_batch
 torch.set_num_threads(4);torch.backends.mha.set_fastpath_enabled(False)
 folder=ROOT/'examples/real_frozen_mini'
 for rel,digest in read(ROOT/'examples/ASSET_HASHES.json').items():
  if rel.startswith('real_frozen_mini/'):assert sha(ROOT/'examples'/rel)==digest,'Frozen feature/model/data mismatch: '+rel
 meta=read(folder/'manifest.json');spec=read(folder/'feature_spec.json');normalizer=Normalizer.load(folder/'provenance/normalization_v1/archive.json')
 payload=torch.load(folder/'model.pt',map_location='cpu',weights_only=False)
 model=RecoveryNetwork(ModelConfig(**payload['config'])).eval();model.load_state_dict(payload['model'])
 cached={p.stem[4:]:np.load(p) for p in folder.glob('obs_*.npy')};hist=[]
 for i in range(len(meta['profile_indices'])):
  row=read(folder/f'sequence_{i}.json');a=dict(np.load(folder/f'sequence_{i}.npz'));q=row['decision_step']-1
  h=observed_history(a,q,row['engine'],spec['policy_obs_columns'][row['case']],context_s=4.);hist.append(h)
  changed={k:v.copy() for k,v in a.items()}
  for k in ['ego','actors_free','policy_obs']:changed[k][q+1:]=999
  changed['hidden_world']=np.array([999]);changed['ground_truth']=np.array([999])
  h2=observed_history(changed,q,row['engine'],spec['policy_obs_columns'][row['case']],context_s=4.)
  for k,v in history_batch([h],normalizer).items():np.testing.assert_array_equal(v,history_batch([h2],normalizer)[k])
 actual=history_batch(hist,normalizer,max_ticks=cached['ego'].shape[1])
 for k in actual:np.testing.assert_allclose(actual[k],cached[k],rtol=1e-5,atol=1e-6,err_msg=k)
 policies=np.load(folder/'policies.npy');assert policies.shape[-1]==payload['config']['policy_dim']
 with torch.no_grad():pred=model(tensors(actual),torch.from_numpy(policies),sample=False)['recovery']
 rows=read(folder/'rows.json');expected=np.load(folder/'accepted_predictions.npz');flat=np.array([pred['margin_mean'][r['mini_profile_index'],r['candidate_index']].item() for r in rows])
 error=float(abs(flat-expected['margin_mean']).max());np.testing.assert_allclose(flat,expected['margin_mean'],atol=.001,rtol=.001)
 cpu=np.load(folder/'original_cpu_predictions.npz');np.testing.assert_allclose(flat,cpu['margin_mean'],atol=1e-6,rtol=1e-6)
 result=dict(scope='genuine held archive inference replay; CPU FP32 versus saved GPU evaluation',profiles=len(hist),entries=len(rows),max_absolute_error=error,original_cpu_max_error=float(abs(flat-cpu['margin_mean']).max()),adapter_cache_parity=True,future_hidden_isolation=True,checkpoint=sha(folder/'model.pt'),predictions=flat.tolist())
 print(json.dumps(result,indent=2));return result

def synthetic(dataset):
 import torch
 from wmdata.io import load_runs,load_profiles,load_sequence
 from course_mission22_full.observations import observed_history
 from course_mission22_full.data_loading import Normalizer,history_batch
 from course_mission22_full.networks import RecoveryNetwork,ModelConfig
 from course_mission22_full.profile_batches import component_schema,entry_target
 from course_mission22_full.direct_objective import native_profile_loss
 torch.set_num_threads(4);torch.manual_seed(1701);dataset=Path(dataset)
 runs=load_runs(dataset);profiles=load_profiles(dataset);spec=read(dataset/'feature_spec.json');byid={r['run_id']:r for r in runs};schema=component_schema(byid)
 names=tuple(sorted(engine+':'+name for engine in ['victor','kent'] for columns in spec['policy_obs_columns'].values() for name in columns));names=tuple(dict.fromkeys(names))
 # Identity normalizer is EXPLICITLY synthetic-only, never used for the frozen example.
 stats={k:dict(mean=[0.]*n,std=[1.]*n) for k,n in [('ego',32),('actors',11),('policy_obs',len(names))]};normalizer=Normalizer(names,stats)
 histories=[];policies=[];targets=[];statuses=[]
 for p in profiles:
  for e in p['entries']:
   members=[byid[x] for x in e['run_ids']];r=next((r for r in members if r.get('has_sequence')),None)
   if r is None:continue
   a=load_sequence(dataset,r);n=len(a['t']);visible=a['actor_free_visible'];seen=np.maximum.accumulate(visible,axis=0);age=np.zeros_like(visible,dtype=np.float32)
   for t in range(1,n):age[t]=np.where(visible[t],0,age[t-1]+a['t'][t]-a['t'][t-1])
   a.update(state=np.zeros((n,9),np.float32),state_valid=np.zeros((n,9),bool),raw_frame_reference_only=np.arange(n),state_source_frame_reference_only=np.full(n,-1),last_seen_age_s=age,track_seen=seen)
   histories.append(observed_history(a,(r['decision_step'] or 2)-1,r['engine'],spec['policy_obs_columns'][r['case']]))
   descriptor=r['policy_descriptor'];policies.append(descriptor['values']+descriptor['mask'])
   complete=bool(e['margin_robust_complete'] and e['margin_robust'] is not None and e['status'] in ['supported','refuted'])
   target=entry_target(dict(e,original_margin_robust=e['margin_robust'],original_status=e['status'],native_robust_learning_candidate=complete,program_qualified_incomplete_bound_candidate=False),byid,schema)
   targets.append(target);statuses.append(e['status'])
 obs=tensors(history_batch(histories,normalizer));pv=torch.tensor(np.array(policies,np.float32))[:,None];tg=tensors({k:np.array([v[k] for v in targets])[:,None] for k in targets[0]})
 assert {'supported','refuted','unresolved'}<={e['status'] for p in profiles for e in p['entries']}
 for p in profiles:
  for e in p['entries']:
   if e['status']=='unresolved':assert e['margin_robust'] is None and not e['margin_robust_complete']
 assert {'supported','refuted'}<=set(statuses)
 assert any(r['validity']=='invalid' for r in runs)
 assert all(not bool(tg['margin_valid'][i]) for i,s in enumerate(statuses) if s=='unresolved')
 model=RecoveryNetwork(ModelConfig(arm='G',width=64,policy_obs_dim=len(names),policy_dim=pv.shape[-1],components=len(schema['continuous']),events=len(schema['events'])))
 opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01);before=next(model.parameters()).detach().clone()
 pred=model(obs,pv,sample=False);loss,terms=native_profile_loss(pred['recovery'],tg,torch.ones(pv.shape[:2]),torch.ones(len(histories),dtype=torch.bool));assert torch.isfinite(loss)
 loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.);assert torch.isfinite(norm);opt.step();assert not torch.equal(before,next(model.parameters()))
 result=dict(scope='SYNTHETIC contract only; actual RecoveryNetwork and native_profile_loss, debug width64; missing-cue fixture rows use explicit synthetic query tick1 and retain unknown masks',runs=len(runs),entries=len(targets),numeric_targets=int(tg['margin_valid'].sum()),unresolved=sum(e['status']=='unresolved' for p in profiles for e in p['entries']),loss=float(loss.detach()),gradient_norm=float(norm),optimizer_step=True)
 print(json.dumps(result,indent=2));return result

def motorway():
 from course_post_action_learning.runtime import StudentNetwork
 from course_post_action_learning.selection import checked
 f=ROOT/'examples/motorway_replay';profiles=read(f/'profiles.json');actions=read(f/'config.json')['actions'];hist=np.load(f/'histories.npz');results=[]
 for p in profiles:
  model=StudentNetwork(f/'student.npz')
  for row in hist[p['id']]:prob=model.step(row)
  np.testing.assert_allclose(prob,read(f/'accepted_probabilities.json')[p['id']],rtol=1e-5,atol=1e-5)
  choices=sorted([a for a in actions if a!='B'],key=lambda a:(-float(prob[actions.index(a)]),a))[:2]+['B']
  selection=checked(p,choices);assert selection['checks']==3
  results.append(dict(id=p['id'],raw=actions[int(prob.argmax())],probabilities=prob.tolist(),**selection))
 print(json.dumps(dict(scope='genuine recorded-world checking; actual frozen recurrent student; no fresh CARLA',rows=results),indent=2));return results
