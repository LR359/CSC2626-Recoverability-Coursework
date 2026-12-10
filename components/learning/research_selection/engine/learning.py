"""Matched optimization, validation checkpointing and calibration-only abstention."""
import copy,json,math,random,time,pickle,fcntl,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .common import BASE,read,write,sha,snapshot
from .features import collate
from .models import RecoveryCritic,ImitationPolicy
ARMS=['D6','C6','K-D6','K-C6','W6','W6-R']
PROTOCOL=dict(version='m06-learning-v1',seeds=[0,1,2],critic_max_updates=600,student_max_updates=600,batch_size=16,learning_rate=.0007,weight_decay=.0001,validation_interval=50,minimum_updates=200,patience_checks=4,gradient_clip=5.,phase_seconds=4.,dynamics_horizon_seconds=4.,dynamics_dt=.2,calibration_retained_support=[.90,.95],selection='Require calibrated minimum-component score; choose highest score, progress breaks score ties within 0.02, then canonical candidate index. Sigmoid minimum is a ranking score, not joint probability.',teacher_budget=2,teacher_preference='Highest measured progress among verified supported candidates; canonical index tie break.',primary_comparison=['K-D6','K-C6'],dynamics_scope='K only. Four-second nominal-controller-conditioned action rollout; no cross-reveal U imagination claim.',checkpoint='Lowest masked validation recovery loss, same check interval/patience for all critics; no test access.',additional_ablations=['current-frame D6 seeds 0,1,2','current-frame C6 seeds 0,1,2'],on_policy='One iteration, at most 24 training parents, two events, four checks, configured worlds; one aggregated fit plus equal-update BC control, single seed diagnostic.')

def freeze_protocol():
 p=BASE/'learning_protocol.json'
 if p.exists():assert read(p)==PROTOCOL
 else:write(p,PROTOCOL);write(BASE/'learning_protocol_freeze.json',dict(sha256=sha(p),time=time.time(),test_unlocked=False))
def reserve_fit(kind,name,seed):
 caps=dict(primary=18,ablation=12,development=16,student=9,on_policy=2)
 with (BASE/'fit.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);path=BASE/'fits.jsonl';rs=[json.loads(x) for x in path.read_text().splitlines()] if path.exists() else [];assert sum(x['kind']==kind for x in rs)<caps[kind];assert not any(x['name']==name and x['seed']==seed for x in rs),'Fit already reserved; resume checkpoint explicitly'
  r=dict(kind=kind,name=name,seed=seed,time=time.time(),protocol=sha(BASE/'learning_protocol.json'))
  with path.open('a') as f:f.write(json.dumps(r)+'\n')
def make_batch(items,current_only=False):
 fs=[]
 for x in items:
  f=copy.deepcopy(x['features'])
  if current_only:
   for key in ['ego','objects','object_mask']:f[key]=f[key][-1:]
   # Current-frame ablation removes hidden remembered tracks, not just GRU time steps.
   f['object_mask'] &= f['objects'][...,9]>.5;f['lengths']=1
  fs.append(f)
 b=collate(fs)
 if all('forecasts' in x for x in items):
  futures=[]
  for x in items:
   for source in x['forecasts']:
    f=copy.deepcopy(source)
    for key in ['ego','objects','object_mask']:f[key]=f[key][-1:]
    f['lengths']=1;futures.append(f)
  b['forecast']=collate(futures);b['forecast_controls']=torch.from_numpy(np.stack([x['forecast_controls'] for x in items]))
 for key in ['phases','terminal','progress','mask']:b[key]=torch.from_numpy(np.stack([x[key] for x in items]))
 return b

def recovery_loss(pred,b):
 mask=b['mask'].float();den=mask.sum().clamp_min(1);raw=(nn.functional.smooth_l1_loss(pred['phases'],b['phases'],reduction='none')+.2*nn.functional.binary_cross_entropy_with_logits(pred['phases'],(b['phases']>=0).float(),reduction='none')).mean((-1,-2));terminal=nn.functional.binary_cross_entropy_with_logits(pred['terminal'],b['terminal'],reduction='none');progress=nn.functional.smooth_l1_loss(pred['progress'],b['progress'],reduction='none');composite=nn.functional.smooth_l1_loss(pred['composite'],b['phases'][...,2,:],reduction='none').mean(-1)
 return ((raw+terminal+.25*progress+composite)*mask).sum()/den

def dynamics_loss(model,examples):
 b=collate([x['features'] for x in examples]);h=model.encoder(b);idx=torch.arange(len(examples));last=b['lengths']-1;e=b['ego'][idx,last];o=b['objects'][idx,last];mask=b['object_mask'][idx,last];actions=torch.from_numpy(np.stack([x['controls'] for x in examples]));et=torch.from_numpy(np.stack([x['ego'] for x in examples]));ot=torch.from_numpy(np.stack([x['objects'] for x in examples]));valid=torch.from_numpy(np.stack([x['mask'] for x in examples]));loss=0.
 for k in range(20):
  e,o=model.dynamics(e,o,mask,h,actions[:,k]);loss=loss+(e[...,:4]-et[:,k,:4]).square().mean()+((o[...,:4]-ot[:,k,:,:4]).square()*valid[:,k,:,None]).sum()/(valid[:,k].sum().clamp_min(1)*4)
 return loss/20

def validate(model,items,current_only=False):
 model.eval();total=0.;count=0
 with torch.no_grad():
  for i in range(0,len(items),16):
   xs=items[i:i+16];b=make_batch(xs,current_only);value=recovery_loss(model(b),b);total+=float(value)*len(xs);count+=len(xs)
 model.train();return total/max(count,1)

def fit(arm,seed,train,val,dynamics=None,temporal=None,current_only=False,kind='primary',max_updates=None,temporal_head_only=False):
 freeze_protocol();name=arm+('_current' if current_only else '')+('_head_only' if temporal_head_only else '');out=BASE/'models'/(name+'_seed%d'%seed);out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():return read(out/'complete.json')
 reserve_fit(kind,name,seed);torch.set_num_threads(4);random.seed(seed);np.random.seed(seed);torch.manual_seed(60000+seed);model=RecoveryCritic(arm);optimizer=torch.optim.AdamW(model.parameters(),lr=PROTOCOL['learning_rate'],weight_decay=PROTOCOL['weight_decay']);rng=random.Random(60000+seed);train=[x for x in train if x['mask'].any() and (not arm.startswith('W') or x['world_model_supported'])];val=[x for x in val if x['mask'].any() and (not arm.startswith('W') or x['world_model_supported'])];assert train and val
 source=snapshot('fit_'+name+'_seed%d'%seed);best=float('inf');bad=0;curve=[];begun=time.time();maximum=max_updates or PROTOCOL['critic_max_updates'];dynamics_rng=random.Random(62000+seed);temporal_rng=random.Random(63000+seed)
 initial_hash=hashlib.sha256(b''.join(k.encode()+v.detach().numpy().tobytes() for k,v in model.state_dict().items())).hexdigest();sample_hash=hashlib.sha256();dynamic_hash=hashlib.sha256();temporal_hash=hashlib.sha256()
 for step in range(1,maximum+1):
  items=rng.choices(train,k=PROTOCOL['batch_size']);sample_hash.update(json.dumps([x['id'] for x in items]).encode());b=make_batch(items,current_only);optimizer.zero_grad();loss=recovery_loss(model(b),b);dl=0.;tl=0.
  if arm.startswith('W'):
   assert dynamics,'A learned transition must be trained on actual state transitions';dx=dynamics_rng.choices(dynamics,k=8);dynamic_hash.update(json.dumps([x['run'] for x in dx]).encode());dl=dynamics_loss(model,dx);loss=loss+dl
   if arm=='W6-R' and temporal:
    tx=temporal_rng.choices(temporal,k=4);temporal_hash.update(json.dumps([x['successor']['id'] for x in tx]).encode());tl=temporal_loss(model,tx,detach_dynamics=temporal_head_only);loss=loss+.5*tl
  loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
  if step%50==0 or step==maximum:
   vl=validate(model,val,current_only);row=dict(step=step,train_loss=float(loss.detach()),validation_loss=vl,dynamics_loss=float(dl.detach()) if torch.is_tensor(dl) else dl,temporal_loss=float(tl.detach()) if torch.is_tensor(tl) else tl,wall_s=time.time()-begun,sample_stream_sha256=sample_hash.hexdigest(),dynamics_stream_sha256=dynamic_hash.hexdigest(),temporal_stream_sha256=temporal_hash.hexdigest());curve.append(row);write(out/'curve.json',curve)
   if vl<best-1e-5:
    best=vl;bad=0;torch.save(dict(state_dict=model.state_dict(),arm=arm,seed=seed,step=step,protocol=PROTOCOL,source_revision=source,current_only=current_only),out/'best.pt')
   else:bad+=1
   torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step,rng=rng.getstate(),dynamics_rng=dynamics_rng.getstate(),temporal_rng=temporal_rng.getstate(),torch_rng=torch.get_rng_state(),best=best,bad=bad,curve=curve,source_revision=source),out/'resume.pt')
   print('FIT',name,seed,row,flush=True)
   if step>=PROTOCOL['minimum_updates'] and bad>=PROTOCOL['patience_checks']:break
 result=dict(name=name,arm=arm,seed=seed,updates=step,validation_loss=best,train_queries=len(train),validation_queries=len(val),parameters=sum(p.numel() for p in model.parameters()),wall_s=time.time()-begun,checkpoint_sha256=sha(out/'best.pt'),initial_weights_sha256=initial_hash,source_revision=source,temporal_examples=len(temporal or []));write(out/'complete.json',result);return result

def temporal_loss(model,examples,detach_dynamics=False):
 # Each target comes from an independently replayed, matched, still-valid prefix.
 b=make_batch([x['initial'] for x in examples]);b['forecast_controls']=torch.from_numpy(np.stack([x['controls'] for x in examples]));b['forecast_lengths']=torch.tensor([x['length'] for x in examples]);pred=model.successor_heads(b,detach_dynamics=detach_dynamics);n=len(examples);pred={k:v.reshape(n,6,*v.shape[1:])[:,0] for k,v in pred.items()};target=make_batch([x['successor'] for x in examples]);return recovery_loss(pred,target)

def load_model(path):
 checkpoint=torch.load(path,map_location='cpu',weights_only=False);model=RecoveryCritic(checkpoint['arm']);model.load_state_dict(checkpoint['state_dict']);model.eval();return model,checkpoint

def rank(scores,progress,threshold=0.):
 feasible=[i for i,s in enumerate(scores) if s>=threshold]
 if not feasible:return None
 top=max(scores[i] for i in feasible);ties=[i for i in feasible if scores[i]>=top-.02];return max(ties,key=lambda i:(progress[i],-i))
