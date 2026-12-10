"""GPU-batched independent maneuver populations; same samples and CEM updates."""
import time
import numpy as np
import torch
from .search import LOW,HIGH,WARM,descriptor
from .policies import FAMILIES
from .cheap_model import Model
def optimize(h,seed=0,proposal=None,device='cuda',uniform=False):
 torch.set_num_threads(2);rng=np.random.RandomState(seed);model=Model(device);draws={};start=time.perf_counter();all_candidates=[];iterations=[]
 # Preserve the original family-major random draw order while executing all six
 # independent populations in a single GPU batch at each iteration.
 for f in FAMILIES:
  for it in range(4):
   noise=rng.normal(size=(128,9))
   for k in range(1,4):noise[:,k]=.75*noise[:,k-1]+np.sqrt(1-.75**2)*noise[:,k]
   exploration=rng.uniform(LOW,HIGH,(32,9));full=rng.uniform(LOW,HIGH,(128,9)) if uniform else None;draws[f,it]=(noise,exploration,full)
 means={f:WARM.copy() for f in FAMILIES};means['B'][:4]=1.;sds={f:(HIGH-LOW)*.3 for f in FAMILIES};elites={}
 for it in range(4):
  blocks=[]
  for f in FAMILIES:
   noise,exploration,full=draws[f,it];x=np.clip(means[f]+noise*sds[f],LOW,HIGH);x[:32]=exploration
   if uniform:x=full.copy()
   if proposal is not None and not uniform:x[32:96]=np.clip(np.asarray(proposal['means'][FAMILIES.index(f)])+noise[32:96]*(HIGH-LOW)*.15,LOW,HIGH)
   if f in elites and not uniform:x[-len(elites[f]):]=elites[f]
   x[-1]=WARM;x[-1,:4]=1. if f=='B' else .8;blocks.append(x)
  scores,margins=model.rollout(h['packets'][-1],np.concatenate(blocks),[f for f in FAMILIES for _ in range(128)]);torch.cuda.synchronize() if device=='cuda' else None;scores=scores.cpu().numpy();data={k:v.cpu().numpy() for k,v in margins.items()};assert np.isfinite(scores).all()
  for fi,f in enumerate(FAMILIES):
   sl=slice(fi*128,(fi+1)*128);ss=scores[sl];x=blocks[fi];order=np.argsort(ss);elite=x[order[:13]].copy();elites[f]=elite;means[f]=.2*means[f]+.8*elite.mean(0);sds[f]=np.maximum(.2*sds[f]+.8*elite.std(0),(HIGH-LOW)*.06)
   for i in range(128):
    ident='%s_%d_%03d'%(f,it,i);prediction={k:(bool(v[fi*128+i]) if v.dtype==bool else float(v[fi*128+i])) for k,v in data.items()};all_candidates.append(dict(id=ident,descriptor=descriptor(f,x[i],ident),surrogate=float(ss[i]),prediction=prediction,iteration=it))
   iterations.append(dict(family=f,iteration=it,best=float(ss[order[0]]),mean=means[f].tolist(),std=sds[f].tolist(),learned_fraction=0. if proposal is None else .5))
 all_candidates.sort(key=lambda c:(FAMILIES.index(c['descriptor']['family']),c['iteration'],int(c['id'].split('_')[-1])))
 selected=[min((c for c in all_candidates if c['descriptor']['family']==f),key=lambda c:c['surrogate']) for f in FAMILIES];rejected=sorted((c for c in all_candidates if c['prediction']['uncertain'] and c not in selected),key=lambda c:c['surrogate'],reverse=True)
 if len(rejected)<2:rejected=sorted((c for c in all_candidates if c not in selected),key=lambda c:c['surrogate'],reverse=True)
 for i in rng.choice(len(rejected),2,replace=False):selected.append(dict(rejected[i],audit_rejected=True))
 return dict(seed=seed,algorithm='GPU-batched mode-separated iCEM-inspired' if not uniform else 'GPU-batched uniform bounded',model_rollouts=3072,wall_seconds=time.perf_counter()-start,iterations=iterations,candidates=all_candidates,shortlist=selected,history=h,model_is_reference=False)
