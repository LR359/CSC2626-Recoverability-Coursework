"""Mode-separated iCEM-inspired parameter/colored-knot search and audit quotas."""
import json,gzip,time,hashlib
import numpy as np
from .common import open_trace,ROOT,BASE,write,resolve_run
from .policies import FAMILIES
from .cheap_model import Model
LOW=np.array([.35]*4+[1.5,0.,.8,0.,0.])
HIGH=np.array([1.]*4+[3.,.3,1.5,1.,.6])
WARM=np.array([.8]*4+[1.8,0.,1.2,.6,.3])
def descriptor(family,x,ident=None):
 return dict(id=ident or family,family=family,parameters=dict(brake_knots_g=np.asarray(x[:4]).tolist(),brake_g=float(x[0]),duration=float(x[4]),extra_delay=float(x[5]),headway=float(x[6]),stage=float(x[7]),countersteer=float(x[8])))
def vector(d):
 p=d['parameters'];return np.array(p.get('brake_knots_g',[p['brake_g']]*4)+[p['duration'],p['extra_delay'],p['headway'],p['stage'],p['countersteer']])
def history(run):
 run=resolve_run(run);p=BASE/'runs'/run;execution=json.loads((p/'execution.json').read_text());query=execution['query'];packets=[]
 with open_trace(str(p/'trace.jsonl.gz'),'rt') as f:
  for line in f:
   row=json.loads(line)
   if row.get('observation') is not None:packets.append(row['observation'])
   if query is not None and row['pre_time_s']>=query-1e-8:break
 return dict(query=query,packets=packets[-50:] if query is not None else packets[:1],source_run=run)

def optimize(h,seed=0,proposal=None,device='cuda',uniform=False):
 import torch
 torch.set_num_threads(2);model=Model(device);rng=np.random.RandomState(seed);packet=h['packets'][-1];all_candidates=[];iterations=[];start=time.perf_counter();count=0
 for family in FAMILIES:
  mean=WARM.copy();mean[:4]=1. if family=='B' else .8;sd=(HIGH-LOW)*.30;elite=None
  for iteration in range(4):
   noise=rng.normal(size=(128,9));rho=.75
   for k in range(1,4):noise[:,k]=rho*noise[:,k-1]+np.sqrt(1-rho*rho)*noise[:,k]
   x=np.clip(mean+noise*sd,LOW,HIGH)
   # Explicit exploration floor, even when warm-starting from a learned mode.
   x[:32]=rng.uniform(LOW,HIGH,(32,9))
   if uniform:x=rng.uniform(LOW,HIGH,(128,9))
   if proposal is not None and not uniform:
    pm=np.asarray(proposal['means'][FAMILIES.index(family)]);x[32:96]=np.clip(pm+noise[32:96]*(HIGH-LOW)*.15,LOW,HIGH)
   if elite is not None and not uniform:x[-len(elite):]=elite
   x[-1]=WARM;x[-1,:4]=1. if family=='B' else .8
   scores,margins=model.rollout(packet,x,family);torch.cuda.synchronize() if device=='cuda' else None;scores=scores.detach().cpu().numpy();assert np.isfinite(scores).all(),'Nonfinite screening model'
   data={k:v.detach().cpu().numpy() for k,v in margins.items()};order=np.argsort(scores);elite=x[order[:13]].copy();mean=.2*mean+.8*elite.mean(0);sd=np.maximum(.2*sd+.8*elite.std(0),(HIGH-LOW)*.06)
   for i in range(128):
    ident='%s_%d_%03d'%(family,iteration,i);pred={k:(bool(v[i]) if v.dtype==bool else float(v[i])) for k,v in data.items()};all_candidates.append(dict(id=ident,descriptor=descriptor(family,x[i],ident),surrogate=float(scores[i]),prediction=pred,iteration=iteration))
   iterations.append(dict(family=family,iteration=iteration,best=float(scores[order[0]]),mean=mean.tolist(),std=sd.tolist(),learned_fraction=0. if proposal is None else .5));count+=128
 # Six family winners plus TWO screened-out/uncertain audits (25% of shortlist).
 # All execute regardless of predicted feasibility. No model label is a teacher.
 selected=[]
 for family in FAMILIES:selected.append(min((c for c in all_candidates if c['descriptor']['family']==family),key=lambda c:c['surrogate']))
 rejected=sorted((c for c in all_candidates if c['prediction']['uncertain'] and c not in selected),key=lambda c:c['surrogate'],reverse=True)
 if len(rejected)<2:rejected=sorted((c for c in all_candidates if c not in selected),key=lambda c:c['surrogate'],reverse=True)
 for i in rng.choice(len(rejected),2,replace=False):selected.append(dict(rejected[i],audit_rejected=True))
 return dict(seed=seed,algorithm='uniform bounded' if uniform else 'mode-separated iCEM-inspired colored knots + elite memory',model_rollouts=count,wall_seconds=time.perf_counter()-start,iterations=iterations,candidates=all_candidates,shortlist=selected,history=h,model_is_reference=False)

if __name__=='__main__':
 import sys
 run=sys.argv[1];seed=int(sys.argv[2]) if len(sys.argv)>2 else 0;h=history(run);result=optimize(h,seed);dest=BASE/'search'/('pilot_'+run+'_seed%d.json'%seed);assert not dest.exists();write(dest,result);print('SEARCH',run,result['model_rollouts'],result['wall_seconds'],[(s['descriptor']['family'],s['surrogate']) for s in result['shortlist']],flush=True)
