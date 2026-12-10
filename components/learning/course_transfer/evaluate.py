"""Frozen neural predictors and TRAIN-only descriptor controls; no fitting on pilot labels."""
import numpy as np
import torch
from course_dynamics_repair.model import WorldModel
from .common import *


def load_models():
 models={}
 for p in sorted((SOURCE/'models').glob('*/model.pt')):
  c=torch.load(p,map_location='cpu',weights_only=False);m=WorldModel(99,8,64).cuda();m.load_state_dict(c['state_dict']);m.eval();models[p.parent.name]=m
 return models

def baselines():
 meta=read(SOURCE/'dataset_v1.json');rs=[r for r in meta['records'] if r['split']=='train' and r['resolved']]
 X=np.array([r['descriptor'] for r in rs]);y=np.array([r['margin'] for r in rs]);mu=X.mean(0);sd=X.std(0);sd[sd<1e-8]=1
 Z=np.c_[np.ones(len(X)),(X-mu)/sd];pen=np.eye(9);pen[0,0]=0.;w=np.linalg.solve(Z.T@Z+pen,Z.T@y)
 med={f:float(np.median([r['margin'] for r in rs if r['policy']==f])) for f in ['B','R','BR']}
 write(BASE/'BASELINES.json',dict(family_medians=med,mean=mu.tolist(),scale=sd.tolist(),weights=w.tolist(),training_records=[r['tag'] for r in rs],alpha=1.,scope='Frozen TRAIN-only fit; no support for varying previously constant family parameters'))
 return med,mu,sd,w

def metrics(rows):
 good=[r for r in rows if r['scored']];accepted=[r for r in good if r['prediction']>=0];supported=[r for r in good if r['margin']>=0]
 group_errors=[np.mean([abs(r['prediction']-r['margin']) for r in good if r['group']==g]) for g in sorted({r['group'] for r in good})]
 return dict(total=len(rows),resolved_scored=len(good),macro_group_mae=float(np.mean(group_errors)) if group_errors else None,false_admissions=sum(r['margin']<0 for r in accepted),admitted_resolved=len(accepted),supported=len(supported),retained_supported=sum(r['prediction']>=0 for r in supported),admitted_unresolved=sum(not r['scored'] and r['prediction']>=0 for r in rows),admitted_unresolved_with_contact=sum(not r['scored'] and r['prediction']>=0 and r['ego_contact'] for r in rows))

def main(stage):
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 meta=read(BASE/(stage+'_data.json'));a=np.load(str(BASE/(stage+'_data.npz')));models=load_models();med,mu,sd,w=baselines();predictions=[]
 with torch.no_grad():
  for name,model in models.items():
   for r in meta['records']:
    if r['query']!='cue':continue
    anchor=r['anchor'];qi=r['anchor_index'];x=torch.tensor(a[anchor+'_obs'][:qi+1][None],device='cuda');act=torch.tensor(a[anchor+'_action'][:qi][None],device='cuda')
    h=model.encode(x,act)[:,-1];d=torch.tensor([r['descriptor']],device='cuda');v=float(model.margin(h,d).item())
    predictions.append(dict(r,model=name,prediction=v))
 for r in meta['records']:
  if r['query']!='cue':continue
  for name,v in [('family_median',med[r['family']]),('descriptor_ridge',float(np.r_[1,(np.array(r['descriptor'])-mu)/sd]@w))]:predictions.append(dict(r,model=name,prediction=v))
 summary=[];deltas=[]
 for model in sorted({r['model'] for r in predictions}):
  lookup={r['tag']:r for r in predictions if r['model']==model}
  for subset in ['familiar','withheld','all']:
   rs=[r for r in lookup.values() if subset=='all' or r['novel']==(subset=='withheld')]
   summary.append(dict(model=model,subset=subset,**metrics(rs)))
  for p in meta['pairs']:
   r=lookup[p['base']];s=lookup[p['changed']];dy=s['margin']-r['margin'];dp=s['prediction']-r['prediction']
   deltas.append(dict(model=model,base=p['base'],changed=p['changed'],scored=p['scored'],reference_delta=dy,predicted_delta=dp,absolute_delta_error=abs(dy-dp),raw_reference_delta=s['raw_margin']-r['raw_margin'],both_targets_clipped=abs(s['raw_margin'])>=2 and abs(r['raw_margin'])>=2))
 write(BASE/(stage+'_PREDICTIONS.json'),dict(summary=summary,predictions=predictions,parameter_deltas=deltas,checkpoints={str(p.relative_to(ROOT)):sha(p) for p in (SOURCE/'models').glob('*/model.pt')}))
 print(stage,'prediction rows',len(predictions))
if __name__=='__main__':
 import sys
 main(sys.argv[1] if len(sys.argv)>1 else 'development')
