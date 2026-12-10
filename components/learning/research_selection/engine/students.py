"""High-level controller imitation with explicit set-valued positives and defer output."""
import random,time,pickle,copy
import numpy as np
import torch
from torch import nn
from .common import BASE,read,write,sha,snapshot
from .features import collate
from .models import ImitationPolicy
from .learning import reserve_fit,PROTOCOL

def label_loss(logits,targets):
 allowed=torch.zeros_like(logits,dtype=torch.bool)
 for i,t in enumerate(targets):allowed[i,t]=True
 return -(torch.logsumexp(logits.masked_fill(~allowed,-1e9),-1)-torch.logsumexp(logits,-1)).mean()
def fit(name,seed,items,targets,val,val_targets,kind='student',extra_steps=None,initial=None):
 out=BASE/'students'/('%s_seed%d'%(name,seed));out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():return read(out/'complete.json')
 reserve_fit(kind,'student_'+name,seed);torch.set_num_threads(4);torch.manual_seed(61000+seed);rng=random.Random(61000+seed);model=ImitationPolicy()
 if initial:model.load_state_dict(torch.load(initial,map_location='cpu',weights_only=False)['state_dict'])
 optimizer=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.0001);train=[x for x in items if targets.get(x['id'],{}).get('targets')];validation=[x for x in val if val_targets.get(x['id'],{}).get('targets')];assert train and validation
 best=float('inf');bad=0;curve=[];start=time.time();source=snapshot('student_'+name+'_seed%d'%seed);limit=extra_steps or PROTOCOL['student_max_updates']
 for step in range(1,limit+1):
  xs=rng.choices(train,k=16);b=collate([x['features'] for x in xs]);optimizer.zero_grad();loss=label_loss(model(b),[targets[x['id']]['targets'] for x in xs]);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
  if step%50==0 or step==limit:
   model.eval();vl=0.
   with torch.no_grad():
    for i in range(0,len(validation),16):
     xs=validation[i:i+16];vl+=float(label_loss(model(collate([x['features'] for x in xs])),[val_targets[x['id']]['targets'] for x in xs]))*len(xs)
   vl/=len(validation);model.train();curve.append(dict(step=step,loss=float(loss.detach()),validation_loss=vl,wall_s=time.time()-start));write(out/'curve.json',curve)
   if vl<best-1e-5:best=vl;bad=0;torch.save(dict(state_dict=model.state_dict(),name=name,seed=seed,step=step,source_revision=source),out/'best.pt')
   else:bad+=1
   if not extra_steps and step>=200 and bad>=4:break
 # The equal-update on-policy control uses the last checkpoint at exactly the same budget.
 if extra_steps:torch.save(dict(state_dict=model.state_dict(),name=name,seed=seed,step=step,source_revision=source),out/'final.pt')
 result=dict(name=name,seed=seed,updates=step,train_queries=len(train),validation_queries=len(validation),validation_loss=best,wall_s=time.time()-start,checkpoint_sha256=sha(out/'best.pt'),source_revision=source);write(out/'complete.json',result);return result
