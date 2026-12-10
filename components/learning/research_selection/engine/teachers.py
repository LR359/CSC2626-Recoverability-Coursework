"""Distinct-policy checked targets; failed bounded searches never teach emptiness."""
import json,hashlib,collections,pickle
import numpy as np
import torch
from .common import BASE,read,write,sha
from .learning import make_batch,load_model,ARMS

def checked(item,order,budget):
 assert len(order)==len(set(order)),'Duplicate policy checks are forbidden';checked_ids=[];supported=[];world_cost=0
 for i in order[:budget]:
  checked_ids.append(i);world_cost+=len(item['parent']['worlds'])
  if item['statuses'][i]=='SUPPORTED':supported.append(i)
 if supported:
  best=max(item['progress'][i] for i in supported);targets=sorted(i for i in supported if item['progress'][i]>=best-.02);return dict(status='VERIFIED_TARGET',targets=targets,checked=checked_ids,cached_world_lookups=world_cost)
 return dict(status='NO_VERIFIED_OPTION_WITHIN_BUDGET',targets=[],checked=checked_ids,cached_world_lookups=world_cost)

def target(item,order,budget):
 x=checked(item,order,budget)
 if item['library']=='REFERENCE_LIBRARY_EMPTY':x.update(status='REFERENCE_LIBRARY_EMPTY',targets=[6],shared_exhaustive_emptiness_cost=len(item['statuses'])*len(item['parent']['worlds']))
 return x

def predictions(model,items,current_only=False):
 rows=[];model.eval()
 with torch.no_grad():
  for start in range(0,len(items),16):
   xs=items[start:start+16];b=make_batch(xs,current_only);out=model(b)
   for i,x in enumerate(xs):rows.append(dict(id=x['id'],score=out['score'][i].tolist(),progress=out['progress'][i].tolist(),terminal=out['terminal'][i].sigmoid().tolist(),phases=out['phases'][i].tolist()))
 return rows

def build(train,val):
 # Select the direct system on validation checked-target coverage, then pair structure.
 candidates=[];all_predictions={}
 for arm in ['D6','K-D6']:
  for seed in [0,1,2]:
   path=BASE/'models'/('%s_seed%d'%(arm,seed))/'best.pt';model,ck=load_model(path);pr=predictions(model,val);covered=sum(bool(checked(x,list(np.argsort(-np.array(p['score']))),2)['targets']) for x,p in zip(val,pr));candidates.append(dict(arm=arm,seed=seed,covered=covered,queries=len(val),checkpoint=str(path)))
 selected=max(candidates,key=lambda x:(x['covered'],-x['seed'],x['arm']=='K-D6'));comp=selected['arm'].replace('D6','C6');write(BASE/'teacher_selection.json',dict(validation_candidates=candidates,selected_direct=selected,matched_compositional=comp,primary_budget=2,test_used=False))
 conditions={'REFERENCE':None,'DIRECT_CHECKED':selected['checkpoint'],'COMPOSITIONAL_CHECKED':str(BASE/'models'/('%s_seed%d'%(comp,selected['seed']))/'best.pt')};datasets={};budget_rows=[]
 for name,path in conditions.items():
  if path:model,ck=load_model(path);prs=predictions(model,train)
  else:prs=[None]*len(train)
  targets={}
  for x,pr in zip(train,prs):
   order=list(range(6)) if pr is None else list(np.argsort(-np.array(pr['score'])).astype(int));order=[int(i) for i in order]
   for budget in ([6] if path is None else [1,2,4]):
    t=target(x,order,budget);budget_rows.append(dict(parent=x['id'],teacher=name,budget=budget,**t))
    if budget==(6 if path is None else 2):targets[x['id']]=t
  datasets[name]=targets
 equivalence={};canonical={}
 for name,targets in datasets.items():
  signature=hashlib.sha256(json.dumps({k:sorted(v['targets']) for k,v in targets.items()},sort_keys=True).encode()).hexdigest();equivalence[name]=canonical.setdefault(signature,name)
 out=BASE/'teachers';out.mkdir(exist_ok=True)
 for name,data in datasets.items():write(out/(name+'.json'),data)
 write(out/'budget_rows.json',budget_rows);write(out/'equivalence.json',equivalence);write(out/'cost_accounting.json',dict(cached_target_queries=len(budget_rows),acquisition='All policy/world matrices were physically acquired under the main/successor ledger; cached budget comparisons do not claim free verification.',shared_emptiness='Exhaustive resolved-empty tranche is offered equally to all conditions. Bounded failure remains unlabelled.',equivalence_rule='Exact sets of canonical policy indices at every training history, including shared negatives and missing targets.'))
 return equivalence
