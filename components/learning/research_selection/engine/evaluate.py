"""Fresh evaluation after checkpoint, teacher and calibration freeze."""
import json,time,collections,copy,pickle
import numpy as np
import torch
from .common import BASE,read,write,sha
from .dataset import load_items
from .learning import ARMS,load_model,make_batch,rank
from .teachers import predictions
from .models import ImitationPolicy
from .features import collate

def summarize(rows):
 counts=collections.Counter(r['outcome'] for r in rows);n=len(rows);selected=[r for r in rows if r['choice'] is not None];return dict(queries=n,outcomes=dict(counts),supported_fraction=counts['SUPPORTED']/n if n else None,refuted_fraction=counts['REFUTED']/n if n else None,coverage=len(selected)/n if n else None,mean_supported_progress_m=float(np.mean([r['progress_m'] for r in rows if r['outcome']=='SUPPORTED'])) if counts['SUPPORTED'] else None)

def decision(x,name,choice,scores=None):
 outcome='NO_SELECTION' if choice is None else x['statuses'][choice];return dict(parent=x['id'],root_id=x['root_id'],family=x['parent']['family'],site=x['parent']['site_id'],panel=x['parent']['panel'],system=name,choice=choice,outcome=outcome,library=x['library'],progress_m=0. if choice is None else float(x['progress'][choice]*100),progress_definition='Maximum forward route advance after this query; live raw records separately report final net advance.',scores=scores)

def bootstrap_pair(rows,a,b,replications=2000):
 lookup={(r['system'],r['parent']):r for r in rows};parents=sorted({r['parent'] for r in rows if r['system']==a and r['outcome']!='NOT_SUPPORTED'}&{r['parent'] for r in rows if r['system']==b and r['outcome']!='NOT_SUPPORTED'});clusters=collections.defaultdict(list)
 for pid in parents:
  x=lookup[a,pid];y=lookup[b,pid];clusters[x['root_id']].append(float(x['outcome']=='SUPPORTED')-float(y['outcome']=='SUPPORTED'))
 values=np.array([np.mean(v) for v in clusters.values()]);rng=np.random.default_rng(606);samples=rng.choice(values,(replications,len(values)),replace=True).mean(1) if len(values) else np.array([np.nan]);return dict(a=a,b=b,paired_queries=len(parents),root_clusters=len(values),mean_root_support_difference=float(values.mean()) if len(values) else None,interval95=np.quantile(samples,[.025,.975]).tolist(),scope='Paired root-cluster bootstrap; configured few-site panel, not a population-of-roads confidence interval. Seeds are paired optimization replications.')

def unlock():
 assert (BASE/'training_completed.json').exists() and (BASE/'calibration.json').exists() and (BASE/'live_plan.json').exists()
 files=[BASE/'training_completed.json',BASE/'calibration.json',BASE/'teacher_selection.json',BASE/'teachers/equivalence.json',BASE/'live_plan.json',BASE/'evidence_v2_freeze.json',BASE/'feature_freeze.json',BASE/'forecast_adapter_freeze.json',BASE/'sample_stream_addendum.json',BASE/'evaluation_diagnostic_freeze.json']+list((BASE/'models').glob('*/best.pt'))+list((BASE/'students').glob('*/best.pt'));path=BASE/'test_unlock.json'
 if not path.exists():write(path,dict(time=time.time(),frozen_artifacts={str(p):sha(p) for p in files},implementation={name:sha('research_selection.engine/'+name+'.py') for name in ['models','features','forecast','learning','inference','live','isolated_live','replay','live_events','evaluate','diagnostics','teachers','on_policy','on_policy_fit']},reason='All primary/ablation/student fitting, validation teacher choice and calibration completed before opening test outcomes. Planned on-policy diagnostic remains TRAIN-only with fixed hyperparameters.'))

def run():
 unlock();torch.set_num_threads(4);items=load_items(('TEST',),include_transfer=True);cal=read(BASE/'calibration.json');out=BASE/'evaluation';out.mkdir(exist_ok=True);decisions=[];predictions_all=[]
 for arm in ARMS:
  for seed in [0,1,2]:
   name='%s_seed%d'%(arm,seed);model,_=load_model(BASE/'models'/name/'best.pt');applicable=[x for x in items if not arm.startswith('W') or x['world_model_supported']];pr=predictions(model,applicable)
   for x,p in zip(applicable,pr):
    choice=rank(p['score'],p['progress'],cal[name]['0.9']['chosen']['threshold']);decisions.append(decision(x,name,choice,p['score']));predictions_all.append(dict(system=name,**p))
   applicable_ids={x['id'] for x in applicable}
   for x in items:
    if x['id'] not in applicable_ids:decisions.append(dict(decision(x,name,None),outcome='NOT_SUPPORTED'))
   # Frozen-head route substitutions are explicitly diagnostic.
   if arm not in ['D6','C6']:
    for route in ['no_propagation','fixed_substitution']:
     if route=='fixed_substitution' and not arm.startswith('W'):continue
     with torch.no_grad():
      for start in range(0,len(applicable),16):
       xs=applicable[start:start+16];b=make_batch(xs)
       if route=='no_propagation':pred=model(b,propagation=False)
       else:h=model.encoder(b);future=model.encoder(b['forecast']).reshape(len(xs),6,-1);pred=model.heads((h[:,None]+future)*.5,b['candidates'])
       for i,x in enumerate(xs):
        scores=pred['score'][i].tolist();progress=pred['progress'][i].tolist();choice=rank(scores,progress,cal[name]['0.9']['chosen']['threshold']);decisions.append(decision(x,name+'__'+route,choice,scores))
 for arm in ['D6','C6']:
  for seed in [0,1,2]:
   name='%s_current_seed%d'%(arm,seed);model,_=load_model(BASE/'models'/name/'best.pt');pr=predictions(model,items,current_only=True)
   for x,p in zip(items,pr):decisions.append(decision(x,name,rank(p['score'],p['progress'],cal[name]['0.9']['chosen']['threshold']),p['score']))
 for seed in [0,1,2]:
  name='W6-R_head_only_seed%d'%seed;model,_=load_model(BASE/'models'/name/'best.pt');xs=[x for x in items if x['world_model_supported']];pr=predictions(model,xs)
  for x,p in zip(xs,pr):decisions.append(decision(x,name,rank(p['score'],p['progress'],cal[name]['0.9']['chosen']['threshold']),p['score']))
 for condition in sorted(set(read(BASE/'teachers/equivalence.json').values())):
  for seed in [0,1,2]:
   name='student_%s_seed%d'%(condition,seed);model=ImitationPolicy();model.load_state_dict(torch.load(BASE/'students'/('%s_seed%d'%(condition,seed))/'best.pt',map_location='cpu',weights_only=False)['state_dict']);model.eval()
   with torch.no_grad():
    for start in range(0,len(items),16):
     xs=items[start:start+16];logits=model(collate([x['features'] for x in xs]))
     for i,x in enumerate(xs):
      action=int(logits[i].argmax());row=decision(x,name,None if action==6 else action,logits[i].tolist());row['operational_action']='DEFER_TO_FALLBACK' if action==6 else 'SELECT';decisions.append(row)
 from .inference import physical_choice
 for x in items:
  physical=physical_choice(x['context']);choice=physical['policy'] if physical['action']=='SELECT' else None;decisions.append(decision(x,'RULE_PHYSICS',choice,physical['scores']))
  supported=[i for i,s in enumerate(x['statuses']) if s=='SUPPORTED'];choice=max(supported,key=lambda i:(x['progress'][i],-i)) if supported else None;decisions.append(decision(x,'REFERENCE_LIBRARY',choice));decisions.append(decision(x,'BRAKE_WAIT',0))
 write(out/'predictions.json',predictions_all);write(out/'decisions.json',decisions)
 groups=collections.defaultdict(list)
 for r in decisions:groups[(r['system'],r['panel'],r['family'])].append(r)
 table=[dict(system=k[0],panel=k[1],family=k[2],**summarize(v)) for k,v in sorted(groups.items())];write(out/'stratified_metrics.json',table)
 ordinary=[r for r in decisions if r['panel']=='ordinary'];boundary=[r for r in decisions if r['panel']=='boundary_challenge'];intervals=[]
 for rows,name in [(ordinary,'ordinary'),(boundary,'boundary_challenge')]:
  for seed in [0,1,2]:
   for a,b in [('K-C6','K-D6'),('C6','D6'),('W6-R','W6'),('W6-R','W6-R_head_only')]:intervals.append(dict(panel=name,**bootstrap_pair(rows,'%s_seed%d'%(a,seed),'%s_seed%d'%(b,seed))))
 write(out/'paired_intervals.json',intervals);write(out/'completed.json',dict(time=time.time(),test_parents=len(items),prediction_rows=len(predictions_all),decision_rows=len(decisions),scope='Ordinary, constructed-boundary and each transfer axis are separate. Unsupported U learned-imagination rows remain explicit. Frozen-head substitutions reuse original operating thresholds and are out-of-distribution diagnostics.'))
 print('EVALUATION COMPLETE',len(items),'parents',flush=True)
if __name__=='__main__':run()
