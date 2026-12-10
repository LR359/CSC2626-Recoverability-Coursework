"""Persistent inference process. Input is only the permitted deployment contract."""
import sys,json,copy,math
import numpy as np
import torch
from .common import BASE,read
from .features import encode,collate
from .forecast import predict
from .learning import load_model,rank
from .models import ImitationPolicy
from .geometry import Route,supported_margin
from recovery_benchmark.geometry import signed_clearance
from shapely.ops import unary_union

def physical_choice(context):
 p=context['public'];road=unary_union([Route(p['ego_route']).corridor(p['road_width']),Route(p['cross_route']).corridor(p['other_width'])]);values=[];progress=[]
 def body(a):
  x,y=a['position'][:2];co=math.cos(a['yaw']);si=math.sin(a['yaw']);l,w=a['extent'];return [[x+u*co-v*si,y+u*si+v*co] for u,v in [(-l,-w),(-l,w),(l,w),(l,-w)]]
 for i in range(6):
  _,tr=predict(context,i);margin=100.
  for t in tr:
   o=t['observation'];eb=body(o['ego']);m=min([signed_clearance(eb,body(a),p['reserve_m']) for a in o['objects']] or [100]);margin=min(margin,m,supported_margin(eb,road)-p['road_reserve_m'])
  values.append(margin);progress.append(tr[-1]['observation']['ego']['route_s'])
 feasible=[i for i,m in enumerate(values) if m>=0];choice=max(feasible,key=lambda i:(progress[i],values[i],-i)) if feasible else 0
 return dict(policy=choice,action='SELECT' if feasible else 'DEFER_TO_FALLBACK',scores=values,scope='Observed-track four-second public reactive forecast; no reference access or hidden-mode pruning.')

class Engine:
 def __init__(self,spec):
  torch.set_num_threads(2);self.spec=spec;self.model=None
  if spec['kind']=='critic':self.model,self.checkpoint=load_model(spec['checkpoint'])
  elif spec['kind']=='m07student':
   from research_selection.models import Student
   self.model=Student();self.model.load_state_dict(torch.load(spec['checkpoint'],map_location='cpu',weights_only=False)['state_dict']);self.model.eval()
  elif spec['kind']=='student':
   self.model=ImitationPolicy();self.model.load_state_dict(torch.load(spec['checkpoint'],map_location='cpu',weights_only=False)['state_dict']);self.model.eval()
 def __call__(self,context):
  if self.spec['kind']=='fixed':return dict(policy=self.spec.get('policy',0),action='SELECT')
  if self.spec['kind']=='physical':return physical_choice(context)
  f=encode(context)
  with torch.no_grad():
   if self.spec['kind'] in ['student','m07student']:
    logits=self.model(collate([f]))[0];action=int(logits.argmax());confidence=float(logits.softmax(-1).max());deferred=action==6 or confidence<self.spec.get('gate_threshold',0.);return dict(policy=0 if deferred else action,action='DEFER_TO_FALLBACK' if deferred else 'SELECT',raw_action=action,confidence=confidence,logits=logits.tolist())
   b=collate([f])
   if self.model.arm not in ['D6','C6']:
    future=[];commands=[]
    for i in range(6):
     ff,tr=predict(context,i);v=encode(ff)
     for key in ['ego','objects','object_mask']:v[key]=v[key][-1:]
     v['lengths']=1;future.append(v);commands.append([[t['control'][k] for k in ['throttle','brake','steer']] for t in tr])
    b['forecast']=collate(future);b['forecast_controls']=torch.tensor([commands],dtype=torch.float32)
   pred=self.model(b);scores=pred['score'][0].tolist();progress=pred['progress'][0].tolist();choice=rank(scores,progress,self.spec.get('threshold',0.));return dict(policy=0 if choice is None else choice,action='DEFER_TO_FALLBACK' if choice is None else 'SELECT',scores=scores,predicted_progress=progress)

def main():
 spec=json.loads(sys.argv[1]);engine=Engine(spec)
 for line in sys.stdin:
  try:answer=engine(json.loads(line));print(json.dumps(dict(ok=True,result=answer),allow_nan=False),flush=True)
  except Exception as exc:print(json.dumps(dict(ok=False,error=repr(exc))),flush=True)
if __name__=='__main__':main()
