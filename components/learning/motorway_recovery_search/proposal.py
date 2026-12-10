"""Three-seed optimizer-to-policy distillation from verified TRAIN parents only.
Shared physical object scaling, 11-object masks, three history snapshots,
separate family heads. No image perception, future roles, or APEX claim.
"""
import json,time,random
import numpy as np
import torch
from torch import nn
from .common import ROOT,BASE,write,digest
from .policies import FAMILIES
from .search import LOW,HIGH,vector,descriptor,history
from .archive import build
from .history_scope import qualify

def features(h):
 packets=h['packets'];features=[];ego=[]
 for index in [0,max(0,len(packets)-25),len(packets)-1]:
  p=packets[index];e=p['ego'];objects=p.get('memory',p['objects']);assert len(objects)<=11,'No silent actor truncation';visible={a['track'] for a in p['objects']};arr=[]
  for a in objects:
   accel=a.get('observed_long_accel_mps2');arr.append([(a['s_m']-e['s_m'])/150.,(a['d_m']-e['d_m'])/5.,(a['speed_mps']-e['speed_mps'])/35.,(accel or 0.)/9.80665,a['extent'][0]/3.,a['extent'][1]/2.,(p['delivery_time_s']-a['capture_time_s'])/4.,float(a['track'] in visible),float(accel is not None),1.])
  arr+= [[0.]*10 for _ in range(11-len(arr))];features.append(arr);applied=p['previous_applied'];ego.append([e['speed_mps']/35.,e['road_acceleration'][0]/9.80665,e['road_acceleration'][1]/9.80665,e['d_m']/3.5,e['road_velocity'][1]/5.,e['yaw_rate_radps']/.5,e['sideslip_rad']/.2,np.sin(np.deg2rad(e['road_rotation_deg'][0]))/.1,p['remaining_horizon_s']/20.,applied['throttle'],applied['brake'],applied['steer'],(p['delivery_time_s']-p['capture_time_s'])/.2,.2/.3])
 return np.array(features,dtype=np.float32),np.array(ego,dtype=np.float32)

class Proposal(nn.Module):
 def __init__(self):
  super().__init__();self.object=nn.Sequential(nn.Linear(9,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU());self.body=nn.Sequential(nn.Linear(3*(64+14),128),nn.SiLU(),nn.Linear(128,96),nn.SiLU());self.mode=nn.Linear(96,6);self.params=nn.Linear(96,54)
 def forward(self,objects,ego):
  mask=objects[...,9:10];z=self.object(objects[...,:9]);mean=(z*mask).sum(2)/mask.sum(2).clamp(min=1);maximum=z.masked_fill(mask==0,-1e4).max(2).values;maximum=torch.where(mask.sum(2)>0,maximum,torch.zeros_like(maximum));state=self.body(torch.cat([mean,maximum,ego],-1).flatten(1));return self.mode(state),torch.sigmoid(self.params(state)).reshape(-1,6,9)

def train():
 assert torch.cuda.is_available(),'CUDA training requested; do not silently switch runtime'
 torch.set_num_threads(2);archive=build('train');by={}
 assert not any(e['status']=='MISSING' for p in archive['parents'] for e in p['evidence']),'Finish every assigned TRAIN reference/search world before fitting'
 assert all((BASE/'search'/(p['lineage']+'_U.json')).exists() for p in archive['parents']),'Finish TRAIN search generation before fitting'
 from .diversity import compute
 diversity=compute('train');representatives={}
 for lineage,record in diversity['lineages'].items():
  representatives[lineage]={min(members,key=lambda x:(FAMILIES.index(x['family']),x['coordinate']))['coordinate'] for members in record['classes']}
 for p in archive['parents']:
  if p['status']=='SUPPORTED' and p['coordinate'] in representatives[p['lineage']]:by.setdefault(p['lineage'],[]).append(p)
 records=[];sources=[]
 for lineage,parents in sorted(by.items()):
  # All teacher fitting inputs come from TRAIN; no test search warm starts.
  reference=next(p for p in parents if p['coordinate'].startswith('reference')) if any(p['coordinate'].startswith('reference') for p in parents) else parents[0]
  run=reference['evidence'][0]['run'];h=history(run)
  if h['query'] is None:continue
  if reference['required_worlds']>1 and h['query']>=4.:continue
  chosen={}
  for p in parents:
   # A complete-world target also has to belong to the history actually fed to
   # this training example, not merely another execution in the same lineage.
   if not qualify([run]+[e['run'] for e in p['evidence']])['qualified']:continue
   family=p['descriptor']['family'];score=(p['minimum_supported_clearance_margin'],p['minimum_progress_m'])
   if family not in chosen or score>chosen[family][0]:chosen[family]=(score,p)
  f,e=features(h);target=np.zeros((6,9),np.float32);mask=np.zeros(6,np.float32)
  for family,(_,p) in chosen.items():
   k=FAMILIES.index(family);target[k]=np.clip((vector(p['descriptor'])-LOW)/(HIGH-LOW),0,1);mask[k]=1.
  assert mask.sum()>0,'Input parent itself must remain a qualified target'
  records.append((f,e,target,mask));sources.append(dict(lineage=lineage,input_run=run,targets={k:p['coordinate'] for k,(_,p) in chosen.items()},target_runs={k:[e['run'] for e in p['evidence']] for k,(_,p) in chosen.items()},target_input_history_qualified=True,required_worlds=reference['required_worlds']))
 if len(records)<16:
  write(BASE/'learning/blocker.json',dict(reason='Fewer than 16 independent train lineages with supported complete-world causal teachers',available=len(records),required=16));return
 objects=torch.tensor(np.stack([r[0] for r in records]),device='cuda');ego=torch.tensor(np.stack([r[1] for r in records]),device='cuda');target=torch.tensor(np.stack([r[2] for r in records]),device='cuda');mask=torch.tensor(np.stack([r[3] for r in records]),device='cuda');distribution=mask/mask.sum(1,keepdim=True)
 write(BASE/'learning/training_sources.json',dict(sources=sources,archive_sha256=digest(BASE/'DEMONSTRATION_ARCHIVE/parents_train.json'),scaling='Shared fixed physical scales; no slot standard deviations',epochs=600,optimizer='AdamW lr .001, weight decay .0001',architecture='11-object shared encoder + masked mean/max; 3 history snapshots; 6 bounded mode heads',aggregation=False))
 for seed in [0,1,2]:
  checkpoint=BASE/'learning'/('proposal_seed%d.pt'%seed)
  if checkpoint.exists():
   assert (BASE/'learning'/('fit_seed%d.json'%seed)).exists(),'Incomplete checkpoint requires explicit diagnosis'
   continue
  torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);model=Proposal().cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);start=time.perf_counter();losses=[]
  ledger=BASE/'learning/fits.jsonl';ledger.parent.mkdir(parents=True,exist_ok=True)
  existing=[json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else [];assert sum(x['status']=='STARTED' for x in existing)<6
  with ledger.open('a') as f:f.write(json.dumps(dict(seed=seed,fit_id='history_repaired_seed%d'%seed,generation='history_repaired',status='STARTED',lineages=len(records),time=time.time()))+'\n')
  for epoch in range(600):
   logits,p=model(objects,ego);mode_loss=-(distribution*torch.log_softmax(logits,1)).sum(1).mean();parameter_loss=(((p-target)**2).mean(2)*mask).sum()/mask.sum();loss=mode_loss+4*parameter_loss;optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
   if epoch%25==0:losses.append(dict(epoch=epoch,total=float(loss.detach()),mode=float(mode_loss.detach()),parameter=float(parameter_loss.detach())))
  torch.cuda.synchronize();torch.save(dict(state_dict=model.cpu().state_dict(),seed=seed,train_lineages=len(records),LOW=LOW.tolist(),HIGH=HIGH.tolist()),checkpoint);elapsed=time.perf_counter()-start;write(BASE/'learning'/('fit_seed%d.json'%seed),dict(seed=seed,seconds=elapsed,losses=losses,checkpoint_sha256=digest(checkpoint),lineages=len(records)))
  with ledger.open('a') as f:f.write(json.dumps(dict(seed=seed,fit_id='history_repaired_seed%d'%seed,generation='history_repaired',status='COMPLETE',lineages=len(records),seconds=elapsed))+'\n')
  print('FIT',seed,len(records),elapsed,flush=True)

def load(seed,device='cuda'):
 m=Proposal().to(device);record=torch.load(BASE/'learning'/('proposal_seed%d.pt'%seed),map_location=device,weights_only=False);m.load_state_dict(record['state_dict']);m.eval();return m
def predict(model,h,device='cuda'):
 f,e=features(h)
 with torch.no_grad():logits,p=model(torch.tensor(f[None],device=device),torch.tensor(e[None],device=device));means=p[0].cpu().numpy()*(HIGH-LOW)+LOW;probs=torch.softmax(logits[0],0).cpu().numpy();k=int(probs.argmax())
 return dict(probabilities=probs.tolist(),means=means.tolist(),descriptor=descriptor(FAMILIES[k],means[k],'learned_proposal'))
if __name__=='__main__':train()
