"""TRAIN-only gradient snapshots and pair strata; diagnostics do not establish causation."""
import itertools
import numpy as np
import torch
from torch.nn import functional as F
from course_comparison.train import Dataset,tensors,variance_loss
from .common import *
from .evaluate import load_models

def main():
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
 data=Dataset();train=[r for r in data.records if r['split']=='train'];loc={r['tag']:i for i,r in enumerate(train)}
 x,mask,actions,valid=data.batch(train);idx,q,desc,y,res=tensors(train)
 profiles=[p for p in data.meta['profiles'] if p['split']=='train'];pairs=[];stats=[]
 for i,p in enumerate(profiles):
  for pp in profiles[i+1:]:
   common=np.array(p['mask'])&np.array(pp['mask'])
   if p['query']!=pp['query'] or not common.any():continue
   dist=float(np.max(abs(np.array(p['margins'])[common]-np.array(pp['margins'])[common])))
   pairs.append([loc[p['anchor']],p['query_index'],loc[pp['anchor']],pp['query_index'],dist])
   stats.append(dict(left=p['id'],right=pp['id'],left_group=p['group'],right_group=pp['group'],query=p['query'],shared_resolved=int(common.sum()),distance=dist,saturated_entries=int(sum(abs(v)>=2 for v in np.r_[np.array(p['margins'])[common],np.array(pp['margins'])[common]]))))
 pa=torch.tensor([p[:4] for p in pairs],device='cuda',dtype=torch.long);py=torch.tensor([p[4] for p in pairs],device='cuda')
 successors=[p for p in profiles if p['query']!='cue' and any(p['mask'])]
 si=torch.tensor([loc[p['anchor']] for p in successors],device='cuda');ss=torch.tensor([train[loc[p['anchor']]]['original_query_index'] for p in successors],device='cuda');se=torch.tensor([p['query_index'] for p in successors],device='cuda')
 sd=torch.tensor([[data.lookup[k]['descriptor'] for k in p['members']] for p in successors],device='cuda');sy=torch.tensor([p['margins'] for p in successors],device='cuda');sm=torch.tensor([p['mask'] for p in successors],device='cuda')
 outputs=[]
 for name,model in load_models().items():
  if not name.startswith('full'):continue
  model.train()  # cuDNN backward requires train mode; this model has no dropout/batchnorm.
  torch.manual_seed(1729);h=model.encode(x,actions)
  loss={};loss['margin']=(F.smooth_l1_loss(model.margin(h[idx,q],desc),y,reduction='none')*res).sum()/res.sum()
  sample=torch.randperm(x.shape[1]-1,device='cuda')[:64];pred,_=model.imagine(h[:,sample],actions[:,sample]);m=mask[:,sample+1]*valid[:,sample,None]
  loss['one_step']=((pred-x[:,sample+1]).square()*m).sum()/m.sum().clamp_min(1)
  starts=torch.randperm(x.shape[1]-11,device='cuda')[:8];latent=h[:,starts];alive=torch.ones_like(valid[:,starts]);roll=h.sum()*0
  for offset in range(10):
   at=starts+offset;pred,latent=model.imagine(latent,actions[:,at]);alive=alive*valid[:,at];w=mask[:,at+1]*alive[...,None]
   roll+=((pred-x[:,at+1]).square()*w).sum()/w.sum().clamp_min(1)/10
  loss['rollout']=roll;imag=h[si,ss]
  for j in range(int((se-ss).max())):
   _,next_h=model.imagine(imag,actions[si,ss+j]);imag=torch.where((ss+j<se)[:,None],next_h,imag)
  mp=model.margin(imag[:,None,:].expand(-1,3,-1),sd)
  loss['successor']=.3*((F.smooth_l1_loss(mp,sy,reduction='none')*sm).sum(1)/sm.sum(1).clamp_min(1)).mean()
  loss['profile_pair']=.1*(torch.linalg.vector_norm(model.projection(h[pa[:,0],pa[:,1]])-model.projection(h[pa[:,2],pa[:,3]]),dim=-1)-py).square().mean()
  loss['variance']=.01*variance_loss(h[idx,q,:64],res)
  named=list(model.named_parameters());grads={}
  for term,value in loss.items():
   g=torch.autograd.grad(value,[p for _,p in named],allow_unused=True,retain_graph=True)
   grads[term]={n:(torch.zeros_like(p) if v is None else v).detach() for (n,p),v in zip(named,g)}
  blocks={b:[n for n,_ in named if n.startswith(prefix)] for b,prefix in [('encoder','encoder'),('recurrent','history'),('dynamics','dynamics'),('decoder','decoder'),('projection','projection'),('readout','recovery')]}
  norms={};cosines={}
  for block,names in blocks.items():
   vs={term:torch.cat([g[n].flatten() for n in names]) for term,g in grads.items()}
   norms[block]={term:float(v.norm()) for term,v in vs.items()};cosines[block]={}
   for term in ['margin','one_step','rollout','successor']:
    a=vs['profile_pair'];b=vs[term];den=float(a.norm()*b.norm());cosines[block][term]=float(torch.dot(a,b)/den) if den>1e-20 else None
  result=read(SOURCE/'models'/name/'results.json')
  outputs.append(dict(model=name,weighted_losses={k:float(v.detach()) for k,v in loss.items()},gradient_norms=norms,pair_gradient_cosines=cosines,historical_loss_curve=result['curve'],historical_initial_pair_encoder_norm=result['pair_encoder_gradient_norm']))
  del h,loss,grads
  print(name,'gradient audit complete',flush=True)
 write(BASE/'LOSS_DIAGNOSTIC.json',dict(checkpoints=outputs,pairs=stats,scope='All pair statistics use TRAIN only. Gradients are weighted-loss snapshots at frozen selected checkpoints on fixed sampled TRAIN transitions, not reconstructed training-time gradients. Historical scalar curves are retained. Correlation/conflict is not causation; no optimizer step or tuning.',contract=dict(original_horizon=28,command_delay=.65,singleton_actor_law=True,same_query_pairs_only=True,all_shared_labels_resolved=True,descriptor_order=['B','R','BR'])))
if __name__=='__main__':main()
