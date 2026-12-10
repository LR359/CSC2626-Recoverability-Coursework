"""Matched relational critics and bounded action-conditioned object dynamics."""
import torch
from torch import nn
OBJ=12;EGO=14;LANE=10;CONTEXT=44;CANDIDATE=12

def pooled(values,mask):
 m=mask.unsqueeze(-1);mean=(values*m).sum(-2)/m.sum(-2).clamp_min(1);maximum=values.masked_fill(~m.bool(),-1e9).amax(-2);maximum=torch.where(mask.any(-1,keepdim=True),maximum,torch.zeros_like(maximum));return torch.cat([mean,maximum],-1)
class RelationalEncoder(nn.Module):
 def __init__(self):
  super().__init__();self.objects=nn.Sequential(nn.Linear(OBJ,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU());self.lanes=nn.Sequential(nn.Linear(LANE,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU());self.history=nn.GRU(EGO+128,128,batch_first=True);self.fusion=nn.Sequential(nn.Linear(128+64+CONTEXT,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
 def forward(self,b):
  objects=pooled(self.objects(b['objects']),b['object_mask']);sequence=torch.cat([b['ego'],objects],-1);packed=nn.utils.rnn.pack_padded_sequence(sequence,b['lengths'].cpu(),batch_first=True,enforce_sorted=False);_,h=self.history(packed);lanes=pooled(self.lanes(b['lanes']),b['lane_mask']);return self.fusion(torch.cat([h[-1],lanes,b['context']],-1))
class ObjectDynamics(nn.Module):
 """One shared residual transition; W6 and W6-R differ only in training loss."""
 def __init__(self):
  super().__init__()
  from .common import BASE,read
  self.register_buffer('physics_coefficients',torch.tensor(read(BASE/'runtime/fixed_predictor_calibration.json')['coefficients'],dtype=torch.float32))
  self.ego=nn.Sequential(nn.Linear(EGO+128+3,96),nn.SiLU(),nn.Linear(96,4));self.objects=nn.Sequential(nn.Linear(OBJ+128+3,96),nn.SiLU(),nn.Linear(96,4))
 def forward(self,ego,objects,mask,context,control,dt=.2):
  # Feature channels 0:4 = normalized planar position and velocity, in both state types.
  er=torch.tanh(self.ego(torch.cat([ego,context,control],-1)));ctx=context.unsqueeze(-2).expand(*objects.shape[:-1],128);act=control.unsqueeze(-2).expand(*objects.shape[:-1],3);ar=torch.tanh(self.objects(torch.cat([objects,ctx,act],-1)))
  next_ego=ego.clone();next_objects=objects.clone()
  speed=torch.linalg.vector_norm(ego[...,2:4],dim=-1)*10;features=torch.stack([control[...,0],control[...,1],speed,torch.ones_like(speed)],-1);acc=(features*self.physics_coefficients).sum(-1).clamp(-5,3);velocity=(speed+acc*dt).clamp_min(0);yaw=torch.atan2(ego[...,5],ego[...,4])+velocity/2.875*torch.tan(control[...,2]*1.2217304764)*dt
  baseline_v=torch.stack([velocity*torch.cos(yaw),velocity*torch.sin(yaw)],-1)/10
  next_ego[...,:2]=ego[...,:2]+baseline_v*dt*.2+er[...,:2]*.02;next_ego[...,2:4]=baseline_v+er[...,2:4]*.1
  next_ego[...,4]=torch.cos(yaw);next_ego[...,5]=torch.sin(yaw);next_ego[...,6]=torch.linalg.vector_norm(baseline_v+er[...,2:4]*.1,dim=-1)
  movable=objects[...,11:12]*mask.unsqueeze(-1);next_objects[...,:2]=objects[...,:2]+(objects[...,2:4]*dt*.2+ar[...,:2]*.02)*movable;next_objects[...,2:4]=objects[...,2:4]+ar[...,2:4]*.1*movable
  return next_ego,next_objects
class RecoveryCritic(nn.Module):
 def __init__(self,arm='D6'):
  super().__init__();assert arm in ['D6','C6','K-D6','K-C6','W6','W6-R'];self.arm=arm;self.encoder=RelationalEncoder();self.candidate=nn.Sequential(nn.Linear(CANDIDATE,32),nn.SiLU());self.readout=nn.Sequential(nn.Linear(160,96),nn.SiLU(),nn.Linear(96,17));self.dynamics=ObjectDynamics() if arm.startswith('W') else None
 def heads(self,latent,candidates):
  c=self.candidate(candidates);h=latent.unsqueeze(1).expand(-1,c.shape[1],-1) if latent.ndim==2 else latent;v=self.readout(torch.cat([h,c],-1));phases=v[...,:15].reshape(*v.shape[:-1],3,5);terminal=v[...,15];progress=v[...,16];composite=phases[...,:2,:].amin(-2) if self.arm in ['C6','K-C6','W6','W6-R'] else phases[...,2,:];score=torch.cat([composite,terminal.unsqueeze(-1)],-1).sigmoid().amin(-1);return dict(phases=phases,terminal=terminal,progress=progress,composite=composite,score=score)
 def latent_route(self,b,propagation=True,detach_dynamics=True):
  h=self.encoder(b)
  if self.arm in ['D6','C6'] or not propagation:return h
  count=b['candidates'].shape[1]
  if self.arm.startswith('K'):
   future=self.encoder(b['forecast']).reshape(h.shape[0],count,-1);return (h.unsqueeze(1)+future)*.5
  future=self.imagined(b,h,detach_dynamics=detach_dynamics);future_h=self.encoder(future).reshape(h.shape[0],count,-1);return (h.unsqueeze(1)+future_h)*.5
 def imagined(self,b,h=None,detach_dynamics=False):
  h=self.encoder(b) if h is None else h;batch,count=b['candidates'].shape[:2];idx=torch.arange(batch,device=h.device);last=b['lengths'].to(h.device)-1
  e=b['ego'][idx,last].repeat_interleave(count,0);o=b['objects'][idx,last].repeat_interleave(count,0);mask=b['object_mask'][idx,last].repeat_interleave(count,0);ctx=h.repeat_interleave(count,0);controls=b['forecast_controls'].reshape(batch*count,-1,3)
  lengths=b.get('forecast_lengths',torch.full((batch,),controls.shape[1],device=h.device)).repeat_interleave(count,0)
  for k in range(controls.shape[1]):
   ne,no=self.dynamics(e,o,mask,ctx,controls[:,k]);active=(k<lengths);e=torch.where(active[:,None],ne,e);o=torch.where(active[:,None,None],no,o)
  if detach_dynamics:e=e.detach();o=o.detach()
  # Preserve original query axes; translate ego to the new origin for input consistency.
  shift=e[:,:2].clone();e=e.clone();o=o.clone();e[:,:2]=0;o[:,:,:2]=o[:,:,:2]-shift[:,None,:]
  lanes=b['lanes'].repeat_interleave(count,0).clone();lanes[:,:,:2]-=shift[:,None,:];context=b['context'].repeat_interleave(count,0).clone();context[:,1]=(context[:,1]-lengths*.2/45).clamp_min(0);e[:,8]=context[:,1];e[:,9:12]=controls[torch.arange(len(controls),device=h.device),(lengths-1).clamp_min(0)]
  return dict(ego=e[:,None],objects=o[:,None],object_mask=mask[:,None],lengths=torch.ones(batch*count,dtype=torch.long,device=h.device),lanes=lanes,lane_mask=b['lane_mask'].repeat_interleave(count,0),context=context,candidates=b['candidates'].repeat_interleave(count,0))
 def forward(self,b,propagation=True):return self.heads(self.latent_route(b,propagation),b['candidates'])
 def successor_heads(self,b,detach_dynamics=False):
  future=self.imagined(b,detach_dynamics=detach_dynamics);h=self.encoder(future);return self.heads(h,future['candidates'])

class ImitationPolicy(nn.Module):
 def __init__(self):
  super().__init__();self.encoder=RelationalEncoder();self.candidate=nn.Sequential(nn.Linear(CANDIDATE,32),nn.SiLU());self.rank=nn.Sequential(nn.Linear(160,96),nn.SiLU(),nn.Linear(96,1));self.defer=nn.Linear(128,1)
 def forward(self,b):
  h=self.encoder(b);c=self.candidate(b['candidates']);scores=self.rank(torch.cat([h.unsqueeze(1).expand(-1,c.shape[1],-1),c],-1)).squeeze(-1);return torch.cat([scores,self.defer(h)],-1)
