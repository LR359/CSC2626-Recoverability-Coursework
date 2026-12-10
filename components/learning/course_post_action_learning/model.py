"""Matched prefix-conditioned predictors with explicit physical observation skip."""
import torch
from torch import nn
from course_dynamics_repair.model import WorldModel,constant_velocity

class Predictor(WorldModel):
    def __init__(self,arm,mean,scale):
        super().__init__(99,8,64);self.arm=arm
        self.register_buffer('obs_mean',torch.as_tensor(mean));self.register_buffer('obs_scale',torch.as_tensor(scale))
        self.recovery=nn.Sequential(nn.Linear(64+8+3,96),nn.SiLU(),nn.Linear(96,1))
        self.progress_head=nn.Sequential(nn.Linear(64+8+3,96),nn.SiLU(),nn.Linear(96,1))
        if arm in ['direct_conditioned','trained_cv_clock']:
            for module in [self.dynamics,self.decoder]:
                for p in module.parameters():p.requires_grad_(False)
    def embedding(self,x,a):return self.encoder(torch.cat([(x-self.obs_mean)/self.obs_scale,a],-1))
    def encode(self,x,a):
        previous=torch.cat([torch.zeros_like(a[:,:1]),a],1)
        h=self.history(self.embedding(x,previous))[0]
        return torch.cat([h,x],-1)
    def imagine(self,h,a):
        belief,x=h[...,:64],h[...,64:];base=constant_velocity(x,a)
        if self.arm=='trained_cv_clock':prior=belief;obs=base
        else:
            prior=belief+self.dynamics(torch.cat([belief,a],-1))
            dt=a.reshape(*a.shape[:-1],5,6)[...,5].sum(-1)*.02
            proposed=base+self.decoder(prior)*dt[...,None]
            keep=torch.ones_like(proposed);keep[...,6:11]=0
            obs=proposed*keep+base*(1-keep)
            bounded=obs.clone();objects=obs[...,11:].reshape(*obs.shape[:-1],11,8);out=bounded[...,11:].reshape(*obs.shape[:-1],11,8)
            out[...,5]=objects[...,5].clamp_min(0);out[...,6:8]=objects[...,6:8].clamp(0,1);obs=bounded
        updated=self.history(self.embedding(obs,a).reshape(-1,1,64),prior.reshape(-1,64)[None].contiguous())[0].reshape(prior.shape)
        return obs,torch.cat([updated,obs],-1)
    def readout(self,state,batch):
        k=batch['descriptors'].shape[1]
        x=torch.cat([state[:,:64,None].transpose(1,2).expand(-1,k,-1),batch['descriptors'],batch['context'][:,None,:].expand(-1,k,-1)],-1)
        return self.recovery(x).squeeze(-1),self.progress_head(x).squeeze(-1)
