"""Structured, causal architecture candidates for the full Mission 22 study.

Models consume numerical observations/actions only. Reference targets and source
metadata are supplied exclusively to training losses, outside this module.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    arm: str='S'
    width: int=512
    latent: int=64
    ego_dim: int=32
    actor_dim: int=11
    policy_obs_dim: int=120
    policy_dim: int=128
    action_dim: int=4
    components: int=6
    events: int=4
    mixture_modes: int=6


def mlp(n,w,out):
    return nn.Sequential(nn.Linear(n,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,out))


class ActorEncoder(nn.Module):
    """Permutation-invariant ego attention over role-free observed actors."""
    def __init__(self,c):
        super().__init__();self.c=c
        self.actor=mlp(c.actor_dim,c.width,c.width)
        self.ego=mlp(c.ego_dim+2*c.policy_obs_dim,c.width,c.width)
        self.attention=nn.MultiheadAttention(c.width,8,batch_first=True)
        self.norm=nn.LayerNorm(c.width)
        self.ff=nn.Sequential(nn.Linear(c.width,4*c.width),nn.SiLU(),nn.Linear(4*c.width,c.width))

    def forward(self,ego,actors,visible,policy_obs,policy_mask):
        b,t,k,_=actors.shape
        values=torch.where(policy_mask,policy_obs,torch.zeros_like(policy_obs))
        e=self.ego(torch.cat([ego,values,policy_mask.to(values.dtype)],-1)).reshape(b*t,1,-1)
        actors=torch.where(visible[...,None],actors,torch.zeros_like(actors))
        a=self.actor(actors).reshape(b*t,k,-1)
        tokens=torch.cat([e,a],1)
        # Ego token is always present, including a wholly occluded scene.
        missing=torch.cat([torch.zeros((b*t,1),device=ego.device,dtype=torch.bool),~visible.reshape(b*t,k)],1)
        x=self.attention(e,tokens,tokens,key_padding_mask=missing,need_weights=False)[0]
        x=self.norm(e+x);x=self.norm(x+self.ff(x))
        return x.reshape(b,t,-1)


class RecoveryHeads(nn.Module):
    def __init__(self,c,state_dim):
        super().__init__();self.c=c
        self.policy=mlp(c.policy_dim,c.width,c.width)
        self.joint=mlp(state_dim+c.width,c.width,2+c.components+c.events+1)
        self.projection=nn.Sequential(nn.Linear(state_dim,c.width),nn.SiLU(),nn.Linear(c.width,64))

    def forward(self,state,policies):
        # [B,D] and [B,P,Q]; every candidate receives the same state.
        p=self.policy(policies)
        out=self.joint(torch.cat([state[:,None,:].expand(-1,p.shape[1],-1),p],-1))
        n=self.c.components
        return {'margin_mean':out[...,0], 'margin_log_std':out[...,1].clamp(-5,2),
                'components':out[...,2:2+n],'event_logits':out[...,2+n:2+n+self.c.events],
                'progress':out[...,-1], 'projection':self.projection(state)}


class PhysicalDecoder(nn.Module):
    """Shared per-track decoder; permutations of track queries permute outputs."""
    def __init__(self,c,state_dim):
        super().__init__();self.c=c
        self.ego=mlp(state_dim,c.width,11)  # five means/log-stds plus termination
        self.actor=mlp(state_dim+c.actor_dim,c.width,16)  # 7 means/scales, visible/new

    def forward(self,state,track_queries):
        e=self.ego(state)
        state=state[:,None,:].expand(-1,track_queries.shape[1],-1)
        a=self.actor(torch.cat([state,track_queries],-1))
        return {'ego_mean':e[:,:5],'ego_log_std':e[:,5:10].clamp(-5,2),
                'termination_logit':e[:,10], 'actor_mean':a[...,:7],
                'actor_log_std':a[...,7:14].clamp(-5,2),
                'visible_logits':a[...,14],'new_track_logits':a[...,15]}


class RecoveryNetwork(nn.Module):
    def __init__(self,c):
        super().__init__();self.config=c
        if c.arm not in {'G','T','F','S','M','P','N','L','C'}:raise ValueError(c.arm)
        self.encoder=ActorEncoder(c) if c.arm!='C' else None
        w=c.width;z=c.latent
        self.stochastic=c.arm in {'S','P','N'}
        if c.arm=='T':
            layer=nn.TransformerEncoderLayer(w,8,4*w,dropout=0.,activation=F.gelu,batch_first=True,norm_first=True)
            self.temporal=nn.TransformerEncoder(layer,4,enable_nested_tensor=False)
            self.time_embedding=mlp(2,w,w)
        elif self.stochastic:
            self.transition=nn.GRUCell(z+c.action_dim,w)
            self.prior=mlp(w,w,2*z)
            self.posterior=mlp(2*w,w,2*z)
        elif c.arm not in {'L','C'}:
            self.temporal=nn.GRU(w+c.action_dim,w,2,batch_first=True)
        self.state_dim=w+z if self.stochastic else w
        self.heads=RecoveryHeads(c,self.state_dim)
        self.decoder=PhysicalDecoder(c,self.state_dim) if c.arm in {'F','S','P','M'} else None
        # F's action-conditioned latent advance is distinct from its posterior
        # history encoder. It is never given the next recorded observation.
        if c.arm in {'F','M'}:self.advance=nn.GRUCell(c.action_dim,w)
        if c.arm=='M':
            self.mode_offsets=nn.Parameter(torch.randn(c.mixture_modes,self.state_dim)*.01)
            self.mode_logits=nn.Linear(self.state_dim,c.mixture_modes)
        if c.arm=='C':self.constant=nn.Parameter(torch.zeros(w))

    @staticmethod
    def distribution(raw):
        mean,raw_scale=raw.chunk(2,-1)
        return mean, F.softplus(raw_scale)+.1

    def encode_history(self,batch,sample=True):
        c=self.config
        if c.arm=='C':
            state=self.constant[None,:].expand(batch['ego'].shape[0],-1)
            return state,{}
        x=self.encoder(batch['ego'],batch['actors'],batch['actor_visible'],batch['policy_obs'],batch['policy_obs_valid'])
        valid=batch['time_valid'];actions=batch['past_actions'];b,t,_=x.shape
        if c.arm=='T':
            time=batch['relative_time_s']
            x=x+self.time_embedding(torch.stack([time,torch.log1p(time.abs())],-1))
            # Histories are right padded. Every query sees only its actual prefix.
            causal=torch.ones((t,t),device=x.device,dtype=torch.bool).triu(1)
            seq=self.temporal(x,mask=causal,src_key_padding_mask=~valid,is_causal=True)
        elif self.stochastic:
            h=x.new_zeros((b,c.width));z=x.new_zeros((b,c.latent))
            states=[];priors=[];posts=[]
            for i in range(t):
                hn=self.transition(torch.cat([z,actions[:,i]],-1),h)
                pm,ps=self.distribution(self.prior(hn))
                qm,qs=self.distribution(self.posterior(torch.cat([hn,x[:,i]],-1)))
                zn=qm+qs*torch.randn_like(qm) if sample else qm
                keep=valid[:,i,None];h=torch.where(keep,hn,h);z=torch.where(keep,zn,z)
                states.append(torch.cat([h,z],-1));priors.append((pm,ps));posts.append((qm,qs))
            seq=torch.stack(states,1)
            aux={'prior_mean':torch.stack([v[0] for v in priors],1),'prior_std':torch.stack([v[1] for v in priors],1),
                 'posterior_mean':torch.stack([v[0] for v in posts],1),'posterior_std':torch.stack([v[1] for v in posts],1)}
        elif c.arm=='L':seq=x
        else:seq=self.temporal(torch.cat([x,actions],-1))[0]
        lengths=valid.long().sum(1)
        torch._assert_async(torch.all(lengths>0),'Empty history')
        torch._assert_async(torch.all(~(valid[:,1:] & ~valid[:,:-1])),'History padding must be on the right')
        state=seq[torch.arange(b,device=x.device),lengths-1]
        return state,{'states':seq,**(aux if self.stochastic else {})}

    def forward(self,batch,policies,sample=True):
        state,aux=self.encode_history(batch,sample)
        # Prediction-only probe may fit its readout but cannot shape the encoder.
        recovery=self.heads(state.detach() if self.config.arm=='P' else state,policies)
        return {'state':state,'recovery':recovery,'aux':aux}

    def prior_step(self,state,applied_control,sample=True):
        """Causal latent advance: no argument accepts future observations."""
        if self.stochastic:
            h,z=state.split([self.config.width,self.config.latent],-1)
            h=self.transition(torch.cat([z,applied_control],-1),h)
            mean,std=self.distribution(self.prior(h))
            z=mean+std*torch.randn_like(mean) if sample else mean
            return torch.cat([h,z],-1)
        if self.config.arm in {'F','M'}:return self.advance(applied_control,state)
        raise ValueError('This arm has no causal recurrent prior')

    def decode(self,state,track_queries):
        if self.decoder is None:raise ValueError('This arm has no physical decoder')
        if self.config.arm!='M':return self.decoder(state,track_queries)
        return {'mode_logits':self.mode_logits(state),
                'modes':[self.decoder(state+offset,track_queries) for offset in self.mode_offsets]}
