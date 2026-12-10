"""Geometry/queue-aware public-history encoder for controlled learning.

This module contains no future-record reader and no reference-label access.
It supplies an encoder and direct readout; stochastic dynamics and causal rollout
qualification remain separate required components before the factorial release.
"""
import numpy as np
import torch
from torch import nn


def normalized(array,definition,mask=None):
    v=(array-np.asarray(definition['mean']))/np.asarray(definition['scale'])
    if mask is not None:v=np.where(mask,v,0.)
    assert np.isfinite(v).all()
    return v.astype(np.float32)


def batch(arrays,normalizer,device='cpu'):
    b=len(arrays);t=max(len(a['time_s']) for a in arrays)
    k=max(1,max(int(np.diff(a['actor_ptr']).max(initial=0)) for a in arrays))
    v=max(1,max(int(np.diff(a['vertex_ptr']).max(initial=0)) for a in arrays))
    ev=max(1,max(int(np.diff(a['ego_vertex_ptr']).max(initial=0)) for a in arrays))
    q=max(1,max(int(np.diff(a['queue_ptr']).max(initial=0)) for a in arrays))
    c=max(len(a['steering_curve']) for a in arrays)
    def zeros(shape,bool_=False):return np.zeros(shape,bool if bool_ else np.float32)
    out=dict(dense=zeros((b,t,arrays[0]['dense'].shape[-1])),dense_known=zeros((b,t,arrays[0]['dense'].shape[-1]),True),
        actors=zeros((b,t,k,arrays[0]['actors'].shape[-1])),actor_known=zeros((b,t,k,arrays[0]['actors'].shape[-1]),True),actor_present=zeros((b,t,k),True),
        vertices=zeros((b,t,k,v,2)),vertex_valid=zeros((b,t,k,v),True),
        ego_vertices=zeros((b,t,ev,2)),ego_vertex_valid=zeros((b,t,ev),True),
        queue=zeros((b,t,q,arrays[0]['queue'].shape[-1])),queue_known=zeros((b,t,q,arrays[0]['queue'].shape[-1]),True),queue_present=zeros((b,t,q),True),
        route_preview=zeros((b,t,8,5)),steering_curve=zeros((b,c,2)),steering_valid=zeros((b,c),True),time_valid=zeros((b,t),True))
    norms=normalizer['blocks']
    for i,a in enumerate(arrays):
        n=len(a['time_s']);out['time_valid'][i,:n]=True
        for key,mask in [('dense','dense_known'),('actors','actor_known'),('queue','queue_known')]:
            if key=='dense':out[key][i,:n]=normalized(a[key],norms[key],a[mask]);out[mask][i,:n]=a[mask]
        out['route_preview'][i,:n]=normalized(a['route_preview'],norms['route_preview'])
        nc=len(a['steering_curve']);out['steering_curve'][i,:nc]=normalized(a['steering_curve'],norms['steering_curve']);out['steering_valid'][i,:nc]=True
        for j in range(n):
            lo,hi=a['actor_ptr'][j:j+2];count=hi-lo;out['actor_present'][i,j,:count]=True
            out['actors'][i,j,:count]=normalized(a['actors'][lo:hi],norms['actors'],a['actor_known'][lo:hi]);out['actor_known'][i,j,:count]=a['actor_known'][lo:hi]
            for slot,index in enumerate(range(lo,hi)):
                start,end=a['vertex_ptr'][index:index+2];out['vertices'][i,j,slot,:end-start]=normalized(a['vertices'][start:end],norms['vertices']);out['vertex_valid'][i,j,slot,:end-start]=True
            lo,hi=a['ego_vertex_ptr'][j:j+2];out['ego_vertices'][i,j,:hi-lo]=normalized(a['ego_vertices'][lo:hi],norms['ego_vertices']);out['ego_vertex_valid'][i,j,:hi-lo]=True
            lo,hi=a['queue_ptr'][j:j+2];out['queue'][i,j,:hi-lo]=normalized(a['queue'][lo:hi],norms['queue'],a['queue_known'][lo:hi]);out['queue_known'][i,j,:hi-lo]=a['queue_known'][lo:hi];out['queue_present'][i,j,:hi-lo]=True
    return {k:torch.as_tensor(v,device=device) for k,v in out.items()}


def mlp(a,b,c):return nn.Sequential(nn.Linear(a,b),nn.SiLU(),nn.Linear(b,c))


def masked_pool(tokens,valid):
    return torch.where(valid[...,None],tokens,torch.zeros_like(tokens)).sum(-2)/valid.sum(-1,keepdim=True).clamp_min(1)


class CourseHistoryEncoder(nn.Module):
    def __init__(self,dense_dim=61,actor_dim=17,queue_dim=5,width=128):
        super().__init__();assert width%8==0
        self.width=width;self.vertex=mlp(2,32,32);self.curve=mlp(2,32,32)
        self.ego=mlp(2*dense_dim+40+32+32,width,width)
        self.actor=mlp(2*actor_dim+32,width,width);self.queue=mlp(2*queue_dim,width,width)
        self.attention=nn.MultiheadAttention(width,8,batch_first=True,dropout=0.)
        self.norm=nn.LayerNorm(width);self.ff=mlp(width,4*width,width)
        self.history=nn.GRU(width,width,2,batch_first=True)
        self.projection=mlp(width,width,64)

    def frame_tokens(self,x):
        b,t,k,_=x['actors'].shape;q=x['queue'].shape[2]
        own=masked_pool(self.vertex(torch.where(x['ego_vertex_valid'][...,None],x['ego_vertices'],torch.zeros_like(x['ego_vertices']))),x['ego_vertex_valid'])
        body=masked_pool(self.vertex(torch.where(x['vertex_valid'][...,None],x['vertices'],torch.zeros_like(x['vertices']))),x['vertex_valid'])
        curve=masked_pool(self.curve(torch.where(x['steering_valid'][...,None],x['steering_curve'],torch.zeros_like(x['steering_curve']))),x['steering_valid'])[:,None].expand(-1,t,-1)
        d=torch.where(x['dense_known'],x['dense'],torch.zeros_like(x['dense']))
        e=self.ego(torch.cat([d,x['dense_known'].float(),x['route_preview'].flatten(-2),own,curve],-1)).reshape(b*t,1,-1)
        av=torch.where(x['actor_known'],x['actors'],torch.zeros_like(x['actors']))
        a=self.actor(torch.cat([av,x['actor_known'].float(),body],-1)).reshape(b*t,k,-1)
        qv=torch.where(x['queue_known'],x['queue'],torch.zeros_like(x['queue']))
        qt=self.queue(torch.cat([qv,x['queue_known'].float()],-1)).reshape(b*t,q,-1)
        tokens=torch.cat([e,a,qt],1)
        mask=torch.cat([torch.zeros((b*t,1),dtype=torch.bool,device=e.device),~x['actor_present'].reshape(b*t,k),~x['queue_present'].reshape(b*t,q)],1)
        y=self.norm(e+self.attention(e,tokens,tokens,key_padding_mask=mask,need_weights=False)[0]);y=self.norm(y+self.ff(y))
        return y.reshape(b,t,-1)

    def forward(self,x):
        sequence=self.history(self.frame_tokens(x))[0]
        lengths=x['time_valid'].sum(-1);assert bool((lengths>0).all())
        assert not bool((x['time_valid'][:,1:]&~x['time_valid'][:,:-1]).any())
        state=sequence[torch.arange(len(lengths),device=sequence.device),lengths-1]
        return dict(state=state,projection=self.projection(state),sequence=sequence)


MOTORWAY=('B','F','R','BR','L','RA')
PEDESTRIAN=('nominal','immediate','conditioned','caution','observe')
MW_PARAMS=('brake_g','duration','extra_delay','ttc','headway','standstill','stage','countersteer','secondary_response')
PED_PARAMS=('brake_mps2','delay_s','speed_fraction','observe_s')
POLICY_DIM=2*(len(MOTORWAY)+len(PEDESTRIAN)+len(MW_PARAMS)+len(PED_PARAMS)+1)


def policy_vector(program,successor=False):
    d=program['definition'];n=POLICY_DIM//2;values=np.zeros(n,np.float32);known=np.zeros(n,np.float32)
    known[:len(MOTORWAY)+len(PEDESTRIAN)]=1.
    offset=len(MOTORWAY)+len(PEDESTRIAN)
    if 'family' in d:
        assert set(d)=={'family','parameters'} and set(d['parameters'])<=set(MW_PARAMS)
        values[MOTORWAY.index(d['family'])]=1.
        for j,name in enumerate(MW_PARAMS):
            if name in d['parameters']:values[offset+j]=d['parameters'][name];known[offset+j]=1.
    else:
        assert set(d)=={'mode',*PED_PARAMS}
        values[len(MOTORWAY)+PEDESTRIAN.index(d['mode'])]=1.
        for j,name in enumerate(PED_PARAMS):values[offset+len(MW_PARAMS)+j]=d[name];known[offset+len(MW_PARAMS)+j]=1.
    values[-1]=float(successor);known[-1]=1.
    return np.r_[values,known]


class CourseRecoveryReadout(nn.Module):
    def __init__(self,width=128):
        super().__init__();self.policy=mlp(POLICY_DIM,width,width);self.head=mlp(2*width,width,3)

    def forward(self,state,policies):
        p=self.policy(policies);x=self.head(torch.cat([state[:,None].expand(-1,p.shape[1],-1),p],-1))
        return dict(margin_mean=x[...,0],margin_log_std=x[...,1].clamp(-5.,2.),support_logits=x[...,2])
