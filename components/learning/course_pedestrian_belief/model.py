"""Matched deterministic/stochastic recurrent priors and causal public feedback.

The learned predictor advances 100 ms observation steps. The physical controller
remains the unchanged 50 Hz NativeTracker; imagined acceleration requests are a
public-feature approximation, and no future recorded controls are inputs.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

OBS=101
HIDDEN=64
LATENT=16
CONTEXT=3
ARMS=('direct','finite_mode','deterministic','stochastic','full','scalar')

def normal_parameters(v):
    mu,logstd=v.chunk(2,-1)
    return mu,logstd.clamp(-4.,1.)

def sample(parameters,noise=None):
    mu,logstd=parameters
    return mu+logstd.exp()*(torch.randn_like(mu) if noise is None else noise)

def kl_divergence(q,p):
    qm,qs=q;pm,ps=p
    return (ps-qs+(torch.exp(2*qs)+(qm-pm).square())/(2*torch.exp(2*ps))-.5).sum(-1)

def feedback(x,context,elapsed,cruise):
    """Public geometry guard; no actual future observation or control argument."""
    speed=x[...,0]*35.
    ax=(1.5*(cruise-speed)).clamp(-7.,2.)
    ax=torch.where(x[...,100]>.5,(-1.5*speed).clamp(min=-7.),ax)
    for slot in range(11):
        s=11+slot*8
        forward=x[...,s]*150.;lateral=x[...,s+1]*7.
        objspeed=x[...,s+2]*35.
        # Observed footprint following; dimensions are fixed declared model approximations.
        follow=.6*(forward-3.-3.-1.4*speed)+1.3*(objspeed-speed)
        active=(x[...,s+7]>.5)&(x[...,s+6]>.5)&(forward>0)&(lateral.abs()<1.5)
        ax=torch.where(active,torch.minimum(ax,follow.clamp(min=-7.)),ax)
    pulse=(context[...,1]>.5)&(elapsed>=-1e-7)&(elapsed<.4-1e-7)
    return torch.where(pulse,torch.minimum(ax,torch.full_like(ax,-3.)),ax)

def action_features(ax):
    """Declared virtual actuator representation, not a replay of physical controls."""
    throttle=(.4+.06*ax).clamp(0.,1.)
    brake=(-ax/9.81).clamp(0.,1.)
    throttle=torch.where(brake>.01,torch.zeros_like(throttle),throttle)
    z=torch.zeros_like(ax);one=torch.ones_like(ax)
    return torch.stack([throttle,brake,z,ax/10.,z,one],-1).repeat(*([1]*ax.ndim),5)

def cv_step(x,ax,dt):
    y=x.clone();v=x[...,0]*35.
    nv=(v+ax*dt).clamp(min=0.)
    y[...,0]=nv/35.;y[...,3]=ax/10.;y[...,6]=x[...,6]-dt/28.
    y[...,99]=x[...,99]+(v+nv)*.5*dt/200.
    a=action_features(ax);y[...,8:11]=a[...,:3]
    for slot in range(11):
        s=11+slot*8
        y[...,s]=x[...,s]+(x[...,s+2]*35.-v)*dt/150.
        y[...,s+1]=x[...,s+1]+x[...,s+3]*10.*dt/7.
        y[...,s+5]=x[...,s+5]+dt/4.
    return y

class Predictor(nn.Module):
    def __init__(self,arm,mean,scale):
        super().__init__();self.arm=arm
        self.stochastic=arm in ('stochastic','full','no_terminal')
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('scale',torch.as_tensor(scale,dtype=torch.float32))
        self.input=nn.Linear(OBS+30+CONTEXT,HIDDEN)
        self.encoder=nn.GRU(HIDDEN,HIDDEN,batch_first=True)
        self.transition=nn.GRUCell(LATENT+6+CONTEXT,HIDDEN)
        self.prior=nn.Sequential(nn.Linear(HIDDEN,64),nn.SiLU(),nn.Linear(64,2*LATENT))
        self.posterior=nn.Sequential(nn.Linear(HIDDEN+OBS,96),nn.SiLU(),nn.Linear(96,2*LATENT))
        self.decoder=nn.Sequential(nn.Linear(HIDDEN+LATENT,128),nn.SiLU(),nn.Linear(128,OBS))
        self.obs_logstd=nn.Parameter(torch.full((OBS,),-1.))
        self.readout=nn.Sequential(nn.Linear(HIDDEN+LATENT+CONTEXT,96),nn.SiLU(),nn.Linear(96,24))
        self.scalar=nn.Sequential(nn.Linear(HIDDEN+CONTEXT,64),nn.SiLU(),nn.Linear(64,1))
        self.projection=nn.Linear(HIDDEN+LATENT,16)
        self.register_buffer('release_mean',torch.tensor(4.4))

    def encode(self,x,actions,context):
        # At observation t only controls from completed interval t-1 are supplied.
        previous=torch.cat([torch.zeros_like(actions[:,:1]),actions],1)[:,:x.shape[1]]
        c=context[:,None].expand(-1,x.shape[1],-1)
        inp=torch.cat([(x-self.mean)/self.scale,previous,c],-1)
        return self.encoder(torch.tanh(self.input(inp)))[0]

    def latent(self,h,x=None,noise=None):
        p=normal_parameters(self.prior(h))
        q=normal_parameters(self.posterior(torch.cat([h,(x-self.mean)/self.scale],-1))) if x is not None else p
        z=sample(q,noise) if self.stochastic else torch.zeros_like(p[0])
        return z,p,q

    def head(self,h,z,context):
        v=self.readout(torch.cat([h,z,context],-1)).reshape(*h.shape[:-1],3,8)
        return dict(margin=v[...,0],logstd=v[...,1].clamp(-4.,1.),support_logit=v[...,2],progress=v[...,3]*200.,
                    physical_margin=v[...,4],physical_logstd=v[...,5].clamp(-4.,1.),
                    physical_support_logit=v[...,6],physical_progress=v[...,7]*200.)

    def advance(self,h,z,x,context,elapsed,cruise,dt=.1,observation=None,noise=None):
        ax=feedback(x.detach(),context,elapsed,cruise).detach()
        af=action_features(ax)
        nh=self.transition(torch.cat([z,af[...,:6],context],-1),h)
        nz,p,q=self.latent(nh,observation,noise)
        baseline=cv_step(x,ax,dt)
        correction=self.decoder(torch.cat([nh,nz],-1))*.1
        pred=baseline+correction*self.scale
        # Known clocks/context are not hallucinated; visibility and presence are bounded.
        unconstrained=pred
        pred=unconstrained.clone();pred[...,6]=baseline[...,6];pred[...,7]=x[...,7]
        pred[...,0]=unconstrained[...,0].clamp(min=0.)
        pred[...,100]=x[...,100]
        for slot in range(11):
            s=11+slot*8
            pred[...,s+5]=unconstrained[...,s+5].clamp(min=0.)
            pred[...,s+6:s+8]=torch.sigmoid(correction[...,s+6:s+8]*10.+(x[...,s+6:s+8]-.5)*4.)
        return nh,nz,pred,p,q,ax

    def forecast(self,x,actions,context,cue_index,steps,samples=1,noise_seed=0):
        # The API receives a cue-truncated tensor. No later history can enter the encoder.
        torch.manual_seed(noise_seed)
        hs=self.encode(x,actions,context);ids=torch.arange(len(x),device=x.device)
        h=hs[ids,cue_index];current=x[ids,cue_index]
        if self.arm=='scalar':return dict(scalar_logit=self.scalar(torch.cat([h,context],-1)).squeeze(-1))
        if self.arm=='finite_mode':samples=2
        h=h.repeat_interleave(samples,0);current=current.repeat_interleave(samples,0)
        c=context.repeat_interleave(samples,0);nsteps=steps.repeat_interleave(samples,0)
        z,_,_=self.latent(h,current);cruise=current[:,0]*35.
        if self.arm=='finite_mode':
            mode=torch.arange(len(h),device=h.device)%2 # 0 waiting, 1 crossing; neither is realized-mode input
            for k in range(int(nsteps.max().item())):
                ax=feedback(current.detach(),c,torch.full_like(cruise,k*.1),cruise).detach()
                nx=cv_step(current,ax,.1)
                now=(1-nx[:,6])*28.;capture=now-c[:,0]*3.
                # Known fixed map crossing and declared two motion laws. The release
                # clock is a TRAIN-estimated mean, never a query's hidden release.
                pd=(8.10204-(capture-self.release_mean).clamp(min=0)*1.6*mode).clamp(min=-.04793)
                ps=torch.full_like(pd,159.)
                es=nx[:,99]*200.-nx[:,0]*35.*c[:,0]*3.
                vs=current[:,11]*150.+current[:,99]*200.
                vd=current[:,12]*7.+current[:,1]*7.
                ray_d=nx[:,1]*7.+(pd-nx[:,1]*7.)*(vs-es)/(ps-es).clamp(min=.1)
                blocked=(vs>es)&(vs<ps)&((ray_d-vd).abs()<1.3)
                visible=(~blocked)&((ps-es).abs()<120.)&(capture>=0)
                pv=torch.where((mode==1)&(capture>self.release_mean)&(pd>-.0479),torch.full_like(pd,1.6),torch.zeros_like(pd))
                s=19
                nx[:,s+6]=visible.float();nx[:,s+7]=torch.maximum(current[:,s+7],visible.float())
                for offset,value in [(0,(ps-nx[:,99]*200.)/150.),(1,(pd-nx[:,1]*7.)/7.),
                                     (2,pv/35.),(3,-pv/10.),(4,torch.zeros_like(pd)),(5,c[:,0]*3./4.)]:
                    nx[:,s+offset]=torch.where(visible,value,nx[:,s+offset])
                inp=torch.cat([(nx-self.mean)/self.scale,action_features(ax),c],-1)
                nh=self.encoder(torch.tanh(self.input(inp))[:,None],h[None])[0][:,0]
                live=(k<nsteps)[:,None];h=torch.where(live,nh,h);current=torch.where(live,nx,current)
        if self.arm not in ('direct','finite_mode'):
            for k in range(int(nsteps.max().item())):
                nh,nz,nx,_,_,_=self.advance(h,z,current,c,torch.full_like(cruise,k*.1),cruise)
                live=(k<nsteps)[:,None]
                h=torch.where(live,nh,h);z=torch.where(live,nz,z);current=torch.where(live,nx,current)
        out=self.head(h,z,c)
        out={k:v.reshape(len(x),samples,3) for k,v in out.items()}
        out['successor_observation']=current.reshape(len(x),samples,OBS)
        out['latent_sample']=z.reshape(len(x),samples,LATENT)
        return out

def gaussian_nll(value,mu,logstd):
    return .5*((value-mu)/logstd.exp()).square()+logstd+.5*math.log(2*math.pi)
