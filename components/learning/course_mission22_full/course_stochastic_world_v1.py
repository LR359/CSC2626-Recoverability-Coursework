"""Structured RSSM and full public-geometry decoder for the course factorial.

The prior forecast accepts actual controls and dt, never future observations or
track assignments. Posterior assimilation is a separately named training path.
This is a physical prediction component; generated native-controller feedback
must still be qualified before claiming closed-loop causal imagination.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .course_tensor_encoder_v1 import CourseHistoryEncoder, CourseRecoveryReadout, mlp
from .course_history_tensor_v1 import DENSE_NAMES, ACTOR_NAMES
from .course_physical_targets_v1 import EGO_NAMES, TRACK_QUERY_DIM, VERTEX_CAPACITY, NEW_TRACK_CAPACITY


def gaussian(raw):
    mean, scale = raw.chunk(2, -1)
    return mean, (F.softplus(scale) + .1).clamp_max(3.)


def diagonal_kl(qm, qs, pm, ps):
    return (torch.log(ps / qs) + (qs.square() + (qm - pm).square()) / (2 * ps.square()) - .5).sum(-1)


class CourseObservationDecoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = mlp(TRACK_QUERY_DIM, width, width)
        self.new_tracks = nn.Parameter(torch.randn(NEW_TRACK_CAPACITY, width) * .02)
        self.ego = mlp(width, 2*width, 3*len(EGO_NAMES) + 2 + 5*VERTEX_CAPACITY)
        self.actor = mlp(2*width, 2*width, 3*len(ACTOR_NAMES) + 3 + 5*VERTEX_CAPACITY)

    @staticmethod
    def unpack(raw, dimension, actor):
        # Gaussian geometry, explicit feature availability, binary observation,
        # geometry availability and polygon vertex presence have distinct heads.
        result=dict(mean=raw[...,:dimension], log_std=raw[...,dimension:2*dimension].clamp(-5,2),
                    known_logits=raw[...,2*dimension:3*dimension])
        offset=3*dimension
        if actor: result['present_logits']=raw[...,offset];offset+=1
        result['binary_logits']=raw[...,offset];offset+=1
        result['body_available_logits']=raw[...,offset];offset+=1
        result['body_mean']=raw[...,offset:offset+2*VERTEX_CAPACITY].reshape(*raw.shape[:-1],VERTEX_CAPACITY,2);offset+=2*VERTEX_CAPACITY
        result['body_log_std']=raw[...,offset:offset+2*VERTEX_CAPACITY].reshape(*raw.shape[:-1],VERTEX_CAPACITY,2).clamp(-5,2);offset+=2*VERTEX_CAPACITY
        result['body_present_logits']=raw[...,offset:offset+VERTEX_CAPACITY]
        assert offset+VERTEX_CAPACITY==raw.shape[-1]
        return result

    def forward(self, state, queries, known):
        b,t,w=state.shape
        q=self.query(torch.where(known[...,None],queries,torch.zeros_like(queries)))
        q=torch.cat([q,self.new_tracks[None].expand(b,-1,-1)],1)
        actor=self.actor(torch.cat([state[:,:,None].expand(-1,-1,q.shape[1],-1),q[:,None].expand(-1,t,-1,-1)],-1))
        return dict(ego=self.unpack(self.ego(state),len(EGO_NAMES),False),
                    actors=self.unpack(actor,len(ACTOR_NAMES),True))


class CourseStochasticWorld(nn.Module):
    def __init__(self, normalizer, width=128, latent=32):
        super().__init__()
        self.width=width;self.latent=latent
        self.observation=CourseHistoryEncoder(width=width)
        # RSSM supplies temporal recurrence/projection, so the direct encoder's
        # extra GRU and projection must not become unused trainable parameters.
        self.observation.history=nn.Identity();self.observation.projection=nn.Identity()
        self.recurrence=nn.GRUCell(latent+4,width)
        self.prior=mlp(width,width,2*latent)
        self.posterior=mlp(2*width,width,2*latent)
        self.feature=mlp(width+latent,width,width)
        self.projection=mlp(width,width,64)
        self.recovery=CourseRecoveryReadout(width)
        self.decoder=CourseObservationDecoder(width)
        indices=[DENSE_NAMES.index(n) for n in ['incoming_throttle','incoming_brake','incoming_steer','dt_s']]
        self.register_buffer('incoming_indices',torch.tensor(indices,dtype=torch.long))
        self.register_buffer('incoming_mean',torch.tensor([normalizer['blocks']['dense']['mean'][i] for i in indices],dtype=torch.float32))
        self.register_buffer('incoming_scale',torch.tensor([normalizer['blocks']['dense']['scale'][i] for i in indices],dtype=torch.float32))

    @staticmethod
    def draw(mean, std, sample, noise=None):
        if not sample:return mean
        return mean+std*(torch.randn_like(mean) if noise is None else noise)

    def transition(self, state, control, dt, sample=True, noise=None):
        h=self.recurrence(torch.cat([state['z'],control,dt[...,None]],-1),state['h'])
        mean,std=gaussian(self.prior(h))
        return dict(h=h,z=self.draw(mean,std,sample,noise)),mean,std

    def assimilate(self, advanced, frame, sample=True, noise=None):
        mean,std=gaussian(self.posterior(torch.cat([advanced['h'],frame],-1)))
        return dict(h=advanced['h'],z=self.draw(mean,std,sample,noise)),mean,std

    @staticmethod
    def retain(old, new, valid):
        return {k:torch.where(valid[:,None],new[k],old[k]) for k in old}

    def state_feature(self,state):return self.feature(torch.cat([state['h'],state['z']],-1))

    def frames(self,history):
        clean={}
        for name,value in history.items():
            if name in ['steering_curve','steering_valid','time_valid']:
                clean[name]=value;continue
            mask=history['time_valid']
            while mask.ndim<value.ndim:mask=mask.unsqueeze(-1)
            clean[name]=torch.where(mask,value,torch.zeros_like(value))
        return self.observation.frame_tokens(clean)

    def encode(self, history, sample=True):
        frames=self.frames(history);b,t,_=frames.shape
        valid=history['time_valid']
        if not bool(valid[:,0].all()) or bool((valid[:,1:]&~valid[:,:-1]).any()):
            raise ValueError('Histories must be nonempty causal prefixes')
        controls=history['dense'][...,self.incoming_indices]*self.incoming_scale+self.incoming_mean
        if not bool(history['dense_known'][...,self.incoming_indices][valid].all()):
            raise ValueError('Missing applied controls or native dt in observed history')
        state=dict(h=frames.new_zeros((b,self.width)),z=frames.new_zeros((b,self.latent)))
        losses=[]
        for i in range(t):
            incoming=torch.where(valid[:,i,None],controls[:,i],torch.zeros_like(controls[:,i]))
            if i:
                advanced,pm,ps=self.transition(state,incoming[:,:3],incoming[:,3],False)
            else:
                advanced=state;pm,ps=gaussian(self.prior(state['h']))
            observed,qm,qs=self.assimilate(advanced,frames[:,i],sample)
            state=self.retain(state,observed,valid[:,i])
            losses.append(torch.where(valid[:,i],diagonal_kl(qm,qs,pm,ps),torch.zeros_like(pm[:,0])))
        features=self.state_feature(state)
        return dict(state=state,features=features,projection=self.projection(features),history_kl=torch.stack(losses,1))

    def forecast(self, initial, controls, dt, valid, track_queries, known_tracks, sample=True, noise=None):
        """Open-loop recorded-control forecast. No future-observation arguments."""
        state=initial;features=[];prior_mean=[];prior_std=[]
        for i in range(controls.shape[1]):
            c=torch.where(valid[:,i,None],controls[:,i],torch.zeros_like(controls[:,i]))
            step=torch.where(valid[:,i],dt[:,i],torch.zeros_like(dt[:,i]))
            advanced,pm,ps=self.transition(state,c,step,sample,None if noise is None else noise[:,i])
            state=self.retain(state,advanced,valid[:,i]);features.append(self.state_feature(state));prior_mean.append(pm);prior_std.append(ps)
        path=torch.stack(features,1)
        return dict(features=path,final_state=state,prior_mean=torch.stack(prior_mean,1),prior_std=torch.stack(prior_std,1),
                    decoded=self.decoder(path,track_queries,known_tracks))

    def posterior_forecast(self, initial, controls, dt, valid, future_observations, track_queries, known_tracks, sample=True):
        """Training posterior only; must never supply an inference rollout score."""
        frames=self.frames(future_observations)
        assert frames.shape[:2]==valid.shape and torch.equal(future_observations['time_valid'],valid)
        state=initial;features=[];losses=[]
        for i in range(controls.shape[1]):
            c=torch.where(valid[:,i,None],controls[:,i],torch.zeros_like(controls[:,i]))
            step=torch.where(valid[:,i],dt[:,i],torch.zeros_like(dt[:,i]))
            advanced,pm,ps=self.transition(state,c,step,False)
            observed,qm,qs=self.assimilate(advanced,frames[:,i],sample)
            state=self.retain(state,observed,valid[:,i]);features.append(self.state_feature(state))
            # Balanced gradients train both predictive prior and observed posterior.
            kl=.8*diagonal_kl(qm.detach(),qs.detach(),pm,ps)+.2*diagonal_kl(qm,qs,pm.detach(),ps.detach())
            losses.append(torch.where(valid[:,i],kl,torch.zeros_like(kl)))
        path=torch.stack(features,1)
        return dict(features=path,final_state=state,kl=torch.stack(losses,1),decoded=self.decoder(path,track_queries,known_tracks),
                    role='OBSERVATION_CONDITIONED_TRAINING_POSTERIOR_NOT_CAUSAL_FORECAST')
