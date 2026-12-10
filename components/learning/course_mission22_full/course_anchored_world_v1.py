"""Query-anchored residual dynamics, a separate physical-learning candidate.

The physical forecast starts from the last public ego measurement and a
constant-velocity continuation. The network learns time-dependent deviations.
All anchor values/masks come from the query; elapsed time comes from applied
transition dt. Future observations remain restricted to posterior training.
"""
import torch
from torch import nn

from .course_stochastic_world_v1 import CourseStochasticWorld
from .course_tensor_encoder_v1 import CourseRecoveryReadout,mlp
from .course_physical_targets_v1 import EGO_NAMES,EGO_INDICES
from .course_history_tensor_v1 import ACTOR_NAMES
from .course_typed_decoder_v1 import transform

EGO_DIM=len(EGO_NAMES)
CONTEXT_DIM=2*EGO_DIM+1


def constant_velocity_ego(values,elapsed):
    """Current ego public fields to a baseline in the original history anchor.

Position uses the public body-frame velocity rotated into the fixed initial
heading frame. Road s/d use the supplied road-frame velocity. This is a baseline,
not an assumption that future actions have no effect; residuals learn the changes.
"""
    i={n:j for j,n in enumerate(EGO_NAMES)}
    replacements={}
    angle=torch.atan2(values[...,i['ego_yaw_sin']],values[...,i['ego_yaw_cos']])
    c,s=torch.cos(angle),torch.sin(angle)
    vx,vy=values[...,i['ego_vx_mps']],values[...,i['ego_vy_mps']]
    velocities=[c*vx-s*vy,s*vx+c*vy,values[...,i['ego_vz_mps']]]
    for axis,v in zip('xyz',velocities):
        index=i['ego_local_'+axis+'_m'];replacements[index]=values[...,index]+elapsed*v
    for position,velocity in [('ego_s_displacement_m','ego_road_vx_mps'),('ego_d_m','ego_road_vy_mps')]:
        replacements[i[position]]=values[...,i[position]]+elapsed*values[...,i[velocity]]
    return torch.stack([replacements.get(j,values[...,j]) for j in range(EGO_DIM)],-1)


def residual_factors(elapsed):
    # Times are measured in seconds, with a fixed 1 s scale. Position has a
    # quadratic departure from CV; other measured quantities depart linearly.
    position={'ego_local_x_m','ego_local_y_m','ego_local_z_m','ego_s_displacement_m','ego_d_m'}
    return torch.stack([.5*elapsed.square() if n in position else elapsed for n in EGO_NAMES],-1)


class AnchoredDecoder(nn.Module):
    def __init__(self,base,normalizer,width):
        super().__init__();self.base=base;self.width=width
        self.context=nn.Linear(CONTEXT_DIM,width,bias=False)
        nn.init.zeros_(self.context.weight)
        # Start the learned ego residual at zero, preserving the useful public
        # baseline. Other decoder outputs retain their ordinary initialization.
        with torch.no_grad():
            self.base.ego[-1].weight[:EGO_DIM].zero_()
            self.base.ego[-1].bias[:EGO_DIM].zero_()
        dense=normalizer['blocks']['dense'];actor=normalizer['blocks']['actors']
        for key,values in [('ego_mean',[dense['mean'][i] for i in EGO_INDICES]),
                           ('ego_scale',[dense['scale'][i] for i in EGO_INDICES]),
                           ('actor_mean',actor['mean']),('actor_scale',actor['scale'])]:
            self.register_buffer(key,torch.tensor(values,dtype=torch.float32))

    def forward(self,features,queries,known):
        assert features.shape[-1]==self.width+CONTEXT_DIM
        context=features[...,self.width:]
        output=self.base(features[...,:self.width]+self.context(context),queries,known)
        query=context[...,:EGO_DIM]*self.ego_scale+self.ego_mean
        query_known=context[...,EGO_DIM:2*EGO_DIM]>.5
        elapsed=context[...,-1]
        assert bool((elapsed>=0).all())
        base=constant_velocity_ego(query,elapsed)
        normalized=(base-self.ego_mean)/self.ego_scale
        # Missing query channels are not fabricated baseline measurements. Their
        # numeric head learns directly, with availability still predicted/masked.
        raw=output['ego']['mean']
        mean=torch.where(query_known,normalized+residual_factors(elapsed)*raw,raw)
        for block,names,center,scale,value in [
            ('ego',EGO_NAMES,self.ego_mean,self.ego_scale,mean),
            ('actors',ACTOR_NAMES,self.actor_mean,self.actor_scale,output['actors']['mean'])]:
            physical=value.float()*scale+center
            mapped=transform(physical,names)
            changed=torch.tensor([n in ['ego_speed_mps','speed_mps','capture_age_s','delivery_age_s'] or 'extent_' in n for n in names],device=value.device)
            output[block]['mean']=torch.where(changed,(mapped-center)/scale,value)
        return output


class CourseAnchoredWorld(CourseStochasticWorld):
    def __init__(self,normalizer,width=128,latent=32):
        super().__init__(normalizer,width,latent)
        self.feature_width=width+CONTEXT_DIM
        self.decoder=AnchoredDecoder(self.decoder,normalizer,width)
        self.recovery=CourseRecoveryReadout(self.feature_width)
        self.projection=mlp(self.feature_width,width,64)
        self.register_buffer('anchor_indices',torch.tensor(EGO_INDICES,dtype=torch.long))

    @staticmethod
    def carry(advanced,result,dt=None):
        if 'public_anchor' in advanced:
            result['public_anchor']=advanced['public_anchor']
            result['anchor_elapsed']=advanced['anchor_elapsed'] if dt is None else advanced['anchor_elapsed']+dt[:,None]
        return result

    def transition(self,state,control,dt,sample=True,noise=None):
        result,mean,std=super().transition(state,control,dt,sample,noise)
        return self.carry(state,result,dt),mean,std

    def assimilate(self,advanced,frame,sample=True,noise=None):
        result,mean,std=super().assimilate(advanced,frame,sample,noise)
        return self.carry(advanced,result),mean,std

    def state_feature(self,state):
        learned=super().state_feature(state)
        if 'public_anchor' not in state:
            return torch.cat([learned,learned.new_zeros((len(learned),CONTEXT_DIM))],-1)
        return torch.cat([learned,state['public_anchor'],state['anchor_elapsed']],-1)

    def encode(self,history,sample=True):
        result=super().encode(history,sample)
        last=history['time_valid'].sum(1)-1;rows=torch.arange(len(last),device=last.device)
        values=history['dense'][rows,last][:,self.anchor_indices]
        known=history['dense_known'][rows,last][:,self.anchor_indices]
        # Position, velocity and heading must be observable for this model's CV
        # baseline. Missing mandatory ego telemetry fails explicitly.
        required=[EGO_NAMES.index(n) for n in ['ego_local_x_m','ego_local_y_m','ego_local_z_m',
            'ego_vx_mps','ego_vy_mps','ego_vz_mps','ego_yaw_sin','ego_yaw_cos',
            'ego_s_displacement_m','ego_d_m','ego_road_vx_mps','ego_road_vy_mps']]
        if not bool(known[:,required].all()):raise ValueError('Anchored model requires public ego position, velocity and heading')
        state=result['state'];state['public_anchor']=torch.cat([values,known.to(values.dtype)],-1)
        state['anchor_elapsed']=values.new_zeros((len(values),1))
        features=self.state_feature(state)
        result.update(features=features,projection=self.projection(features))
        return result
