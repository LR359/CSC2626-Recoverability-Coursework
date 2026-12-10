"""Smooth physical-domain parameterization, applied in learning and inference.

This is a separate candidate architecture. It never edits a recorded target or
changes native feedback validity gates. Gaussian losses remain observation
surrogates; their standard deviations are not certified physical uncertainty.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .course_history_tensor_v1 import ACTOR_NAMES
from .course_physical_targets_v1 import EGO_NAMES,EGO_INDICES
from .course_stochastic_world_v1 import CourseStochasticWorld

MINIMUM=2.e-5
AGE_TEMPERATURE=.01
SPEED_TEMPERATURE=.1
EXTENT_TEMPERATURE=.01


def positive(value,temperature):
    # A declared 20 micro-unit floor keeps inverse-normalization roundoff from
    # making a boundary value negative. It is not an acceptance tolerance.
    return MINIMUM+temperature*F.softplus(value/temperature)


def transform(values,names):
    """Physical units in/out. Unknown/presence masks are never modified."""
    replacements={}
    for i,name in enumerate(names):
        if name in ['ego_speed_mps','speed_mps']:
            replacements[i]=positive(values[...,i],SPEED_TEMPERATURE)
        elif name in ['ego_extent_x_m','ego_extent_y_m','ego_extent_z_m','extent_x_m','extent_y_m','extent_z_m']:
            replacements[i]=positive(values[...,i],EXTENT_TEMPERATURE)
        elif name in ['capture_age_s','delivery_age_s']:
            replacements[i]=positive(values[...,i],AGE_TEMPERATURE)
    if 'delivery_age_s' in names and 'capture_age_s' in names:
        delivery=names.index('delivery_age_s');capture=names.index('capture_age_s')
        # Capture cannot be later than delivery. Learn the additional time from
        # capture to delivery separately, retaining the same two raw channels.
        replacements[capture]=replacements[delivery]+positive(values[...,capture]-values[...,delivery],AGE_TEMPERATURE)
    return torch.stack([replacements.get(i,values[...,i]) for i in range(len(names))],-1)


class TypedObservationDecoder(nn.Module):
    def __init__(self,base,normalizer):
        super().__init__();self.base=base
        dense=normalizer['blocks']['dense'];actor=normalizer['blocks']['actors']
        for key,values in [('ego_mean',[dense['mean'][i] for i in EGO_INDICES]),
                           ('ego_scale',[dense['scale'][i] for i in EGO_INDICES]),
                           ('actor_mean',actor['mean']),('actor_scale',actor['scale'])]:
            self.register_buffer(key,torch.tensor(values,dtype=torch.float32))

    def forward(self,*args,**kwargs):
        output=self.base(*args,**kwargs)
        for block,names,prefix in [('ego',EGO_NAMES,'ego'),('actors',ACTOR_NAMES,'actor')]:
            mean=getattr(self,prefix+'_mean');scale=getattr(self,prefix+'_scale')
            original=output[block]['mean']
            physical=original.float()*scale+mean
            mapped=transform(physical,names)
            changed=torch.tensor([name in ['ego_speed_mps','speed_mps','capture_age_s','delivery_age_s'] or 'extent_' in name for name in names],device=original.device)
            normalized=(mapped-mean)/scale
            # Signed coordinates, velocities, angles and accelerations retain
            # their original network values exactly; avoid gratuitous roundoff.
            output[block]['mean']=torch.where(changed,normalized,original)
        return output


class CourseTypedWorld(CourseStochasticWorld):
    def __init__(self,normalizer,width=128,latent=32):
        super().__init__(normalizer,width,latent)
        self.decoder=TypedObservationDecoder(self.decoder,normalizer)

    def import_legacy_parameters_for_diagnostic(self,legacy):
        """Explicit post-hoc diagnostic only; not a registered training resume."""
        renamed={('decoder.base.'+k[len('decoder.'):] if k.startswith('decoder.') else k):v for k,v in legacy.items()}
        result=self.load_state_dict(renamed,strict=False)
        assert not result.unexpected_keys
        assert set(result.missing_keys)=={'decoder.ego_mean','decoder.ego_scale','decoder.actor_mean','decoder.actor_scale'}
