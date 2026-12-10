"""Retain valid partial-world upper bounds without fabricating resolved margins.

The qualified resolved-target kernel remains unchanged. This explicit extension
adds the same partial information to each arm's observed supervision and, only
when enabled, to its imagined-successor route.
"""
import torch
from torch.nn import functional as F
from . import course_factorial_loss_v1 as base


def targets(profiles,device='cpu'):
    out=base.targets(profiles,device)
    upper=torch.zeros_like(out['margin']);valid=torch.zeros_like(out['margin_valid'])
    for i,p in enumerate(profiles):
        if not p['public_history_qualified']:continue
        for j,e in enumerate(p['entries']):
            value=e.get('observed_upper_bound')
            if not e['margin_valid'] and value is not None:
                assert torch.isfinite(torch.tensor(value));upper[i,j]=value;valid[i,j]=True
    return dict(out,upper_bound=upper,upper_bound_valid=valid)


def upper_loss(prediction,target):
    mask=target['upper_bound_valid']&~target['margin_valid']
    mean=prediction['margin_mean'].float()
    upper=torch.where(mask,target['upper_bound'],mean.detach())
    return base.row_mean(F.relu(mean-upper).square(),mask)


def objective(arm,observed_prediction,observed_target,projection,pairs,
              successor_prediction,successor_target,imagined_prediction,physical_loss,
              pair_weight=1.,consistency_weight=1.,variance_weight=.01):
    out=base.objective(arm,observed_prediction,observed_target,projection,pairs,
        successor_prediction,successor_target,imagined_prediction,physical_loss,
        pair_weight,consistency_weight,variance_weight)
    initial=upper_loss(observed_prediction,observed_target)
    successor=upper_loss(successor_prediction,successor_target)
    imagined=upper_loss(imagined_prediction,successor_target) if base.ARMS[arm][1] else out['total']*0
    out['shared']=out['shared']+initial+successor
    out['total']=out['total']+initial+successor+consistency_weight*imagined
    out.update(initial_upper_bound=initial,successor_upper_bound=successor,imagined_upper_bound=imagined,
        observed_bound_count=int(observed_target['upper_bound_valid'].sum()),
        successor_bound_count=int(successor_target['upper_bound_valid'].sum()))
    return out
