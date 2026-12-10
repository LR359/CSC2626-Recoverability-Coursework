"""Masked observation likelihood and whole-path anonymous track assignment.

This is an assignment surrogate, not a likelihood marginalized over identities.
Unknown measurements never become zero-valued geometry targets. A track appearing
late is absent before its first observation, not present at its future coordinates.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

from .course_physical_targets_v1 import EGO_NAMES
from .course_history_tensor_v1 import ACTOR_NAMES


@torch.no_grad()
def match_new_tracks(decoded, target, known_count):
    mean=decoded['actors']['mean'][...,known_count:,:].float()
    truth=target['actors'][...,known_count:,:].float()
    present=target['actor_present'][...,known_count:]
    masks=target['actor_known'][...,known_count:,:] & present[...,None] & target['valid'][...,None,None]
    b,t,capacity,_=mean.shape
    assert truth.shape==mean.shape
    cost=mean.new_zeros((b,capacity,capacity));counts=masks.sum((1,3)).clamp_min(1)
    for j in range(len(ACTOR_NAMES)):
        if ACTOR_NAMES[j]=='in_delivered_packet':continue
        label=torch.where(masks[...,j],truth[...,j],0.)
        delta=mean[...,j,None]-label[:,:,None]
        cost+=torch.where(masks[:,:,None,:,j],delta.square(),0.).sum(1)/counts[:,None]
    logits=decoded['actors']['present_logits'][...,known_count:].float()
    visibility=F.softplus(logits)[...,None]-logits[...,None]*present[:,:,None].float()
    valid=target['valid'][:,:,None,None]
    cost+=torch.where(valid,visibility,0.).sum(1)/valid.sum(1).clamp_min(1)
    if not bool(torch.isfinite(cost).all()):raise ValueError('Nonfinite whole-trajectory association cost')
    match=np.zeros((b,capacity),np.int64)
    for i,array in enumerate(cost.cpu().numpy()):
        rows,columns=linear_sum_assignment(array);match[i,rows]=columns
    return torch.as_tensor(match,device=mean.device)


def align_targets(target,assignment,known_count):
    b,capacity=assignment.shape
    fixed=torch.arange(known_count,device=assignment.device)[None].expand(b,-1)
    indices=torch.cat([fixed,assignment+known_count],1)
    result=dict(target)
    for name in ['actors','actor_known','actor_present','body','body_present','body_available']:
        value=target[name];idx=indices[:,None].expand(-1,value.shape[1],-1)
        for _ in range(value.ndim-3):idx=idx.unsqueeze(-1)
        result[name]=torch.gather(value,2,idx.expand_as(value))
    return result


def masked_mean(loss,mask):
    axes=tuple(range(1,loss.ndim));count=mask.expand_as(loss).sum(axes)
    value=torch.where(mask,loss,torch.zeros_like(loss)).sum(axes)/count.clamp_min(1)
    valid=count>0
    return value[valid].mean() if bool(valid.any()) else loss.sum()*0.,count


def gaussian_term(mean,log_std,label,mask):
    safe=torch.where(mask,label,mean.detach())
    loss=.5*(mean-safe).square()*torch.exp(-2*log_std)+log_std+.5*math.log(2*math.pi)
    return masked_mean(loss,mask)


def binary_term(logits,label,mask):
    safe=torch.where(mask,label.float(),torch.zeros_like(logits))
    return masked_mean(F.binary_cross_entropy_with_logits(logits,safe,reduction='none'),mask)


def observation_loss(forecast,target,known,assignment=None):
    decoded=forecast['decoded'];k=known.shape[1]
    if assignment is None:assignment=match_new_tracks(decoded,target,k)
    truth=align_targets(target,assignment,k);valid=truth['valid']
    slot=torch.cat([known,torch.ones((known.shape[0],assignment.shape[1]),device=known.device,dtype=torch.bool)],1)
    event=valid[:,:,None]&slot[:,None];actor=event&truth['actor_present']
    ego_mask=truth['ego_known']&valid[...,None]
    actor_mask=truth['actor_known']&actor[...,None]
    ei=EGO_NAMES.index('red_light');ai=ACTOR_NAMES.index('in_delivered_packet')
    ego_numeric=ego_mask.clone();ego_numeric[...,ei]=False
    actor_numeric=actor_mask.clone();actor_numeric[...,ai]=False
    e=decoded['ego'];a=decoded['actors'];parts={};counts={}
    def add(name,result):parts[name],counts[name]=result
    add('ego_numeric',gaussian_term(e['mean'],e['log_std'],truth['ego'],ego_numeric))
    add('actor_numeric',gaussian_term(a['mean'],a['log_std'],truth['actors'],actor_numeric))
    add('ego_observation_availability',binary_term(e['known_logits'],truth['ego_known'],valid[...,None].expand_as(ego_mask)))
    add('actor_observation_availability',binary_term(a['known_logits'],truth['actor_known'],actor[...,None].expand_as(actor_mask)))
    add('actor_presence',binary_term(a['present_logits'],truth['actor_present'],event))
    add('red_light',binary_term(e['binary_logits'],truth['ego'][...,ei],ego_mask[...,ei]))
    add('actor_delivered',binary_term(a['binary_logits'],truth['actors'][...,ai],actor_mask[...,ai]))
    add('ego_geometry_availability',binary_term(e['body_available_logits'],truth['ego_body_available'],valid))
    add('actor_geometry_availability',binary_term(a['body_available_logits'],truth['body_available'],actor))
    ego_body_valid=valid&truth['ego_body_available'];body_valid=actor&truth['body_available']
    add('ego_vertices',gaussian_term(e['body_mean'],e['body_log_std'],truth['ego_body'],
                                    (ego_body_valid[...,None]&truth['ego_body_present'])[...,None].expand_as(truth['ego_body'])))
    add('actor_vertices',gaussian_term(a['body_mean'],a['body_log_std'],truth['body'],
                                     (body_valid[...,None]&truth['body_present'])[...,None].expand_as(truth['body'])))
    add('ego_vertex_presence',binary_term(e['body_present_logits'],truth['ego_body_present'],ego_body_valid[...,None].expand_as(truth['ego_body_present'])))
    add('actor_vertex_presence',binary_term(a['body_present_logits'],truth['body_present'],body_valid[...,None].expand_as(truth['body_present'])))
    return dict(total=sum(parts.values()),components=parts,scalar_counts=counts,assignment=assignment,
                scope='Masked public-observation assignment surrogate; component weights require substantive registration.')
