"""Causal, actor-permutation-invariant summaries for non-neural controls."""
import numpy as np


def history_features(batch,row):
    valid=batch['time_valid'][row]
    ego=batch['ego'][row,valid]
    policy=batch['policy_obs'][row,valid]
    pmask=batch['policy_obs_valid'][row,valid]
    actors=batch['actors'][row,valid]
    visible=batch['actor_visible'][row,valid]
    time=batch['relative_time_s'][row,valid]
    n=visible.sum(-1)
    means=np.where(visible[...,None],actors,0).sum(1)/np.maximum(n[:,None],1)
    lo=np.where(visible[...,None],actors,np.inf).min(1)
    hi=np.where(visible[...,None],actors,-np.inf).max(1)
    lo=np.where(n[:,None]>0,lo,0);hi=np.where(n[:,None]>0,hi,0)
    per_tick=np.concatenate([ego,policy,pmask,means,lo,hi,n[:,None]/16,
                            actors[...,8].sum(1)[:,None]/16,
                            actors[...,10].sum(1)[:,None]/16],axis=-1).astype(np.float32)
    snapshots=[]
    for seconds in [-4.,-2.,-1.,-.5,0.]:
        ix=np.searchsorted(time,seconds+1e-5,side='right')-1
        snapshots.append(np.concatenate([per_tick[ix] if ix>=0 else np.zeros(per_tick.shape[1]),[float(ix>=0)]]))
    result=np.concatenate(snapshots+[per_tick.mean(0),per_tick.std(0),[-time[0]]]).astype(np.float32)
    if not np.isfinite(result).all():raise ValueError('Invalid baseline features')
    return result
