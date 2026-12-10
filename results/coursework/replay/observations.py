"""Causal model interface, separate from recorded future supervision.

No labels, source IDs, absolute frames, hidden settings or future action sequences
are returned by observed_history. All quantities use declared physical units;
training-only normalization belongs to a subsequent, separately fitted object.
"""
from dataclasses import dataclass
from functools import lru_cache
import json

import numpy as np

from .common import BULK, DATA


def wrap_radians(degrees):
    radians = np.deg2rad(degrees)
    return np.arctan2(np.sin(radians), np.cos(radians))


@dataclass(frozen=True)
class ObservedHistory:
    relative_time_s: np.ndarray
    ego: np.ndarray  # speed, longitudinal/lateral acceleration, yaw radians, road lateral m
    actors: np.ndarray  # rel_s, rel_t, rel_vs, rel_vt, yaw radians, length, width
    actor_visible: np.ndarray
    actor_new: np.ndarray
    actor_age_s: np.ndarray
    actor_seen: np.ndarray
    applied_past: np.ndarray
    applied_past_valid: np.ndarray
    controller: np.ndarray
    controller_valid: np.ndarray
    controller_age_s: np.ndarray
    controller_age_valid: np.ndarray
    policy_observations: np.ndarray
    policy_observations_valid: np.ndarray
    policy_observation_names: tuple


@dataclass(frozen=True)
class RecordedTransitions:
    """Supervision only. Never pass this object to a deployed/imagination policy."""
    source_ticks: np.ndarray
    destination_ticks: np.ndarray
    dt_s: np.ndarray
    applied_controls: np.ndarray
    next_ego: np.ndarray
    next_actors: np.ndarray
    next_actor_visible: np.ndarray
    next_actor_new: np.ndarray


def observed_history(arrays, query_tick, engine, policy_columns, context_s=None):
    q = int(query_tick)
    if not 0 <= q < len(arrays['t']):
        raise IndexError(q)
    if context_s is not None and context_s < 0:
        raise ValueError('context_s must be nonnegative')
    t = arrays['t'][:q+1]
    lo = 0 if context_s is None else int(np.searchsorted(t, t[-1]-context_s-1e-5))
    sl = slice(lo, q+1)
    ego = np.array(arrays['ego'][sl], dtype=np.float32, copy=True)
    ego[:,3] = wrap_radians(ego[:,3])
    visible = np.array(arrays['actor_free_visible'][sl], dtype=bool, copy=True)
    actors = np.where(visible[...,None], arrays['actors_free'][sl], 0).astype(np.float32)
    actors[:,:,4] = wrap_radians(actors[:,:,4])
    indices = np.arange(lo, q+1)
    if engine == 'victor':
        action_indices = indices-1
    elif engine == 'kent':
        action_indices = indices
    else:
        raise ValueError(engine)
    action_valid = action_indices >= 0
    action = np.zeros((len(indices),4), np.float32)
    action[action_valid] = arrays['action'][action_indices[action_valid]]
    cmask = np.array(arrays['state_valid'][sl], dtype=bool, copy=True)
    controller = np.where(cmask, arrays['state'][sl], 0).astype(np.float32)
    # Absolute frames are used only to look up elapsed time, never returned.
    # A snapshot before the available clock has unknown age, not asserted zero.
    frames = arrays['raw_frame_reference_only'][:q+1]
    source_frames = arrays['state_source_frame_reference_only'][sl]
    ref_indices = np.searchsorted(frames,source_frames)
    clipped = np.minimum(ref_indices,len(frames)-1)
    age_valid = (source_frames>=0)&(ref_indices<len(frames))&(frames[clipped]==source_frames)&(ref_indices<=indices)
    age_s = np.zeros(len(indices),np.float32)
    age_s[age_valid] = arrays['t'][indices[age_valid]]-arrays['t'][ref_indices[age_valid]]
    pmask = np.array(arrays['policy_obs_valid'][sl], dtype=bool, copy=True)
    return ObservedHistory(
        relative_time_s=np.array(t[sl]-t[-1],copy=True), ego=ego, actors=actors,
        actor_visible=visible, actor_new=np.array(arrays['actor_free_new'][sl],dtype=bool,copy=True),
        actor_age_s=np.array(arrays['last_seen_age_s'][sl],copy=True),
        actor_seen=np.array(arrays['track_seen'][sl],dtype=bool,copy=True),
        applied_past=action, applied_past_valid=action_valid,
        controller=controller, controller_valid=cmask,
        controller_age_s=age_s, controller_age_valid=age_valid,
        policy_observations=np.where(pmask,arrays['policy_obs'][sl],0).astype(np.float32),
        policy_observations_valid=pmask,
        # Source recorder schemas disambiguate same-name, different-unit channels.
        policy_observation_names=tuple(engine+':'+s for s in policy_columns))


def recorded_transitions(arrays, first_tick, last_tick, engine):
    """Return *every* native interval; no averaging away within-step controls.

    A 10 Hz learner must compose the two 20 Hz transitions. No future action in
    this supervision API is automatically known during causal free imagination.
    last_tick is the inclusive destination bound.
    """
    first, last = int(first_tick), int(last_tick)
    if not 0 <= first < last < len(arrays['t']):
        raise IndexError((first,last))
    src = np.arange(first,last); dst = src+1
    if engine not in ('victor','kent'):
        raise ValueError(engine)
    action_idx = src if engine=='victor' else dst
    ego = np.array(arrays['ego'][dst],dtype=np.float32,copy=True)
    ego[:,3] = wrap_radians(ego[:,3])
    visible = np.array(arrays['actor_free_visible'][dst],dtype=bool,copy=True)
    actors = np.where(visible[...,None],arrays['actors_free'][dst],0).astype(np.float32)
    actors[:,:,4] = wrap_radians(actors[:,:,4])
    return RecordedTransitions(src,dst,np.diff(arrays['t'][first:last+1]).copy(),
        np.array(arrays['action'][action_idx],copy=True),ego,actors,visible,
        np.array(arrays['actor_free_new'][dst],dtype=bool,copy=True))


class SequenceStore:
    """Read-only, bounded-open-file access to the fully verified archive."""
    def __init__(self, bulk=BULK):
        self.bulk=bulk
        self.runs={}
        for folder in sorted((bulk/'sequences_v1').glob('teammate_rcx__*')):
            for r in json.loads((folder/'runs.json').read_text()):
                self.runs[r['run_id']]={**r,'shard':folder.name}
        self.columns=json.loads((DATA/'feature_spec.json').read_text())['policy_obs_columns']

    @lru_cache(maxsize=4)
    def _shard(self,name):
        fields=['t','ego','actors_free','actor_free_visible','actor_free_new','action',
                'last_seen_age_s','track_seen','policy_obs','policy_obs_valid']
        a={k:np.load(self.bulk/'sequences_v1'/name/(k+'.npy'),mmap_mode='r') for k in fields}
        a.update({k:np.load(self.bulk/'causal_state_v1'/name/(k+'.npy'),mmap_mode='r')
                  for k in ['state','state_valid','state_age_frames',
                            'raw_frame_reference_only','state_source_frame_reference_only']})
        return a

    def arrays(self,run_id):
        r=self.runs[run_id]; sl=slice(r['start'],r['start']+r['length'])
        return {k:v[sl] for k,v in self._shard(r['shard']).items()}

    def history(self,run_id,query_tick=None,context_s=None):
        r=self.runs[run_id]
        q=r['decision_step']-1 if query_tick is None else query_tick
        return observed_history(self.arrays(run_id),q,r['engine'],self.columns[r['case']],context_s)

    def supervision(self,run_id,first_tick,last_tick):
        return recorded_transitions(self.arrays(run_id),first_tick,last_tick,self.runs[run_id]['engine'])
