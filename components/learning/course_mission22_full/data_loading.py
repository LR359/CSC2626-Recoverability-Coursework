"""Real-data model inputs, TRAIN-only normalization and separate future targets.

Native policy channels retain engine-qualified names/units. No labels, IDs,
scene parameters or recorded future actions enter the observation dictionary.
"""
from dataclasses import dataclass
import json

import numpy as np

from .common import BULK
from .observations import SequenceStore


EGO_CONTINUOUS = tuple(range(5)) + tuple(range(10, 19)) + (28, 30)
ACTOR_CONTINUOUS = tuple(range(7)) + (9,)
HORIZONS_S = (.5, 1., 2., 4., 6.)


def policy_schema(store):
    return tuple(sorted({r['engine'] + ':' + name for r in store.runs.values()
                         for name in store.columns[r['case']]}))


def permitted_training_runs(study, bulk=BULK):
    """Read assignment manifests only, never use label values to select inputs."""
    split_path = bulk / 'split_candidates_v2/runs.json'
    split = json.loads(split_path.read_text())
    paths = [split_path]
    base = {r['run_id'] for r in split if r['has_sequence'] and r['split_candidate'] == 'train'}
    if study == 'archive':
        return base, paths
    if study in {'composition', 'policy_parameter'}:
        path = bulk / 'transfer_protocols_v1/run_roles.json'
        flag = 'composition_pretraining_allowed' if study == 'composition' else 'parameter_pretraining_allowed'
        ids = {r['run_id'] for r in json.loads(path.read_text()) if r[flag]}
    elif study.startswith('family_'):
        path = bulk / 'family_protocols_v1' / (study[len('family_'):] + '.json')
        ids = {r['run_id'] for r in json.loads(path.read_text()) if r['role'] == 'train'}
    else:
        raise ValueError('Unknown training protocol: ' + study)
    assert ids <= base, 'Transfer training cannot include held scene groups'
    return ids, paths + [path]


def pack_history(history, names):
    h = history
    n = len(h.ego)
    dt = np.zeros(n, np.float32)
    dt[1:] = np.diff(h.relative_time_s)
    dt_valid = np.arange(n) > 0
    ego = np.concatenate([
        h.ego, h.applied_past, h.applied_past_valid[:, None],
        h.controller, h.controller_valid, h.controller_age_s[:, None],
        h.controller_age_valid[:, None], dt[:, None], dt_valid[:, None]], axis=-1).astype(np.float32)
    assert ego.shape == (n, 32)
    ego_mask = np.ones_like(ego, bool)
    ego_mask[:, 5:9] = h.applied_past_valid[:, None]
    ego_mask[:, 10:19] = h.controller_valid
    ego_mask[:, 28] = h.controller_age_valid
    ego_mask[:, 30] = dt_valid
    actors = np.concatenate([h.actors, h.actor_visible[..., None], h.actor_new[..., None],
                             h.actor_age_s[..., None], h.actor_seen[..., None]], axis=-1).astype(np.float32)
    actor_mask = np.ones_like(actors, bool)
    actor_mask[..., :7] = h.actor_visible[..., None]
    actor_mask[..., 9] = h.actor_seen
    lookup = {name: i for i, name in enumerate(names)}
    cols = [lookup[name] for name in h.policy_observation_names]
    policy = np.zeros((n, len(names)), np.float32)
    policy_mask = np.zeros_like(policy, bool)
    policy[:, cols] = h.policy_observations
    policy_mask[:, cols] = h.policy_observations_valid
    batch = {'ego': np.where(ego_mask, ego, 0), 'actors': np.where(actor_mask, actors, 0),
             'actor_visible': h.actor_visible.copy(), 'policy_obs': policy,
             'policy_obs_valid': policy_mask, 'time_valid': np.ones(n, bool),
             'relative_time_s': h.relative_time_s.astype(np.float32),
             'past_actions': h.applied_past.copy()}
    for key, value in batch.items():
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite causal input: ' + key)
    return batch, {'ego': ego_mask, 'actors': actor_mask, 'policy_obs': policy_mask}


class MaskedMoments:
    """Numerically stable mergeable per-feature population moments."""
    def __init__(self, dimension):
        self.count = np.zeros(dimension, np.int64)
        self.mean = np.zeros(dimension, np.float64)
        self.m2 = np.zeros(dimension, np.float64)

    def add(self, values, mask):
        x = np.asarray(values, np.float64).reshape(-1, values.shape[-1])
        mask = np.asarray(mask, bool).reshape(x.shape)
        if not np.isfinite(x[mask]).all():
            raise ValueError('Nonfinite valid training observations')
        count = mask.sum(axis=0)
        mean = np.where(mask, x, 0).sum(axis=0) / np.maximum(count, 1)
        delta = mean - self.mean
        m2 = np.where(mask, x - mean, 0)
        m2 = (m2 * m2).sum(axis=0)
        total = self.count + count
        self.m2 += m2 + delta * delta * self.count * count / np.maximum(total, 1)
        self.mean += delta * count / np.maximum(total, 1)
        self.count = total

    def export(self, continuous=None):
        mean = self.mean.copy()
        std = np.sqrt(self.m2 / np.maximum(self.count, 1))
        # Constant/unseen channels retain physical scale. No held data is used
        # to estimate a range and no OOD values are clipped away.
        std = np.where(std < 1e-3, 1., std)
        if continuous is not None:
            binary = np.ones(len(mean), bool)
            binary[list(continuous)] = False
            mean[binary] = 0
            std[binary] = 1
        return {'count': self.count.tolist(), 'mean': mean.tolist(), 'std': std.tolist()}

    def merge(self, other):
        delta = other.mean - self.mean
        total = self.count + other.count
        self.m2 += other.m2 + delta * delta * self.count * other.count / np.maximum(total, 1)
        self.mean += delta * other.count / np.maximum(total, 1)
        self.count = total


@dataclass
class Normalizer:
    names: tuple
    stats: dict

    @classmethod
    def load(cls, path):
        d = json.loads(path.read_text())
        return cls(tuple(d['policy_observation_names']), d['statistics'])

    def transform(self, batch, masks):
        result = dict(batch)
        for key in ['ego', 'actors', 'policy_obs']:
            stats = self.stats[key]
            mean = np.asarray(stats['mean'], np.float32)
            std = np.asarray(stats['std'], np.float32)
            result[key] = np.where(masks[key], (batch[key] - mean) / std, 0).astype(np.float32)
        return result

    def physical_target(self, key, values, mask):
        count = values.shape[-1]
        stats = self.stats[key]
        mean = np.asarray(stats['mean'][:count], np.float32)
        std = np.asarray(stats['std'][:count], np.float32)
        return np.where(mask[..., None], (values - mean) / std, 0).astype(np.float32)


def history_batch(histories, normalizer, max_ticks=None):
    packed = []
    for history in histories:
        values, masks = pack_history(history, normalizer.names)
        packed.append(normalizer.transform(values, masks))
    if not packed:
        raise ValueError('Empty batch')
    length = max(len(b['ego']) for b in packed) if max_ticks is None else max_ticks
    if any(len(b['ego']) > length for b in packed):
        raise ValueError('History exceeds configured padding; never silently truncate')
    result = {}
    for key in packed[0]:
        example = packed[0][key]
        result[key] = np.zeros((len(packed), length) + example.shape[1:], example.dtype)
        for i, b in enumerate(packed):
            result[key][i, :len(b[key])] = b[key]
    return result


def future_targets(store, run_id, query_tick, normalizer, max_horizon_s=6.):
    """Teacher-forced action-conditioned targets, separate from deployed inputs.

    Recording end is censoring, not a terminal event label. No native interval
    control is averaged away; horizon availability is explicit.
    """
    arrays = store.arrays(run_id)
    t = arrays['t']
    end = min(len(t) - 1, int(np.searchsorted(t, t[query_tick] + max_horizon_s + 1e-5, side='right') - 1))
    if end <= query_tick:
        raise ValueError('No future interval available')
    transitions = store.supervision(run_id, query_tick, end)
    relative = (t[query_tick + 1:end + 1] - t[query_tick]).astype(np.float32)
    indices = np.searchsorted(relative, np.asarray(HORIZONS_S) - 1e-5)
    valid = indices < len(relative)
    safe = np.minimum(indices, len(relative) - 1)
    # Accept the first recorded sample at/after the horizon only within one
    # native interval. Sparse recordings cannot masquerade as exact horizons.
    valid &= np.abs(relative[safe] - np.asarray(HORIZONS_S)) <= .051
    return {
        'applied_controls': transitions.applied_controls.astype(np.float32),
        'dt_s': transitions.dt_s.astype(np.float32), 'relative_time_s': relative,
        'ego': normalizer.physical_target('ego', transitions.next_ego, np.ones(len(relative), bool)),
        'actors': normalizer.physical_target('actors', transitions.next_actors, transitions.next_actor_visible),
        'actor_visible': transitions.next_actor_visible, 'actor_new': transitions.next_actor_new,
        'transition_valid': np.ones(len(relative), bool),
        'horizon_indices': np.where(valid, indices, -1), 'horizon_valid': valid,
        'terminal_known': np.zeros(len(relative), bool),
    }


def target_batch(targets, max_ticks=None):
    length = max(len(t['dt_s']) for t in targets) if max_ticks is None else max_ticks
    if any(len(t['dt_s']) > length for t in targets):
        raise ValueError('Future exceeds padding; never silently truncate native intervals')
    result = {}
    for key in targets[0]:
        if key in {'horizon_indices', 'horizon_valid'}:
            result[key] = np.stack([t[key] for t in targets])
        else:
            value = targets[0][key]
            result[key] = np.zeros((len(targets), length) + value.shape[1:], value.dtype)
            for i, t in enumerate(targets):
                result[key][i, :len(t[key])] = t[key]
    return result
