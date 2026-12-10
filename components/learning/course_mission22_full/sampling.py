"""TRAIN-only causal-event anchor index and hierarchical trajectory sampler."""
import collections
import json
from pathlib import Path

import numpy as np

from .common import BULK, REPORT, dump, sha
from .data_loading import permitted_training_runs
from .observations import SequenceStore
from .sequence_index import anchor_indices

EVENT_FIELDS = {'obs_cue', 'obs_hazard', 'obs_delivered', 'obs_handback'}


def event_indices(t, causal_actions, valid_actions, event_observations, event_valid):
    """Anchors within +/-0.5 s of observed cue or applied-control changes.

    Applied-control change threshold is 0.1 native command units. Observations
    must be available at both ticks. All anchors are TRAIN sampling choices;
    future event selection is never returned as a model input or a test subset.
    """
    changed = (np.abs(np.diff(causal_actions, axis=0)).max(axis=1) >= .1)
    changed &= valid_actions[1:] & valid_actions[:-1]
    if event_observations.shape[-1]:
        cue = (event_observations[1:] != event_observations[:-1]) & event_valid[1:] & event_valid[:-1]
        changed |= cue.any(axis=-1)
    times = t[np.flatnonzero(changed)+1]
    if not len(times):
        return np.empty(0, np.int64)
    grid = (times[:, None] + np.arange(-5, 6)[None, :] * .1).reshape(-1)
    grid = grid[(grid >= t[1]-1e-5) & (grid < t[-1]-1e-5)]
    ticks = np.unique(np.searchsorted(t, grid-1e-5))
    return ticks[(ticks > 0) & (ticks < len(t)-1)]


class HierarchicalSampler:
    """Equal engine, case, connected history-group, policy-family, run draws.

    The sampler returns IDs only to the data loader, never as model features.
    A uniform-anchor control uses the same eligible index and exposure count.
    """
    def __init__(self, records, seed, event_fraction=.5):
        if not 0 <= event_fraction <= 1:
            raise ValueError('Invalid event mixture')
        self.rng = np.random.default_rng(seed)
        self.event_fraction = event_fraction
        self.tree = {}
        self.records = {r['run_id']: r for r in records if len(r['fixed_anchors'])}
        if not self.records:
            raise ValueError('No eligible anchors')
        for r in self.records.values():
            node = self.tree
            for key in [r['engine'], r['case'], r['component_id'], r['policy_family']]:
                node = node.setdefault(key, {})
            node[r['run_id']] = r
        self.ids = list(self.records)
        self.cumulative = np.cumsum([len(self.records[i]['fixed_anchors']) for i in self.ids])

    def _choose(self, mapping):
        keys = list(mapping)
        return mapping[keys[self.rng.integers(len(keys))]]

    def draw(self, uniform_anchor=False):
        if uniform_anchor:
            offset = int(self.rng.integers(self.cumulative[-1]))
            ix = int(np.searchsorted(self.cumulative, offset, side='right'))
            row = self.records[self.ids[ix]]
            anchor = row['fixed_anchors'][offset-(self.cumulative[ix-1] if ix else 0)]
            return row['run_id'], int(anchor), 'uniform'
        node = self.tree
        for _ in range(5):
            node = self._choose(node)
        use_event = bool(len(node['event_anchors'])) and self.rng.random() < self.event_fraction
        anchors = node['event_anchors'] if use_event else node['fixed_anchors']
        return node['run_id'], int(anchors[self.rng.integers(len(anchors))]), 'event' if use_event else 'fixed'


def main():
    out = BULK / 'anchor_sampling_v1'
    if out.exists():
        raise FileExistsError('Preserve prior anchor index')
    store = SequenceStore()
    allowed, dependencies = permitted_training_runs('archive')
    splits = {r['run_id']: r for r in json.loads((BULK/'split_candidates_v2/runs.json').read_text())}
    rows = []
    coverage = collections.defaultdict(collections.Counter)
    for run_id in sorted(allowed, key=lambda i: (store.runs[i]['shard'], i)):
        r = store.runs[run_id]
        if not r['eligible_for_sequence_learning']:
            continue
        arrays = store.arrays(run_id)
        h = store.history(run_id, r['length']-1)
        columns = [i for i, name in enumerate(h.policy_observation_names) if name.split(':', 1)[1] in EVENT_FIELDS]
        fixed = anchor_indices(arrays['t'])
        events = event_indices(arrays['t'], h.applied_past, h.applied_past_valid,
                               h.policy_observations[:, columns], h.policy_observations_valid[:, columns])
        rows.append({k:r[k] for k in ['run_id','engine','case','policy_family']} | {
            'component_id': splits[run_id]['component_id'], 'fixed_anchors': fixed.tolist(), 'event_anchors': events.tolist()})
        c = coverage[r['engine']+':'+r['case']]
        c['runs'] += 1; c['fixed_anchors'] += len(fixed); c['event_anchors'] += len(events)
        c['runs_with_events'] += int(bool(len(events)))
    path = out / 'runs.json'
    dump(path, rows)
    sampler = HierarchicalSampler(rows, seed=22)
    sampled = collections.Counter()
    for _ in range(10000):
        run_id, tick, kind = sampler.draw()
        assert run_id in allowed and 0 < tick < store.runs[run_id]['length']-1
        sampled[sampler.records[run_id]['engine']+':'+kind] += 1
    report = {'status': 'TRAIN_ANCHOR_SAMPLER_IMPLEMENTED', 'training_release': False,
        'runs':len(rows), 'coverage':{k:dict(v) for k,v in coverage.items()},
        'totals':dict(sum(coverage.values(),collections.Counter())),
        'sampling_order':['engine','case','connected history component within case','policy family','run/world','anchor'],
        'event_fraction':.5, 'event_fields':sorted(EVENT_FIELDS), 'control_change_threshold':.1,
        'event_radius_s':.5, 'event_spacing_s':.1, 'fixed_spacing_s':.5,
        'uniform_control':'Uniform over all permitted fixed anchors; same number of draws.',
        'ten_thousand_draw_exposure':dict(sampled),
        'labels_used':False, 'held_trajectories_read':False,
        'code_sha256':sha(Path(__file__)), 'outputs':{'runs.json':sha(path)},
        'inputs':{str(p.relative_to(BULK)):sha(p) for p in dependencies}}
    dump(REPORT/'ANCHOR_SAMPLING.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='coverage'},indent=2))


if __name__=='__main__':
    main()
