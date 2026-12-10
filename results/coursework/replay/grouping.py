"""Label-blind provenance components and observation-equivalence diagnostics.

These are split candidates, not a training release. Short-context equivalence is
reported separately: identical last 0.5 s does not imply identical full history.
No reference margin, success flag, world identity or policy descriptor is hashed.
"""
import collections
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .common import BULK, DATA, RAW, REPORT, dump, sha

HORIZONS = (None, .5, 1., 2., 4., 6.)


class Components:
    def __init__(self, nodes):
        self.parent = {n: n for n in nodes}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

    def groups(self):
        groups = collections.defaultdict(list)
        for x in sorted(self.parent):
            groups[self.find(x)].append(x)
        return list(groups.values())


def source_key(run):
    # Existing split_group also groups metadata-only and superseded evidence.
    return run['source'] + '|' + str(run.get('split_group') or run.get('history_id') or run['scene_id'])


def canonical_prefix(arrays, end, engine, columns, horizon=None, quantum=1e-6,
                     include_controller=True):
    """Hash all actually available prefix rows ending at inclusive query index.

    Victor's row action is issued after observing that row, so replace it with
    the preceding applied control. Kent's row action already produced the row.
    Actor slots are canonicalized by their entire masked window, preserving track
    histories and new-track flags without using source actor IDs.
    """
    if end < 0 or end >= len(arrays['t']):
        raise ValueError('Invalid prefix endpoint')
    time = arrays['t'][:end+1]
    start = 0 if horizon is None else int(np.searchsorted(time, time[-1]-horizon-1e-5))
    if horizon is not None and time[-1]-time[0] < horizon-1e-5:
        return None  # Do not call a 0.2-second prefix a complete 6-second context.
    sl = slice(start, end+1)
    h = hashlib.sha256()

    def pack(value):
        a = np.asarray(value, dtype=np.float64)
        if not np.isfinite(a).all():
            raise ValueError('Nonfinite visible feature')
        return json.dumps(a.shape).encode()+np.rint(a/quantum).astype('<i8').tobytes()

    h.update(pack(time[sl]-time[-1]))
    h.update(pack(arrays['ego'][sl]))
    action = np.zeros((end+1, 4), dtype=np.float64)
    action_valid = np.ones(end+1)
    if engine == 'victor':
        action[1:] = arrays['action'][:end]
        action_valid[0] = 0
    elif engine == 'kent':
        action[:] = arrays['action'][:end+1]
    else:
        raise ValueError(engine)
    h.update(pack(action[sl])); h.update(pack(action_valid[sl]))
    visible = arrays['actor_free_visible'][sl].astype(bool)
    actors = np.where(visible[..., None], arrays['actors_free'][sl], 0)
    tracks = [pack(visible[:, i])+pack(arrays['actor_free_new'][sl, i])+pack(actors[:, i])
              for i in range(visible.shape[1])]
    for track in sorted(tracks):
        h.update(track)
    # Schema-labelled channels prevent same-width, different-semantic collisions.
    order = np.argsort(columns)
    h.update(json.dumps(sorted(columns)).encode())
    valid = arrays['policy_obs_valid'][sl][:, order].astype(bool)
    h.update(pack(valid))
    h.update(pack(np.where(valid, arrays['policy_obs'][sl][:, order], 0)))
    if include_controller:
        valid = arrays['state_valid'][sl].astype(bool)
        h.update(pack(valid))
        h.update(pack(np.where(valid, arrays['state'][sl], 0)))
        h.update(pack(arrays['state_age_frames'][sl]))
    return h.hexdigest()


def main():
    runs = [json.loads(l) for l in gzip.open(DATA/'runs.jsonl.gz', 'rt')]
    run_by_id = {r['run_id']: r for r in runs}
    nodes = sorted({source_key(r) for r in runs})
    base = Components(nodes)
    edges = []

    def connect(a, b, reason):
        base.join(a, b)
        if a != b:
            edges.append({'a': a, 'b': b, 'reason': reason})

    # A physical scene's reruns/worlds/policies must never straddle partitions.
    scene_first = {}
    for r in runs:
        key = source_key(r)
        scene = (r['source'], r['scene_id'])
        if scene in scene_first:
            connect(key, scene_first[scene], 'same_scene')
        scene_first[scene] = key
    parent_lookup = collections.defaultdict(set)
    for r in runs:
        if r['source'] == 'teammate_rcx':
            sid = r.get('source_history_id')
            if sid:
                parent_lookup[(r['case'], sid)].add(source_key(r))
            # Parent metadata can have no history (e.g. superseded vsearch RC03).
            variation = r['scenario'].split('/')[-1].split('~')[0]
            parent_lookup[(r['case'], variation)].add(source_key(r))
    rc19_receipts = []; unmatched = []
    selected_hashes = {}
    for p in sorted((RAW/'results_search/rc19/carla').glob('*/selected.json')):
        selected_hashes[str(p.relative_to(RAW))] = sha(p)
        for c in json.loads(p.read_text()):
            lineage = c.get('rc19')
            if not lineage:
                continue
            child_key = 'teammate_rcx|RC19:'+c['history_id']
            if child_key not in base.parent:
                continue
            parents = parent_lookup[(lineage['base_rc'].upper(), lineage['anchor'])]
            record = {'child': child_key, 'parent_case': lineage['base_rc'].upper(),
                      'anchor': lineage['anchor'], 'parents': sorted(parents)}
            rc19_receipts.append(record)
            if not parents:
                unmatched.append(record)
            for parent in parents:
                connect(child_key, parent, 'rc19_source_anchor')
    # Deduplicate repeated policy references to the same provenance edge.
    edges = [json.loads(x) for x in sorted({json.dumps(e, sort_keys=True) for e in edges})]
    rc19_receipts = [json.loads(x) for x in sorted({json.dumps(e, sort_keys=True) for e in rc19_receipts})]
    unmatched = [json.loads(x) for x in sorted({json.dumps(e, sort_keys=True) for e in unmatched})]
    spec = json.loads((DATA/'feature_spec.json').read_text())
    out = BULK/'group_audit_v1'; out.mkdir(parents=True, exist_ok=True)
    fingerprints = []
    for number, folder in enumerate(sorted((BULK/'sequences_v1').glob('teammate_rcx__*'))):
        metas = json.loads((folder/'runs.json').read_text())
        seq = {name: np.load(folder/(name+'.npy'), mmap_mode='r') for name in
               ['t','ego','action','actors_free','actor_free_visible','actor_free_new','policy_obs','policy_obs_valid']}
        causal = BULK/'causal_state_v1'/folder.name
        seq.update({name: np.load(causal/(name+'.npy'), mmap_mode='r') for name in
                    ['state','state_valid','state_age_frames']})
        for meta in metas:
            r = run_by_id[meta['run_id']]
            start = meta['start']; end = start+meta['length']
            arrays = {k: a[start:end] for k, a in seq.items()}
            q = meta['decision_step']-1
            if q < 0:
                continue
            hashes = {}
            for horizon in HORIZONS:
                name = 'full' if horizon is None else str(horizon)
                for quant, label in [(1e-6, 'fine'), (1e-3, 'coarse')]:
                    hashes[name+':'+label] = canonical_prefix(arrays, q, r['engine'],
                        spec['policy_obs_columns'][r['case']], horizon, quant)
            hashes['full:without_controller'] = canonical_prefix(arrays, q, r['engine'],
                spec['policy_obs_columns'][r['case']], include_controller=False)
            fingerprints.append({'run_id': r['run_id'], 'source_group': source_key(r),
                'history_id': r['history_id'], 'case': r['case'], 'upstream_split': r['split'],
                'query_tick': q, 'hashes': hashes})
        print(json.dumps({'group_audit_shards': number+1, 'runs': len(fingerprints)}), flush=True)
    dump(out/'fingerprints.json', fingerprints)
    dump(out/'provenance_edges.json', edges)
    dump(out/'rc19_lineage.json', rc19_receipts)
    audits = {}
    for mode in fingerprints[0]['hashes']:
        graph = Components(nodes)
        for e in edges:
            graph.join(e['a'], e['b'])
        seen = {}; members = collections.defaultdict(list)
        for f in fingerprints:
            key = f['hashes'][mode]
            if key is None:
                continue
            if key in seen:
                graph.join(f['source_group'], seen[key])
            seen[key] = f['source_group']
            members[key].append(f)
        groups = graph.groups()
        crossing = [v for v in members.values() if len({f['upstream_split'] for f in v})>1]
        audits[mode] = {'components': len(groups), 'largest_source_group_component': max(map(len,groups)),
            'distinct_fingerprints': len(members), 'covered_runs': sum(map(len,members.values())),
            'cross_upstream_split_fingerprints': len(crossing),
            'cross_upstream_split_runs': sum(map(len,crossing)),
            'multi_history_fingerprints': sum(len({f['history_id'] for f in v})>1 for v in members.values())}
        dump(out/('components_'+mode.replace(':','_')+'.json'), groups)
    report = {'status': 'INITIAL_QUERY_PROVENANCE_AND_EQUIVALENCE_AUDITED_NOT_TRAINING_RELEASE',
        'source_runs': len(runs), 'source_groups': len(nodes), 'provenance_components': len(base.groups()),
        'sequence_prefixes': len(fingerprints), 'rc19_links': rc19_receipts,
        'rc19_missing_parent_metadata': unmatched, 'fingerprint_audits': audits,
        'limitations': ['Quantized equality is a candidate diagnostic; near neighbours across rounding boundaries remain to be checked.',
            'Short-context equality is not full-history equality; per-context graphs remain separate.',
            'Shifted-window overlaps, earlier coursework sources and policy-transfer exclusions remain to be qualified.',
            'Existing upstream splits are retrospective; no fresh-confirmation claim.'],
        'training_release': False, 'labels_used_to_group': False,
        'source_code_sha256': sha(Path(__file__)), 'source_metadata_sha256': sha(DATA/'runs.jsonl.gz'),
        'lineage_sources_sha256': selected_hashes,
        'outputs': {p.name: sha(p) for p in sorted(out.glob('*.json'))}}
    dump(REPORT/'GROUP_AUDIT.json', report)
    print(json.dumps({k:v for k,v in report.items() if k not in ['outputs','rc19_links','lineage_sources_sha256']},indent=2))


if __name__ == '__main__':
    main()
