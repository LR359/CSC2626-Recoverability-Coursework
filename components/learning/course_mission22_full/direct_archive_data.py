"""Cached initial-query archive inputs, preserving every evaluable candidate."""
import collections
import json
from pathlib import Path

import numpy as np

from .common import BULK, REPORT, dump, sha
from .profile_batches import NativeProfileStore

OUT = BULK / 'direct_archive_v1'


def hierarchical_weights(rows, keys):
    tree = {}
    for index, row in enumerate(rows):
        node = tree
        for key in keys:
            node = node.setdefault(row[key], {})
        node[index] = 1
    weights = []
    for index, row in enumerate(rows):
        node = tree; w = 1.
        for value in [row[k] for k in keys] + [index]:
            w /= len(node); node = node[value]
        weights.append(w)
    return np.asarray(weights, np.float64)


def prepare():
    folder = OUT / 'cache'
    if folder.exists():
        raise FileExistsError('Preserve the prepared cohort')
    store = NativeProfileStore()
    baseline_rows = json.loads((BULK / 'native_baselines_v2/archive/rows.json').read_text())
    ids = sorted({r['history_id'] for r in baseline_rows})
    observations, policies, candidate_valid, targets, pids, metadata = store.batch(ids, context_s=4.)
    programs = {p['program_id']: p for p in json.loads((BULK/'policy_programs_v1/programs.json').read_text())}
    candidate_weight = np.zeros(candidate_valid.shape, np.float32)
    flattened = []
    for i, (hid, m) in enumerate(zip(ids, metadata)):
        m['engine'] = store.sequences.runs[store.profiles[hid]['reference_run']]['engine']
        candidates = []
        for j, pid in enumerate(pids[i]):
            if candidate_valid[i, j]:
                candidates.append(dict(family=programs[pid]['family'], program=pid, column=j))
                flattened.append(dict(history_id=hid, component_id=m['component_id'], case=m['case'], engine=m['engine'],
                                      program_id=pid, panel='train' if m['split']=='train' else m['split'],
                                      profile_index=i, candidate_index=j))
        weights = hierarchical_weights(candidates, ['family', 'program'])
        for c, w in zip(candidates, weights):
            candidate_weight[i, c['column']] = w
    # Exact candidate ordering/coverage agreement with the frozen controls.
    identity = lambda r: (r['history_id'], r['program_id'], r['panel'])
    assert [identity(r) for r in flattened] == [identity(r) for r in baseline_rows]
    supervised = targets['margin_valid'].any(1) | targets['upper_bound_valid'].any(1)
    train = np.array([m['split']=='train' for m in metadata]) & supervised
    weights = np.zeros(len(metadata), np.float64)
    weights[train] = hierarchical_weights([m for m, use in zip(metadata, train) if use], ['engine', 'case', 'component_id'])
    assert abs(weights.sum()-1) < 1e-10
    folder.mkdir(parents=True)
    shapes = {}; float32_error = {}
    arrays = {**{'obs_'+k:v for k,v in observations.items()}, **{'target_'+k:v for k,v in targets.items()},
              'policies':policies,'candidate_valid':candidate_valid,'candidate_weight':candidate_weight,
              'train':train,'sampling_weight':weights}
    for key, array in arrays.items():
        if array.dtype.kind=='f' and key!='sampling_weight':
            original = array
            array = array.astype(np.float32)
            float32_error[key] = float(np.max(np.abs(original.astype(np.float64)-array.astype(np.float64))))
        assert np.isfinite(array).all(), key
        np.save(folder / (key+'.npy'), array, allow_pickle=False)
        shapes[key] = dict(shape=list(array.shape), dtype=str(array.dtype), bytes=array.nbytes)
    dump(folder/'profiles.json', metadata);dump(folder/'rows.json', flattened)
    from .native_baselines import dependencies as baseline_dependencies
    deps = baseline_dependencies()
    deps.update({str(Path(__file__)):sha(Path(__file__)), str(BULK/'native_baselines_v2/archive/rows.json'):sha(BULK/'native_baselines_v2/archive/rows.json')})
    receipt = dict(status='PREPARED_NOT_TRAINED', profiles=len(ids), candidate_entries=len(flattened),
                   training_profiles=int(train.sum()), training_margin_entries=int(targets['margin_valid'][train].sum()),
                   training_bound_entries=int(targets['upper_bound_valid'][train].sum()),
                   dependencies=deps, arrays=shapes, float32_max_conversion_error=float32_error,
                   total_array_bytes=sum(v['bytes'] for v in shapes.values()),
                   mask_policy='Native complete margins, unresolved complete numeric margins and qualified incomplete upper bounds. Unknown candidates retained in evaluation.',
                   source_contract='Native archive; no physical certification upgrade or successor labels',
                   artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()})
    dump(folder/'RECEIPT.json',receipt);dump(REPORT/'DIRECT_ARCHIVE_DATA.json',receipt)
    print(json.dumps({k:receipt[k] for k in ['status','profiles','candidate_entries','training_profiles','training_margin_entries','training_bound_entries','total_array_bytes']}))


if __name__ == '__main__':
    prepare()
