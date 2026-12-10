"""Build all eight corrected profile caches without changing frozen old caches."""
import collections
import copy
import gc
import gzip
import json
from pathlib import Path

import numpy as np

from .common import BULK, DATA, REPORT, dump, sha
from .data_loading import Normalizer
from .observations import SequenceStore
from .profile_batches import NativeProfileStore, component_schema
from .native_baselines import panel_for
from .direct_archive_data import hierarchical_weights

BASE=BULK/'lineage_repair_data_v1'
OUT=BASE/'profile_cache_v2'


def read(path):return json.loads(Path(path).read_text())


class RepairedProfileStore(NativeProfileStore):
    def __init__(self,study):
        self.bulk=BULK;self.sequences=SequenceStore()
        self.normalizer=Normalizer.load(BASE/'normalization_v1'/f'{study}.json')
        self.profiles={p['history_id']:p for p in read(BASE/'profiles.json')}
        with gzip.open(DATA/'runs.jsonl.gz','rt') as stream:
            self.runs={r['run_id']:r for r in map(json.loads,stream)}
        self.schema=component_schema(self.runs)
        programs=read(BULK/'policy_programs_v1/programs.json')
        self.program_index={p['program_id']:i for i,p in enumerate(programs)}
        self.vectors=np.load(BULK/'policy_programs_v1/vectors.npy',mmap_mode='r')


def build(study):
    folder=OUT/study;assert not folder.exists(),'Preserve prior cache'
    normalizer=BASE/'normalization_v1'/f'{study}.json'
    allowed=set(read(BASE/'training_runs'/f'{study}.json'))
    assert set(read(normalizer)['training_runs'])==allowed
    roles_path=(BASE/'family_roles'/f'{study[7:]}.json' if study.startswith('family_') else BASE/'policy_roles.json')
    roles={r['run_id']:r for r in read(roles_path)}
    store=RepairedProfileStore(study)
    old_rows=read(BULK/'direct_archive_v1/cache/rows.json')
    ids=sorted({r['history_id'] for r in old_rows})
    replacements=[]
    for hid in ids:
        p=store.profiles[hid]
        training=[e for e in p['entries'] if panel_for(study,p['split_candidate'],e,roles)=='train'
            and (e['complete_continuous_margin_candidate'] or e['incomplete_upper_bound_candidate'])
            and set(e['run_ids'])<=allowed]
        if training and p['reference_run'] not in allowed:
            replacement=min(r for e in training for r in e['run_ids'])
            replacements.append(dict(history_id=hid,original=p['reference_run'],training_reference=replacement))
            p['reference_run']=replacement
    obs,policies,valid,target,pids,metadata=store.batch(ids,context_s=4.)
    programs={p['program_id']:p for p in read(BULK/'policy_programs_v1/programs.json')}
    candidate_weight=np.zeros(valid.shape,np.float32);train_allowed=np.zeros(valid.shape,bool)
    rows=[];panel_values={};checks=[]
    for i,(hid,m) in enumerate(zip(ids,metadata)):
        p=store.profiles[hid];m.update(engine=store.sequences.runs[p['reference_run']]['engine'],
                                     reference_run=p['reference_run'],study=study)
        candidates=[]
        for j,e in enumerate(p['entries']):
            if not valid[i,j]:continue
            panel=panel_for(study,p['split_candidate'],e,roles)
            eligible=p['reference_run'] in allowed and set(e['run_ids'])<=allowed
            if panel=='train' and not eligible:panel='unavailable_training_reference'
            panel_values[i,j]=panel;train_allowed[i,j]=panel=='train'
            if panel=='train':
                candidates.append(dict(family=programs[pids[i][j]]['family'],program=pids[i][j],column=j))
                checks.append(dict(history_id=hid,reference_run=p['reference_run'],run_ids=e['run_ids']))
            rows.append(dict(row_id=len(rows),history_id=hid,component_id=m['component_id'],case=m['case'],
                engine=m['engine'],program_id=pids[i][j],panel=panel,profile_index=i,candidate_index=j))
        if candidates:
            for c,w in zip(candidates,hierarchical_weights(candidates,['family','program'])):
                candidate_weight[i,c['column']]=w
    assert [(r['history_id'],r['program_id']) for r in rows]==[(r['history_id'],r['program_id']) for r in old_rows]
    # Targets and semantic descriptors are unchanged for every candidate, even
    # when its panel has moved. No removed source label is relabelled negative.
    old_folder=BULK/'direct_archive_v1/cache'
    for key,value in target.items():
        previous=np.load(old_folder/('target_'+key+'.npy'))
        np.testing.assert_array_equal(value.astype(previous.dtype),previous)
    np.testing.assert_array_equal(policies,np.load(old_folder/'policies.npy'))
    np.testing.assert_array_equal(valid,np.load(old_folder/'candidate_valid.npy'))
    names=sorted(set(panel_values.values()));lookup={n:i for i,n in enumerate(names)}
    panel_code=np.full(valid.shape,-1,np.int16)
    for key,value in panel_values.items():panel_code[key]=lookup[value]
    train=(train_allowed & (target['margin_valid']|target['upper_bound_valid'])).any(1)
    weights=np.zeros(len(ids),np.float64)
    weights[train]=hierarchical_weights([m for m,use in zip(metadata,train) if use],['engine','case','component_id'])
    assert np.isclose(weights.sum(),1.)
    arrays={**{'obs_'+k:v for k,v in obs.items()},**{'target_'+k:v for k,v in target.items()},
        'policies':policies,'candidate_valid':valid,'candidate_weight':candidate_weight,
        'train_allowed':train_allowed,'panel_code':panel_code,'train':train,'sampling_weight':weights}
    folder.mkdir(parents=True);shapes={}
    for name,value in arrays.items():
        if value.dtype.kind=='f' and name!='sampling_weight':value=value.astype(np.float32)
        assert np.isfinite(value).all(),name
        np.save(folder/(name+'.npy'),value,allow_pickle=False)
        shapes[name]=dict(shape=list(value.shape),dtype=str(value.dtype),bytes=value.nbytes)
    for name,value in [('profiles',metadata),('rows',rows),('panel_names',names),
                       ('training_reference_checks',checks),('permitted_training_runs',sorted(allowed)),
                       ('reference_replacements',replacements)]:dump(folder/(name+'.json'),value)
    sources=[Path(__file__),BASE/'profiles.json',normalizer,roles_path,
             BASE/'training_runs'/f'{study}.json',REPORT/'LINEAGE_REPAIR_NORMALIZATION_VERIFICATION_V1.json',
             Path(__file__).with_name('profile_batches.py'),Path(__file__).with_name('native_baselines.py'),
             Path(__file__).with_name('direct_archive_data.py'),old_folder/'RECEIPT.json']
    receipt=dict(status='REPAIRED_PROFILE_CACHE_BUILT_READER_QUALIFICATION_PENDING',study=study,
        profiles=len(ids),candidate_entries=len(rows),training_profiles=int(train.sum()),
        training_exact_entries=int((train_allowed & target['margin_valid']).sum()),
        training_bound_entries=int((train_allowed & target['upper_bound_valid']).sum()),
        panels=dict(collections.Counter(r['panel'] for r in rows)),reference_replacements=len(replacements),
        unchanged_original_targets_and_descriptors_exact=True,
        target_comparison="Exact after the original declared storage dtype conversion; native float64 labels unchanged",
        sources={str(p):sha(p) for p in sources},arrays=shapes,
        total_array_bytes=sum(v['bytes'] for v in shapes.values()),
        artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()},
        scientific_fit_credit=0,training_release=False)
    dump(folder/'RECEIPT.json',receipt)
    print(json.dumps({k:receipt[k] for k in ['study','profiles','candidate_entries','training_profiles','training_exact_entries','total_array_bytes']}),flush=True)
    del store,obs,target,arrays;gc.collect()
    return receipt


def main():
    assert not OUT.exists(),'Preserve prior build'
    verification=read(REPORT/'LINEAGE_REPAIR_NORMALIZATION_VERIFICATION_V1.json')
    assert verification['status']=='PASS_ALL_EIGHT_NORMALIZERS_FROM_SOURCE_OBSERVATIONS'
    assert sha(REPORT/'LINEAGE_REPAIR_NORMALIZATION_V1.json')==verification['normalizer_registration_sha256']
    results=[build(p.stem) for p in sorted((BASE/'training_runs').glob('*.json'))]
    dump(REPORT/'LINEAGE_REPAIR_PROFILE_CACHES_V2.json',dict(
        status='ALL_EIGHT_REPAIRED_PROFILE_CACHES_BUILT_READER_QUALIFICATION_PENDING',
        studies=[{k:r[k] for k in ['study','profiles','candidate_entries','training_profiles','training_exact_entries','total_array_bytes']} for r in results],
        sources={str(OUT/r['study']/'RECEIPT.json'):sha(OUT/r['study']/'RECEIPT.json') for r in results},
        training_release=False,scientific_fit_credit=0,hold_remains=True))


if __name__=='__main__':main()
