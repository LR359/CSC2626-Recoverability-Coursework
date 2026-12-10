"""Outcome-blind nested TRAIN component selection for all 18 scaling fits."""
import collections
import hashlib
import json
import math
from pathlib import Path
import time

from .common import ROOT, BULK, REPORT, dump, sha

CONFIG=ROOT/'configs/mission22_full/data_scaling_v1.json'
OUT=BULK/'data_scaling_v1'
REG=REPORT/'DATA_SCALING_SELECTION_REGISTRATION_V1.json'


def read(path):return json.loads(Path(path).read_text())


def component_order(groups,seed):
    """Coverage first, then stable random order; only IDs and source/case names."""
    rank=lambda c:hashlib.sha256(f'{seed}\0{c}'.encode()).hexdigest()
    remaining=set(groups);uncovered=set().union(*groups.values());order=[]
    while uncovered:
        chosen=min(remaining,key=lambda c:(-len(groups[c]&uncovered),rank(c),c))
        assert groups[chosen]&uncovered
        order.append(chosen);uncovered-=groups[chosen];remaining.remove(chosen)
    coverage=len(order)
    order+=sorted(remaining,key=lambda c:(rank(c),c))
    return order,coverage


def prepare():
    assert not OUT.exists() and not REG.exists(),'Preserve data scaling registration'
    config=read(CONFIG)
    paths=[BULK/p for p in ['split_candidates_v2/runs.json','program_sampling_v2/runs.json',
        'anchor_sampling_v1/runs.json','trajectory_native_units_v1/RECEIPT.json',
        'trajectory_native_units_v1/runs.json','direct_archive_v1/cache/RECEIPT.json',
        'direct_archive_v1/cache/profiles.json','normalization_v1/archive.json']]
    sources=[CONFIG,Path(__file__),*paths,REPORT/'DIRECT_ARCHIVE_REGISTRATION_V1.json',
             REPORT/'FULL_WORLD_REGISTRATION_V1.json']
    assert all(p.exists() for p in sources)
    registration=dict(status='REGISTERED_BEFORE_SUBSET_GENERATION',config=config,
        sources={str(p):sha(p) for p in sources},created_unix=time.time(),
        selection_uses_outcomes=False,substantive_fits=18,scientific_fit_credit=0,training_released=False)
    dump(REG,registration);OUT.mkdir()
    split={r['run_id']:r for r in read(paths[0])}
    rows=read(paths[1]);groups=collections.defaultdict(set)
    for r in rows:
        a=split[r['run_id']]
        assert a['split_candidate']=='train' and a['has_sequence']
        assert a['component_id']==r['component_id']
        groups[r['component_id']].add(r['engine']+':'+r['case'])
    allowed={rid for rid,r in split.items() if r['split_candidate']=='train' and r['has_sequence']}
    assert allowed=={r['run_id'] for r in rows}==set(read(BULK/'normalization_v1/archive.json')['training_runs'])
    order,coverage=component_order(groups,config['subset_seed'])
    strata=set.union(*groups.values());profiles=read(BULK/'direct_archive_v1/cache/profiles.json')
    source_counts=collections.Counter(r['engine']+':'+r['case'] for r in rows)
    manifests={};previous=set()
    for fraction in config['fractions']:
        count=math.ceil(len(order)*fraction);assert count>=coverage
        selected=set(order[:count]);assert previous<=selected;previous=selected
        ids=sorted(r['run_id'] for r in rows if r['component_id'] in selected)
        members=sorted(rid for rid,r in split.items() if r['component_id'] in selected)
        assert all(split[rid]['split_candidate']=='train' for rid in members)
        selected_strata=set.union(*(groups[c] for c in selected));assert selected_strata==strata
        name=f'p{round(fraction*100):02d}'
        document=dict(name=name,requested_fraction=fraction,full_components=len(order),
            selected_components=sorted(selected),actual_group_fraction=len(selected)/len(order),
            eligible_trajectory_runs=ids,all_linked_train_members=members,
            source_case_run_counts=dict(collections.Counter(r['engine']+':'+r['case'] for r in rows if r['component_id'] in selected)),
            training_profile_indices=[i for i,p in enumerate(profiles) if p['split']=='train' and p['component_id'] in selected],
            source_case_coverage=sorted(selected_strata),registration_sha256=sha(REG),
            label_values_used=False,held_groups_selected=False)
        path=OUT/'subsets'/f'{name}.json';dump(path,document)
        manifests[name]=dict(path=str(path),sha256=sha(path),groups=len(selected),
            trajectories=len(ids),linked_members=len(members),profiles=len(document['training_profile_indices']),actual_fraction=document['actual_group_fraction'])
    dump(OUT/'COMPONENT_ORDER.json',dict(order=order,coverage_prefix_count=coverage,full_source_case_counts=dict(source_counts)))
    report=dict(status='ALL_THREE_NESTED_SUBSETS_PREPARED_NORMALIZATION_PENDING',
        full_components=len(order),full_training_trajectories=len(allowed),source_case_strata=len(strata),
        coverage_prefix_components=coverage,subsets=manifests,registration_sha256=sha(REG),
        order_sha256=sha(OUT/'COMPONENT_ORDER.json'),scientific_fit_credit=0,training_released=False,
        jobs=[dict(id=f'{name}_{arm}_{seed}',subset=name,arm=arm,seed=seed) for name in manifests for arm in config['arms'] for seed in config['seeds']])
    dump(OUT/'SELECTION.json',report);dump(REPORT/'DATA_SCALING_SELECTION_V1.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='jobs'},indent=2))


if __name__=='__main__':prepare()
