"""TRAIN-selected, DEVELOPMENT-scored successor controls and information audit.

Exploratory reference analysis, not learned selection or confirmation. Progress
is the logged whole-episode longitudinal displacement, compared only within a
common-prefix context. Keep abstentions, unresolved worlds and library limits.
"""
import collections
import itertools
import math
from pathlib import Path
import time

from .common import ROOT,BULK,REPORT,dump,sha
from .course_core_preflight import read
from .course_initial_development_controls_v1 import score
from .course_profile_table_v1 import aggregate
from .course_pedestrian_successor_audit_v1 import compatible_classes

TRAIN=REPORT/'COURSE_SUCCESSOR_TRAIN_CONTROLS_V1.json'
TARGET=REPORT/'COURSE_SUCCESSOR_DEVELOPMENT_CONTROLS_V1.json'


def rank(result):
    """Coverage first; conditional grouped gap second, deterministic tie break."""
    gap=result['mean_group_progress_gap_m']
    return (-result['accepted_contexts'],float('inf') if gap is None else gap,tuple(result['candidates']))


def choose(rows,k):
    names=sorted(rows[0]['entries'])
    assert all(set(r['entries'])==set(names) for r in rows)
    candidates=[score(rows,c) for c in itertools.combinations(names,k)]
    return min(candidates,key=rank),candidates


def load_rows(split):
    assert split in ('train','development')
    path=BULK/('course_profile_table_v1/full_successor01.json' if split=='train' else 'course_development_profiles_v1/full01.json')
    table=read(path)
    if split=='train':
        assert not any(table['pending_initial_contexts'].values()) and not any(table['pending_successor_banks'].values())
    else:assert not any(table['pending'].values())
    sources={str(path):sha(path)}
    for p,h in table['sources'].items():assert sha(p)==h;sources[p]=h
    rows=[];bank_records=collections.defaultdict(dict);bank_audits={}
    for profile in table['profiles']:
        assert profile['split']==split
        if profile['query_kind']!='successor':continue
        ap=Path(profile['context_audit']);assert sha(ap)==profile['context_audit_sha256'];sources[str(ap)]=sha(ap)
        audit=read(ap);bank_audits[str(ap)]=audit
        family=profile['family'];base=BULK/('course_motorway_successor_bank_v1/runs' if family=='motorway' else 'course_pedestrian_successor_bank_v1/B04/runs')
        entries={};delivered=[]
        for entry in profile['entries']:
            progress={};native_evidence=[]
            for evidence in entry['evidence']:
                folder=base/evidence['tag'];prov=folder/'successor_provenance.json'
                assert sha(prov)==evidence['provenance_sha256']==audit['provenance_sha256'][evidence['tag']]
                record=read(prov);sources[str(prov)]=sha(prov)
                remaining=folder/'remaining_reference_v1.json'
                assert sha(remaining)==evidence['remaining_reference_sha256']==record['remaining_reference_sha256']
                reference=folder/('reference.json' if family=='motorway' else 'qualification.json')
                assert sha(reference)==record['original_reference_sha256']
                sources[str(remaining)]=sha(remaining);sources[str(reference)]=sha(reference)
                r=read(remaining);original=read(reference)
                assert r['query_time_s']==record['query_s']==profile['history']['query_s']
                assert r['horizon_end_s']==28. and r['remaining_status']==record['status'] and r['remaining_margin']==record['margin']
                eligible=bool(r['eligible_for_successor_learning'])
                if family=='motorway':eligible &= audit['matched_history_controller_queue']
                assert eligible==evidence['eligible']
                assert r['remaining_status']==evidence['status'] and r['remaining_margin']==evidence['margin']
                native_evidence.append(dict(world=evidence['world'],status=r['remaining_status'],margin=r['remaining_margin'],eligible=eligible))
                value=original['progress_m'];assert math.isfinite(value);progress[evidence['world']]=value
                bank_records[str(ap)][evidence['tag']]=record
                if family=='pedestrian':
                    first=original['first_delivery_s'];delivered.append(dict(tag=evidence['tag'],world=evidence['world'],query_s=record['query_s'],first_pedestrian_delivery_s=first,
                        pedestrian_delivered_by_query=first is not None and first<=record['query_s']+1.e-8))
            reduced=aggregate(native_evidence,entry['worlds'])
            for key in ['status','classification_valid','margin_valid','margin','observed_upper_bound']:assert reduced[key]==entry[key],(profile['id'],key)
            assert set(progress)==set(entry['worlds']) and len(progress)==len(entry['evidence'])
            entries[entry['policy_name']]=dict(status=entry['status'] if profile['public_history_qualified'] else 'UNRESOLVED',
                worst_world_progress_m=min(progress.values()),progress_by_world_m=progress,program_key=entry['program_key'],margin_valid=entry['margin_valid'])
        rows.append(dict(family=family,context=profile['id'],base_group=profile['base_group'],entries=entries,
            public_history_qualified=profile['public_history_qualified'],compatible_worlds=profile.get('compatible_worlds',['native_singleton_law']),
            feedback_interval_s=profile['feedback_interval_s'],predecessor_context=profile['predecessor_context'],
            query_s=profile['history']['query_s'],pedestrian_delivery=delivered,context_audit=str(ap)))
    partitions=[]
    for path,records in sorted(bank_records.items()):
        if 'pedestrian' not in path:continue
        rr=list(records.values());worlds=sorted({r['world_id'] for r in rr});policies=sorted({r['policy_id'] for r in rr})
        classes=compatible_classes(rr,worlds,policies)
        assert classes==bank_audits[path]['compatible_world_classes']
        partitions.append(dict(bank=Path(path).stem,classes=classes,world_count=len(worlds),candidate_count=len(policies),
            physical_prefixes=len({r['audit']['successor_prefix']['physical_ego_prefix_sha256'] for r in rr})))
    assert len(rows)==128 and len(partitions)==64
    return rows,partitions,sources


def summary(rows,partitions):
    output={}
    for family in ['motorway','pedestrian']:
        rr=[r for r in rows if r['family']==family]
        output[family]=dict(contexts=len(rr),independent_groups=len({r['base_group'] for r in rr}),
            qualified_histories=sum(r['public_history_qualified'] for r in rr),
            candidate_statuses=dict(collections.Counter(e['status'] for r in rr for e in r['entries'].values())),
            supported_policy_sets=dict(collections.Counter(','.join(sorted(p for p,e in r['entries'].items() if e['status']=='SUPPORTED')) or '(none)' for r in rr)))
    ped=[r for r in rows if r['family']=='pedestrian']
    output['pedestrian_information']=dict(banks=len(partitions),class_count_distribution=dict(collections.Counter(len(p['classes']) for p in partitions)),
        world_class_size_distribution=dict(collections.Counter(len(c['worlds']) for p in partitions for c in p['classes'])),
        delivered_by_query_executions=sum(d['pedestrian_delivered_by_query'] for r in ped for d in r['pedestrian_delivery']),
        all_candidate_world_executions=sum(len(r['pedestrian_delivery']) for r in ped),
        multiple_physical_prefix_banks=sum(p['physical_prefixes']!=1 for p in partitions))
    return output


def main():
    assert not TRAIN.exists() and not TARGET.exists()
    train,parts,sources=load_rows('train');controls={};alternatives={}
    for family in ['motorway','pedestrian']:
        rr=[r for r in train if r['family']==family];controls[family]={};alternatives[family]={}
        for name,k in [('fixed',1),('static_three',3)]:
            best,all_results=choose(rr,k);controls[family][name]=best;alternatives[family][name]=all_results
    frozen=dict(status='TRAIN_ONLY_SUCCESSOR_CONTROL_SELECTION',created_unix=time.time(),sources=sources,
        source_code_sha256=sha(__file__),controls=controls,all_alternatives=alternatives,records=train,partitions=parts,
        summary=summary(train,parts),selection_rule='Maximum verified-supported context coverage, then minimum conditional equal-base-group progress gap, then lexical policy tuple.',
        development_used_for_selection=False,confirmation_accessed=False,scientific_fit_credit=0)
    dump(TRAIN,frozen)
    # Only after serializing the TRAIN choices load development outcomes.
    dev,dparts,dsources=load_rows('development');results={}
    for family in ['motorway','pedestrian']:
        rr=[r for r in dev if r['family']==family];results[family]={}
        for r in rr:
            for policy,e in r['entries'].items():
                assert {x['entries'][policy]['program_key'] for x in train if x['family']==family}=={e['program_key']}
        for name,control in controls[family].items():results[family][name]=score(rr,control['candidates'])
    output=dict(status='COMPLETE_EXPLORATORY_SUCCESSOR_FIXED_CONTROL_AND_INFORMATION_DIAGNOSTIC',created_unix=time.time(),
        sources=dict(dsources,**{str(TRAIN):sha(TRAIN),str(Path(__file__)):sha(__file__),str(ROOT/'course_mission22_full/course_initial_development_controls_v1.py'):sha(ROOT/'course_mission22_full/course_initial_development_controls_v1.py')}),
        results=results,records=dev,partitions=dparts,summary=summary(dev,dparts),
        limitations=['Six tested continuation policies per context; this is a finite-library benchmark.',
        'Initial-bank strongest pedestrian fixed control caution75 is absent from successor references; strongest initial motorway static-three includes RA_g08_d20, also absent. Complete those controls before claiming a learned advantage over the strongest known controls.',
        'Static-three uses full reference screening and best supported progress; it is not a learned selection result.',
        'Progress is original whole-episode longitudinal displacement through 28 seconds, compared within common-prefix contexts; conditional gaps never substitute for abstention coverage.',
        'First-delivery timing is retrospective reference diagnosis, never an input to the learner.',
        'TRAIN and development have already been examined; this is exploratory diagnosis, not blind confirmation.'],
        confirmation_accessed=False,learned_models_evaluated=0,scientific_fit_credit=0)
    for p,h in output['sources'].items():assert sha(p)==h,p
    dump(TARGET,output)
    print({f:{n:{k:v for k,v in r.items() if k not in ('context_results','per_group_progress_gap_m')} for n,r in rs.items()} for f,rs in results.items()},flush=True)
    print(output['summary'],flush=True)


if __name__=='__main__':main()
