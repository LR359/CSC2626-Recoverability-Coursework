"""Evaluate previously TRAIN-chosen controls on complete DEVELOPMENT references.

No control is chosen on DEVELOPMENT; this is exploratory reference-based
headroom analysis, not confirmation or a learned-selector outcome.
"""
import collections
import math
from pathlib import Path
import statistics
import time

from .common import ROOT,BULK,REPORT,dump,sha
from .course_core_preflight import read

TARGET=REPORT/'COURSE_INITIAL_DEVELOPMENT_FIXED_CONTROLS_V1.json'


def pick(entries,candidates):
    assert set(candidates)<=set(entries),'A frozen candidate is absent'
    valid=[p for p in sorted(candidates) if entries[p]['status']=='SUPPORTED']
    if not valid:return None
    name=max(valid,key=lambda p:entries[p]['worst_world_progress_m'])
    return dict(policy=name,progress_m=entries[name]['worst_world_progress_m'])


def score(rows,candidates):
    items=[]
    for row in rows:
        oracle=pick(row['entries'],list(row['entries']))
        chosen=pick(row['entries'],candidates)
        gap=oracle['progress_m']-chosen['progress_m'] if oracle and chosen else None
        assert gap is None or gap>=-1e-9
        items.append(dict(context=row['context'],base_group=row['base_group'],selected=chosen,
                          best_verified_supported=oracle,progress_gap_m=gap,
                          unresolved_candidates=sum(e['status']=='UNRESOLVED' for e in row['entries'].values())))
    by_group=collections.defaultdict(list)
    for item in items:
        if item['progress_gap_m'] is not None:by_group[item['base_group']].append(item['progress_gap_m'])
    group_means={g:statistics.mean(v) for g,v in by_group.items()}
    return dict(candidates=list(candidates),charged_reference_checks=len(candidates),contexts=len(items),
                independent_base_groups=len({r['base_group'] for r in rows}),
                accepted_contexts=sum(r['selected'] is not None for r in items),
                contexts_with_any_verified_support=sum(r['best_verified_supported'] is not None for r in items),
                common_support_contexts=sum(r['progress_gap_m'] is not None for r in items),
                mean_group_progress_gap_m=statistics.mean(group_means.values()) if group_means else None,
                per_group_progress_gap_m=group_means,
                positive_gap_contexts=sum(r['progress_gap_m'] is not None and r['progress_gap_m']>1e-6 for r in items),
                context_results=items)


def main():
    assert not TARGET.exists()
    controls_path=REPORT/'COURSE_INITIAL_TRAIN_STRONG_CONTROLS_FULL02.json';controls=read(controls_path)
    assert controls['status']=='TRAIN_ONLY_STRONG_FIXED_CONTROL_DIAGNOSTIC' and not controls['heldout_accessed']
    headroom_path=ROOT/controls['source'];assert sha(headroom_path)==controls['source_sha256']
    headroom=read(headroom_path);train_path=Path(headroom['source_table'])
    assert sha(train_path)==headroom['source_table_sha256'];train=read(train_path)
    dev_path=BULK/'course_development_profiles_v1/full01.json';dev=read(dev_path)
    closure=REPORT/'COURSE_COMPLETE_DEVELOPMENT_CLOSURE_V1.json'
    assert read(closure)['status']=='PASS_ALL_2304_ASSIGNED_DEVELOPMENT_EVIDENCE_BINDINGS'
    assert dev['status']=='COMPLETE_DEVELOPMENT_REFERENCE_ACCOUNTING' and not any(dev['pending'].values())
    sources={str(p):sha(p) for p in [Path(__file__),controls_path,headroom_path,train_path,dev_path,closure]}
    for table in [train,dev]:
        for path,h in table['sources'].items():assert sha(path)==h,path
    programs=collections.defaultdict(set)
    for p in train['profiles']:
        assert p['split']=='train' and p['query_kind']=='initial'
        for e in p['entries']:programs[p['family'],e['policy_name']].add(e['program_key'])
    rows=[]
    for p in dev['profiles']:
        assert p['split']=='development'
        if p['query_kind']!='initial':continue
        assert sha(p['context_audit'])==p['context_audit_sha256']
        entries={};family=p['family'];base=BULK/('course_motorway_bank_v1/runs' if family=='motorway' else 'course_pedestrian_bank_v1/B04/runs')
        for e in p['entries']:
            assert programs[family,e['policy_name']]=={e['program_key']},'Same policy name has different executable definition'
            progress={}
            for v in e['evidence']:
                path=base/v['tag'];prov=path/'bank_provenance.json'
                assert sha(prov)==v['provenance_sha256'];receipt=read(prov)
                reference=path/('reference.json' if family=='motorway' else 'qualification.json')
                field='reference_sha256' if family=='motorway' else 'qualification_sha256'
                assert sha(reference)==receipt[field]
                value=read(reference)['progress_m'];assert math.isfinite(value)
                progress[v['world']]=value;sources[str(prov)]=sha(prov);sources[str(reference)]=sha(reference)
            assert set(progress)==set(e['worlds']) and len(progress)==len(e['evidence'])
            entries[e['policy_name']]=dict(status=e['status'] if p['public_history_qualified'] else 'UNRESOLVED',
                worst_world_progress_m=min(progress.values()),progress_by_world_m=progress,
                program_key=e['program_key'],margin_valid=e['margin_valid'])
        rows.append(dict(family=family,context=p['id'],base_group=p['base_group'],entries=entries))
    results={}
    for family in ('motorway','pedestrian'):
        rr=[r for r in rows if r['family']==family];assert len(rr)==16
        choices={
            'train_chosen_fixed':controls[family]['posthoc_best_full_coverage_fixed']['candidates'],
            'train_chosen_static_three':controls[family]['posthoc_best_full_coverage_static_shortlist']['candidates'],
            'earlier_named_shortlist':controls[family]['earlier_named_shortlist']['candidates']}
        results[family]={name:score(rr,candidates) for name,candidates in choices.items()}
    for p,h in sources.items():assert sha(p)==h,p
    report=dict(status='COMPLETE_TRAIN_CHOSEN_CONTROLS_ON_DEVELOPMENT_REFERENCE_BANK',created_unix=time.time(),
                sources=sources,results=results,records=rows,control_selected_on_development=False,
                confirmation_accessed=False,scientific_fit_credit=0,learned_models_evaluated=0,
                scope='Exploratory development evaluation of earlier TRAIN-chosen controls, with executable program identity checked. Reference screening and best-known-supported progress use complete references and are not learned selection. Conditional progress, abstention and unknown coverage are separate; the benchmark is limited to tested policies/worlds.')
    dump(TARGET,report)
    print({f:{n:{k:v for k,v in item.items() if k not in ('context_results','per_group_progress_gap_m')} for n,item in rs.items()} for f,rs in results.items()},flush=True)


if __name__=='__main__':main()
