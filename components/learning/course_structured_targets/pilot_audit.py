"""Development-only causal feature extraction, exact replay and headroom gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .pilot_common import ROOT, BASE, read, write, sha, trace, verify
from course_decision_value.baselines import fit, summarize


def cue_features(obs, query_index, plan_index, horizon):
    # All 99 inputs have already passed the original public-observation contract.
    x=np.asarray(obs[query_index],float)
    assert len(x)==99 and np.isfinite(x).all()
    return np.r_[x,float(plan_index==0),float(plan_index==1),horizon/2.].tolist()


def profile_audit(jobs):
    from course_post_action.analyze import prefix_hash
    from course_post_action.analyze import timing_audit
    from course_successor_learning.prefix_validity import inspect_anchor
    from course_successor_students.aggregation import prefix_flags
    from course_comparison.data import features
    anchor=next(j for j in jobs if j['mission20']['action']=='B')
    path=BASE/'runs'/anchor['tag'];rows=trace(path);r=read(path/'reference.json');p=read(path/'provenance.json')
    event=p['replay']['event'];end=event['time_s'];query=r['original_query_s'];meta=anchor['mission20']
    timing=timing_audit(rows,event,query)
    assert timing['observed_after_application_s']>=anchor['post_action_observation_s']-1e-8
    flags=prefix_flags(inspect_anchor(path),end)
    digest=prefix_hash(rows,end);outcomes=[];valid_initial=True
    for job in jobs:
        child=BASE/'runs'/job['tag'];pr=read(child/'provenance.json');ref=read(child/'reference.json')
        assert read(child/'job.json')['job']==job
        for name in ['job','trace','reference']:
            filename={'job':'job.json','trace':'trace.jsonl.gz','reference':'reference.json'}[name]
            assert sha(child/filename)==pr[name+'_sha256']
        assert pr['registration_sha256']==sha(BASE/'REGISTRATION.json')
        assert pr['replay']['frames']==1400 and max(pr['replay']['maximum_errors'].values())<=1e-9
        assert pr['command_barrier']['pending']==pr['command_barrier']['extra_ticks']==0
        cr=rows if job==anchor else trace(child)
        aligned=prefix_hash(cr,end)==digest and pr['replay']['event']['time_s']==end and ref['original_query_s']==query
        assert aligned,job['tag']
        valid_initial &= pr['initial_acceleration_max']<=20.
        qualified=bool(ref['resolved'] and flags['physical_valid'] and flags['safety_valid'] and pr['initial_acceleration_max']<=20.)
        outcomes.append(dict(action=meta['action'] if job==anchor else job['mission20']['action'], tag=job['tag'],qualified=qualified,
            status=ref['status'] if qualified else 'UNRESOLVED',physical_status=ref['status'],raw_margin=ref['margin'],progress_m=ref['progress_m'],
            contact=ref['ego_contact'],components=ref['components'],reference_sha256=sha(child/'reference.json'),trace_sha256=sha(child/'trace.jsonl.gz'),aligned=aligned))
    qindex=round(query/.02);assert abs(rows[qindex]['pre_time_s']-query)<1e-8
    public=features(rows[qindex]['observation'],.65)[0]
    result=dict(id=meta['profile'],group=anchor['course_group']['id'],split=meta['split'],plan_index=meta['plan_index'],
        public_features=cue_features([public],0,meta['plan_index'],end-query)+[anchor['observation_delay']],feature_timestamp_s=query,decision_s=end,
        outcomes=outcomes,timing=timing,prefix_validity=flags,prefix_sha256=digest,valid_initial=valid_initial)
    print('PROFILE',meta['profile'],sum(o['qualified'] for o in outcomes),sum(o['status']=='SUPPORTED' for o in outcomes),flush=True)
    return result


def readiness(profiles, evaluation, cfg):
    outcomes=[o for p in profiles for o in p['outcomes']]
    required=cfg['primary_gate'];validation=[p for p in profiles if p['split']=='validation']
    technical=dict(all_assigned=len(outcomes)==required['technical_completion'],
        all_exact_prefixes=all(o['aligned'] for o in outcomes),
        all_post_action_timing=all(p['timing']['post_action_pass'] for p in profiles),
        all_prefixes_valid=all(p['prefix_validity']['physical_valid'] and p['prefix_validity']['safety_valid'] and p['valid_initial'] for p in profiles),
        resolved_fraction=sum(o['qualified'] for o in outcomes)/len(outcomes))
    technical_pass=all(v for k,v in technical.items() if k!='resolved_fraction') and technical['resolved_fraction']>=required['minimum_resolved_fraction']
    groups={p['group'] for p in validation}
    coverage=all(r['complete'] and r['oracle']['supported'] and all(v['supported'] for v in r['methods'].values()) for r in evaluation['rows'])
    methods={}
    for name,s in evaluation['summary'].items():
        methods[name]=bool(set(s['group_regret'])==groups and all(v>=required['minimum_group_mean_regret_m'] for v in s['group_regret'].values()) and s['regret_states_above_1m']>=required['minimum_regret_states'])
    go=technical_pass and coverage and all(methods.values())
    return dict(technical=technical,technical_pass=technical_pass,complete_validation_coverage=coverage,method_headroom_pass=methods,
                proceed_to_learning=go,decision='GO_SEPARATE_LEARNING_REGISTRATION' if go else 'NO_GO_FOR_LEARNING_ON_THIS_PANEL')


def physical(preflight=False):
    cfg=verify();jobs=read(BASE/'JOBS.json')
    if preflight:jobs=jobs[:48]
    assert all((BASE/'runs'/j['tag']/'provenance.json').exists() for j in jobs)
    batches=[jobs[i:i+12] for i in range(0,len(jobs),12)]
    with ProcessPoolExecutor(max_workers=4) as pool:profiles=list(pool.map(profile_audit,batches))
    if preflight:
        assert all(p['timing']['post_action_pass'] and p['prefix_validity']['physical_valid'] and p['prefix_validity']['safety_valid'] for p in profiles)
        write(BASE/'PREFLIGHT_VERIFICATION.json',dict(pass_=True,profiles=profiles,replayed_ticks=len(jobs)*1400));return
    train=[p for p in profiles if p['split']=='train'];validation=[p for p in profiles if p['split']=='validation']
    model=fit(train,cfg['actions']);ev=summarize(validation,model,cfg['actions'])
    result=dict(scope='New development-only headroom pilot; no trained world models or confirmation outcomes.',registration_sha256=sha(BASE/'REGISTRATION.json'),
        complete=True,assigned=len(jobs),replayed_ticks=1400*len(jobs),profiles=profiles,baseline=model,train=summarize(train,model,cfg['actions']),validation=ev,
        gate=readiness(profiles,ev,cfg))
    write(BASE/'RESULTS.json',result);print('GATE',result['gate'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['preflight','physical']);args=parser.parse_args()
    physical(args.stage=='preflight')
