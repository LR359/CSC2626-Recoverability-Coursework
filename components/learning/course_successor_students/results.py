"""All-assigned outcomes and paired independent-base-group uncertainty."""
import collections
import numpy as np
from course_successor_learning.common import ROOT,read,write,sha
from .core_data import BASE,CONFIG


def collect(phase,require_complete=True):
    jobs=read(BASE/(phase.upper()+'_V2_JOBS.json'));rows=[];missing=[]
    for job in jobs:
        path=BASE/'runs'/job['tag']
        if not (path/'student_provenance.json').exists():
            missing.append(job['tag']);continue
        ref=read(path/'reference.json');proven=read(path/'student_provenance.json')
        assert sha(path/'job.json')==proven['job_sha256']
        assert sha(path/'trace.jsonl.gz')==proven['trace_sha256']
        events=read(path/'events.json');exp=job['student_experiment']
        initial=next((e['plan'] for e in events if e['event']=='student_plan_commitment'),None)
        second=next((e.get('selected') for e in events if e.get('trigger')=='student_observed_successor'),None)
        execution=read(path/'execution.json')
        complete=execution['frames']==1400 and ref['horizon_end_s']==28.
        qualified=bool(ref['resolved'] and proven['initial_acceleration_max']<=20. and complete and proven['replay']['pass_'])
        rows.append(dict(tag=job['tag'],phase=phase,arm=exp['arm'],seed=exp['seed'],
            group=job['course_group']['id'],context=job['course_group']['context'],
            status=ref['status'],qualified=qualified,supported=bool(qualified and ref['margin']>=0),
            refuted=bool(qualified and ref['margin']<0),contact=ref['ego_contact'],progress_m=ref['progress_m'],
            margin=ref['margin'],quality_failures=ref['quality_failures'],initial_plan=initial,continuation=second,
            simulation_seconds=execution['seconds'],execution_wall_seconds=execution['wall_seconds'],
            road_departure=ref['components']['road']<0,
            envelope_failure=ref['components']['envelope']<0,
            ego_peak_acceleration_mps2=ref['source_evaluator']['envelope']['ego']['max_norm'],
            ego_envelope_violating_samples=ref['source_evaluator']['envelope']['ego']['violating_samples'],
            clearance_failure=ref['components']['clearance']<0,
            stability_failure=ref['components']['stability']<0,
            terminal_failure=ref['components']['terminal_stability']<0 or ref['components']['terminal_spacing']<0,
            reference_sha256=sha(path/'reference.json'),provenance_sha256=sha(path/'student_provenance.json')))
    if require_complete:assert not missing,missing
    return rows,dict(assigned=len(jobs),completed=len(rows),missing=missing)


def summarize(rows):
    supported=[r for r in rows if r['supported']]
    return dict(completed=len(rows),qualified=sum(r['qualified'] for r in rows),
        supported=len(supported),refuted=sum(r['refuted'] for r in rows),unresolved=sum(not r['qualified'] for r in rows),
        contacts=sum(r['contact'] for r in rows),independent_base_groups=len({r['group'] for r in rows}),
        road_departures=sum(r.get('road_departure',False) for r in rows),
        envelope_failures=sum(r.get('envelope_failure',False) for r in rows),
        clearance_failures=sum(r.get('clearance_failure',False) for r in rows),
        stability_failures=sum(r.get('stability_failure',False) for r in rows),
        terminal_failures=sum(r.get('terminal_failure',False) for r in rows),
        simulation_seconds=sum(r.get('simulation_seconds',0.) for r in rows),
        execution_wall_seconds=sum(r.get('execution_wall_seconds',0.) for r in rows),
        supported_progress_mean_m=float(np.mean([r['progress_m'] for r in supported])) if supported else None,
        supported_progress_count=len(supported),initial_plans=dict(collections.Counter(str(r['initial_plan']) for r in rows)),
        continuations=dict(collections.Counter(str(r['continuation']) for r in rows)))


def paired(left,right):
    pairs=[]
    for l in left:
        candidate=[r for r in right if r['context']==l['context'] and (r['seed']==l['seed'] or r['seed'] is None)]
        assert len(candidate)==1,(l['tag'],len(candidate))
        pairs.append((l,candidate[0]))
    result={}
    for metric in ['supported','contact','qualified','supported_pair_progress_m']:
        grouped=collections.defaultdict(list)
        for l,r in pairs:
            if metric=='supported_pair_progress_m':
                if not (l['supported'] and r['supported']):continue
                v=l['progress_m']-r['progress_m']
            else:v=float(l[metric])-float(r[metric])
            grouped[l['group']].append(v)
        values=np.asarray([np.mean(v) for v in grouped.values()])
        if len(values)>=2:
            draws=np.random.default_rng(2026).choice(values,size=(2000,len(values)),replace=True).mean(1)
            interval=np.quantile(draws,[.025,.975]).tolist()
        else:interval=None
        result[metric]=dict(mean_difference=float(values.mean()) if len(values) else None,
            percentile_95=interval,independent_groups=len(values),paired_examples=sum(map(len,grouped.values())),
            group_differences={k:float(np.mean(v)) for k,v in grouped.items()})
    return dict(direction='left minus right',unit='Independent base group; average seeds and corridor siblings within each group before bootstrap.',
        resamples=2000,bootstrap_seed=2026,metrics=result,
        progress_condition='Progress differences use only pairs where both executions are qualified and supported; coverage reported separately.')


def build(require_complete=True):
    phases={};coverage={}
    for phase in ['core','acquisition','checks','pretest','posttest']:
        if not (BASE/(phase.upper()+'_V2_JOBS.json')).exists():
            if require_complete:raise AssertionError('Missing phase '+phase)
            continue
        phases[phase],coverage[phase]=collect(phase,require_complete)
    tables={}
    for phase,rows in phases.items():
        tables[phase]={}
        for arm in sorted({r['arm'] for r in rows}):
            subset=[r for r in rows if r['arm']==arm]
            tables[phase][arm]=dict(pooled=summarize(subset),seeds={str(s):summarize([r for r in subset if r['seed']==s]) for s in {r['seed'] for r in subset}})
    comparisons={};cfg=read(CONFIG)
    if require_complete:
        for left,right in [('equal_label_causal','full_no_propagation'),('full_causal','full_no_propagation'),
                           ('full_causal','equal_label_causal'),('reference','equal_label_causal')]:
            comparisons['core/'+left+'_minus_'+right]=paired([r for r in phases['core'] if r['arm']==left],[r for r in phases['core'] if r['arm']==right])
        for arm in [a['id'] for a in cfg['arms']]+['reference']:
            comparisons['core/'+arm+'_minus_always_B']=paired([r for r in phases['core'] if r['arm']==arm],[r for r in phases['core'] if r['arm']=='always_B'])
        for arm in [a['id'] for a in cfg['arms']]:
            comparisons['aggregation/'+arm]=paired([r for r in phases['posttest'] if r['arm']==arm],[r for r in phases['pretest'] if r['arm']==arm])
    return dict(complete=require_complete,coverage=coverage,tables=tables,paired_comparisons=comparisons,records=phases,
        analysis_source_sha256=sha(__file__),
        checkpoint_amendment_sha256=sha(ROOT/'configs/course_successor_students/execution_v2.json'),
        limitations=['One motorway scene family and six independent held-out base groups. Seeds and corridor siblings are not independent scene samples.',
            'Finite feedback-controller library and retrospective physical teacher checks. No measured online-search speedup.',
            'The reference arm is an executed student trained on exhaustive development labels, not an exhaustive oracle selecting a policy on TEST.',
            'All arms retain the same physical low-level projection. No high-level oracle execution filter.',
            'Only full causal versus full no-propagation isolates propagation in the downstream teacher panel. Equal-label causal versus full no-propagation changes both the objective and propagation.',
            'The original common-reference checkpoint selection chose update zero in nine arms; a documented pre-test amendment uses fixed 600-update endpoints.',
            'Core commitment and the two-decision extension have different authority; only pre-versus-post extension differences measure aggregation.',
            'The inherited switch resets the actuator-output hold. In 96/108 learner acquisitions, the second decision precedes any new emergency tracker update; this mostly tests early reselection under delay, not replanning after an applied evasive manoeuvre.'])


def main():
    result=build();out=BASE/'RESULTS_V2.json';assert not out.exists();write(out,result)
    lines=['# Checked teachers and learned recovery selection','',
           'All figures below are executed CARLA outcomes under the registered fixed-budget amendment.','',
           '| Phase | Arm | Qualified | Supported | Refuted | Unresolved | Contacts | Supported progress (m) |',
           '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for phase in ['core','pretest','posttest']:
        for arm,t in result['tables'][phase].items():
            r=t['pooled'];progress='—' if r['supported_progress_mean_m'] is None else '%.2f'%r['supported_progress_mean_m']
            lines.append('| %s | %s | %d/%d | %d | %d | %d | %d | %s |'%(phase,arm,r['qualified'],r['completed'],r['supported'],r['refuted'],r['unresolved'],r['contacts'],progress))
    lines+=['','Paired group-bootstrap intervals and all seed-level counts are in `RESULTS_V2.json`.','']+['- '+v for v in result['limitations']]
    (BASE/'RESULTS_V2.md').write_text('\n'.join(lines)+'\n')
    print('COMPLETE analysis',result['coverage'],flush=True)


if __name__=='__main__':main()
