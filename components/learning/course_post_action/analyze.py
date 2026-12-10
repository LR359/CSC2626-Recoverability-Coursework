"""Independent physical timing and full-horizon readiness audit (no model fitting)."""
import collections
import hashlib
import json
import re
import numpy as np
from .common import ROOT, BASE, read, write, sha, trace, verify
from course_successor_learning.prefix_validity import inspect_anchor
from course_successor_students.aggregation import prefix_flags
from course_successor_students.two_decision import history


def without_actor_ids(value):
    if isinstance(value, dict):
        return {k:without_actor_ids(v) for k,v in value.items() if k!='id'}
    if isinstance(value, list):return [without_actor_ids(v) for v in value]
    return value


def prefix_hash(rows, end):
    """All predecision control/memory/queue and physical states; end observation.

    CARLA actor instance IDs and absolute frame counters are not physical state.
    No tolerance or missing visibility mask can hide a differing prefix here.
    """
    n=round(end/.02)
    assert abs(rows[n]['pre_time_s']-end)<1e-8
    h=hashlib.sha256()
    for r in rows[:n]:
        payload={k:r[k] for k in ['pre_time_s','post_time_s','actors','applied','control_info','observation','policy_state']}
        h.update(json.dumps(without_actor_ids(payload),sort_keys=True,allow_nan=False).encode())
    h.update(json.dumps(without_actor_ids(rows[n]['observation']),sort_keys=True,allow_nan=False).encode())
    return h.hexdigest()


def timing_audit(rows, event, query):
    end=event['time_s'];n=round(end/.02)
    prefix=[r for r in rows[:n] if r['pre_time_s']>=query-1e-8]
    active=[r for r in prefix if not r['control_info']['ego'].get('held_query_entry',False)]
    first=active[0]['pre_time_s'] if active else None
    result=dict(query_s=query,decision_s=end,decision_after_cue_s=end-query,
                first_application_s=first,scheduled_first_application_s=event['scheduled_first_application_s'],
                active_ticks=len(active),held_ticks=len(prefix)-len(active),
                observed_after_application_s=None if first is None else end-first)
    assert first==event['scheduled_first_application_s'],result
    if first is not None:
        k=round(first/.02);entry=rows[k-1]['applied']['ego']
        changes=max(abs(r['applied']['ego'][c]-entry[c]) for r in active for c in ['throttle','brake','steer'])
        before=rows[k]['observation']['ego'];after=rows[n]['observation']['ego']
        dv=after['speed_mps']-before['speed_mps'];dd=after['d_m']-before['d_m']
        continuous=all(not r['control_info']['ego'].get('held_query_entry',False) for r in rows[k:n])
        result.update(max_actuator_change=changes,speed_change_mps=dv,lateral_change_m=dd,continuous_active=continuous)
    result['post_action_pass']=bool(first is not None and end-first>=.4-1e-8 and len(active)>=20
        and result['continuous_active'] and result['max_actuator_change']>1e-6
        and max(abs(result['speed_change_mps']),abs(result['lateral_change_m']))>1e-3)
    return result


def main():
    cfg=verify();jobs=read(BASE/'JOBS.json');complete=read(BASE/'COMPLETE.json')
    assert complete['complete'] and complete['jobs_sha256']==sha(BASE/'JOBS.json')
    assert not (BASE/'RESULTS.json').exists(),'Preserve completed analyses'
    groups=collections.defaultdict(list)
    for j in jobs:groups[(j['course_group']['context'],j['timing_pilot']['plan'],j['timing_condition'])].append(j)
    records=[];receipts=[];arrays={};elapsed=[]
    for (context,plan,condition),children in groups.items():
        anchor=next(j for j in children if j['timing_pilot']['action']=='B')
        path=BASE/'runs'/anchor['tag'];rows=trace(path);prov=read(path/'provenance.json')
        event=prov['replay']['event'];end=event['time_s'];q=read(path/'reference.json')['original_query_s']
        timing=timing_audit(rows,event,q);flags=prefix_flags(inspect_anchor(path),end)
        ident=anchor['tag'].rsplit('_B',1)[0];arrays[ident],times=history(rows,q,end)
        digest=prefix_hash(rows,end);early_digest=prefix_hash(rows,q+1.)
        outcomes=[]
        for job in children:
            child=BASE/'runs'/job['tag'];p=read(child/'provenance.json');r=read(child/'reference.json')
            assert read(child/'job.json')['job']==job
            assert p['job_sha256']==sha(child/'job.json') and p['trace_sha256']==sha(child/'trace.jsonl.gz')
            assert p['reference_sha256']==sha(child/'reference.json')
            assert p['registration_sha256']==sha(BASE/'REGISTRATION.json')
            assert p['replay']['pass_'] and p['replay']['frames']==1400
            assert p['replay']['trace_sha256']==p['trace_sha256']
            assert p['command_barrier']['pending']==p['command_barrier']['extra_ticks']==0
            cr=rows if job==anchor else trace(child)
            aligned=bool(prefix_hash(cr,end)==digest and p['replay']['event']['time_s']==end and r['original_query_s']==q)
            ta=timing_audit(cr,p['replay']['event'],q)
            resolved=bool(aligned and r['resolved'] and flags['physical_valid'] and flags['safety_valid'] and p['initial_acceleration_max']<=20.)
            status=('SUPPORTED' if r['margin']>=0 else 'REFUTED') if resolved else 'UNRESOLVED'
            outcomes.append(dict(action=job['timing_pilot']['action'],tag=job['tag'],status=status,physical_status=r['status'],
                margin=r['margin'],components=r['components'],progress_m=r['progress_m'],contact=r['ego_contact'],
                aligned=aligned,post_action_pass=ta['post_action_pass'],negative_components=[k for k,v in r['components'].items() if v<0],
                reference_sha256=sha(child/'reference.json'),quality_failures=r['quality_failures']))
            log=(BASE/'logs'/(job['tag']+'.log')).read_text()
            duration=re.findall(r'^JOB_DONE '+re.escape(job['tag'])+r' ([0-9.]+)$',log,re.MULTILINE)
            assert len(duration)==1
            elapsed.append(float(duration[0]))
            receipts.append(dict(tag=job['tag'],trace_sha256=p['trace_sha256'],provenance_sha256=sha(child/'provenance.json'),reference_sha256=sha(child/'reference.json')))
        statuses=collections.Counter(o['status'] for o in outcomes)
        records.append(dict(id=ident,context=context,group=anchor['course_group']['id'],plan=plan,condition=condition,
            anchor=anchor['tag'],timing=timing,prefix=flags,prefix_sha256=digest,early_prefix_sha256=early_digest,
            sample_times=times,counts=dict(statuses),informative=statuses['SUPPORTED']>0 and statuses['REFUTED']>0,outcomes=outcomes))
        print('AUDIT',context,plan,condition,dict(statuses),timing['active_ticks'],flush=True)
    pairs=[]
    for r in [r for r in records if r['condition']=='post_action']:
        early=next(x for x in records if x['context']==r['context'] and x['plan']==r['plan'] and x['condition']=='early')
        pairs.append(dict(context=r['context'],plan=r['plan'],matched=r['early_prefix_sha256']==early['early_prefix_sha256']))
    post=[r for r in records if r['condition']=='post_action']
    mechanical=bool(all(r['timing']['post_action_pass'] and all(o['aligned'] and o['post_action_pass'] for o in r['outcomes']) for r in post) and all(p['matched'] for p in pairs))
    contexts=sorted({r['context'] for r in post})
    informative={c:any(r['informative'] for r in post if r['context']==c) for c in contexts}
    all_prefix_valid=all(r['prefix']['physical_valid'] and r['prefix']['safety_valid'] for r in post)
    resolved=all(o['physical_status']!='UNRESOLVED' for r in post for o in r['outcomes'])
    readiness=bool(mechanical and all_prefix_valid and all(informative.values()) and resolved)
    np.savez_compressed(BASE/'pilot_histories.npz',**arrays)
    result=dict(complete=True,assigned=len(jobs),independent_groups=2,contexts=4,unique_decision_states=len(records),
        replayed_ticks=1400*len(jobs),exact_continuation_prefixes=sum(o['aligned'] for r in records for o in r['outcomes']),
        mechanical_gate=mechanical,learning_readiness_gate=readiness,all_post_prefixes_valid=all_prefix_valid,
        informative_post_contexts=informative,all_post_physical_references_resolved=resolved,
        contact_executions=sum(o['contact'] for r in records for o in r['outcomes']),
        summed_execution_seconds=sum(elapsed),cost_scope='Sum of per-job simulation/qualification; excludes startup and replay, not parallel wall time or online latency.',
        condition_counts={c:dict(collections.Counter(o['status'] for r in records if r['condition']==c for o in r['outcomes'])) for c in cfg['conditions']},
        records=records,pairs=pairs,receipts=receipts,arrays_sha256=sha(BASE/'pilot_histories.npz'),
        registration_sha256=sha(BASE/'REGISTRATION.json'),analysis_source_sha256=sha(__file__),
        scope='TRAIN-only fixed-plan timing experiment. No learned student improvement, validation/test generalization, neural dynamics contribution or safety guarantee is established.')
    write(BASE/'RESULTS.json',result);render(result)
    print('MECHANICAL',mechanical,'READINESS',readiness,flush=True)


def render(r):
    lines=['# Post-action replanning pilot','',
        '**Completed: %d physical executions; mechanical gate %s; learning-readiness gate %s.**'%(r['assigned'],r['mechanical_gate'],r['learning_readiness_gate']),'',
        'This TRAIN-only paired pilot changes when the second decision is permitted. It keeps the original controller, pending queue, .65-second delay, 28-second horizon and full safety/terminal checks. Two endpoint TRAIN groups, each occupied/open, receive two fixed initial plans and all six continuation actions at both timings. These are two independent parameter groups, not 96 independent scenes.','',
        'The post-action decision is the first cue-relative 10 Hz tick at least .4 seconds after the initial emergency tracker output applies. Application is scheduled from causal release metadata and independently checked against every physical trace. Early decisions remain at cue + 1 second. The second decision still imposes the unchanged .65-second actuator hold.','',
        '## Verified results','',
        '- Exact controller replay: %s ticks.'%format(r['replayed_ticks'],','),
        '- Exact shared continuation prefixes: %d/%d.'%(r['exact_continuation_prefixes'],r['assigned']),
        '- Early/post common-prefix pairs: %d/8.'%sum(p['matched'] for p in r['pairs']),
        '- Ego-contact executions: %d.'%r['contact_executions'],
        '- Simulation/qualification cost: %.1f summed minutes; excludes startup/replay and is not parallel elapsed time.'%(r['summed_execution_seconds']/60.),'',
        '| Context | Initial plan | Timing | Decision after cue (s) | Applied-feedback ticks | Supported / refuted / unresolved | Prefix valid |',
        '|---|---|---|---:|---:|---|---|']
    for x in r['records']:
        c=x['counts'];t=x['timing'];p=x['prefix']
        lines.append('| %s | %s | %s | %.2f | %d | %d / %d / %d | %s |'%(x['context'],x['plan'],x['condition'],t['decision_after_cue_s'],t['active_ticks'],c.get('SUPPORTED',0),c.get('REFUTED',0),c.get('UNRESOLVED',0),p['physical_valid'] and p['safety_valid']))
    lines+=['','Full outcomes retain negative constraint components, margins, terminal results through the source references, prefix failures, exact hashes and per-case timing. A physical complete-trajectory result is distinguished from eligibility as a training target: an already-invalid prefix cannot become a positive example.','',
        '## Decision','',
        ('The registered engineering gate passes. This qualifies the timing contract for a separately frozen development learning experiment; it does not establish a learned-method gain.' if r['learning_readiness_gate'] else 'The registered readiness gate does not pass. Preserve all assignments and diagnose the listed failure before collecting a larger learning dataset. Do not sweep timing or relax the envelope to manufacture positive labels.'),'',
        'The experiment uses fixed initial plans and checked counterfactual continuations. It does not evaluate trained students, stochastic latent dynamics, another scene family, or raw versus filtered student policies. Earlier experiments remain unchanged.','',
        'Reproduce: `.venv-m07/bin/python -m course_post_action.register` in a fresh evidence directory, then `.venv/bin/python -m course_post_action.physical`, followed by `.venv-m07/bin/python -m course_post_action.analyze`. Registration and completed analysis are append-only. Raw traces are on the Lexar project SSD; compact evidence remains in this directory.','']
    (BASE/'INTERPRETATION.md').write_text('\n'.join(lines))

if __name__=='__main__':main()
