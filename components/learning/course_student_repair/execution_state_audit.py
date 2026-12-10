"""Read-only TRAIN audit of known execution state omitted from student inputs."""
import collections
import hashlib
import json
import numpy as np
from .common import BASE, OLD, read, write, sha, trace


def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def main():
    dataset=read(OLD/'AGGREGATION_DATASET.json');records=[]
    with np.load(OLD/'aggregation_histories.npz') as arrays:
        for r in dataset['records']:
            assert r['split']=='train'
            if not r['has_successor']:continue
            path=OLD/'runs'/r['anchor'];rows=trace(path);end=r['sample_times'][-1]
            ref=read(path/'reference.json');query=ref['original_query_s']
            before=[x for x in rows if query-1e-8<=x['pre_time_s']<end-1e-8]
            assert len(before)==50
            plans={e['plan'] for e in read(path/'events.json') if e['event']=='student_plan_commitment'}
            assert len(plans)==1
            last=before[-1];ego=last['control_info']['ego'];state=dict(plan=next(iter(plans)),policy_state=last['policy_state'],queue=ego.get('queue',[]),raw_request=ego.get('raw_request'))
            records.append(dict(id=r['id'],model=next(iter(r['targets'])),target=next(iter(r['targets'].values())),group=r['group'],context=r['context'],
                input_sha256=hashlib.sha256(arrays[r['id']].tobytes()).hexdigest(),execution_state_sha256=signature(state),execution_state=state,
                initial_plan=state['plan'],predecision_policy_state=state['policy_state'],queue_sha256=signature(state['queue']),
                pending_requests=len(state['queue']),last_predecision_time_s=last['pre_time_s'],decision_time_s=end,
                held_ticks=sum(x['control_info']['ego'].get('held_query_entry',False) for x in before),prefix_ticks=len(before),trace_sha256=sha(path/'trace.jsonl.gz')))
            if len(records)%12==0:print('Audited',len(records),'TRAIN executions',flush=True)
    groups=collections.defaultdict(list)
    for r in records:groups[r['input_sha256']].append(r)
    aliases=[]
    for h,rs in groups.items():
        aliases.append(dict(input_sha256=h,assignments=len(rs),models=sorted({r['model'] for r in rs}),plans=sorted({r['initial_plan'] for r in rs}),
            execution_states=len({r['execution_state_sha256'] for r in rs}),queues=len({r['queue_sha256'] for r in rs}),
            positive_targets=sorted({r['target'] for r in rs if r['target'] is not None})))
    within=collections.defaultdict(list)
    for r in records:within[(r['model'],r['input_sha256'])].append(r)
    result=dict(source_sha256=sha(__file__),scope='TRAIN only, read-only diagnostic after fitting; no new feature or target introduced.',records=records,input_classes=aliases,
        assigned=len(records),distinct_inputs=len(groups),fully_held=sum(r['held_ticks']==r['prefix_ticks'] for r in records),
        mixed_plan_input_classes=sum(len(g['plans'])>1 for g in aliases),mixed_execution_state_input_classes=sum(g['execution_states']>1 for g in aliases),
        within_model_conflicting_positive_classes=sum(len({r['target'] for r in rs if r['target'] is not None})>1 for rs in within.values()),
        within_model_mixed_execution_state_classes=sum(len({r['execution_state_sha256'] for r in rs})>1 for rs in within.values()),
        interpretation='Across-model aliasing, if present, does not establish unobservability for one fixed student: its own weights and initial decision are available to its runtime. A causal replay or explicit plan/queue/phase input could expose known execution state. No same-model contradictory positive labels were assumed. Exact state reported one tick before the second decision, avoiding contamination by its reset.')
    write(BASE/'EXECUTION_STATE_AUDIT.json',result)
    print({k:v for k,v in result.items() if k not in ['records','input_classes']},flush=True)


if __name__=='__main__':main()
