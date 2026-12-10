"""Physical-feedback replay gate for the two-decision wrapper and cadence."""
import copy
import numpy as np
from course_successor_learning.common import ROOT,read,write,sha,trace
from course_transfer.adapter import Adapter
from .core_data import BASE,WORLD,CONFIG
from .two_decision import TwoDecisionSelector,TwoDecisionSuccessor,history,policy_factory


def replay(path, fixed=None):
    job=read(path/'job.json')['job'];cfg=read(CONFIG)
    descriptor=job['policy'] if fixed is None else dict(family='TWO_DECISION',parameters=dict(
        selected='cue/BR',continuation_override=fixed,library=cfg['library']))
    a=Adapter(dict(job,policy=dict(family='B',parameters={})),read(path/'physics.json'))
    a.policy=policy_factory(descriptor,job['ego_speed_kmh']/3.6)
    selector=a.policy
    a.successor=TwoDecisionSuccessor(dict(job,policy=descriptor))
    maxima=dict(request=0.,control=0.,memory=0.,queue=0.)
    rows=trace(path)
    for row in rows:
        request,command,info=a.step(row['pre_time_s'],row['observation'])
        original=row['control_info']['ego'];pending=original['queue']
        target=original.get('raw_request') or (pending[-1]['request'] if pending else original['request'])
        maxima['request']=max(maxima['request'],*[abs(request[k]-target[k]) for k in ['ax','target_d']])
        maxima['control']=max(maxima['control'],*[abs(command[k]-row['applied']['ego'][k]) for k in ['throttle','brake','steer']])
        assert len(a.pending)==len(pending)
        for x,y in zip(a.pending,pending):
            maxima['queue']=max(maxima['queue'],abs(x['apply_s']-y['apply_s']),abs(x['generated_s']-y['generated_s']),
                                *[abs(x['request'][k]-y['request'][k]) for k in ['ax','target_d']])
        if info:maxima['memory']=max(maxima['memory'],*[abs(info[k]-original[k]) for k in ['filtered_ax','integral']])
        assert a.query==row['policy_state']['query']
    assert max(maxima.values())<=1e-9,maxima
    assert a.successor.second_done and selector.second is not None
    return dict(tag=path.name,frames=len(rows),maximum_errors=maxima,pass_=True,
        trace_sha256=sha(path/'trace.jsonl.gz'),initial=selector.selected,successor=selector.second)


def gate():
    cfg=read(CONFIG);meta=read(WORLD/'train_data.json');records=[]
    for context in ['s2pt00_occupied','s2pt00_open']:
        for policy in cfg['aggregation']['continuation_library']:
            r=next(r for r in meta['records'] if r['context']==context and r['policy']==policy and r['horizon_s']==1.)
            records.append(replay(WORLD/'runs'/r['tag'],policy))
            print('TWO_DECISION_REPLAY',context,policy,flush=True)
    # The cue dataset must match the deployed clock exactly, including off-grid cues.
    with np.load(str(BASE/'core_histories.npz'),allow_pickle=False) as arrays:
        for c in read(BASE/'CORE_DATASET.json')['records']:
            splitmeta=read(WORLD/(c['split']+'_data.json'))
            p=next(p for p in splitmeta['profiles'] if p['context']==c['context'] and p['horizon_s']==0.)
            path=WORLD/'runs'/p['anchor'];q=read(path/'reference.json')['original_query_s']
            x,times=history(trace(path),q,q)
            assert np.array_equal(x,arrays[c['context']]),c['context']
    out=BASE/'EXTENSION_REPLAY_GATE.json';assert not out.exists()
    write(out,dict(pass_=True,records=records,frames=sum(r['frames'] for r in records),cue_history_parity=True))


if __name__=='__main__':gate()
