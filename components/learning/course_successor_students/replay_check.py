"""Verify that committed plans reproduce the original queued physical controller."""
import copy
from course_successor_learning.common import ROOT,read,write,trace,sha
from course_transfer.adapter import Adapter
from .runtime import PlanSelector,PlanSuccessor


def check(path,plan):
    job=read(path/'job.json')['job'];physics=read(path/'physics.json')
    library=read(ROOT/'configs/course_comparison/frozen_v1.json')['policies']
    descriptor=dict(family='PLAN_SELECTOR',parameters=dict(selected=plan,library=library))
    adapter=Adapter(job,physics);adapter.policy=PlanSelector(descriptor,job['ego_speed_kmh']/3.6)
    adapter.successor=PlanSuccessor(dict(job,policy=descriptor))
    maxima=dict(request=0.,control=0.,memory=0.,queue=0.);switches=[]
    rows=trace(path)
    for row in rows:
        request,command,info=adapter.step(row['pre_time_s'],row['observation'])
        original=row['control_info']['ego'];pending=original['queue']
        target=original.get('raw_request') or (pending[-1]['request'] if pending else original['request'])
        maxima['request']=max(maxima['request'],*[abs(request[k]-target[k]) for k in ['ax','target_d']])
        maxima['control']=max(maxima['control'],*[abs(command[k]-row['applied']['ego'][k]) for k in ['throttle','brake','steer']])
        assert len(adapter.pending)==len(pending)
        for a,b in zip(adapter.pending,pending):
            maxima['queue']=max(maxima['queue'],abs(a['apply_s']-b['apply_s']),*[abs(a['request'][k]-b['request'][k]) for k in ['ax','target_d']])
        if info:maxima['memory']=max(maxima['memory'],*[abs(info[k]-original[k]) for k in ['filtered_ax','integral']])
        assert adapter.query==row['policy_state']['query']
    assert max(maxima.values())<=1e-9,maxima
    return dict(tag=path.name,plan=plan,frames=len(rows),maximum_errors=maxima,
        trace_sha256=sha(path/'trace.jsonl.gz'),successor_events=adapter.successor.events)


def main():
    source=ROOT/'reports/course_successor_learning_v2/runs'
    cases=[('s2p00_occupied_prefix_R_anchor','cue/R'),('s2p00_occupied_prefix_BR_anchor','cue/BR'),
        ('s2p00_occupied_prefix_BR_h0p5_R','BR/h0.5/R'),('s2p00_occupied_prefix_BR_h1p0_B','BR/h1.0/B'),
        ('s2p00_open_prefix_BR_h2p0_R','BR/h2.0/R')]
    records=[check(source/tag,plan) for tag,plan in cases]
    write(ROOT/'reports/course_successor_students_v1/PLAN_REPLAY_CHECK.json',dict(pass_=True,records=records,
        frames=sum(r['frames'] for r in records),scope='Fixed plan commitments on permitted recorded feedback; no learned selector or new physical-execution claim.'))
    print('Plan runtime replay passed',sum(r['frames'] for r in records),'ticks',flush=True)


if __name__=='__main__':main()
