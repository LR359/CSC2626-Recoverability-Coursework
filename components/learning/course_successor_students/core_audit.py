"""Exact request, delay queue and tracker replay for the committed-plan runtime."""
import copy
from course_successor_learning.common import ROOT, read, write, sha, trace
from course_transfer.adapter import Adapter
from .core_data import BASE, WORLD, CONFIG
from .runtime import PlanSelector, PlanSuccessor, policy_factory


def replay(path, fixed_plan=None):
    job = read(path / 'job.json')['job']
    descriptor = job['policy']
    if fixed_plan is not None:
        descriptor = dict(family='PLAN_SELECTOR', parameters=dict(
            selected=fixed_plan, library=read(CONFIG)['library']))
    # Adapter initializes a Policy; replace it before the first tick.
    adapter = Adapter(dict(job, policy=dict(family='B', parameters={})), read(path / 'physics.json'))
    adapter.policy = policy_factory(descriptor, job['ego_speed_kmh']/3.6)
    adapter.successor = PlanSuccessor(dict(job, policy=descriptor))
    maxima = dict(request=0., control=0., memory=0., queue=0.)
    rows = trace(path)
    for row in rows:
        request, command, info = adapter.step(row['pre_time_s'], row['observation'])
        original = row['control_info']['ego']; pending = original['queue']
        target = original.get('raw_request') or (pending[-1]['request'] if pending else original['request'])
        maxima['request'] = max(maxima['request'], *[abs(request[k]-target[k]) for k in ['ax','target_d']])
        maxima['control'] = max(maxima['control'], *[abs(command[k]-row['applied']['ego'][k]) for k in ['throttle','brake','steer']])
        assert len(adapter.pending) == len(pending)
        for a,b in zip(adapter.pending,pending):
            maxima['queue'] = max(maxima['queue'], abs(a['apply_s']-b['apply_s']),
                abs(a['generated_s']-b['generated_s']), *[abs(a['request'][k]-b['request'][k]) for k in ['ax','target_d']])
        if info:
            maxima['memory'] = max(maxima['memory'], *[abs(info[k]-original[k]) for k in ['filtered_ax','integral']])
        assert adapter.query == row['policy_state']['query']
    assert max(maxima.values()) <= 1e-9, maxima
    return dict(tag=path.name, plan=fixed_plan, frames=len(rows), maximum_errors=maxima,
                trace_sha256=sha(path / 'trace.jsonl.gz'), pass_=True)


def gate():
    cfg = read(CONFIG); meta = read(WORLD / 'train_data.json')
    records = []
    for context in ['s2pt00_occupied','s2pt00_open']:
        for plan in cfg['plans']:
            parts = plan.split('/')
            candidates = [r for r in meta['records'] if r['context']==context and r['policy']==parts[-1]
                          and r['horizon_s']==(0. if parts[0]=='cue' else float(parts[1][1:]))]
            assert len(candidates)==1
            records.append(replay(WORLD / 'runs' / candidates[0]['tag'], plan))
            print('REPLAY',context,plan,flush=True)
    out=BASE/'CORE_REPLAY_GATE.json';assert not out.exists()
    write(out,dict(pass_=True,records=records,frames=sum(r['frames'] for r in records),
                   scope='All 24 plans, both development corridors, recorded physical feedback.'))


if __name__=='__main__':
    gate()
