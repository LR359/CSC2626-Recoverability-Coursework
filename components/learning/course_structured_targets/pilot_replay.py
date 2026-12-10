"""Replay delayed exteroception and current proprioception as separate interfaces.

The native runner always sends current measured ego state to the low-level
tracker, even when the public perception packet is delayed or not yet delivered.
This audit uses recorded current proprioception only for exact controller replay;
it is never a predictor or baseline input.
"""
import copy
from course_transfer.adapter import Adapter
from course_post_action_learning.runtime import policy_factory,PostActionSuccessor
from .pilot_common import read,trace,sha

class DelayedObservationAdapter(Adapter):
    def step(self,t,packet,proprioception):
        if packet is None:
            request=dict(ax=0.,target_d=0.,phase='entry_command')
        else:
            conflict=self.policy.cue(packet)
            if self.query is None and conflict:self.query=t;self.release=t+self.job['command_delay']
            self.policy,switched=self.successor.step(t,packet,self.query,self.policy)
            if switched:self.release=t+self.job['command_delay']
            request=self.policy.step(t,packet,self.query is not None)
        self.pending.append(dict(generated_s=t,apply_s=t+(self.job['command_delay'] if self.query is not None else 0.),request=request))
        due=[x for x in self.pending if x['apply_s']<=t+1e-8];self.pending=[x for x in self.pending if x['apply_s']>t+1e-8]
        if due:self.current=due[-1]['request']
        info={}
        if self.query is None or t>=self.release:
            self.applied,info=self.tracker.step(proprioception,self.route,self.current['target_d'],self.current['ax'],self.current.get('ay'))
        return request,copy.deepcopy(self.applied),info

def replay(path):
    job=read(path/'job.json')['job'];a=DelayedObservationAdapter(dict(job,policy=dict(family='B',parameters={})),read(path/'physics.json'))
    a.policy=policy_factory(job['policy'],job['ego_speed_kmh']/3.6);a.successor=PostActionSuccessor(job)
    maxima=dict(request=0.,control=0.,memory=0.,queue=0.);rows=trace(path);ego=read(path/'initial.json')['actors']['ego']
    unavailable=0
    for row in rows:
        unavailable+=int(row['observation'] is None)
        request,command,info=a.step(row['pre_time_s'],row['observation'],ego)
        original=row['control_info']['ego'];pending=original['queue']
        target=original.get('raw_request') or (pending[-1]['request'] if pending else original['request'])
        maxima['request']=max(maxima['request'],*[abs(request[k]-target[k]) for k in ['ax','target_d']])
        maxima['control']=max(maxima['control'],*[abs(command[k]-row['applied']['ego'][k]) for k in ['throttle','brake','steer']])
        assert len(a.pending)==len(pending)
        for x,y in zip(a.pending,pending):
            maxima['queue']=max(maxima['queue'],abs(x['apply_s']-y['apply_s']),abs(x['generated_s']-y['generated_s']),*[abs(x['request'][k]-y['request'][k]) for k in ['ax','target_d']])
        if info:maxima['memory']=max(maxima['memory'],*[abs(info[k]-original[k]) for k in ['filtered_ax','integral']])
        assert a.query==row['policy_state']['query'] and a.release==row['policy_state']['release']
        ego=row['actors']['ego']
    assert max(maxima.values())<=1e-9,maxima
    assert a.successor.second_done
    events=[e for e in read(path/'events.json') if e.get('trigger')=='timing_pilot_successor']
    assert len(events)==1 and events[0]==a.successor.events[-1]
    return dict(frames=len(rows),maximum_errors=maxima,pass_=True,event=events[0],trace_sha256=sha(path/'trace.jsonl.gz'),
        unavailable_sensor_ticks=unavailable,proprioception='Current measured ego before each physics tick; public perception independently delayed.')
