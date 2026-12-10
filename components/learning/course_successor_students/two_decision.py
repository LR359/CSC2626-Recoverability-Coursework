"""Matched cue commitment and one observed-successor decision at cue + 1 s.

The outer physical runner retains the queue, tracker and original horizon. Both
pre-aggregation and post-aggregation students use exactly this authority.
"""
import copy
import numpy as np
from course_comparison.data import features
from motorway_recovery_search.policies import Policy
from motorway_recovery_search.successor import Successor as PhysicalSuccessor
from .runtime import PlanSelector, policy_factory as core_factory


def history(rows, query, end):
    """Match the deployed 10 Hz cadence, resetting cadence at the forced cue."""
    output=[];times=[];last=-1e9;last_active=False
    for row in rows:
        t=row['pre_time_s']
        if t>end+1e-8:break
        active=t>=query-1e-8
        if t-last>=.1-1e-8 or active!=last_active:
            output.append(np.r_[features(row['observation'],.65)[0],float(active)])
            times.append(t);last=t;last_active=active
    assert times and abs(times[-1]-end)<1e-8, 'Successor must be reached on the registered cadence'
    return np.asarray(output,np.float32),times


class TwoDecisionSelector(PlanSelector):
    def __init__(self,descriptor,cruise):
        super().__init__(descriptor,cruise)
        self.second=None

    def choose_successor(self,t,packet):
        self.prepare(t,packet,True)
        if 'continuation_override' in self.parameters:
            self.second=self.parameters['continuation_override'];probabilities=None
        else:
            w=self.network.w
            logits=w['successor_head.weight']@self.network.hidden+w['successor_head.bias']
            probabilities=np.exp(logits-logits.max());probabilities/=probabilities.sum()
            self.second=self.parameters['continuations'][int(probabilities.argmax())]
        descriptor=copy.deepcopy(next(p for p in self.parameters['library'] if p['id']==self.second))
        descriptor['parameters'].update(relative_lateral_start=True,
            lane_hold=min([-3.5,0.,3.5],key=lambda x:abs(x-packet['ego']['d_m'])))
        self.controller=Policy(descriptor,self.cruise)
        return dict(event='executed_prefix_successor',trigger='student_observed_successor',
            time_s=t,ego_s_m=packet['ego']['s_m'],ego_d_m=packet['ego']['d_m'],
            continuation_descriptor=descriptor,selected=self.second,
            probabilities=None if probabilities is None else probabilities.tolist())


class TwoDecisionSuccessor:
    def __init__(self,job):
        self.job=copy.deepcopy(job);self.delegate=None;self.events=[];self.second_done=False
        self.physical=PhysicalSuccessor(job)

    def step(self,t,packet,query,policy):
        if not isinstance(policy,TwoDecisionSelector):
            return self.physical.step(t,packet,query,policy)
        if packet is None:return policy,False
        policy.prepare(t,packet,query is not None)
        if query is None:return policy,False
        if not self.second_done and t-query>=1.-1e-8:
            self.events.append(policy.choose_successor(t,packet));self.second_done=True
            # The runner reads this switch and reinstates the same delay hold.
            return policy,True
        if self.second_done:return policy,False
        if self.delegate is None:
            self.delegate=PhysicalSuccessor(dict(self.job,**policy.definition))
        child,switched=self.delegate.step(t,packet,query,policy)
        if switched:
            policy.controller=child
            self.events.append(copy.deepcopy(self.delegate.events[-1]))
        # Keep the recurrent observer alive after an earlier timed plan switch.
        return policy,switched


def policy_factory(descriptor,cruise):
    return TwoDecisionSelector(descriptor,cruise) if descriptor['family']=='TWO_DECISION' else core_factory(descriptor,cruise)
