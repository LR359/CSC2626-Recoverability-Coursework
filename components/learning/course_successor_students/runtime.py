"""Commit to a learned plan while retaining causal physical feedback and delays."""
import copy
import numpy as np
from course_comparison.data import features
from course_selector.runtime import NumpySelector
from motorway_recovery_search.policies import Policy
from motorway_recovery_search.successor import Successor as PhysicalSuccessor


def plan_definition(plan,library):
    lookup={p['id']:p for p in library}
    parts=plan.split('/')
    if parts[0]=='cue':
        assert len(parts)==2
        return dict(policy=copy.deepcopy(lookup[parts[1]]))
    assert len(parts)==3 and parts[0] in ['B','R','BR'] and parts[1].startswith('h')
    child=copy.deepcopy(lookup[parts[2]])
    child['parameters']['relative_lateral_start']=True
    return dict(policy=copy.deepcopy(lookup[parts[0]]),continuation_policy=child,
        successor_event='query_elapsed',successor_after_s=float(parts[1][1:]))


class PlanSelector:
    def __init__(self,descriptor,cruise):
        self.parameters=descriptor['parameters'];self.cruise=cruise
        self.approach=Policy(dict(family='B',parameters={}),cruise)
        self.network=NumpySelector(self.parameters['weights']) if 'weights' in self.parameters else None
        self.last_time=-1e9;self.last_active=False;self.probabilities=None
        self.selected=None;self.definition=None;self.controller=None
        self.start=None;self.aborted=False;self.events=[]

    def cue(self,packet):return self.approach.cue(packet)

    def prepare(self,t,packet,active):
        if self.network is not None and (t-self.last_time>=.1-1e-8 or active!=self.last_active):
            x=np.r_[features(packet,.65)[0],float(active)].astype(np.float32)
            self.probabilities=self.network.step(x);self.last_time=t;self.last_active=active
        if active and self.selected is None:
            if self.network is None:self.selected=self.parameters['selected']
            else:self.selected=self.parameters['plans'][int(np.argmax(self.probabilities))]
            self.definition=plan_definition(self.selected,self.parameters['library'])
            self.controller=Policy(self.definition['policy'],self.cruise)
            self.events.append(dict(event='student_plan_commitment',time_s=t,plan=self.selected,
                probabilities=self.probabilities.tolist() if self.probabilities is not None else None))

    def step(self,t,packet,active):
        if packet is None:return dict(ax=0.,target_d=0.,phase='await_sensor')
        self.prepare(t,packet,active)
        if not active:return self.approach.step(t,packet,False)
        request=self.controller.step(t,packet,True)
        self.start=self.controller.start;self.aborted=self.controller.aborted
        return request


class PlanSuccessor:
    """Reuse the original switch, exposing its release event to the outer runner.

    This is essential: switching only inside the policy would omit the runner's
    delay hold. The outer runner owns the same pending queue throughout.
    """
    def __init__(self,job):
        self.job=copy.deepcopy(job);self.delegate=PhysicalSuccessor(job);self.configured=False;self.events=[]

    def step(self,t,packet,query,policy):
        if isinstance(policy,PlanSelector) and packet is not None:
            policy.prepare(t,packet,query is not None)
            if policy.selected is not None and not self.configured:
                self.delegate=PhysicalSuccessor(dict(self.job,**policy.definition));self.configured=True
        result,switched=self.delegate.step(t,packet,query,policy)
        if switched:self.events.append(copy.deepcopy(self.delegate.events[-1]))
        return result,switched


def policy_factory(descriptor,cruise):
    return PlanSelector(descriptor,cruise) if descriptor['family']=='PLAN_SELECTOR' else Policy(descriptor,cruise)
