"""Prescribed initial plans and causal observed-history continuation students."""
import copy
import numpy as np
from course_comparison.data import features
from course_selector.runtime import NumpySelector
from course_successor_students.two_decision import TwoDecisionSelector,policy_factory as original_factory
from course_post_action.runtime import PostActionSuccessor

class StudentNetwork(NumpySelector):
    def step(self,x):
        return super().step((np.asarray(x,np.float32)-self.w['input_mean'])/self.w['input_scale'])

def student_features(packet,active,plan_index,elapsed):
    return np.r_[features(packet,.65)[0],float(active),float(plan_index==0),float(plan_index==1),elapsed/2.].astype(np.float32)

class ContinuationStudent(TwoDecisionSelector):
    def __init__(self,descriptor,cruise):
        d=copy.deepcopy(descriptor);weights=d['parameters'].pop('student_weights')
        super().__init__(d,cruise)
        self.student=StudentNetwork(weights);self.student_last=-1e9;self.student_active=False;self.query_time=None;self.student_probabilities=None
    def prepare(self,t,packet,active):
        super().prepare(t,packet,active)
        if active and self.query_time is None:self.query_time=t
        if t-self.student_last>=.1-1e-8 or active!=self.student_active:
            elapsed=t-self.query_time if active else 0.
            x=student_features(packet,active,self.parameters['plan_index'],elapsed)
            self.student_probabilities=self.student.step(x)
            self.student_last=t;self.student_active=active
    def choose_successor(self,t,packet):
        self.prepare(t,packet,True)
        actions=self.parameters['continuations'];probs=self.student_probabilities
        if 'expected_probabilities' in self.parameters:
            expected=np.asarray(self.parameters['expected_probabilities'])
            assert np.max(np.abs(probs-expected))<1e-5
            assert int(probs.argmax())==int(expected.argmax())
        chosen=actions[int(probs.argmax())]
        if self.parameters.get('mode')=='checked':
            proposals=sorted([a for a in actions if a!='B'],key=lambda a:(-float(probs[actions.index(a)]),a))[:2]+['B']
            assert proposals==self.parameters['checked_candidates']
            chosen=self.parameters['checked_choice']
            assert chosen in proposals
        self.parameters['continuation_override']=chosen
        event=super().choose_successor(t,packet)
        event.update(probabilities=probs.tolist(),student_mode=self.parameters.get('mode','raw'))
        return event

def policy_factory(descriptor,cruise):
    if 'student_weights' in descriptor.get('parameters',{}):return ContinuationStudent(descriptor,cruise)
    return original_factory(descriptor,cruise)
