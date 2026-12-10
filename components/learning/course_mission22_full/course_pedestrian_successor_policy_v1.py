"""One causal post-action switch, preserving the ordinary public response law.

The physical tracker and observation delivery remain owned by the unchanged
runner. This class changes only the high-level continuation at a public clock.
"""
import copy
from .course_pedestrian_policy_v1 import PedestrianResponse


class PedestrianSuccessorResponse:
    def __init__(self,candidate,cruise,gate_s,settings):
        self.definition=copy.deepcopy(settings['mission22_successor'])
        assert set(self.definition)=={'initial_policy','continuation','observation_s'}
        assert self.definition['observation_s'] in [.4,.8]
        self.settings={k:copy.deepcopy(v) for k,v in settings.items() if k!='mission22_successor'}
        self.cruise=cruise;self.gate_s=gate_s
        self.initial=PedestrianResponse(candidate,cruise,gate_s,
            dict(self.settings,mission22_policy=self.definition['initial_policy']))
        self.child=None;self.successor_time=None;self.initial_query=None;self.events=[]

    def step(self,t,ego,tracks,red_light=False):
        new=False
        if self.child is None:
            out=self.initial.step(t,ego,tracks,red_light)
            if self.initial_query is None:self.initial_query=out['query_time_s']
            if self.initial_query is not None and t-self.initial_query>=self.definition['observation_s']-1.e-8:
                self.successor_time=float(t);new=True
                self.child=PedestrianResponse('nominal',self.cruise,self.gate_s,
                    dict(self.settings,mission22_policy=self.definition['continuation']))
                # Keep ordinary following/red-light and original gate history.
                self.child.base=self.initial.base
                # PedestrianResponse measures delay from its original query.
                # Bind the new program's delay to this successor instead. The
                # unbound registered descriptor is preserved in definition.
                self.child.p['delay_s']+=self.successor_time-self.initial_query
                self.events.append(dict(event='pedestrian_post_action_successor',time_s=self.successor_time,
                    initial_query_s=self.initial_query,initial_policy=copy.deepcopy(self.definition['initial_policy']),
                    continuation=copy.deepcopy(self.definition['continuation']),
                    bound_original_query_delay_s=self.child.p['delay_s'],
                    minimum_observed_authority_s=self.definition['observation_s']))
                out=self.child.step(t,ego,tracks,red_light)
        else:
            out=self.child.step(t,ego,tracks,red_light)
        out.update(successor_query_time_s=self.successor_time,new_successor_query=new,
                   initial_query_time_s=self.initial_query)
        return out
