"""Later-query program binding from public histories and known prior actions.

The initial program and authority interval are known decisions, not hidden scene
metadata. The new continuation is not used when replaying the earlier prefix.
Native controller state and pending commands survive the program replacement.
"""
import copy

from .course_causal_rollout_v1 import InitialNativeRuntime,error
from .course_pedestrian_tracker_v1 import memory


class SuccessorNativeRuntime(InitialNativeRuntime):
    def __init__(self,capsule,initial_definition,continuation,observation_s):
        from course_post_action.runtime import DecisionClock
        from motorway_recovery_search.policies import Policy
        from .course_pedestrian_policy_v1 import PedestrianResponse
        assert observation_s in [.4,.8]
        q=float(capsule['query_s']);seed=copy.deepcopy(capsule)
        seed['records']=seed['records'][:1];seed['query_s']=seed['records'][0]['time_s']
        seed['records'][0].pop('past_request',None);seed['records'][0].pop('past_applied',None)
        super().__init__(seed,initial_definition)
        task=capsule['public_task']
        clock=DecisionClock('post_action',task['command_delay_s'],observation_s) if self.family=='motorway' else None
        errors=dict(memory=0.,queue=0.,control=0.,request=0.)
        for record in capsule['records']:
            t=record['time_s']
            errors['memory']=max(errors['memory'],error(memory(self.tracker),record['tracker_before']))
            if self.family=='motorway':errors['queue']=max(errors['queue'],error(self.adapter.pending,record['pending_before']))
            if t>=q-1.e-8:break
            request,control,_=self.step(t,self.packet(record))
            errors['control']=max(errors['control'],error(control,record['past_applied']))
            errors['request']=max(errors['request'],max(abs(request[k]-record['past_request'][k]) for k in ['ax','target_d']))
            if self.family=='motorway' and self.adapter.query is not None:
                clock.begin(self.adapter.query)
                assert not clock.ready(t),'Successor query is later than first eligible public authority tick'
                clock.application_tick(t)
            elif self.family=='pedestrian' and self.policy.base.query_time is not None:
                assert t-self.policy.base.query_time<observation_s-1.e-8,'Successor query passed before supplied query'
        assert max(errors.values())<=1.e-9,errors
        self.query_s=q;self.prefix_errors=errors
        tracker_before=copy.deepcopy(memory(self.tracker))
        if self.family=='motorway':
            assert clock.query is not None and clock.ready(q),'Successor has insufficient actual prior authority'
            assert self.adapter.query is not None
            packet=self.packet(capsule['records'][-1]);bound=copy.deepcopy(continuation)
            assert bound['family'] in ['B','F','R','BR','L','RA']
            bound['parameters'].update(relative_lateral_start=True,
                lane_hold=min([-3.5,0.,3.5],key=lambda x:abs(x-packet['ego']['d_m'])))
            pending=copy.deepcopy(self.adapter.pending);held=copy.deepcopy(self.adapter.current)
            applied=copy.deepcopy(self.adapter.applied)
            self.adapter.policy=Policy(bound,task['cruise_mps'])
            self.adapter.release=q+task['command_delay_s']
            assert self.adapter.pending==pending and self.adapter.current==held and self.adapter.applied==applied
            self.binding=dict(original_query_s=self.adapter.query,successor_s=q,release_s=self.adapter.release,
                initial_application_s=clock.first_application,observation_s=observation_s,bound_definition=bound)
        else:
            old=self.policy;original=old.base.query_time
            assert original is not None and abs(q-original-observation_s)<=1.e-8
            settings=dict(copy.deepcopy(task['prefix']),mission22_policy=dict(id='chosen_program',**continuation))
            child=PedestrianResponse('nominal',task['cruise_mps'],task['gate_s_m'],settings)
            child.base=old.base
            child.p['delay_s']+=q-original
            self.policy=child
            self.binding=dict(original_query_s=original,successor_s=q,observation_s=observation_s,
                bound_original_query_delay_s=child.p['delay_s'],bound_definition=copy.deepcopy(continuation))
        assert memory(self.tracker)==tracker_before,'Binding must not reset native controller memory'
