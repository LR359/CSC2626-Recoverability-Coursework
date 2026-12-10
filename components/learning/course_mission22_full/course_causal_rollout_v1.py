"""Initial-query imagination with native policies, carried controllers and queues.

Only a public query capsule, chosen executable program and learned model are
accepted. There is no future trace reader or fallback to recorded controls.
Native feedback is deliberately stop-gradient; latent dynamics remain trainable.
Successor program rebinding requires its separate runtime and is not claimed here.
"""
import copy

import numpy as np
import torch

from .course_generated_geometry_v1 import anchor, decoded_frame, GeneratedTrackKeys
from .course_history_tensor_v1 import encode
from .course_physical_targets_v1 import query_inputs
from .course_pedestrian_tracker_v1 import memory


def error(left, right):
    if isinstance(left, dict):
        assert set(left) == set(right)
        return max([error(left[k], right[k]) for k in left] or [0.])
    if isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        return max([error(a,b) for a,b in zip(left,right)] or [0.])
    if left is None or isinstance(left,(str,bool)):
        assert left == right
        return 0.
    return abs(float(left)-float(right))


class NoScheduledSwitch:
    def step(self, t, packet, query, policy):
        return policy, False


class InitialNativeRuntime:
    """Reconstruct native memory solely from the permitted observed prefix."""
    def __init__(self, capsule, definition):
        from course_transfer.adapter import Adapter
        from motorway_recovery_search.control import Tracker
        from motorway_recovery_search.policies import Policy
        from base_scenes.native_control import NativeTracker
        from research_selection.engine.geometry import Route
        from .course_pedestrian_policy_v1 import PedestrianResponse
        self.family = capsule['family']; task = capsule['public_task']
        self.query_s = float(capsule['query_s']); self.last_t = None
        assert self.family in ['motorway','pedestrian']
        assert 'past_applied' not in capsule['records'][-1]
        assert 'past_request' not in capsule['records'][-1]
        self.route = Route(task['route_points'])
        cls = Tracker if self.family == 'motorway' else NativeTracker
        tracker = cls.__new__(cls)
        for k,v in capsule['controller_constants'].items(): setattr(tracker,k,copy.deepcopy(v))
        for k,v in capsule['records'][0]['tracker_before'].items(): setattr(tracker,k,copy.deepcopy(v))
        tracker.info = {}; self.tracker = tracker
        first = capsule['records'][0]
        if self.family == 'motorway':
            assert definition['family'] in ['B','F','R','BR','L','RA']
            a = Adapter.__new__(Adapter)
            a.job = dict(command_delay=task['command_delay_s'])
            a.policy = Policy(definition,task['cruise_mps']); a.tracker = tracker
            a.route = self.route; a.successor = NoScheduledSwitch()
            a.query = a.release = None
            a.pending = copy.deepcopy(first['pending_before'])
            a.current = copy.deepcopy(first['request_before'])
            a.applied = copy.deepcopy(first['applied_before'])
            self.adapter = a
        else:
            settings = dict(copy.deepcopy(task['prefix']),mission22_policy=dict(id='chosen_program',**definition))
            self.policy = PedestrianResponse('nominal',task['cruise_mps'],task['gate_s_m'],settings)
        self.prefix_errors = dict(memory=0.,queue=0.,control=0.,request=0.)
        for record in capsule['records']:
            self.prefix_errors['memory'] = max(self.prefix_errors['memory'],error(memory(tracker),record['tracker_before']))
            if self.family == 'motorway':
                self.prefix_errors['queue'] = max(self.prefix_errors['queue'],error(self.adapter.pending,record['pending_before']))
            if record['time_s'] >= self.query_s - 1.e-8: break
            request, control, _ = self.step(record['time_s'],self.packet(record))
            self.prefix_errors['control'] = max(self.prefix_errors['control'],error(control,record['past_applied']))
            # Pedestrian stored controller request intentionally omits policy metadata.
            self.prefix_errors['request'] = max(self.prefix_errors['request'],
                max(abs(request[k]-record['past_request'][k]) for k in ['ax','target_d']))
        assert max(self.prefix_errors.values()) <= 1.e-9, self.prefix_errors
        if self.family == 'motorway':
            assert self.adapter.query is None, 'Initial-query runtime cannot silently rebind a successor'
        else:
            assert self.policy.base.query_time is None, 'Initial-query runtime cannot silently rebind a successor'

    def packet(self, record):
        if self.family == 'motorway': return copy.deepcopy(record['observation'])
        return {k:copy.deepcopy(record[k]) for k in ['ego','observations','red_light','delivery']}

    @property
    def previous_applied(self):
        return copy.deepcopy(self.adapter.applied if self.family == 'motorway' else self.tracker.cmd)

    def step(self,t,packet):
        if self.last_t is not None and abs(t-self.last_t-self.tracker.dt)>1.e-8:
            raise ValueError('Native controller requires its uninterrupted registered cadence')
        self.last_t = float(t)
        if self.family == 'motorway': return self.adapter.step(t,packet)
        request = self.policy.step(t,packet['ego'],packet['observations'],packet['red_light'])
        control, info = self.tracker.step(packet['ego'],self.route,request['target_d'],request['ax'])
        return request,control,info


def observed_track_keys(capsule):
    """Opaque public track association, never IDs as network features."""
    if capsule['family'] != 'motorway':
        # The course pedestrian public interface contains one observed walker;
        # reject additional anonymous detections rather than invent association.
        keys=[]
        for r in capsule['records']:
            if len(r['observations'])>1: raise ValueError('Pedestrian multi-track association is not qualified')
            keys.extend([0]*len(r['observations']))
        return np.asarray(keys,np.int64), ([0] if keys else [])
    lookup={};keys=[]
    for r in capsule['records']:
        p=r['observation']
        for a in p.get('memory',p['objects']):
            key=a['track']
            if key not in lookup:lookup[key]=len(lookup)
            keys.append(lookup[key])
    return np.asarray(keys,np.int64), list(lookup)


def rollout(model, capsule, definition, normalizer, steps, *, sample=False, noise=None):
    """Return prior states driven by native controls computed from generated views.

    There is no observed-future argument. Invalid predicted geometry ends the
    path with explicit coverage; it is not repaired with truth or generic actors.
    This function does not certify learned quality or correctness of the policy.
    """
    assert steps>0
    runtime=InitialNativeRuntime(capsule,definition);dt=runtime.tracker.dt;q=runtime.query_s
    assert q+steps*dt<=capsule['public_task']['horizon_end_s']+1.e-8
    device=next(model.parameters()).device
    associations, identities=observed_track_keys(capsule)
    inputs=query_inputs([encode(capsule)],[associations],normalizer,device)
    known=inputs['known_tracks'][0].detach().cpu().numpy()
    keys=GeneratedTrackKeys(identities+[None]*(len(known)-len(identities)))
    state=model.encode(inputs['history'],sample=sample)['state']
    packet=runtime.packet(capsule['records'][-1]);origin=anchor(capsule)
    features=[];records=[];invalid=None
    for i in range(steps):
        t=q+i*dt;request,control,info=runtime.step(t,packet)
        c=torch.tensor([[control[k] for k in ['throttle','brake','steer']]],device=device,dtype=state['h'].dtype)
        advanced,_,_=model.transition(state,c,c.new_tensor([dt]),sample,
                                     None if noise is None else noise[:,i])
        feature=model.state_feature(advanced)
        decoded=model.decoder(feature[:,None],inputs['track_queries'],inputs['known_tracks'])
        one={name:{k:v[0,0] for k,v in value.items()} for name,value in decoded.items()}
        try:
            new_packet=decoded_frame(one,normalizer,known,keys,origin=origin,time_s=t+dt,
                family=capsule['family'],horizon_end_s=capsule['public_task']['horizon_end_s'],
                previous_applied=runtime.previous_applied)
        except (ValueError,KeyError,FloatingPointError) as exc:
            invalid=dict(step=i,attempted_time_s=t+dt,reason=repr(exc))
            break
        features.append(feature);state=advanced;packet=new_packet
        records.append(dict(time_s=t,next_time_s=t+dt,request=copy.deepcopy(request),control=copy.deepcopy(control),
            tracker_after=memory(runtime.tracker),pending_after=copy.deepcopy(runtime.adapter.pending) if runtime.family=='motorway' else [],
            decoded_actor_count=len(packet.get('memory',packet.get('observations',[])))))
    return dict(status='COMPLETE_GENERATED_PATH' if invalid is None else 'INVALID_GENERATED_FEEDBACK',
        features=torch.stack(features,1) if features else model.state_feature(state).new_empty((1,0,model.width)),
        final_state=state,records=records,requested_steps=steps,valid_steps=len(records),invalid=invalid,
        prefix_errors=runtime.prefix_errors,generated_tracks=len(keys.new),
        scope='Initial-query prior imagination. Native policy/controller feedback is stop-gradient. No recorded future or observed-posterior assimilation during rollout.')
