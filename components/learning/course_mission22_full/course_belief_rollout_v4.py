"""V4 causal imagination with continuous gradients through validated public feedback.

This extends the qualified prior-only interface. A native policy receives only
public packets. After predicting a packet, the observation encoder updates the
latent belief before recovery scoring and subsequent actions. Discrete geometry choices and native controls remain stop-gradient. Continuous
public fields preserve their exact validated native values and restore analytic
derivatives to the stochastic prior and decoder. Missing generated geometry never falls back to truth.
"""
import copy

import torch

from .course_causal_rollout_v1 import InitialNativeRuntime, observed_track_keys
from .course_successor_causal_runtime_v1 import SuccessorNativeRuntime
from .course_generated_geometry_v1 import anchor, decoded_frame, GeneratedTrackKeys
from .course_history_tensor_v1 import encode
from .course_tensor_encoder_v1 import batch
from .course_observed_future_v1 import slice_ticks
from .course_physical_targets_v1 import query_inputs
from .course_pedestrian_tracker_v1 import memory
from .course_differentiable_feedback_v2 import restore_gradients


def append_public_step(public, runtime, request, control, packet, time_s):
    """Append only the generated packet and deterministically carried execution state."""
    previous=public['records'][-1]
    assert abs(time_s-previous['time_s']-runtime.tracker.dt)<1.e-8
    previous['past_applied']=copy.deepcopy(control)
    previous['past_request']=copy.deepcopy(request) if runtime.family=='motorway' else {k:request[k] for k in ['ax','target_d']}
    row=dict(time_s=time_s,tracker_before=memory(runtime.tracker))
    if runtime.family=='motorway':
        row.update(observation=copy.deepcopy(packet),pending_before=copy.deepcopy(runtime.adapter.pending),
                   applied_before=runtime.previous_applied,request_before=copy.deepcopy(runtime.adapter.current))
    else:
        row.update({k:copy.deepcopy(packet[k]) for k in ['ego','observations','delivery','red_light']})
    public['records'].append(row);public['query_s']=time_s
    arrays=encode(public)
    # Slice after encoding so coordinates keep the original public anchor and dt.
    return slice_ticks(arrays,len(arrays['time_s'])-1,len(arrays['time_s']))


def _rollout(model,capsule,normalizer,steps,runtime,sample,prior_noise,posterior_noise):
    assert steps>0
    dt=runtime.tracker.dt;q=runtime.query_s
    assert q+steps*dt<=capsule['public_task']['horizon_end_s']+1.e-8
    device=next(model.parameters()).device
    associations,identities=observed_track_keys(capsule)
    inputs=query_inputs([encode(capsule)],[associations],normalizer,device)
    known=inputs['known_tracks'][0].detach().cpu().numpy()
    keys=GeneratedTrackKeys(identities+[None]*(len(known)-len(identities)))
    state=model.encode(inputs['history'],sample=sample)['state']
    packet=runtime.packet(capsule['records'][-1]);origin=anchor(capsule)
    public=copy.deepcopy(capsule);features=[];records=[];invalid=None
    for i in range(steps):
        t=q+i*dt;request,control,_=runtime.step(t,packet)
        c=torch.tensor([[control[k] for k in ['throttle','brake','steer']]],device=device,dtype=state['h'].dtype)
        advanced,_,_=model.transition(state,c,c.new_tensor([dt]),sample,
            None if prior_noise is None else prior_noise[:,i])
        predicted=model.state_feature(advanced)
        decoded=model.decoder(predicted[:,None],inputs['track_queries'],inputs['known_tracks'])
        one={name:{k:v[0,0] for k,v in value.items()} for name,value in decoded.items()}
        try:
            new_packet=decoded_frame(one,normalizer,known,keys,origin=origin,time_s=t+dt,
                family=capsule['family'],horizon_end_s=capsule['public_task']['horizon_end_s'],
                previous_applied=runtime.previous_applied)
            current=append_public_step(public,runtime,request,control,new_packet,t+dt)
        except (ValueError,KeyError,FloatingPointError) as exc:
            invalid=dict(step=i,attempted_time_s=t+dt,reason=repr(exc));break
        numeric=batch([current],normalizer,device)
        numeric=restore_gradients(numeric,one,normalizer,known,origin,capsule['public_task'],capsule['family'])
        frame=model.frames(numeric)[:,0]
        state,_,_=model.assimilate(advanced,frame,sample,
            None if posterior_noise is None else posterior_noise[:,i])
        features.append(model.state_feature(state));packet=new_packet
        records.append(dict(time_s=t,next_time_s=t+dt,request=copy.deepcopy(request),control=copy.deepcopy(control),
            tracker_after=memory(runtime.tracker),pending_after=copy.deepcopy(runtime.adapter.pending) if runtime.family=='motorway' else [],
            generated_public_frame_assimilated=True))
    return dict(status='COMPLETE_GENERATED_BELIEF_PATH' if invalid is None else 'INVALID_GENERATED_FEEDBACK',
        features=torch.stack(features,1) if features else model.state_feature(state).new_empty((1,0,model.state_feature(state).shape[-1])),
        final_state=state,records=records,requested_steps=steps,valid_steps=len(records),invalid=invalid,
        prefix_errors=runtime.prefix_errors,binding=getattr(runtime,'binding',None),
        generated_tracks=len(keys.new),
        scope='Generated public packets assimilated before recovery readout. No observed future or hidden-world identifier. Native controls and discrete geometry decisions are stop-gradient; continuous public feedback, latent recurrence and observation assimilation are trainable. Native forward values and gates are unchanged.')


def rollout(model,capsule,definition,normalizer,steps,*,sample=False,prior_noise=None,posterior_noise=None):
    return _rollout(model,capsule,normalizer,steps,InitialNativeRuntime(capsule,definition),sample,prior_noise,posterior_noise)


def successor_rollout(model,capsule,initial_definition,continuation,observation_s,normalizer,steps,*,sample=False,prior_noise=None,posterior_noise=None):
    runtime=SuccessorNativeRuntime(capsule,initial_definition,continuation,observation_s)
    return _rollout(model,capsule,normalizer,steps,runtime,sample,prior_noise,posterior_noise)
