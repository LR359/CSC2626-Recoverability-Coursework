"""Inference-only V7 continuation with cached observed-prefix encoding.

The generated-step body is identical to frozen V7; training continues using V7.
"""
import copy

import torch

from .course_causal_rollout_v1 import InitialNativeRuntime, observed_track_keys
from .course_successor_causal_runtime_v1 import SuccessorNativeRuntime
from .course_generated_geometry_v1 import anchor, decoded_frame, GeneratedTrackKeys
from .course_history_tensor_v1 import encode
from .course_last_public_frame_v1 import encode_last
from .course_tensor_encoder_v1 import batch
from .course_observed_future_v1 import slice_ticks
from .course_physical_targets_v1 import query_inputs
from .course_pedestrian_tracker_v1 import memory
from .course_differentiable_feedback_v2 import restore_gradients


from .course_belief_rollout_v7 import (packed_cpu_decoder, packed_numeric_to_device,
    compact_public_prefix, append_public_step)
from .observed_prefix_cache_v1 import ObservedPrefixCache

def _rollout(model,capsule,normalizer,steps,runtime,sample,prior_noise,posterior_noise,cache):
    assert steps>0
    dt=runtime.tracker.dt;q=runtime.query_s
    assert q+steps*dt<=capsule['public_task']['horizon_end_s']+1.e-8
    device=next(model.parameters()).device
    inputs,identities,state=cache.prepare(model,capsule,normalizer,sample)
    known=inputs['known_tracks'][0].detach().cpu().numpy()
    keys=GeneratedTrackKeys(identities+[None]*(len(known)-len(identities)))
    packet=runtime.packet(capsule['records'][-1]);origin=anchor(capsule)
    public=compact_public_prefix(capsule);features=[];records=[];invalid=None
    dt_tensor=torch.tensor([dt],device=device,dtype=state['h'].dtype)
    for i in range(steps):
        t=q+i*dt;request,control,_=runtime.step(t,packet)
        c=torch.tensor([[control[k] for k in ['throttle','brake','steer']]],device=device,dtype=state['h'].dtype)
        advanced,_,_=model.transition(state,c,dt_tensor,sample,
            None if prior_noise is None else prior_noise[:,i])
        predicted=model.state_feature(advanced)
        decoded=model.decoder(predicted[:,None],inputs['track_queries'],inputs['known_tracks'])
        one={name:{k:v[0,0] for k,v in value.items()} for name,value in decoded.items()}
        one=packed_cpu_decoder(one)
        try:
            new_packet=decoded_frame(one,normalizer,known,keys,origin=origin,time_s=t+dt,
                family=capsule['family'],horizon_end_s=capsule['public_task']['horizon_end_s'],
                previous_applied=runtime.previous_applied)
            current=append_public_step(public,runtime,request,control,new_packet,t+dt)
        except (ValueError,KeyError,FloatingPointError) as exc:
            invalid=dict(step=i,attempted_time_s=t+dt,reason=repr(exc));break
        numeric=batch([current],normalizer,'cpu')
        numeric=restore_gradients(numeric,one,normalizer,known,origin,capsule['public_task'],capsule['family'])
        numeric=packed_numeric_to_device(numeric,device)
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



def rollout(model,capsule,definition,normalizer,steps,*,cache,sample=False,prior_noise=None,posterior_noise=None):
    # Native replay remains candidate-specific, including on cache hits.
    return _rollout(model,capsule,normalizer,steps,InitialNativeRuntime(capsule,definition),
        sample,prior_noise,posterior_noise,cache)
