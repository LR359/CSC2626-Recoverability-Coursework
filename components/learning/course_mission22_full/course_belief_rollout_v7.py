"""V7 causal imagination with packed transfers and a compact validated public prefix.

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
from .course_last_public_frame_v1 import encode_last
from .course_tensor_encoder_v1 import batch
from .course_observed_future_v1 import slice_ticks
from .course_physical_targets_v1 import query_inputs
from .course_pedestrian_tracker_v1 import memory
from .course_differentiable_feedback_v2 import restore_gradients


def packed_cpu_decoder(decoded):
    """One synchronous differentiable transfer, preserving every FP32 field.

    Native geometry already runs on CPU. Performing the small FP64 analytic
    derivative there avoids hundreds of tiny GPU launches and scalar syncs.
    This changes placement only; native values, masks and controller are intact.
    """
    layout = [(group, name, value) for group, fields in decoded.items()
              for name, value in fields.items()]
    if not layout or any(v.dtype != torch.float32 for _, _, v in layout):
        raise ValueError('Packed feedback requires the qualified FP32 decoder')
    if len({v.device for _, _, v in layout}) != 1:
        raise ValueError('Mixed decoder devices')
    packed = torch.cat([v.reshape(-1) for _, _, v in layout]).to('cpu')
    result = {}; offset = 0
    for group, name, value in layout:
        result.setdefault(group, {})[name] = packed[offset:offset+value.numel()].view(value.shape)
        offset += value.numel()
    return result


def packed_numeric_to_device(numeric, device):
    """Transfer one FP32 buffer and one Boolean buffer, retaining gradients."""
    allowed = {torch.float32, torch.bool}
    if any(v.device.type != 'cpu' or v.dtype not in allowed for v in numeric.values()):
        raise ValueError('Expected the qualified CPU FP32/Boolean feedback layout')
    result = {}
    for dtype in [torch.float32, torch.bool]:
        fields = [(name, value) for name, value in numeric.items() if value.dtype == dtype]
        if not fields:
            continue
        packed = torch.cat([value.reshape(-1) for _, value in fields]).to(device)
        offset = 0
        for name, value in fields:
            result[name] = packed[offset:offset+value.numel()].view(value.shape)
            offset += value.numel()
    return result


def compact_public_prefix(capsule):
    """Copy the final-frame dependencies after the full prefix was validated.

    Full history encoding, track association and native prefix replay still use
    the original complete capsule. Only the generated-frame codec uses this tree.
    """
    public = copy.deepcopy({k:v for k,v in capsule.items() if k != 'records'})
    records = capsule['records']
    public['records'] = copy.deepcopy([records[0], records[-1]] if len(records) > 1 else records)
    return public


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
    if len(public['records'])>3:
        public['records']=[public['records'][0],public['records'][-2],public['records'][-1]]
    return encode_last(public)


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


def rollout(model,capsule,definition,normalizer,steps,*,sample=False,prior_noise=None,posterior_noise=None):
    return _rollout(model,capsule,normalizer,steps,InitialNativeRuntime(capsule,definition),sample,prior_noise,posterior_noise)


def successor_rollout(model,capsule,initial_definition,continuation,observation_s,normalizer,steps,*,sample=False,prior_noise=None,posterior_noise=None):
    runtime=SuccessorNativeRuntime(capsule,initial_definition,continuation,observation_s)
    return _rollout(model,capsule,normalizer,steps,runtime,sample,prior_noise,posterior_noise)
