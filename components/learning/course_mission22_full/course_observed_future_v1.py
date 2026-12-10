"""Recorded public futures as supervision, strictly separated from query inputs.

Individual candidate outcomes stay separate. No compatible-world averaging, no
copied initial profile target, and no hidden actor state is exposed as input.
This reader accepts initial-bank trajectories; successor trajectories need their
own actual-continuation replay and are deliberately rejected here.
"""
import copy
import gzip
import json
from pathlib import Path
import numpy as np
from .course_core_preflight import read,sha
from .course_public_history_v1 import motorway,pedestrian,digest
from .course_history_tensor_v1 import encode


def slice_ticks(arrays,begin,end):
    """Lossless ragged slicing, keeping independent actor/vertex/queue offsets."""
    assert 0<=begin<=end<=len(arrays['time_s'])
    a,b=arrays['actor_ptr'][[begin,end]];v,w=arrays['vertex_ptr'][[a,b]]
    q,r=arrays['queue_ptr'][[begin,end]];e,f=arrays['ego_vertex_ptr'][[begin,end]]
    return dict(dense=arrays['dense'][begin:end].copy(),dense_known=arrays['dense_known'][begin:end].copy(),
        time_s=arrays['time_s'][begin:end].copy(),actors=arrays['actors'][a:b].copy(),actor_known=arrays['actor_known'][a:b].copy(),
        actor_ptr=arrays['actor_ptr'][begin:end+1].copy()-a,vertices=arrays['vertices'][v:w].copy(),vertex_ptr=arrays['vertex_ptr'][a:b+1].copy()-v,
        queue=arrays['queue'][q:r].copy(),queue_known=arrays['queue_known'][q:r].copy(),queue_ptr=arrays['queue_ptr'][begin:end+1].copy()-q,
        ego_vertices=arrays['ego_vertices'][e:f].copy(),ego_vertex_ptr=arrays['ego_vertex_ptr'][begin:end+1].copy()-e,
        route_preview=arrays['route_preview'][begin:end].copy(),steering_curve=arrays['steering_curve'].copy())


def read_example(path,family,horizon_s=6.):
    """Return physically distinct query and target objects, with explicit timestamps."""
    path=Path(path);assert family in ['motorway','pedestrian'] and 0<horizon_s<=6.
    provenance=read(path/'bank_provenance.json');assert not (path/'successor_provenance.json').exists()
    assert sha(path/'trace.jsonl.gz')==provenance['trace_sha256']
    if family=='motorway':
        job=read(path/'job.json')['job'];assert job['mission22']['role']=='train'
        assert job['policy']['family']!='TWO_DECISION'
        routine=motorway
    else:
        spec=read(path/'scenario.json');assert spec['mission22']['role']=='train'
        assert 'mission22_policy' in spec['belief'] and 'mission22_successor' not in spec['belief']
        assert sha(path/'controller_state.json.gz')==provenance['controller_state_sha256']
        routine=pedestrian
    q=provenance['query_s'];assert q is not None
    end=min(27.98,round((q+horizon_s)/.02)*.02);qi=round(q/.02)
    query_capsule=routine(path,q);query=encode(query_capsule)
    # This longer capsule is an explicit teacher target; it is never sent to the
    # query encoder or used to choose a future action during imagination.
    full_capsule=routine(path,end);full=encode(full_capsule)
    prefix=slice_ticks(full,0,qi+1)
    for name,value in query.items():assert np.array_equal(value,prefix[name]),('Future-contaminated query field',name)
    future=slice_ticks(full,qi+1,len(full['time_s']))
    with gzip.open(path/'trace.jsonl.gz','rt') as f:rows=[json.loads(s) for s in f]
    applied=[];requests=[]
    for i,row in enumerate(rows[qi:round(end/.02)]):
        if family=='motorway':
            native=row['applied']['ego'];info=row['control_info']['ego'];pending=info['queue']
            req=info.get('raw_request') or (pending[-1]['request'] if pending else info['request'])
        else:
            native=row['commands']['ego']['applied'];public=row['public_policy']
            req=dict(ax=public['ax'],target_d=public['target_d'],ay=None)
        recorded=[native[k] for k in ['throttle','brake','steer']]
        replayed=[full_capsule['records'][qi+i]['past_applied'][k] for k in ['throttle','brake','steer']]
        assert max(abs(a-b) for a,b in zip(recorded,replayed))<=1.e-9
        applied.append(recorded);requests.append([req['ax'],req['target_d'],req.get('ay') or 0.])
    actions=np.asarray(applied,np.float64);requests=np.asarray(requests,np.float64)
    assert len(actions)==len(future['time_s']) and np.all(future['time_s']>q)
    # Identity is reference-only association of delivered tracks, never a neural
    # value. Do not inspect the hidden actor roster to populate absent objects.
    identity={};history_keys=[];future_keys=[];known_at_query=None
    for i,row in enumerate(rows[:round(end/.02)+1]):
        if family=='motorway':
            packet=row['observation'];objects=packet.get('memory',packet['objects']);keyname='track'
        else:objects=row['observations'];keyname='id'
        keys=[]
        for actor in objects:
            key=actor[keyname]
            if key not in identity:identity[key]=len(identity)
            keys.append(identity[key])
        if i<=qi:history_keys.extend(keys)
        else:future_keys.extend(keys)
        if i==qi:known_at_query=len(identity)
    assert len(history_keys)==len(query['actors']) and len(future_keys)==len(future['actors'])
    return dict(query=query,supervision=dict(observed_future=future,outgoing_recorded_controls=actions,
        outgoing_requests=requests,transition_dt_s=np.diff(np.r_[q,future['time_s']]),
        reference_association=dict(history_actor_keys=np.asarray(history_keys,np.int64),
            future_actor_keys=np.asarray(future_keys,np.int64),known_track_count_at_query=known_at_query,
            role='Observed track association for trajectory/set loss only; no actor IDs or keys as scalar neural inputs.')),
        provenance=dict(tag=path.name,family=family,split='train',query_s=q,end_s=end,
            source_provenance_sha256=sha(path/'bank_provenance.json'),trace_sha256=provenance['trace_sha256'],
            public_query_sha256=digest(query_capsule),
            original_reference_status=provenance['status'],
            physical_target_scope='Recorded public observations and outgoing control intervals only; no learned-feedback or terminal-target qualification.'))
