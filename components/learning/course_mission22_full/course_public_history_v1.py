"""Lossless public histories at a decision, with no candidate's query action.

These capsules are preprocessing inputs, not neural features. Metadata, simulator
IDs, future captures and other actors' ground truth never enter the public view.
The full source trace remains independently hashed by the profile-table builder.
"""
import copy
import gzip
import hashlib
import json
from pathlib import Path


def canonical(value):
    if isinstance(value, dict):
        return {k:canonical(v) for k,v in value.items() if k != 'id'}
    if isinstance(value, (list,tuple)):
        return [canonical(v) for v in value]
    return value


def digest(value):
    return hashlib.sha256(json.dumps(canonical(value),sort_keys=True,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()


def load_rows(path, end):
    """Read no future rows beyond the first clock needed to stop iteration."""
    rows=[]
    with gzip.open(Path(path)/'trace.jsonl.gz','rt') as f:
        for line in f:
            row=json.loads(line); t=row.get('pre_time_s',row.get('time_s'))
            if t>end+1.e-8:break
            rows.append(row)
    assert rows and abs(rows[-1].get('pre_time_s',rows[-1].get('time_s'))-end)<1.e-8
    return rows


def motorway(path, query, successor=False):
    from course_transfer.adapter import Adapter
    from .course_core_preflight import ROOT,read
    path=Path(path);job=read(path/'job.json')['job'];physics=read(path/'physics.json')
    safe=copy.deepcopy(job)
    if successor:
        from course_post_action.runtime import policy_factory, PostActionSuccessor
        safe['policy']['parameters'].pop('continuation_override',None)
        adapter=Adapter(dict(safe,policy=dict(family='B',parameters={})),physics)
        adapter.policy=policy_factory(safe['policy'],safe['ego_speed_kmh']/3.6)
        adapter.successor=PostActionSuccessor(safe)
    else:
        adapter=Adapter(safe,physics)
    records=[]
    for row in load_rows(path,query):
        t=row['pre_time_s'];tr=adapter.tracker
        memory={k:copy.deepcopy(getattr(tr,k)) for k in ['cmd','filtered_ax','integral','budget']}
        record=dict(time_s=t,observation=canonical(row['observation']),
            tracker_before=memory,pending_before=copy.deepcopy(adapter.pending),
            applied_before=copy.deepcopy(adapter.applied),request_before=copy.deepcopy(adapter.current))
        records.append(record)
        if t>=query-1.e-8:break
        request,applied,info=adapter.step(t,row['observation'])
        assert max(abs(applied[k]-row['applied']['ego'][k]) for k in ['throttle','brake','steer'])<=1.e-9
        record['past_applied']=copy.deepcopy(applied);record['past_request']=copy.deepcopy(request)
    # Neither policy object, future continuation override nor hidden scene config is exported.
    return dict(family='motorway',query_s=query,records=records,
        public_task=dict(cruise_mps=job['ego_speed_kmh']/3.6,command_delay_s=job['command_delay'],
            route_points=read(ROOT/'configs/mission13/route.json')['points'],horizon_end_s=28.),
        controller_constants=dict(vehicle_type=adapter.tracker.vehicle_type,dt=adapter.tracker.dt,
            max_angle=adapter.tracker.max_angle,curve=adapter.tracker.curve))


def pedestrian(path, query):
    from .course_core_preflight import read
    path=Path(path)
    with gzip.open(path/'controller_state.json.gz','rt') as f: controller=json.load(f)
    controls=controller['records'][controller['warmup_records']:];spec=read(path/'scenario.json')
    records=[]
    for i,row in enumerate(load_rows(path,query)):
        t=row['time_s'];record=dict(time_s=t,ego=canonical(row['actors']['ego']),
            observations=canonical(row['observations']),delivery=copy.deepcopy(row['observation_delivery']),
            red_light=bool(row['public_policy']['red_light_observed']),
            tracker_before=copy.deepcopy(controls[i]['before']))
        records.append(record)
        if t<query-1.e-8:
            record['past_applied']=copy.deepcopy(row['commands']['ego']['applied'])
            record['past_request']=copy.deepcopy(controls[i]['request'])
    prefix={k:copy.deepcopy(v) for k,v in spec['belief'].items()
            if k not in ['mission22_policy','mission22_successor']}
    return dict(family='pedestrian',query_s=query,records=records,
        controller_constants=copy.deepcopy(controller['constants']),
        public_task=dict(cruise_mps=spec['actors'][0]['speed'],gate_s_m=spec['timing']['gate_s_m'],
            route_points=spec['routes']['ego'],prefix=prefix,horizon_end_s=28.))
