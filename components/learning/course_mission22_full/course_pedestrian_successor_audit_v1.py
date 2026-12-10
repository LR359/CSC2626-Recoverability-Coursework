"""Exact causal input matching, policy replay and measured post-action timing."""
import gzip
import hashlib
import json
from .course_core_preflight import read,sha
from .audit_course_pedestrian_inputs_v1 import digest_update
from .course_pedestrian_successor_policy_v1 import PedestrianSuccessorResponse


def full_prefix(rows,controller,end):
    records=controller['records'][controller['warmup_records']:]
    public=hashlib.sha256();physical=hashlib.sha256();ticks=0
    digest_update(public,controller['constants']);digest_update(physical,controller['constants'])
    for i,row in enumerate(rows):
        t=row['time_s']
        if t>end+1.e-8:break
        own=dict(time_s=t,ego=row['actors']['ego'],controller_memory=records[i]['before'])
        digest_update(physical,own)
        digest_update(public,dict(own,observations=row['observations'],delivery=row['observation_delivery'],
            red_light=row['public_policy']['red_light_observed']))
        if t<end-1.e-8:
            applied=row['commands']['ego']['applied'];digest_update(public,applied);digest_update(physical,applied)
        ticks+=1
    assert ticks==round(end/.02)+1
    return dict(public_history_sha256=public.hexdigest(),physical_ego_prefix_sha256=physical.hexdigest(),ticks=ticks)


def audit(path,rows):
    spec=read(path/'scenario.json');settings=spec['belief']
    policy=PedestrianSuccessorResponse('nominal',spec['actors'][0]['speed'],spec['timing']['gate_s_m'],settings)
    for i,row in enumerate(rows):
        output=policy.step(row['time_s'],row['actors']['ego'],row['observations'],row['public_policy']['red_light_observed'])
        assert output==row['public_policy'],('complete_public_policy_replay',i)
    assert len(policy.events)==1
    event=policy.events[0];q=event['initial_query_s'];end=event['time_s'];start=round(q/.02);stop=round(end/.02)
    assert 0<start<stop<len(rows)
    previous=rows[start-1]['commands']['ego']['applied']
    changes=[max(abs(row['commands']['ego']['applied'][k]-previous[k]) for k in ['throttle','brake']) for row in rows[start:stop]]
    first=next((rows[start+i]['time_s'] for i,x in enumerate(changes) if x>1.e-6),None)
    speed_delta=rows[stop]['actors']['ego']['speed_mps']-rows[start]['actors']['ego']['speed_mps']
    timing=dict(initial_query_s=q,successor_query_s=end,first_changed_throttle_brake_s=first,
        observed_after_authority_s=None if first is None else end-first,
        required_observation_s=event['minimum_observed_authority_s'],speed_change_mps=speed_delta,
        max_throttle_brake_change=max(changes),command_delay_s=0.)
    timing['post_action_pass']=bool(first is not None and abs(first-q)<1.e-8
        and end-first>=event['minimum_observed_authority_s']-1.e-8 and abs(speed_delta)>1.e-3)
    assert timing['post_action_pass'],timing
    with gzip.open(str(path/'controller_state.json.gz'),'rt') as stream:controller=json.load(stream)
    initial=full_prefix(rows,controller,q);successor=full_prefix(rows,controller,end)
    return dict(status='PASS_COMPLETE_POLICY_REPLAY_AND_MEASURED_AUTHORITY',frames=len(rows),event=event,timing=timing,
        initial_prefix=initial,successor_prefix=successor,trace_sha256=sha(path/'trace.jsonl.gz'),
        controller_sha256=sha(path/'controller_state.json.gz'))


def compatible_classes(records,world_ids,policy_ids):
    """Only exact observed histories define finite-world equivalence classes."""
    assert len(records)==len(world_ids)*len(policy_ids)
    worlds={}
    for world in world_ids:
        members=[r for r in records if r['world_id']==world]
        assert {r['policy_id'] for r in members}==set(policy_ids)
        signatures={(r['audit']['successor_prefix']['public_history_sha256'],r['query_s']) for r in members}
        assert len(signatures)==1,('Candidate histories differ',world)
        worlds[world]=next(iter(signatures))
    classes=[]
    for signature in sorted(set(worlds.values())):
        classes.append(dict(public_history_sha256=signature[0],query_s=signature[1],
            worlds=sorted(w for w,s in worlds.items() if s==signature)))
    return classes


def anchor_prefix(anchor,end,actual):
    """Check the branch prefix against the separately executed initial bank."""
    receipt=read(anchor/'bank_provenance.json')
    assert sha(anchor/'trace.jsonl.gz')==receipt['trace_sha256']
    assert sha(anchor/'controller_state.json.gz')==receipt['controller_state_sha256']
    with gzip.open(str(anchor/'trace.jsonl.gz'),'rt') as stream:rows=[json.loads(s) for s in stream]
    with gzip.open(str(anchor/'controller_state.json.gz'),'rt') as stream:controller=json.load(stream)
    expected=full_prefix(rows,controller,end)
    assert expected==actual,('Fresh successor prefix differs from independent initial-bank execution',anchor.name)
    return dict(status='PASS_EXACT_INITIAL_BANK_PREFIX',anchor=str(anchor),query_s=end,
        provenance_sha256=sha(anchor/'bank_provenance.json'),trace_sha256=receipt['trace_sha256'],
        controller_sha256=receipt['controller_state_sha256'],prefix=expected)
