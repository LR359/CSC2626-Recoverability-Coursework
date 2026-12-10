"""Independent measured outcomes and comparison-specific matching gates."""
import argparse
import gzip
import json
import itertools
import math
import numpy as np
from shapely.geometry import Polygon
from course_pedestrian.prepare import PublicHistory, support_contact
from course_pedestrian.contract import aggregate_modes
from course_pedestrian.smoke_audit import compare
from .control import Delivery, GateResponse
from .jobs import ROOT, BASE, CONFIG, write, sha


def load(path):
    return [json.loads(l) for l in gzip.open(str(path/'trace.jsonl.gz'),'rt')]


def arrays(rows, duration):
    h=PublicHistory(); out={k:[] for k in ['time','obs','mask','action','ego_position','ego_speed']}
    for r in rows:
        x,m=h.step(r['actors']['ego'],r['observations'],r['time_s'],duration)
        a=[r['commands']['ego']['applied'][k] for k in ['throttle','brake','steer']]
        for k,v in dict(time=r['time_s'],obs=np.r_[x,float(r['public_policy']['red_light_observed'])],mask=np.r_[m,1.],
                        action=a,ego_position=r['actors']['ego']['position'][:2],ego_speed=r['actors']['ego']['speed_mps']).items(): out[k].append(v)
        h.previous_control=a
    return {k:np.array(v) for k,v in out.items()}


def measure(path, qualification):
    rows=load(path); spec=json.loads((path/'scenario.json').read_text()); result=json.loads((path/'result.json').read_text())
    independent=json.loads((path/'independent_review.json').read_text())
    road=json.loads((path/'full_road_review.json').read_text())
    timing=spec['timing']; pedid=result['actor_ids']['pedestrian_0']
    delivery=Delivery(timing['observation_delay_s']); policy=GateResponse(spec['response'],spec['actors'][0]['speed'],timing['gate_s_m'])
    delivery_ok=True; replay_error=0.; first_capture=None; first_delivery=None; query=None; response=None
    contacts=[c for c in result['contacts'] if not support_contact(c)]
    ego_contacts=[c for c in contacts if c['role']=='ego' or c['other_id']==result['actor_ids']['ego']]
    first_contact_frame=min([c['frame'] for c in contacts] or [float('inf')])
    ped_positions=[]; ped_speeds=[]; clock=True; minimum=1e9; envelope=1e9; min_ped=1e9
    brake_application=None; measured_braking=None; prev=None
    for r in rows:
        t=r['time_s'];e=r['actors']['ego'];p=r['actors']['pedestrian_0']
        d,stamp=delivery.step(t,r['captured_observations'])
        delivery_ok &= d==r['observations'] and stamp==r['observation_delivery']
        replay=policy.step(t,e,d,r['public_policy']['red_light_observed'])
        replay_error=max(replay_error,abs(replay['ax']-r['public_policy']['ax']),abs(replay['target_d']-r['public_policy']['target_d']))
        assert replay['query_time_s']==r['public_policy']['query_time_s']
        assert replay['response_request_time_s']==r['public_policy']['response_request_time_s']
        if any(q['id']==pedid for q in r['captured_observations']) and first_capture is None:first_capture=t
        if any(q['id']==pedid for q in d) and first_delivery is None:first_delivery=t
        if query is None:query=replay['query_time_s']
        if response is None:response=replay['response_request_time_s']
        if query is not None and t>=query:
            if brake_application is None and r['commands']['ego']['applied']['brake']>.05:brake_application=t
            if measured_braking is None and e['road_acceleration'][0]<-.5:measured_braking=t
        if prev is not None:clock &= abs(t-prev['time_s']-.02)<1e-7 and r['pre_frame']==prev['post_frame']
        prev=r
        for n,q in r['actors'].items():
            if n!='ego':minimum=min(minimum,Polygon(e['body']).distance(Polygon(q['body'])))
        min_ped=min(min_ped,Polygon(e['body']).distance(Polygon(p['body'])))
        ax,ay=e['road_acceleration'][:2]
        envelope=min(envelope,ax+9.81,4.905-ax,9.81-abs(ay),9.81-math.hypot(ax,ay))
        if r['post_frame']<first_contact_frame:
            ped_positions.append(p['position'][:2]);ped_speeds.append(p['speed_mps'])
    pp=np.array(ped_positions); start=np.array(spec['walker_crossing']['start'][:2]);end=np.array(spec['walker_crossing']['end'][:2]);direction=end-start;direction/=np.linalg.norm(direction)
    along=(pp-start)@direction; across=np.abs((pp-start)@np.array([-direction[1],direction[0]]))
    path_ok=bool(len(pp) and np.max(across)<=qualification['pedestrian_path_tolerance_m'] and np.min(np.diff(along))>=-.02 and max(ped_speeds)<=spec['walker_crossing']['speed_mps']+qualification['pedestrian_speed_tolerance_mps'])
    if timing['mode']=='wait_on_sidewalk':path_ok &= bool(np.max(np.linalg.norm(pp-start,axis=1))<.05)
    else:
        if not contacts:path_ok &= bool(np.linalg.norm(pp[-1]-end)<.4 and max(ped_speeds)>1.4 and ped_speeds[-1]<.05)
    # Measure terminal state through the final recorded second and post-final tick.
    terminal=json.loads((path/'terminal_state.json').read_text()); es=[r['actors']['ego'] for r in rows[-50:]]+[terminal['ego']]
    stopped=all(e['speed_mps']<=qualification['terminal_speed_mps'] for e in es)
    stable=all(abs(e['d_m'])<=qualification['terminal_lateral_m'] and abs(e['road_acceleration'][0])<=qualification['terminal_longitudinal_acceleration_mps2'] for e in es)
    from research_selection.engine.geometry import Route
    crossing_s=Route(spec['routes']['ego']).project(end)[0]
    passed=all(e['s_m']>=crossing_s+10 for e in es)
    terminal_ok=stable and (stopped or passed)
    # Construction must hold up to the first ego counterexample. Impact-generated
    # ground contacts or displaced walker footprints cannot erase that counterexample.
    first_ego_frame=min([c['frame'] for c in ego_contacts] or [float('inf')])
    first_ego_time=(first_ego_frame-rows[0]['pre_frame'])*.02
    non_ego_contacts=[c for c in contacts if c not in ego_contacts and c['frame']<first_ego_frame]
    bad_road_ego=any(r['actor']=='ego' for r in road['failed'])
    bad_road_other=any(r['actor']!='ego' and r['time_s']<first_ego_time for r in road['failed'])
    other_envelope={k:v for k,v in independent['envelope_violation_samples'].items() if k!='ego'}
    construction=bool(result['completed'] and len(rows)==round(spec['duration']/.02) and clock and query is not None and path_ok and not non_ego_contacts and not bad_road_other and not other_envelope and delivery_ok and replay_error<1e-9)
    failure=[]
    if ego_contacts:failure.append('CONTACT')
    if minimum<qualification['clearance_reserve_m']:failure.append('CLEARANCE_RESERVE')
    if envelope<0:failure.append('VEHICLE_ENVELOPE')
    if bad_road_ego:failure.append('ROAD')
    if not terminal_ok:failure.append('TERMINAL')
    margin=min((minimum-qualification['clearance_reserve_m'])/5.,envelope/9.81,1. if terminal_ok else -1.,1. if not bad_road_ego else -1.,1. if not ego_contacts else -1.)
    status='UNRESOLVED' if not construction else 'REFUTED' if failure else 'SUPPORTED'
    return dict(tag=path.name,group=timing['group'],mode=timing['mode'],condition=timing['condition'],response=spec['response'],status=status,margin=float(np.clip(margin,-1,1)) if construction else None,
        failures=failure,construction_valid=construction,pedestrian_path_valid=path_ok,contacts=len(ego_contacts),other_contacts=len(non_ego_contacts),other_envelope=other_envelope,other_road_failure=bad_road_other,
        query_s=query,first_capture_s=first_capture,first_delivery_s=first_delivery,response_request_s=response,first_brake_application_s=brake_application,first_measured_braking_s=measured_braking,
        minimum_clearance_m=minimum,pedestrian_clearance_m=min_ped,envelope_margin_mps2=envelope,terminal_ok=terminal_ok,terminal_stopped=stopped,terminal_passed=passed,
        progress_m=terminal['ego']['s_m']-rows[0]['actors']['ego']['s_m'],delivery_replay_exact=bool(delivery_ok),policy_replay_max_error=replay_error,
        trace_sha256=sha(path/'trace.jsonl.gz'))


def main():
    protocol=json.loads((CONFIG/'qualification_v1.json').read_text());q=protocol['qualification']
    jobs=protocol['jobs']; records=[]; data={}; raw={}
    for job in jobs:
        path=BASE/'B04/runs'/job['tag']
        if not (path/'full_road_review.json').exists():continue
        rec=measure(path,q);records.append(rec);write(path/'qualification.json',rec)
        rows=load(path);raw[job['tag']]=rows;data[job['tag']]=arrays(rows,28.)
    tol=dict(time_tolerance_s=.020001,ego_position_tolerance_m=q['ego_position_tolerance_m'],ego_speed_tolerance_mps=q['ego_speed_tolerance_mps'],normalized_feature_max_difference=q['feature_tolerance'],command_max_difference=q['control_tolerance'])
    comparisons=[]
    for a,b in itertools.combinations(records,2):
        if a['group']!=b['group']:continue
        kind=None
        if a['mode']==b['mode'] and a['condition']==b['condition']:kind='policy'
        elif a['mode']==b['mode'] and a['response']==b['response']:kind='information'
        elif a['condition']==b['condition'] and a['response']==b['response']:kind='mode_hidden_gate'
        if kind is None:continue
        if a['query_s'] is None or b['query_s'] is None:continue
        end=min(a['query_s'],b['query_s']);aa,bb=data[a['tag']],data[b['tag']]
        m=compare(aa,bb,end,tol)
        n=min(np.searchsorted(aa['time'],end)+1,np.searchsorted(bb['time'],end)+1)
        actor_errors={}
        for actor in raw[a['tag']][0]['actors']:
            actor_errors[actor]=max(float(np.linalg.norm(np.array(x['actors'][actor]['position'])-y['actors'][actor]['position'])) for x,y in zip(raw[a['tag']][:n],raw[b['tag']][:n]))
        memory_error=max(abs(x['commands']['ego']['request'][k]-y['commands']['ego']['request'][k]) for x,y in zip(raw[a['tag']][:max(1,n-1)],raw[b['tag']][:max(1,n-1)]) for k in ['integral','filtered_ax'])
        physical=memory_error<=q['control_tolerance'] and max(actor_errors.values())<=q['ego_position_tolerance_m'] and m['ego_speed_max_mps']<=q['ego_speed_tolerance_mps'] and m['command_max']<=q['control_tolerance']
        # Information interventions intentionally differ in delivered histories.
        matched=physical if kind=='information' else physical and m['matched']
        matched &= abs(a['query_s']-b['query_s'])<=.020001
        # Include query observation and tracker's previous command/memory boundary.
        query_feature=float(np.max(np.abs(aa['obs'][n-1]-bb['obs'][n-1])))
        if kind!='information':matched &= query_feature<=q['feature_tolerance'] and bool(np.array_equal(aa['mask'][n-1],bb['mask'][n-1]))
        comparisons.append(dict(kind=kind,tags=[a['tag'],b['tag']],matched=bool(matched),actor_position_max_m=actor_errors,controller_memory_max_difference=memory_error,query_feature_difference=query_feature,prequery=m))
    profiles=[]
    for condition in ('early','late'):
        for response in ('immediate','nominal','conditioned'):
            rs=[r for r in records if r['condition']==condition and r['response']==response]
            if len(rs)!=2:continue
            relevant=[c for c in comparisons if c['kind']=='mode_hidden_gate' and set(c['tags'])==set(r['tag'] for r in rs)]
            ok=len(relevant)==1 and relevant[0]['matched']
            ev={r['mode']:dict(status=r['status'],margin=r['margin']) for r in rs} if ok else {}
            profiles.append(dict(condition=condition,response=response,history_matched=ok,**aggregate_modes(ev)))
    out=dict(scope='One development lineage; not independent test evidence',runs=records,comparisons=comparisons,hidden_gate_profiles=profiles,complete=len(records)==len(jobs),
             all_comparisons_matched=bool(comparisons) and all(c['matched'] for c in comparisons),qualification_protocol_sha256=sha(CONFIG/'qualification_v1.json'))
    write(BASE/'QUALIFICATION.json',out)
    print(json.dumps(dict(runs=len(records),statuses={s:sum(r['status']==s for r in records) for s in ['SUPPORTED','REFUTED','UNRESOLVED']},matched=sum(c['matched'] for c in comparisons),comparisons=len(comparisons))))


if __name__=='__main__':main()
