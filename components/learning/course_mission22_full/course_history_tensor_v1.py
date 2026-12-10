"""Public-only numerical histories with ragged geometry and pending commands.

No fixed actor/vertex/queue truncation, learned actor IDs, or scenario labels.
All coordinates are derived from the supplied public capsule only. This codec
is a learning interface, not a claim that predicted geometry is physically valid.
"""
import math
import numpy as np

DENSE_NAMES=(
 'elapsed_s','remaining_s','dt_s','ego_local_x_m','ego_local_y_m','ego_local_z_m',
 'ego_s_displacement_m','ego_d_m','ego_speed_mps','ego_vx_mps','ego_vy_mps','ego_vz_mps',
 'ego_ax_mps2','ego_ay_mps2','ego_az_mps2','ego_road_vx_mps','ego_road_vy_mps','ego_road_vz_mps',
 'ego_road_ax_mps2','ego_road_ay_mps2','ego_road_az_mps2','ego_yaw_sin','ego_yaw_cos',
 'ego_road_heading_sin','ego_road_heading_cos','ego_pitch_sin','ego_pitch_cos','ego_roll_sin','ego_roll_cos',
 'road_pitch_sin','road_pitch_cos','ego_yaw_rate_radps','ego_sideslip_rad','ego_extent_x_m','ego_extent_y_m','ego_extent_z_m',
 'controller_throttle','controller_brake','controller_steer','controller_filtered_ax','controller_integral','controller_budget',
 'incoming_throttle','incoming_brake','incoming_steer','held_request_ax','held_request_target_d','held_request_ay',
 'command_delay_s','capture_age_s','delivery_age_s','red_light','cruise_mps','gate_relative_s_m',
 'max_steer_angle_rad','native_dt_s','transport_queue_known','prefix_query_offset_s',
 'prefix_pulse_start_s','prefix_pulse_end_s','prefix_pulse_ax_mps2')
ACTOR_NAMES=('local_x_m','local_y_m','local_z_m','vx_mps','vy_mps','vz_mps','speed_mps',
 'relative_s_m','relative_d_m','yaw_sin','yaw_cos','extent_x_m','extent_y_m','extent_z_m',
 'observed_long_accel_mps2','capture_age_s','in_delivered_packet')
QUEUE_NAMES=('generated_age_s','remaining_delay_s','ax_mps2','target_d_m','ay_mps2')
PREVIEW_DISTANCES=(0.,5.,10.,20.,40.,60.,80.,100.)


def rotate(vector,heading):
    x,y=vector[:2];c,s=math.cos(heading),math.sin(heading)
    return [c*x+s*y,-s*x+c*y]+list(vector[2:])


def fields(mapping,names):
    values=np.zeros(len(names),np.float64);known=np.zeros(len(names),bool)
    for i,n in enumerate(names):
        v=mapping.get(n)
        if v is None:continue
        if not math.isfinite(float(v)):raise ValueError('Nonfinite public field: '+n)
        values[i]=v;known[i]=True
    return values,known


def vector_fields(out,prefix,vector,suffix):
    if vector is not None:
        for axis,v in zip('xyz',vector):out[prefix+axis+suffix]=v


def polygon(body,center,heading):
    return np.asarray([rotate([p[0]-center[0],p[1]-center[1]],heading) for p in body],np.float64).reshape(-1,2)


def encode(capsule):
    from research_selection.engine.geometry import Route
    family=capsule['family'];records=capsule['records'];task=capsule['public_task'];const=capsule['controller_constants']
    assert family in ['motorway','pedestrian'] and records
    def own(r):return r['observation']['ego'] if family=='motorway' else r['ego']
    origin=own(records[0]);op=np.asarray(origin['position']);oh=origin['yaw_rad'];os=origin['s_m']
    route=Route(task['route_points']);dense=[];known=[];times=[];actors=[];actor_known=[];actor_ptr=[0]
    vertices=[];vertex_ptr=[0];ego_vertices=[];ego_vertex_ptr=[0];queue=[];queue_known=[];queue_ptr=[0];preview=[]
    for i,r in enumerate(records):
        t=float(r['time_s']);e=own(r);h=e['yaw_rad'];memory=r['tracker_before'];cmd=memory['cmd']
        dt=0. if not i else t-records[i-1]['time_s'];assert i==0 or dt>0
        d=dict(elapsed_s=t,remaining_s=task['horizon_end_s']-t,dt_s=dt,
            ego_s_displacement_m=e['s_m']-os,ego_d_m=e['d_m'],ego_speed_mps=e['speed_mps'],
            ego_yaw_sin=math.sin(h-oh),ego_yaw_cos=math.cos(h-oh),
            ego_road_heading_sin=math.sin(e['road_heading_rad']-oh),ego_road_heading_cos=math.cos(e['road_heading_rad']-oh),
            ego_yaw_rate_radps=e.get('yaw_rate_radps'),ego_sideslip_rad=e.get('sideslip_rad'),
            controller_filtered_ax=memory['filtered_ax'],controller_integral=memory['integral'],controller_budget=memory['budget'],
            cruise_mps=task['cruise_mps'],max_steer_angle_rad=const['max_angle'],native_dt_s=const['dt'],transport_queue_known=1.)
        local=rotate(np.asarray(e['position'])-op,oh);vector_fields(d,'ego_local_',local,'_m')
        vector_fields(d,'ego_v',rotate(e['velocity'],h),'_mps')
        vector_fields(d,'ego_a',rotate(e['acceleration'],h),'_mps2')
        vector_fields(d,'ego_road_v',e['road_velocity'],'_mps')
        vector_fields(d,'ego_road_a',e['road_acceleration'],'_mps2')
        vector_fields(d,'ego_extent_',e.get('extent'),'_m')
        rotation=e.get('rotation_deg')
        if rotation is not None:
            for name,angle in [('pitch',rotation[0]),('roll',rotation[2])]:
                d['ego_'+name+'_sin']=math.sin(math.radians(angle));d['ego_'+name+'_cos']=math.cos(math.radians(angle))
        # Road pitch is what the native longitudinal controller uses; it is public.
        if e.get('road_rotation_deg') is not None:
            d['road_pitch_sin']=math.sin(math.radians(e['road_rotation_deg'][0]));d['road_pitch_cos']=math.cos(math.radians(e['road_rotation_deg'][0]))
        for k in ['throttle','brake','steer']:
            d['controller_'+k]=cmd[k];d['incoming_'+k]=(r.get('applied_before') or cmd)[k]
        request=r.get('request_before') if family=='motorway' else (records[i-1].get('past_request') if i else None)
        if request is not None:
            d.update(held_request_ax=request.get('ax'),held_request_target_d=request.get('target_d'),held_request_ay=request.get('ay'))
        if family=='motorway':
            packet=r['observation'];objects=packet.get('memory',packet['objects'])
            live={a['track'] for a in packet['objects']}
            capture=packet.get('capture_time_s');delivery=packet.get('delivery_time_s')
            d['command_delay_s']=task['command_delay_s'];pending=r['pending_before']
        else:
            objects=r['observations'];live=None;capture=r['delivery']['capture_time_s'];delivery=r['delivery']['availability_time_s'];pending=[]
            d.update(command_delay_s=0.,red_light=float(r['red_light']),gate_relative_s_m=task['gate_s_m']-e['s_m'])
        for name in ['query_offset_s','pulse_start_s','pulse_end_s','pulse_ax_mps2']:
            d['prefix_'+name]=task.get('prefix',{}).get(name)
        d['capture_age_s']=None if capture is None else t-capture
        d['delivery_age_s']=None if delivery is None else t-delivery
        dv,dm=fields(d,DENSE_NAMES);dense.append(dv);known.append(dm);times.append(t)
        ev=polygon(e.get('body',[]),e['position'],h);ego_vertices.extend(ev);ego_vertex_ptr.append(len(ego_vertices))
        pv=[]
        for distance in PREVIEW_DISTANCES:
            point=route.at(e['s_m']+distance);pos=rotate(np.asarray(point[:3])-np.asarray(e['position']),h)
            pv.append(pos+[math.sin(point[3]-h),math.cos(point[3]-h)])
        preview.append(pv)
        for a in objects:
            center=a['position'];pos=rotate(np.asarray(center)-np.asarray(e['position']),h)
            v=rotate(a['velocity'],h) if a.get('velocity') is not None else None
            stamp=a.get('capture_time_s',capture);assert stamp is not None and stamp<=t+1.e-8
            ad=dict(speed_mps=a.get('speed_mps'),capture_age_s=t-stamp,
                in_delivered_packet=float(live is None or a['track'] in live),observed_long_accel_mps2=a.get('observed_long_accel_mps2'))
            vector_fields(ad,'local_',pos,'_m');vector_fields(ad,'v',v,'_mps');vector_fields(ad,'extent_',a.get('extent'),'_m')
            if a.get('s_m') is not None:ad['relative_s_m']=a['s_m']-e['s_m']
            if a.get('d_m') is not None:ad['relative_d_m']=a['d_m']-e['d_m']
            if a.get('yaw_rad') is not None:ad.update(yaw_sin=math.sin(a['yaw_rad']-h),yaw_cos=math.cos(a['yaw_rad']-h))
            av,am=fields(ad,ACTOR_NAMES);actors.append(av);actor_known.append(am)
            points=polygon(a['body'],center,h);vertices.extend(points);vertex_ptr.append(len(vertices))
        actor_ptr.append(len(actors))
        for q in pending:
            assert q['generated_s']<t+1.e-8
            v,m=fields(dict(generated_age_s=t-q['generated_s'],remaining_delay_s=q['apply_s']-t,
                ax_mps2=q['request']['ax'],target_d_m=q['request']['target_d'],ay_mps2=q['request'].get('ay')),QUEUE_NAMES)
            queue.append(v);queue_known.append(m)
        queue_ptr.append(len(queue))
    assert abs(times[-1]-capsule['query_s'])<1.e-8
    result=dict(dense=np.asarray(dense),dense_known=np.asarray(known),time_s=np.asarray(times),
        actors=np.asarray(actors,np.float64).reshape(-1,len(ACTOR_NAMES)),actor_known=np.asarray(actor_known,bool).reshape(-1,len(ACTOR_NAMES)),actor_ptr=np.asarray(actor_ptr,np.int64),
        vertices=np.asarray(vertices,np.float64).reshape(-1,2),vertex_ptr=np.asarray(vertex_ptr,np.int64),
        ego_vertices=np.asarray(ego_vertices,np.float64).reshape(-1,2),ego_vertex_ptr=np.asarray(ego_vertex_ptr,np.int64),
        queue=np.asarray(queue,np.float64).reshape(-1,len(QUEUE_NAMES)),queue_known=np.asarray(queue_known,bool).reshape(-1,len(QUEUE_NAMES)),queue_ptr=np.asarray(queue_ptr,np.int64),
        route_preview=np.asarray(preview,np.float64),steering_curve=np.asarray(const['curve'],np.float64))
    assert all(np.isfinite(v).all() for v in result.values())
    assert len(result['vertex_ptr'])==len(result['actors'])+1
    return result


def schema():
    return dict(dense=list(DENSE_NAMES),actors=list(ACTOR_NAMES),queue=list(QUEUE_NAMES),
        route_preview_distances_m=list(PREVIEW_DISTANCES),route_preview_fields=['local_x','local_y','local_z','heading_sin','heading_cos'],
        numeric_precision='float64 preprocessing; model conversion requires separate measured validation',
        actor_identity='No IDs or role names in numeric fields; actors are unordered per-time sets.',
        source_contract='Delivered geometry only. Current invisible geometry is never filled from simulator state.',
        masks='Unknown fields are zero with a false mask. Absence of an actor is separate from zero-valued measurements.',
        queue_semantics='All pending known native commands retained, including commands due at this decision before current processing.',
        prediction_scope='This codec does not qualify a learned decoder, actor tracking, generated policy feedback, or a new model fit.')
