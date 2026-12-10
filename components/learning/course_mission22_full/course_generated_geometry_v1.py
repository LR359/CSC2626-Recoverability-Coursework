"""Invert the course physical observation representation into native feedback.

Only the public initial coordinate anchor, clock, model geometry and carried
applied controls are accepted. Missing required geometry raises an error; there
is no hidden-state lookup, generic-vehicle substitution or future association.
"""
import copy
import math
import numpy as np

from .course_history_tensor_v1 import DENSE_NAMES, ACTOR_NAMES, rotate
from .course_physical_targets_v1 import EGO_NAMES, EGO_INDICES, NEW_TRACK_CAPACITY


def anchor(capsule):
    first=capsule['records'][0]
    ego=first['observation']['ego'] if capsule['family']=='motorway' else first['ego']
    return {key:copy.deepcopy(ego[key]) for key in ['position','yaw_rad','s_m']}


def available(values,mask,names):
    values=np.asarray(values,dtype=float);mask=np.asarray(mask,dtype=bool)
    assert values.shape==mask.shape==(len(names),)
    if not np.isfinite(values[mask]).all():raise ValueError('Nonfinite generated measurement')
    return {name:float(v) for name,v,ok in zip(names,values,mask) if ok}


def angle(values,prefix):
    y,x=values[prefix+'_sin'],values[prefix+'_cos']
    if math.hypot(x,y)<1.e-8:raise ValueError('Undefined generated orientation')
    return math.atan2(y,x)


def vector(values,prefix,suffix):return [values[prefix+axis+suffix] for axis in 'xyz']


def global_body(body,center,heading):
    body=np.asarray(body,dtype=float).reshape(-1,2)
    if not np.isfinite(body).all():raise ValueError('Nonfinite generated footprint')
    if len(body) and len(body)<3:raise ValueError('Incomplete generated footprint')
    return [(np.asarray(rotate(p,-heading))+np.asarray(center[:2])).tolist() for p in body]


def restore_ego(values,mask,body,origin):
    d=available(values,mask,EGO_NAMES);h=origin['yaw_rad']+angle(d,'ego_yaw')
    position=(np.asarray(origin['position'])+rotate(vector(d,'ego_local_','_m'),-origin['yaw_rad'])).tolist()
    e=dict(position=position,yaw_rad=h,s_m=origin['s_m']+d['ego_s_displacement_m'],d_m=d['ego_d_m'],
           speed_mps=d['ego_speed_mps'],road_heading_rad=origin['yaw_rad']+angle(d,'ego_road_heading'),
           road_velocity=vector(d,'ego_road_v','_mps'),road_acceleration=vector(d,'ego_road_a','_mps2'),
           velocity=rotate(vector(d,'ego_v','_mps'),-h),acceleration=rotate(vector(d,'ego_a','_mps2'),-h))
    if e['speed_mps']<0:raise ValueError('Negative generated speed')
    e['road_rotation_deg']=[math.degrees(angle(d,'road_pitch')),0.,math.degrees(e['road_heading_rad'])]
    for name,output in [('ego_yaw_rate_radps','yaw_rate_radps'),('ego_sideslip_rad','sideslip_rad')]:
        if name in d:e[output]=d[name]
    if all('ego_extent_'+axis+'_m' in d for axis in 'xyz'):e['extent']=vector(d,'ego_extent_','_m')
    if all('ego_'+name+'_'+part in d for name in ['pitch','roll'] for part in ['sin','cos']):
        e['rotation_deg']=[math.degrees(angle(d,'ego_pitch')),math.degrees(h),math.degrees(angle(d,'ego_roll'))]
    if len(body):e['body']=global_body(body,position,h)
    return e,d


def restore_actor(values,mask,body,time_s,ego,key):
    d=available(values,mask,ACTOR_NAMES)
    pos=(np.asarray(ego['position'])+rotate(vector(d,'local_','_m'),-ego['yaw_rad'])).tolist()
    if not len(body):raise ValueError('Observed generated actor has no measured footprint')
    age=d['capture_age_s']
    if age<-1.e-8:raise ValueError('Generated actor capture occurs in the future')
    a=dict(track=key,position=pos,body=global_body(body,pos,ego['yaw_rad']),capture_time_s=time_s-age,
           speed_mps=d['speed_mps'])
    if a['speed_mps']<0:raise ValueError('Negative generated actor speed')
    if all('v'+axis+'_mps' in d for axis in 'xyz'):a['velocity']=rotate(vector(d,'v','_mps'),-ego['yaw_rad'])
    if all('extent_'+axis+'_m' in d for axis in 'xyz'):a['extent']=vector(d,'extent_','_m')
    if 'relative_s_m' in d:a['s_m']=ego['s_m']+d['relative_s_m']
    if 'relative_d_m' in d:a['d_m']=ego['d_m']+d['relative_d_m']
    if 'yaw_sin' in d and 'yaw_cos' in d:a['yaw_rad']=ego['yaw_rad']+angle(d,'yaw')
    if 'observed_long_accel_mps2' in d:a['observed_long_accel_mps2']=d['observed_long_accel_mps2']
    return a,bool(d['in_delivered_packet']>=.5)


def restore_frame(ego_values,ego_known,ego_body,actor_values,actor_known,bodies,keys,
                  *,origin,time_s,family,horizon_end_s,previous_applied):
    assert len(actor_values)==len(actor_known)==len(bodies)==len(keys)
    if len(set(keys))!=len(keys):raise ValueError('Duplicate generated track keys')
    ego,d=restore_ego(ego_values,ego_known,ego_body,origin)
    actors=[];objects=[]
    for v,m,body,key in zip(actor_values,actor_known,bodies,keys):
        a,delivered=restore_actor(v,m,body,time_s,ego,key);actors.append(a)
        if delivered:objects.append(a)
    if any(d[name]<-1.e-8 for name in ['capture_age_s','delivery_age_s'] if name in d):
        raise ValueError('Generated packet arrives from the future')
    capture=time_s-d['capture_age_s'] if 'capture_age_s' in d else None
    delivery=time_s-d['delivery_age_s'] if 'delivery_age_s' in d else None
    if capture is None or delivery is None:
        if family!='pedestrian' or actors or (capture is not None and delivery is None):
            raise ValueError('Inconsistent packet availability and generated actors')
        # Before the first delayed pedestrian packet, capture is unknown while
        # the public availability clock can already be known. Preserve both masks.
    if family=='motorway':
        return dict(ego=ego,memory=actors,objects=objects,capture_time_s=capture,delivery_time_s=delivery,
                    previous_applied=copy.deepcopy(previous_applied),remaining_horizon_s=horizon_end_s-time_s)
    if family!='pedestrian':raise ValueError('Unknown native interface')
    if 'body' not in ego:raise ValueError('Pedestrian policy requires observed ego footprint')
    return dict(ego=ego,observations=actors,red_light=bool(d['red_light']>=.5),
                delivery=dict(capture_time_s=capture,availability_time_s=delivery))


def array_frame(arrays,index,keys,**kwargs):
    lo,hi=arrays['actor_ptr'][index:index+2];eb,ee=arrays['ego_vertex_ptr'][index:index+2]
    bodies=[arrays['vertices'][arrays['vertex_ptr'][i]:arrays['vertex_ptr'][i+1]] for i in range(lo,hi)]
    return restore_frame(arrays['dense'][index,EGO_INDICES],arrays['dense_known'][index,EGO_INDICES],
                         arrays['ego_vertices'][eb:ee],arrays['actors'][lo:hi],arrays['actor_known'][lo:hi],bodies,keys,**kwargs)


class GeneratedTrackKeys:
    """Allocate anonymous identities on first predicted appearance, never by a target."""
    def __init__(self,known_keys):
        self.known_keys=list(known_keys);self.new={}

    def key(self,slot):
        if slot<len(self.known_keys):
            if self.known_keys[slot] is None:raise ValueError('Padded known slot has no identity')
            return self.known_keys[slot]
        index=slot-len(self.known_keys)
        if not 0<=index<NEW_TRACK_CAPACITY:raise ValueError('Anonymous slot outside registered capacity')
        if index not in self.new:self.new[index]=('imagined_new_track',index)
        return self.new[index]


def decoded_frame(decoded,normalizer,known_slots,keys,**kwargs):
    """One model step, already selected from batch/time; no reference target input.

    Numeric means and availability/presence logits are decoded literally. Invalid
    generated geometry is rejected, never silently replaced by measured feedback.
    The caller must record invalid-prediction coverage and controller failures.
    """
    def array(value):return value.detach().float().cpu().numpy() if hasattr(value,'detach') else np.asarray(value)
    assert len(keys.known_keys)==len(known_slots), 'Public track keys must retain the padded known-slot layout'
    e={k:array(v) for k,v in decoded['ego'].items()};a={k:array(v) for k,v in decoded['actors'].items()}
    ego=e['mean']*np.asarray(normalizer['blocks']['dense']['scale'])[EGO_INDICES]+np.asarray(normalizer['blocks']['dense']['mean'])[EGO_INDICES]
    ego[EGO_NAMES.index('red_light')]=float(e['binary_logits']>=0)
    body=e['body_mean'][e['body_present_logits']>=0] if e['body_available_logits']>=0 else []
    values=[];masks=[];bodies=[];identities=[]
    for slot in np.flatnonzero(a['present_logits']>=0):
        if slot<len(known_slots) and not known_slots[slot]:continue
        v=a['mean'][slot]*np.asarray(normalizer['blocks']['actors']['scale'])+np.asarray(normalizer['blocks']['actors']['mean'])
        v[ACTOR_NAMES.index('in_delivered_packet')]=float(a['binary_logits'][slot]>=0)
        values.append(v);masks.append(a['known_logits'][slot]>=0)
        bodies.append(a['body_mean'][slot][a['body_present_logits'][slot]>=0] if a['body_available_logits'][slot]>=0 else [])
        identities.append(keys.key(int(slot)))
    return restore_frame(ego,e['known_logits']>=0,body,values,masks,bodies,identities,**kwargs)
