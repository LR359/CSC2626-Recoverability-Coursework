"""Continuous derivative of validated decoded geometry -> public numerical frame.

Native conversion remains authoritative for values and validity. This supplies
the analytic derivative of continuous fields while holding availability, presence,
vertex selection, track association and route segment choices fixed. It never
relaxes a gate, invents an observation or differentiates the native controller.
"""
import torch

from .course_history_tensor_v1 import DENSE_NAMES,ACTOR_NAMES,PREVIEW_DISTANCES
from .course_physical_targets_v1 import EGO_NAMES,EGO_INDICES


def constants(value,reference):
    return torch.as_tensor(value,device=reference.device,dtype=torch.float64)


def physical(value,stats):
    return value.double()*constants(stats['scale'],value)+constants(stats['mean'],value)


def normalize(value,stats):
    return (value-constants(stats['mean'],value))/constants(stats['scale'],value)


def unit_angles(values,names,prefixes):
    replacements={}
    for prefix in prefixes:
        iy,ix=names.index(prefix+'_sin'),names.index(prefix+'_cos')
        y,x=values[...,iy],values[...,ix]
        squared=y.square()+x.square()
        # Unknown orientation pairs can be zero and are masked later. Required
        # orientations already passed the native angle() validity threshold.
        safe=torch.sqrt(squared.clamp_min(1.e-16))
        replacements[iy]=y/safe;replacements[ix]=x/safe
    return torch.stack([replacements.get(i,values[...,i]) for i in range(len(names))],-1)


def rotate_to_world(vector,heading):
    c,s=torch.cos(heading),torch.sin(heading)
    return torch.stack([c*vector[...,0]-s*vector[...,1],s*vector[...,0]+c*vector[...,1],vector[...,2]],-1)


def route_preview(ego,origin,task):
    heading=constants(origin['yaw_rad'],ego)+torch.atan2(ego[EGO_NAMES.index('ego_yaw_sin')],ego[EGO_NAMES.index('ego_yaw_cos')])
    local=ego[[EGO_NAMES.index('ego_local_'+axis+'_m') for axis in 'xyz']]
    position=constants(origin['position'],ego)+rotate_to_world(local,constants(origin['yaw_rad'],ego))
    longitudinal=constants(origin['s_m'],ego)+ego[EGO_NAMES.index('ego_s_displacement_m')]
    points=constants(task['route_points'],ego)
    segment=points[1:,:2]-points[:-1,:2]
    length=torch.linalg.vector_norm(segment,dim=-1)
    knots=torch.cat([length.new_zeros(1),length.cumsum(0)])
    distance=(longitudinal+constants(PREVIEW_DISTANCES,ego)).clamp(0.,float(knots[-1]))
    index=(torch.searchsorted(knots,distance.detach(),right=True)-1).clamp(0,len(segment)-1)
    fraction=(distance-knots[index])/length[index]
    location=points[index]*(1-fraction[:,None])+points[index+1]*fraction[:,None]
    if location.shape[-1]<3:location=torch.cat([location,torch.zeros_like(location[:,:1])],-1)
    delta=location[:,:3]-position
    c,s=torch.cos(heading),torch.sin(heading)
    local=torch.stack([c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1],delta[:,2]],-1)
    yaw=torch.atan2(segment[index,1],segment[index,0])-heading
    return torch.cat([local,torch.sin(yaw)[:,None],torch.cos(yaw)[:,None]],-1)


def continuous_candidates(literal,decoded,normalizer,known_slots,origin,task,family):
    """Analytic continuous values in the native encoder's layout, before bridging."""
    assert literal['dense'].shape[:2]==(1,1),'One validated generated frame at a time'
    stats=normalizer['blocks'];e=decoded['ego'];a=decoded['actors']
    ego_stats={k:[stats['dense'][k][i] for i in EGO_INDICES] for k in ['mean','scale']}
    ego=unit_angles(physical(e['mean'],ego_stats),EGO_NAMES,
        ['ego_yaw','ego_road_heading','ego_pitch','ego_roll','road_pitch'])
    # Constant/public execution fields have no decoder derivative. Clone literal
    # values for those fields so numeric parity checks cover the full frame.
    dense=literal['dense'].double().clone()
    for j,name in enumerate(EGO_NAMES):
        if name=='red_light':continue  # native discrete predicate
        i=DENSE_NAMES.index(name)
        dense[0,0,i]=(ego[j]-stats['dense']['mean'][i])/stats['dense']['scale'][i]
    if family=='pedestrian':
        i=DENSE_NAMES.index('gate_relative_s_m')
        gate=task['gate_s_m']-origin['s_m']-ego[EGO_NAMES.index('ego_s_displacement_m')]
        dense[0,0,i]=(gate-stats['dense']['mean'][i])/stats['dense']['scale'][i]
    dense=torch.where(literal['dense_known'],dense,torch.zeros_like(dense))
    selected=[i for i in range(len(a['present_logits'])) if bool(a['present_logits'][i].detach()>=0)
              and (i>=len(known_slots) or bool(known_slots[i]))]
    assert len(selected)==int(literal['actor_present'].sum())
    actors=literal['actors'].double().clone();vertices=literal['vertices'].double().clone()
    for row,slot in enumerate(selected):
        values=unit_angles(physical(a['mean'][slot],stats['actors']),ACTOR_NAMES,['yaw'])
        for i,name in enumerate(ACTOR_NAMES):
            if name=='in_delivered_packet':continue
            actors[0,0,row,i]=(values[i]-stats['actors']['mean'][i])/stats['actors']['scale'][i]
        chosen=(a['body_present_logits'][slot].detach()>=0)
        if not bool(a['body_available_logits'][slot].detach()>=0):chosen=torch.zeros_like(chosen)
        body=a['body_mean'][slot][chosen].double();count=len(body)
        assert count==int(literal['vertex_valid'][0,0,row].sum())
        vertices[0,0,row,:count]=normalize(body,stats['vertices'])
    actors=torch.where(literal['actor_known'],actors,torch.zeros_like(actors))
    chosen=e['body_present_logits'].detach()>=0
    if not bool(e['body_available_logits'].detach()>=0):chosen=torch.zeros_like(chosen)
    body=e['body_mean'][chosen].double();count=len(body)
    assert count==int(literal['ego_vertex_valid'].sum())
    own=literal['ego_vertices'].double().clone();own[0,0,:count]=normalize(body,stats['ego_vertices'])
    preview=normalize(route_preview(ego,origin,task),stats['route_preview'])[None,None]
    return dict(dense=dense,actors=actors,vertices=vertices,ego_vertices=own,route_preview=preview)


def restore_gradients(literal,decoded,normalizer,known_slots,origin,task,family):
    candidates=continuous_candidates(literal,decoded,normalizer,known_slots,origin,task,family)
    result=dict(literal)
    for name,value in candidates.items():
        value=value.to(literal[name].dtype)
        if not bool(torch.isfinite(value).all()):raise ValueError('Nonfinite continuous feedback derivative')
        # Preserve the exact validated native forward value. Only the continuous
        # derivative is supplied by the equivalent analytic geometry above.
        result[name]=literal[name]+(value-value.detach())
    return result
