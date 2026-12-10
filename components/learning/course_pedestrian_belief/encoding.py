"""Public-only encoding with imagination steps aligned to the original cue."""
import numpy as np
from research_selection.engine.geometry import Route
from course_comparison.data import features
from course_pedestrian.prepare import support_contact

def encode(rows,spec,result):
    geometry=spec['routes']['ego']
    route=geometry if isinstance(geometry,Route) else Route(geometry)
    slots={};memory={};previous={};xs=[];ms=[]
    qs=next(r['time_s'] for r in rows if r['public_policy']['new_query'])
    oq=next(i for i,r in enumerate(rows) if r['actors']['ego']['s_m']>=90.)
    qi=round(qs/.02);indices=sorted(set(list(range(0,oq,5))+list(range(oq,len(rows),5))+[qi,oq]))
    for r in rows:
        fresh=[]; stamp=r['observation_delivery']['capture_time_s']
        for a in sorted(r['observations'],key=lambda a:tuple(a['position'][:2])):
            if a['id'] not in slots:slots[a['id']]=len(slots)
            k=slots[a['id']];s,d,_=route.project(a['position'][:2]);old=memory.get(k)
            acc=None
            if old is not None and stamp>old['capture_time_s']+1e-8:acc=(a['speed_mps']-old['speed_mps'])/(stamp-old['capture_time_s'])
            memory[k]=dict(track=k,s_m=s,d_m=d,speed_mps=a['speed_mps'],velocity=a['velocity'],observed_long_accel_mps2=acc,capture_time_s=stamp)
            fresh.append(memory[k])
        assert len(slots)<=11
        packet=dict(ego=r['actors']['ego'],remaining_horizon_s=28-r['time_s'],previous_applied=previous,objects=fresh,memory=list(memory.values()),delivery_time_s=r['time_s'])
        x,m=features(packet,spec['timing']['observation_delay_s']);xs.append(x);ms.append(m)
        previous=r['commands']['ego']['applied']
    contacts=[c['frame'] for c in result['contacts'] if not support_contact(c)];first=min(contacts or [float('inf')])
    actions=[];valid=[]
    for i,j in zip(indices,indices[1:]):
        assert 0<j-i<=5
        a=np.zeros((5,6),np.float32)
        for k,r in enumerate(rows[i:j]):
            c=r['commands']['ego']['applied'];p=r['public_policy']
            a[k]=[c['throttle'],c['brake'],c['steer'],p['ax']/10,p['target_d']/7,1]
        actions.append(a.ravel());valid.append(rows[j]['post_frame']<first)
    return dict(obs=np.array(xs)[indices],mask=np.array(ms)[indices],action=np.array(actions),valid=np.array(valid,np.float32),
                query_index=indices.index(qi),original_query_index=indices.index(oq),indices=indices,time=np.array([rows[i]['time_s'] for i in indices]))
