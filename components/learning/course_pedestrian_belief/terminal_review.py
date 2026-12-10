"""Conservative post-final-tick closure, additional to every-frame trace checks."""
import argparse
import json
import math
from shapely.geometry import Polygon
from .common import BASE,write


def review_all(paths=None):
    import carla
    from base_scenes.runtime import connect
    c=connect();w=c.get_world()
    assert not any(a.type_id.startswith(('vehicle.','walker.','sensor.')) for a in w.get_actors())
    if not w.get_map().name.endswith('/Town10HD'):w=c.load_world('Town10HD')
    road=w.get_map();count=0
    for p in (paths if paths is not None else sorted((BASE/'B04/runs').iterdir())):
        if not (p/'terminal_state.json').exists():continue
        states=json.loads((p/'terminal_state.json').read_text());e=states['ego'];fail=[]
        for name,q in states.items():
            ped=name.startswith('pedestrian');kind=carla.LaneType.Driving | carla.LaneType.Sidewalk if ped else carla.LaneType.Driving
            for xy in q['body']:
                z=q['position'][2];wp=road.get_waypoint(carla.Location(x=xy[0],y=xy[1],z=z),project_to_road=False,lane_type=kind)
                if wp is not None and abs(wp.transform.location.z-z)<1.5:continue
                hits=w.cast_ray(carla.Location(x=xy[0],y=xy[1],z=z+1),carla.Location(x=xy[0],y=xy[1],z=z-1.5))
                allowed=('Roads','RoadLines','Sidewalks') if ped else ('Roads','RoadLines')
                if not any(str(h.label) in allowed and abs(h.location.z-z)<1.5 for h in hits):fail.append(dict(actor=name,xy=xy))
        gaps={n:Polygon(e['body']).distance(Polygon(q['body'])) for n,q in states.items() if n!='ego'}
        ax,ay=e['road_acceleration'][:2];env=min(ax+9.81,4.905-ax,9.81-abs(ay),9.81-math.hypot(ax,ay))
        write(p/'terminal_review.json',dict(time_s=28.,road_failures=fail,ego_clearances_m=gaps,envelope_margin_mps2=env,scope='Native road/body and raw envelope check after the final physics tick'))
        count+=1
    print('Post-final-tick reviews:',count)


def measure(path,q):
    from .audit import measure as original
    r=original(path,q)
    closure=json.loads((path/'terminal_review.json').read_text())
    gap=min(closure['ego_clearances_m'].values());env=closure['envelope_margin_mps2'];failed=closure['road_failures']
    r['minimum_clearance_m']=min(r['minimum_clearance_m'],gap)
    r['pedestrian_clearance_m']=min(r['pedestrian_clearance_m'],closure['ego_clearances_m']['pedestrian_0'])
    r['envelope_margin_mps2']=min(r['envelope_margin_mps2'],env)
    r['post_final_tick_checked']=True
    extra=[]
    if gap<q['clearance_reserve_m']:extra.append('CLEARANCE_RESERVE')
    if env<0:extra.append('VEHICLE_ENVELOPE')
    if any(f['actor']=='ego' for f in failed):extra.append('ROAD')
    if not r['contacts'] and any(f['actor']!='ego' for f in failed):r.update(status='UNRESOLVED',margin=None,construction_valid=False)
    if r['construction_valid']:
        r['failures']=sorted(set(r['failures']+extra))
        if extra:r['status']='REFUTED'
        r['margin']=min(r['margin'],max(-1.,min(1.,(gap-q['clearance_reserve_m'])/5,env/9.81,-1. if 'ROAD' in extra else 1.)))
    return r


if __name__=='__main__':
    review_all()
    import os,sys
    sys.stdout.flush();os._exit(0)
