"""Measured prefix validity kept separate from full-horizon continuation labels."""
import math
from shapely.geometry import MultiPoint
from research_selection.engine.geometry import supported_margin
from motorway_recovery_search.envelope import margins
from .common import *
from .adapter import route


def main():
 meta=read(BASE/'development_data.json');road=route().corridor(10.5);out=[]
 for rec in meta['records']:
  if rec['query']=='cue':continue
  path=BASE/'runs'/rec['tag'];rows=trace(path);initial=read(path/'initial.json');last=initial['actors'];components=dict(clearance=1e9,envelope=1e9,route_corridor_road=1e9,sideslip=1e9)
  for r in rows:
   if r['post_time_s']>rec['query_time']+1e-8:break
   e=r['actors']['ego'];hull=MultiPoint(last['ego']['body']+e['body']).convex_hull
   components['route_corridor_road']=min(components['route_corridor_road'],supported_margin(list(hull.exterior.coords)[:-1],road)-.05)
   components['sideslip']=min(components['sideslip'],(.2-abs(e['sideslip_rad']))/.2)
   for key in ['road_acceleration','fd_road_acceleration']:
    components['envelope']=min(components['envelope'],min(margins(*e[key][:2]).values())/9.80665)
   for n,s in r['actors'].items():
    if n!='ego':components['clearance']=min(components['clearance'],hull.distance(MultiPoint(last[n]['body']+s['body']).convex_hull)-.3)
   last=r['actors']
  contacts=read(path/'contacts.json');ego_id=initial['actors']['ego']['id'];boundary=rows[round(rec['query_time']/.02)]['pre_frame']
  ego_contact=any(c['frame']<=boundary and (c['role']=='ego' or c['other_id']==ego_id) for c in contacts)
  ref=read(path/'reference.json');native=ref['native_road'].get('first_failure_time_by_actor',{}).get('ego',float('inf'))<=rec['query_time']
  out.append(dict(tag=rec['tag'],prefix_end_s=rec['query_time'],original_horizon_end_s=28.,remaining_horizon_s=28-rec['query_time'],measured_prefix_components=components,ego_contact_in_prefix=ego_contact,native_road_failure_in_prefix=native,prefix_sampled_pass=not ego_contact and not native and all(v>=0 for v in components.values()),full_continuation_status=rec['status'],full_continuation_margin=rec['raw_margin']))
 write(BASE/'PREFIX_VALIDITY.json',dict(records=out,scope='Measured sampled prefix from episode origin through successor, separate from full-horizon status. Predicted prefix safety is NOT certified: missing oriented bodies/native road contact make the 99-channel imagination insufficient for an equivalent physical audit.'))
 print('Prefix checks',len(out))
if __name__=='__main__':main()
