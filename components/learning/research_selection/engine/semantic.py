"""Scene construction checks independent of ego maneuver success or collision outcome."""
import math
from .geometry import Route
from shapely.geometry import LineString,Polygon

def audit_definition(d,site):
 p=d['public'];a=Route(p['ego_route']);b=Route(site['other_route']);checks={}
 checks['map_hash_present']=len(site['map_hash'])==64
 checks['connected_ego_route']=bool(max(a.lengths)<4.2)
 checks['connected_actor_route']=bool(max(b.lengths)<4.2)
 checks['full_width_lanes']=site['width']>3 and site['other_width']>3
 if p['maneuver']=='pass_return':
  dot=math.cos(a.at(a.length/2)[3]-b.at(b.length/2)[3]);checks['opposing_direction']=dot<-.8
  checks['obstruction_in_home_lane']=any(abs(a.project(x['pose'][:2])[1])<.1 for x in d['static'] if x['role']=='parked_obstruction')
  mr=Route(p['maneuver_route']);checks['pass_and_return_path']=abs(a.project(mr.at(mr.length-15)[:2])[1])<.2
 elif p['maneuver']=='merge':
  checks['target_same_direction']=math.cos(a.at(a.length/2)[3]-b.at(b.length/2)[3])>.8
  checks['physical_closure_defined']=sum(x['role']=='lane_end_barrier' for x in d['static'])>=3 and p['closure_start_s']<p['closure_end_s']<a.length
  checks['target_continues']=b.length>p['closure_end_s']+40
  checks['two_gap_actors']=len(d['actors'])>=2
 else:
  checks['real_junction']=site.get('junction_id',-1)>=0
  inter=LineString(a.xy).intersection(LineString(b.xy));checks['actual_crossing_routes']=not inter.is_empty
  checks['independent_exit_region']=p['exit_s']>p['conflict_s']
 return dict(valid=all(checks.values()),checks=checks,scope='Construction predicates only; ego events and mechanism contrasts are separately measured, never scene prerequisites.')
