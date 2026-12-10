"""Custom traffic contracts instantiated on measured lane routes; outcomes never assigned."""
import math,copy
from .geometry import Route
from .policies import library
HORIZONS={'SF01':45.,'SF02':40.,'SF03':35.,'SF04':45.}
def shifted(route,offset,start,end):
 r=Route(route);out=[]
 for s in range(int(r.length)+1):
  u=max(0,min(1,(s-start)/(end-start)));blend=u*u*(3-2*u);out.append(r.at(s,offset*blend)[:3])
 return out

def definition(parent,site,mode):
 family=parent['family'];variant=parent['variant'];r=Route(site['ego_route']);other=Route(site['other_route']);p=parent.get('parameters',{});speed=p.get('actor_speed',4.);gap=p.get('phase_m',25.);actors=[];static=[]
 cx=site.get('conflict_s',50.);exit_s=site.get('junction_exit_s',85.);target_xy=other.at(other.length/2)[:2];_,offset,_=r.project(target_xy)
 public=dict(version='semantic-contract-v1',ego_route=site['ego_route'],rear_road_points=site.get('rear_road_points',[]),maneuver_route=site['ego_route'],cross_route=site['other_route'],road_width=site['width'],other_width=site['other_width'],horizon_s=HORIZONS[family],continuation_s=4.,reserve_m=.3,road_reserve_m=.05,operating_acceleration_mps2=8.,physical_acceleration_mps2=15.,sensor_range_m=200.,sensor_delay_ticks=0,command_delay_ticks=0,conflict_center=r.at(cx)[:2],conflict_s=cx,exit_s=exit_s,target_offset=offset,wait_s=cx-17,observation_s=cx-9,abort_end_s=cx-12,maneuver_end_s=exit_s+8,requires_coverage=False,information_regime=parent.get('regime','K'))
 def moving(route,start,law,role):actors.append(dict(route=route,start_s=max(3,min(Route(route).length-12,start)),law=law,role=role,blueprint='vehicle.tesla.model3'))
 def law(kind='cruise',v=speed,**kw):return dict(mode=kind,speed=v,reaction_s=p.get('reaction_s',.4),command_delay_s=0.,response_distance=2.8,**kw)
 if family=='SF01':
  obstacle=p.get('obstruction_s',50.);public.update(maneuver='pass_return',conflict_s=obstacle,exit_s=obstacle+32,wait_s=obstacle-17,observation_s=obstacle-14,abort_end_s=obstacle-8,maneuver_end_s=obstacle+32,conflict_center=r.at(obstacle)[:2])
  mr=[]
  for ss in range(int(r.length)+1):
   u=max(0,min(1,(ss-(obstacle-30))/18));v=max(0,min(1,(ss-(obstacle+10))/20));d=offset*(u*u*(3-2*u)-v*v*(3-2*v));mr.append(r.at(ss,d)[:3])
  public['maneuver_route']=mr;static.append(dict(pose=r.at(obstacle),blueprint='vehicle.tesla.model3',role='parked_obstruction'))
  start=other.length-(obstacle+gap)
  moving(site['other_route'],start,law('yield' if mode=='yield' else 'cruise'),'opposing')
  if variant in ['C','E']:
   moving(site['ego_route'],obstacle+35,law('stopped',v=0.) if variant=='E' else law('queue',v=3.,release_s=8.),'return_constraint')
 elif family=='SF02':
  public.update(maneuver='merge',ego_spawn_s=20.,wait_s=55.,observation_s=58.,abort_end_s=78.,maneuver_end_s=75.,conflict_s=68.,conflict_center=r.at(68)[:2],exit_s=95.,closure_start_s=75.,closure_end_s=98.)
  end=p.get('lane_end_s',98.);public.update(closure_start_s=end-23.,closure_end_s=end,abort_end_s=end-20.,exit_s=end-3.,wait_s=min(55.,end-43),observation_s=min(58.,end-40))
  public['maneuver_route']=shifted(site['ego_route'],offset,35,70)
  # A physically marked construction taper removes the source corridor by 78 m.
  for ss in range(int(public['closure_start_s']),int(public['closure_end_s'])+3,5):
   dd=site['width']/2*(1-(ss-public['closure_start_s'])/23.);static.append(dict(pose=r.at(ss,dd),blueprint='static.prop.streetbarrier',role='closure_marker'))
  for dd in [-1.,0.,1.]:static.append(dict(pose=r.at(public['closure_end_s']+2,dd),blueprint='static.prop.streetbarrier',role='lane_end_barrier',rotate=90))
  moving(site['other_route'],max(5,35-gap),law('yield' if mode=='yield' else 'cruise'),'target_rear');moving(site['other_route'],75+gap*.5,law('cruise',v=speed*.9),'target_front')
 elif family=='SF03':
  public.update(maneuver='cross',requires_coverage=variant!='A',accepted_terminals=['protected_hold','cleared_conflict'])
  # Physical parked van intercepts approach-to-crossing sightlines. Placement is geometry-based.
  apos=other.at(site['other_conflict_s']-(8. if variant=='E' else gap));ep=r.at(4);u=.55;occ=[ep[i]*(1-u)+apos[i]*u for i in range(3)]+[r.at(cx)[3]+math.pi/6]
  if variant!='A':static.append(dict(pose=occ,blueprint='vehicle.mercedes.sprinter',role='opaque_parked_van'))
  if mode!='absent':moving(site['other_route'],site['other_conflict_s']-gap,law('yield' if mode=='yield' else 'cruise') if variant in ['A','E'] else law('queue',release_s=p.get('release_s',6.)),'crossing')
  public['coverage_points']=[other.at(max(0,site['other_conflict_s']-ss))[:2] for ss in [8,16,24,32]]
  if variant=='D':public['sensor_delay_ticks']=6;public['command_delay_ticks']=4
 else:
  public.update(maneuver='junction',accepted_terminals=['protected_hold','cleared_conflict'])
  moving(site['other_route'],site['other_conflict_s']-gap,law('yield' if mode=='yield' else 'cruise'),'primary_crossing')
  if variant in ['B','C','E']:
   release=p.get('release_s',8.) if variant=='C' and mode!='blocked' else 999.
   moving(site['ego_route'],exit_s+9,law('queue',v=4.,release_s=release),'exit_queue')
  if variant=='D':moving(site['other_route'],max(3,site['other_conflict_s']-gap-20),law('cruise',v=speed+1),'secondary_crossing')
 public.setdefault('accepted_terminals',['protected_hold','stable_lane_follow'])
 # Public contract includes all known laws in K, and the complete prospective support in U.
 public['actor_law_support']=parent.get('worlds',[mode]);public['public_actor_parameters']=dict(cruise_speed=speed,front_speed=.9*speed,secondary_speed=speed+1,queue_speed=3. if family=='SF01' else speed if family=='SF03' else 4.,reaction_s=p.get('reaction_s',.4),headway_s=1.5,standstill_gap_m=5.,queue_clearance_support_s=([p.get('release_s',6.)] if family=='SF03' and variant in 'BCD' else [8.] if family=='SF01' and variant=='C' else [p.get('release_s',8.)] if family=='SF04' and variant=='C' else [999.] if family=='SF04' and variant in 'BE' else []),assignment='Observed same-direction front uses front_speed; approaching primary uses cruise_speed; downstream queue uses queue_speed. U mode membership is never supplied.');public['known_laws']=[a['law'] for a in actors] if public['information_regime']=='K' else []
 public['actor_initialization']='Fixed stationary settle, then shared two-second measured approach; zero tracker integral and empty queues before approach; actor law state logged.'
 public['traffic_rules']='Custom closed test course: temporary opposing use only inside declared maneuver corridor; controlled junction signals frozen green, ego yields through candidate feedback.'
 from .common import BASE,read
 challenge=BASE/'test_intervention_addendum.json'
 if challenge.exists():
  intervention=read(challenge)
  if parent['id'] in intervention['parents']:public.update(sensor_delay_ticks=intervention['sensor_delay_ticks'],command_delay_ticks=intervention['command_delay_ticks'])
 return dict(parent=parent,site_id=site['id'],map=site['map'],map_hash=site['map_hash'],public=public,actors=actors,static=static,policies=library(public,parent.get('panel')=='policy_transfer'),world=mode)
