"""Versioned finite-coverage evidence and full-footprint terminal monitoring."""
from .geometry import Route,supported_margin,swept_status
from recovery_benchmark.geometry import signed_clearance
from shapely.geometry import Polygon
import math
class Monitor:
 def __init__(self,public,road):
  self.p=public;self.road=road;self.previous=None;self.minimum=dict(clearance=1e3,road=1e3,operating=1e3,authority=1e3);self.first={};self.terminal_counts={m:0 for m in public['accepted_terminals']};self.terminal_pass=False;self.terminal_modes=[];self.uncertain=False;self.events={};self.contact=False
 def update(self,ego,obstacles,elapsed,contact):
  p=self.p;body=ego['body'];clear=min([signed_clearance(body,b,p['reserve_m']) for b in obstacles] or [1000.]);road=supported_margin(body,self.road)-p['road_reserve_m'];acc=math.hypot(*ego['acceleration'][:2]);authority=p['physical_acceleration_mps2']-acc;operating=p['operating_acceleration_mps2']-acc;uncertain=False
  if self.previous and len(obstacles)==len(self.previous[1]):
   ambiguous=swept_status(self.previous[0],body,obstacles,self.previous[1],p['reserve_m'])
   if ambiguous and clear>=0 and self.previous[2]>=0:uncertain=True
  self.previous=(body,obstacles,clear);self.uncertain|=uncertain;self.contact|=contact
  vals=dict(clearance=clear,road=road,operating=operating,authority=authority)
  for k,v in vals.items():
   self.minimum[k]=min(self.minimum[k],v)
   if v<0 and k not in self.first:self.first[k]=elapsed
  if contact and 'contact' not in self.first:self.first['contact']=elapsed
  s=ego['route_s'];d=ego['route_d'];r=Route(p['ego_route']);body_s=[r.project(v)[0] for v in body];lo,hi=min(body_s),max(body_s)
  if abs(d)>p['road_width']/2:self.events.setdefault('left_original_lane',elapsed)
  if lo>p['conflict_s']+3:self.events.setdefault('first_conflict_cleared',elapsed)
  if lo>p['exit_s']:self.events.setdefault('full_body_exit',elapsed)
  if p['maneuver']=='merge':
   lane=abs(d-p['target_offset'])<.45
   if lane:self.events.setdefault('full_body_target_lane',elapsed)
   if hi>=p['abort_end_s']:self.events.setdefault('source_return_consumed',elapsed)
  else:lane=abs(d)<.45
  if p['maneuver']=='pass_return' and lo>p['conflict_s']+6 and lane:self.events.setdefault('full_body_returned',elapsed)
  protected=hi<(p.get('closure_start_s',p['conflict_s'])-5) and abs(d)<.5 and ego['speed']<.15
  stable=lo>p['maneuver_end_s'] and lane and ego['speed']>1 and abs(ego['heading_error'])<.12
  cleared=lo>p['exit_s']+3 and lane and ego['speed']>1 and abs(ego['heading_error'])<.12
  safe=min(vals.values())>=0 and not contact and not uncertain
  for mode,predicate in [('protected_hold',protected),('stable_lane_follow',stable),('cleared_conflict',cleared)]:
   if mode not in self.terminal_counts:continue
   self.terminal_counts[mode]=self.terminal_counts[mode]+1 if predicate and safe else 0
   if self.terminal_counts[mode]>=int(p['continuation_s']/.05)+1:
    self.terminal_pass=True
    if mode not in self.terminal_modes:self.terminal_modes.append(mode);self.events.setdefault('terminal_'+mode,elapsed)
  return dict(margins=vals,contact=contact,swept_uncertain=uncertain,terminal_counts=dict(self.terminal_counts),terminal_pass=self.terminal_pass,events=dict(self.events),route_complete=lo>p['exit_s']+3)
 def result(self,complete,valid=True):
  failed=min(self.minimum.values())<0 or self.contact or (complete and not self.terminal_pass)
  status='UNRESOLVED' if not valid else 'REFUTED' if failed else 'SUPPORTED' if complete and self.terminal_pass and not self.uncertain else 'UNRESOLVED'
  return dict(status=status,minimum=self.minimum,contact=self.contact,terminal_pass=self.terminal_pass,terminal_modes=self.terminal_modes,events=self.events,first_violation=self.first,swept_uncertain=self.uncertain,complete=complete,canonical_margin={'tag':'NEGATIVE_INFINITY'} if self.contact or (complete and not self.terminal_pass) else {'tag':'FINITE','value':min(self.minimum['clearance'],self.minimum['road'],self.minimum['operating']/8,self.minimum['authority']/15)})
def aggregate(required_worlds,records):
 by={r['world']:r for r in records};valid=[r for r in records if r.get('valid') and r['world'] in required_worlds]
 if any(r['status']=='REFUTED' for r in valid):return 'REFUTED'
 if all(w in by and by[w].get('valid') and by[w]['status']=='SUPPORTED' for w in required_worlds):return 'SUPPORTED'
 return 'UNRESOLVED'
def library_status(statuses):
 if any(s=='SUPPORTED' for s in statuses):return 'SUPPORTED_OPTION_EXISTS'
 if statuses and all(s=='REFUTED' for s in statuses):return 'REFERENCE_LIBRARY_EMPTY'
 return 'UNRESOLVED'
