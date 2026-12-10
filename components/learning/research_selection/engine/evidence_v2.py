"""Pre-unblinding terminal audit: final continuation, including a safe completed-route stop.
The acquisition monitor's v1 scores remain immutable; v2 is derived from full raw traces.
"""
import copy
from pathlib import Path
from .common import read
from .audit import rows
from .geometry import Route
VERSION='semantic-evidence-v2-final-continuation'

def rescore(record,query_time=0.):
 d=read(Path(record['run'])/'request.json')['definition'];p=d['public'];route=Route(p['ego_route']);minimum=dict(clearance=1e3,road=1e3,operating=1e3,authority=1e3);counts={k:0 for k in p['accepted_terminals']};contact=False;uncertain=False;first={};last=None;frames=0;terminal_history=[]
 for t in rows(record['run']):
  if t['time_s']<query_time or not t['evidence']:continue
  last=t;frames+=1;e=t['ego'];ev=t['evidence'];contact|=ev['contact'];uncertain|=ev['swept_uncertain'];vals=ev['margins']
  for key,v in vals.items():
   minimum[key]=min(minimum[key],v)
   if v<0 and key not in first:first[key]=t['time_s']
  if ev['contact']:first.setdefault('contact',t['time_s'])
  positions=[route.project(v)[0] for v in e['body']];lo,hi=min(positions),max(positions);lateral=e['route_d'];lane=abs(lateral-(p['target_offset'] if p['maneuver']=='merge' else 0))<.45
  predicates=dict(protected_hold=hi<p.get('closure_start_s',p['conflict_s'])-5 and abs(lateral)<.5 and e['speed']<.15,stable_lane_follow=lo>p['maneuver_end_s'] and lane and abs(e['heading_error'])<.12,cleared_conflict=lo>p['exit_s']+3 and lane and abs(e['heading_error'])<.12)
  safe=min(vals.values())>=0 and not ev['contact'] and not ev['swept_uncertain']
  for mode in counts:counts[mode]=counts[mode]+1 if predicates[mode] and safe else 0
 final_modes=[m for m,n in counts.items() if n>=81];terminal=bool(final_modes);valid=record['valid'];complete=record['complete'];failed=min(minimum.values())<0 or contact or (complete and not terminal);status='UNRESOLVED' if not valid else 'REFUTED' if failed else 'SUPPORTED' if complete and terminal and not uncertain else 'UNRESOLVED'
 result=copy.deepcopy(record);result.update(acquisition_status_v1=record['status'],status=status,evidence_version=VERSION,minimum=minimum,contact=contact,terminal_pass=terminal,terminal_modes=final_modes,final_terminal_counts=counts,first_violation=first,swept_uncertain=uncertain,query_time_s=query_time,canonical_margin=dict(tag='NEGATIVE_INFINITY') if contact or (complete and not terminal) else dict(tag='FINITE',value=min(minimum['clearance'],minimum['road'],minimum['operating']/8,minimum['authority']/15)))
 return result
