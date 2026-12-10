"""Post-run physical semantics, independent of the desired ego outcome."""
import math
from .audit import rows
from .common import read
from .geometry import Route

def audit_run(run):
 d=read(str(run)+'/request.json')['definition'];routes=[Route(a['route']) for a in d['actors']];maxerr=[0.]*len(routes);visibility=[];last=None;precontact=True;violations=[];states=[];events={};lastcommands=None;response=0
 for t in rows(run):
  if t['evidence'] and t['evidence']['contact']:precontact=False
  for i,(a,r) in enumerate(zip(t['actors'],routes)):
   _,offset,_=r.project(a['position'][:2]);maxerr[i]=max(maxerr[i],abs(offset))
   if precontact and abs(offset)>d['public']['other_width']/2+.5:violations.append((t['time_s'],i,offset))
  flags=[]
  for a in t['actors']:
   flags.append(any(math.hypot(a['position'][0]-x['position'][0],a['position'][1]-x['position'][1])<.02 for x in t['observation']['objects']))
  if flags!=last:visibility.append(dict(time_s=t['time_s'],visible=flags));last=flags
  if t['evidence']:events=t['evidence']['events']
  response+=sum(int(a['info'].get('yielding',False)) for a in t['actor_controls'])
 return dict(actor_max_lateral_error_m=maxerr,precontact_route_deviation=violations[:20],visibility_transitions=visibility,ego_events=events,scene_geometry_valid=read(str(run)+'/semantic_construction.json')['valid'],route_valid=not violations,scope='Route deviation precedes ego contact; no requirement that ego enters the available conflict. Visibility uses measured bodies, not scenario names.')
