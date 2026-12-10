"""Independent measured-outcome evaluator; never consumes optimizer scores."""
import json,gzip,math,sys
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon,MultiPoint
from research_selection.engine.geometry import Route,supported_margin,wrap
from .common import open_trace,BASE,ROOT,G,write
from .envelope import margins

def evaluate(path,uncertainty=.15,write_output=True):
 path=Path(path);rows=[json.loads(s) for s in open_trace(str(path/'trace.jsonl.gz'),'rt')];job=json.loads((path/'job.json').read_text())['job'];initial=json.loads((path/'initial.json').read_text());contacts=json.loads((path/'contacts.json').read_text());route=Route(json.loads((ROOT/'configs/mission13/route.json').read_text())['points']);road=route.corridor(10.5);previous=initial['actors'];names=list(previous)
 env={n:dict(min_ax=1e9,max_ax=-1e9,max_abs_ay=0.,max_norm=0.,fd_max_norm=0.,fd_max_error=0.,violating_samples=0,min_margin=1e9) for n in names};minclear={n:1e9 for n in names if n!='ego'};roadreserve=1e9;max_slip=0.;max_heading=0.;pairmin={};max_rate=dict(throttle=0.,brake=0.,steer=0.);lastcmd=None;first_ego_contact=min((c['frame'] for c in contacts if c['role']=='ego' or c['other_id']==initial['actors']['ego']['id']),default=10**15);preimpact_actor_margins={n:1e9 for n in names if n!='ego'};first_unsafe=None;terminal=[];primary_clear=None;receiving=None
 for r in rows:
  states=r['actors'];t=r['post_time_s'];ep=Polygon(states['ego']['body']);eh=MultiPoint(previous['ego']['body']+states['ego']['body']).convex_hull
  roadreserve=min(roadreserve,supported_margin(list(eh.exterior.coords)[:-1],road));e=states['ego'];max_slip=max(max_slip,abs(e['sideslip_rad']));heading=abs(wrap(e['yaw_rad']-e['road_heading_rad']));max_heading=max(max_heading,heading)
  for n,s in states.items():
   ax,ay=s['road_acceleration'][:2];fx,fy=s['fd_road_acceleration'][:2];v=env[n];v['min_ax']=min(v['min_ax'],ax);v['max_ax']=max(v['max_ax'],ax);v['max_abs_ay']=max(v['max_abs_ay'],abs(ay));v['max_norm']=max(v['max_norm'],math.hypot(ax,ay));v['fd_max_norm']=max(v['fd_max_norm'],math.hypot(fx,fy));v['fd_max_error']=max(v['fd_max_error'],abs(ax-fx),abs(ay-fy));margin=min(list(margins(ax,ay).values())+list(margins(fx,fy).values()));v['min_margin']=min(v['min_margin'],margin);v['violating_samples']+=int(margin<0.)
   if n!='ego' and r['post_frame']<first_ego_contact:preimpact_actor_margins[n]=min(preimpact_actor_margins[n],margin)
   if n!='ego':minclear[n]=min(minclear[n],eh.distance(MultiPoint(previous[n]['body']+s['body']).convex_hull))
  # All pairs including non-ego actors, rather than silently accepting a broken scene.
  for i,n in enumerate(names):
   for nn in names[i+1:]:
    if n=='ego' or nn=='ego':continue
    aa=states[n];bb=states[nn]
    if abs(aa['s_m']-bb['s_m'])>15:continue
    key=n+'|'+nn;pairmin[key]=min(pairmin.get(key,1e9),Polygon(aa['body']).distance(Polygon(bb['body'])))
  if lastcmd is not None:
   dt=t-lastcmd[0]
   for k in max_rate:max_rate[k]=max(max_rate[k],abs(r['applied']['ego'][k]-lastcmd[1][k])/dt)
  lastcmd=(t,r['applied']['ego'])
  if receiving is None and e['d_m']>=2.625:receiving=t
  if primary_clear is None and 'revealed_slow_sedan' in states and e['s_m']-states['revealed_slow_sedan']['s_m']>e['extent'][0]+states['revealed_slow_sedan']['extent'][0]:primary_clear=t
  if t>=job.get('duration',20.)-3:
   support=True;smallest=1e9
   for n,s in states.items():
    if n=='ego' or abs(s['d_m']-e['d_m'])>s['extent'][1]+e['extent'][1]+.3:continue
    ds=s['s_m']-e['s_m'];gap=abs(ds)-s['extent'][0]-e['extent'][0]
    if ds>=0:req=max(3.+.2*e['speed_mps']+max(0,e['speed_mps']**2-s['speed_mps']**2)/17.,e['speed_mps']*1.)
    else:req=3.+.2*s['speed_mps']+max(0,s['speed_mps']**2-e['speed_mps']**2)/17.
    smallest=min(smallest,gap-req);support &= gap>=req
   lane=min(abs(e['d_m']-d) for d in [-3.5,0,3.5]);terminal.append(dict(t=t,spacing_margin=smallest,stable=abs(e['road_velocity'][1])<.4 and heading<.1 and abs(e['sideslip_rad'])<.1 and lane<.35,supported_spacing=support,stopped=e['speed_mps']<.2))
  previous=states
 ego_contacts=[c for c in contacts if c['role']=='ego' or c['other_id']==initial['actors']['ego']['id']];non_ego=[c for c in contacts if c not in ego_contacts];terminal_pass=len(terminal)>=round(3/job.get('dt',.02)) and all(x['stable'] and x['supported_spacing'] for x in terminal)
 e=env['ego'];limits=dict(envelope=e['min_margin'],clearance=min(minclear.values())-.30 if minclear else 1e9,road=roadreserve-.05,stability=.2-max_slip,terminal_spacing=min(x['spacing_margin'] for x in terminal));fail=[]
 if ego_contacts:fail.append('CONTACT')
 for k,v in limits.items():
  if v<0:fail.append(k.upper())
 if not terminal_pass:fail.append('TERMINAL')
 actor_bad=[n for n,m in preimpact_actor_margins.items() if m<0]
 quality=[]
 if any(c['frame']<first_ego_contact for c in non_ego):quality.append('NON_EGO_CONTACT_BEFORE_EGO_IMPACT')
 if actor_bad:quality.append('TRAFFIC_ENVELOPE')
 if any(max(s['s_m'] for s in r['actors'].values())>route.length-5 for r in rows):quality.append('ROUTE_END')
 status='REFUTED' if fail else ('UNRESOLVED' if e['min_margin']<uncertainty else 'SUPPORTED')
 from .semantics import checks
 semantics=checks(rows,initial,json.loads((path/'execution.json').read_text()).get('query'),job.get('command_delay',.2)) if len(names)>1 else {}
 if any(not v for v in semantics.values()):quality.append('SEMANTICS_OR_CLOCK')
 policy_status=status
 if quality:status='INVALID_SCENE'
 result=dict(status=status,failures=fail,scene_quality_failures=quality,actor_envelope_failures=actor_bad,envelope=env,margins=limits,minimum_body_clearances=minclear,minimum_non_ego_pair_distances=pairmin,minimum_road_reserve_m=roadreserve,max_sideslip_rad=max_slip,max_heading_error_rad=max_heading,command_rate_max=max_rate,terminal_pass=terminal_pass,terminal_mode='protected_hold' if terminal and all(x['stopped'] for x in terminal) else 'stable_follow',terminal_checks=terminal,traffic_pre_ego_impact_margins=preimpact_actor_margins,contacts=contacts,ego_contacts=ego_contacts,non_ego_contacts=non_ego,primary_clearance_time=primary_clear,receiving_entry_time=receiving,progress_m=rows[-1]['actors']['ego']['s_m']-initial['actors']['ego']['s_m'],measurement_uncertainty_mps2=uncertainty,complete=len(rows)==round(job.get('duration',20.)/job.get('dt',.02)),projected_fraction=sum(bool(r['control_info']['ego'].get('projection')) for r in rows)/len(rows))
 result.update(policy_status=policy_status,semantic_checks=semantics,version='evaluator_02',non_ego_contact_note='All contacts retained. Scene construction checks use pre-ego-impact traffic; later traffic impacts are retained as consequences, not suppressed.')
 if write_output:write(path/'outcome.json',result)
 print(path.name,status,fail,quality,'envelope',round(e['min_margin'],3),'clear',round(limits['clearance'],3),'road',round(roadreserve,3),flush=True);return result
if __name__=='__main__':evaluate(BASE/'runs'/sys.argv[1])
