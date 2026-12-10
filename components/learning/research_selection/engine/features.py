"""Permitted-history encoding. Absolute IDs, evaluator state and labels are never read."""
import math,copy
import numpy as np
from .geometry import Route
KINDS=['hold','proceed','timed','observe','abort','creep','creep_then_timed']

def candidate_token(c,p):
 kind=c['kind'];primitives=[kind=='hold',kind=='proceed',kind in ['timed','creep_then_timed'],kind=='observe',kind=='abort',kind in ['creep','creep_then_timed'],kind in ['observe','abort','creep','creep_then_timed']]
 return [float(x) for x in primitives]+[c['speed']/10,c['delay']/5,c['lookahead_m']/10,float(p['maneuver']=='merge'),float(p['maneuver']=='pass_return')]

def encode(context,reference=None):
 history=context['history'];p=context['public'];last=history[-1];origin=last['ego']['position'] if reference is None else reference[0];yaw=last['ego']['yaw'] if reference is None else reference[1];co=math.cos(yaw);si=math.sin(yaw)
 def rotate(v):return [v[0]*co+v[1]*si,-v[0]*si+v[1]*co]
 def xy(v):return rotate([v[0]-origin[0],v[1]-origin[1]])
 chosen=list(range(0,len(history),4))
 if chosen[-1]!=len(history)-1:chosen.append(len(history)-1)
 ego=[];objects=[];masks=[];track_ids=[];memory={}
 for j,o in enumerate(history):
  for a in o['objects']:memory[a['track']]=(a,o['elapsed'])
  if j not in chosen:continue
  e=o['ego'];pos=xy(e['position']);vel=rotate(e['velocity']);control=o['applied'];ego.append([pos[0]/50,pos[1]/50,vel[0]/10,vel[1]/10,math.cos(e['yaw']-yaw),math.sin(e['yaw']-yaw),e['speed']/10,e['route_d']/4,o['remaining_s']/45,control.get('throttle',0),control.get('brake',0),control.get('steer',0),float(o['conflict_coverage']),(o['availability_frame']-o['capture_frame'])/20])
  visible={a['track'] for a in o['objects']};tokens=[];ids=[]
  for track,(a,t) in sorted(memory.items()):
   age=o['elapsed']-t
   if age>6:continue
   ids.append(track);pos=xy(a['position']);vel=rotate(a['velocity']);movable=not(a['extent'][0]<.9 and a['extent'][1]<.5)
   tokens.append([pos[0]/50,pos[1]/50,vel[0]/10,vel[1]/10,math.cos(a['yaw']-yaw),math.sin(a['yaw']-yaw),a['extent'][0]/5,a['extent'][1]/2,age/6,float(track in visible),float(movable),float(movable)])
  assert len(tokens)<=24,'Observed track capacity exceeded; do not silently discard objects'
  track_ids.append(ids+[-1]*(24-len(ids)));objects.append(tokens+[[0.]*12]*(24-len(tokens)));masks.append([True]*len(tokens)+[False]*(24-len(tokens)))
 lanes=[]
 for role,key in enumerate(['ego_route','maneuver_route','cross_route']):
  route=Route(p[key])
  for s in np.linspace(0,route.length,20):
   a=route.at(s);pos=xy(a);lanes.append([pos[0]/50,pos[1]/50,math.cos(a[3]-yaw),math.sin(a[3]-yaw),p['road_width']/4,float(role==0),float(role==1),float(role==2),0.,0.])
 for key in ['conflict_s','exit_s','wait_s','observation_s','abort_end_s','maneuver_end_s']:
  pos=xy(Route(p['ego_route']).at(p[key]));lanes.append([pos[0]/50,pos[1]/50,0.,0.,0.,0.,0.,0.,float(key=='conflict_s'),float(key!='conflict_s')])
 params=p['public_actor_parameters'];ct=[p['horizon_s']/45,last['remaining_s']/45,p['reserve_m'],p['road_reserve_m'],p['sensor_delay_ticks']/20,p['command_delay_ticks']/20,p['target_offset']/4,params['cruise_speed']/10,params['front_speed']/10,params['secondary_speed']/10,params['queue_speed']/10,params['reaction_s'],params['headway_s']/3,float(p['information_regime']=='U'),float(p['requires_coverage']),float(last['conflict_coverage'])]+[float(p['maneuver']==x) for x in ['pass_return','merge','cross','junction']]
 laws=p.get('known_laws',[]);modes=set(p['actor_law_support'])|{a['mode'] for a in laws};releases=params['queue_clearance_support_s'];ct.extend([float(x in modes) for x in ['cruise','yield','queue','stopped','absent','present']]+[min(1.5,min(releases)/45) if releases else 0.,min(1.5,max(releases)/45) if releases else 0.])
 queue=context.get('queue',[]);assert len(queue)<=4,'Actuator queue exceeds declared encoding capacity'
 for q in queue:ct.extend([q['remaining_ticks']/20]+[q['control'].get(k,0.) for k in ['throttle','brake','steer']])
 ct.extend([0.]*(4*(4-len(queue))))
 candidates=[]
 for c in context['candidates']:candidates.append(candidate_token(c,p))
 return dict(track_ids=np.asarray(track_ids,np.int64),ego=np.asarray(ego,np.float32),objects=np.asarray(objects,np.float32),object_mask=np.asarray(masks,bool),lanes=np.asarray(lanes,np.float32),lane_mask=np.ones(len(lanes),bool),context=np.asarray(ct,np.float32),candidates=np.asarray(candidates,np.float32),lengths=len(ego))

def collate(items):
 import torch
 maxlen=max(x['lengths'] for x in items);out={}
 for key in ['ego','objects','object_mask']:
  arrays=[]
  for x in items:
   v=x[key];pad=[(0,maxlen-len(v))]+[(0,0)]*(v.ndim-1);arrays.append(np.pad(v,pad))
  out[key]=torch.from_numpy(np.stack(arrays))
 for key in ['lanes','lane_mask','context','candidates']:out[key]=torch.from_numpy(np.stack([x[key] for x in items]))
 out['lengths']=torch.tensor([x['lengths'] for x in items],dtype=torch.long)
 return out

def context_from_run(run):
 from .common import read
 initial=read(str(run)+'/initial.json');d=read(str(run)+'/request.json')['definition'];return dict(history=initial['history'],public=d['public'],candidates=d['policies'],queue=initial['queue'],applied=initial['applied'],elapsed=(initial['frame']-40)*.05,controller_state=initial.get('policy_state',{}).get('tracker',{}))
