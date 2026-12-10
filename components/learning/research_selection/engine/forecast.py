"""Causal 20Hz policy/queue forecast; no realized future controls or hidden state."""
import copy,math
import numpy as np
from .geometry import Route,wrap
from .policies import CausalPolicy
VERSION='forecast-v2-controller-clock-queue-memory'

def initialize_policy(context,index):
 pi=CausalPolicy(context['candidates'][index],context['public'])
 for past in context['history']:pi.remember(past)
 known=context.get('controller_state',{})
 pi.tracker.integral=known.get('integral',0.)
 pi.tracker.previous_throttle=known.get('previous_throttle',context['applied'].get('throttle',0.))
 pi.tracker.previous_steer=known.get('previous_steer',context['applied'].get('steer',0.))
 return pi

def predict(context,index,seconds=4.,step=.2):
 from .common import BASE,read
 coefficients=read(BASE/'runtime/fixed_predictor_calibration.json')['coefficients'];dt=.05;stride=int(round(step/dt));ticks=int(round(seconds/dt));assert stride>0 and ticks%stride==0
 p=context['public'];history=copy.deepcopy(context['history']);last=history[-1];query=context['elapsed'];pi=initialize_policy(context,index);routes=[Route(p['ego_route']),Route(p['cross_route'])];rr=routes[0];o=copy.deepcopy(last);age=max(0,query-last['elapsed']);visible={a['track'] for a in last['objects']};seen={}
 for past in history:
  for actor in past['objects']:seen[actor['track']]=(copy.deepcopy(actor),past['elapsed'])
 objects=[]
 for actor,t in seen.values():
  if query-t>6:continue
  actor['position']=[actor['position'][i]+(actor['velocity'][i]*(query-t) if i<2 else 0) for i in range(3)];objects.append(actor)
 o['ego']['position']=[o['ego']['position'][i]+(o['ego']['velocity'][i]*age if i<2 else 0) for i in range(3)];o['ego']['route_s'],o['ego']['route_d'],_=rr.project(o['ego']['position'][:2]);o['elapsed']=query;o['remaining_s']=p['horizon_s']-query;o['objects']=[a for a in objects if a['track'] in visible]
 frame=int(round(query/dt))+40;delay=p['sensor_delay_ticks'];command_delay=p['command_delay_ticks'];pending=[dict(due=q['remaining_ticks'],control=copy.deepcopy(q['control'])) for q in context.get('queue',[])];applied=copy.deepcopy(context['applied']);sensor=[];delivered=last
 # Undelivered packets are unavailable. Estimate only from permitted history.
 for ahead in range(1,delay+1):
  packet=copy.deepcopy(last)
  for actor in [packet['ego']]+packet['objects']:
   actor['position']=[actor['position'][i]+(actor['velocity'][i]*ahead*dt if i<2 else 0) for i in range(3)]
  packet['elapsed']+=ahead*dt;packet['remaining_s']=p['horizon_s']-packet['elapsed'];packet['capture_frame']+=ahead;packet['availability_frame']=packet['capture_frame']+delay;packet['ego']['route_s'],packet['ego']['route_d'],_=rr.project(packet['ego']['position'][:2]);sensor.append(packet)
 trace=[];window=[]
 for k in range(ticks):
  ready=[packet for packet in sensor if packet['availability_frame']<=frame+k]
  if ready:delivered=ready[-1];history.extend(copy.deepcopy(ready))
  sensor=[packet for packet in sensor if packet['availability_frame']>frame+k]
  requested=pi.step(delivered);pending.append(dict(due=k+command_delay,control=requested));due=[q for q in pending if q['due']<=k];pending=[q for q in pending if q['due']>k]
  if due:applied=copy.deepcopy(due[-1]['control'])
  window.append(applied);e=o['ego'];v=e['speed'];acc=np.clip(sum(a*b for a,b in zip(coefficients,[applied['throttle'],applied['brake'],v,1])),-5,3);v=max(0,v+float(acc)*dt);e['yaw']=wrap(e['yaw']+v/2.875*math.tan(applied['steer']*math.radians(70))*dt);e['velocity']=[v*math.cos(e['yaw']),v*math.sin(e['yaw'])];e['speed']=v;e['position']=[e['position'][i]+(e['velocity'][i]*dt if i<2 else 0) for i in range(3)];e['route_s'],e['route_d'],_=rr.project(e['position'][:2])
  for a in objects:
   speed=math.hypot(*a['velocity'])
   if speed<.1:continue
   choices=[]
   for route in routes:
    s,d,y=route.project(a['position'][:2]);choices.append((abs(d)+4*abs(wrap(a['yaw']-y)),route,s,d,y))
   _,route,s,d,y=min(choices,key=lambda x:x[0]);target=speed;es,ed,_=route.project(e['position'][:2])
   if 'yield' in p['actor_law_support'] and -3<es-s<25 and abs(ed)<2.8:target=0.
   speed=max(0,speed+np.clip(target-speed,-2*dt,2*dt));pose=route.at(s+speed*dt,d);a['position']=pose[:3];a['yaw']=pose[3];a['velocity']=[speed*math.cos(pose[3]),speed*math.sin(pose[3])]
  o['elapsed']=query+(k+1)*dt;o['remaining_s']=max(0,p['horizon_s']-o['elapsed']);o['capture_frame']=frame+k+1;o['availability_frame']=o['capture_frame']+delay;o['applied']=copy.deepcopy(applied);o['objects']=[a for a in objects if a['track'] in visible];sensor.append(copy.deepcopy(o))
  if (k+1)%stride==0:
   trace.append(dict(control={key:float(np.mean([u[key] for u in window])) for key in ['throttle','brake','steer']},observation=copy.deepcopy(o)));window=[]
 ready=[packet for packet in sensor if packet['availability_frame']<=frame+ticks];history.extend(copy.deepcopy(ready));queue=[dict(remaining_ticks=q['due']-ticks,control=q['control']) for q in pending]
 return dict(history=history,public=p,candidates=context['candidates'],applied=applied,queue=queue,elapsed=query+seconds,controller_state=pi.state()['tracker']),trace
