"""Declared 150 m, 360-degree ideal structured sensor with multi-body occlusion.
Public tracks are assigned on first sight. Hidden objects retain stale memory only.
"""
import math,copy
import numpy as np
from shapely.geometry import Polygon,LineString

def is_visible(origin,target,others,max_range=150.):
 return _visible(origin,Polygon(target['body']),target['body'],[Polygon(o['body']) for o in others],max_range)
def _visible(origin,p,body,others,max_range=150.):
 cx,cy=p.centroid.x,p.centroid.y
 if math.hypot(cx-origin[0],cy-origin[1])>max_range:return False
 # Test body centroid and four footprint vertices against every closer opaque body.
 for dest in [(cx,cy)]+body:
  ray=LineString([origin,dest]);blocked=False
  for op in others:
   if ray.crosses(op) or ray.within(op):blocked=True;break
  if not blocked:return True
 return False
class Observer:
 def __init__(self,delay=0.,period=.02):
  self.delay=delay;self.period=period;self.queue=[];self.tracks={};self.memory={};self.history=[];self.last=None;self.next_capture=0.;self.previous_visible={}
 def step(self,t,states,applied,horizon=20.):
  captured=None
  if t+1e-8>=self.next_capture:
   self.next_capture+=self.period;e=states['ego'];others=[(n,a) for n,a in states.items() if n!='ego'];visible=[]
   polygons={n:Polygon(a['body']) for n,a in others}
   for name,a in others:
    if not _visible(e['position'][:2],polygons[name],a['body'],[polygons[n] for n,b in others if n!=name]):continue
    if a['id'] not in self.tracks:self.tracks[a['id']]=len(self.tracks)
    visible.append(dict(track=self.tracks[a['id']],capture_time_s=t,position=list(a['position']),velocity=list(a['velocity']),body=copy.deepcopy(a['body']),extent=list(a['extent']),yaw_rad=a['yaw_rad'],s_m=a['s_m'],d_m=a['d_m'],speed_mps=a['speed_mps']))
   ego={k:copy.deepcopy(e[k]) for k in ['position','velocity','acceleration','road_acceleration','road_velocity','yaw_rad','road_heading_rad','road_rotation_deg','road_normal','speed_mps','s_m','d_m','extent','sideslip_rad','yaw_rate_radps']}
   for obj in visible:
    prev=self.previous_visible.get(obj['track']);age=t-prev['capture_time_s'] if prev else 0.
    obj['observed_long_accel_mps2']=(obj['speed_mps']-prev['speed_mps'])/age if prev and .015<=age<=.12 else None
    self.previous_visible[obj['track']]=copy.deepcopy(obj)
   captured=dict(capture_time_s=t,delivery_time_s=t+self.delay,ego=ego,objects=visible,previous_applied=copy.deepcopy(applied),remaining_horizon_s=horizon-t)
   self.queue.append(captured)
  due=[p for p in self.queue if p['delivery_time_s']<=t+1e-8];self.queue=[p for p in self.queue if p['delivery_time_s']>t+1e-8]
  for packet in due:
   for a in packet['objects']:self.memory[a['track']]=copy.deepcopy(a)
   packet=copy.deepcopy(packet);packet['memory']=[copy.deepcopy(a) for a in self.memory.values() if t-a['capture_time_s']<=4.];self.history.append(packet);self.last=packet
  return captured,copy.deepcopy(self.last)

def body_gap(e,a):
 h=e['road_heading_rad'];axis=np.array([math.cos(h),math.sin(h)]);ep=np.array(e['position'][:2]);back=min(float(np.dot(np.asarray(v)-ep,axis)) for v in a['body'])
 return back-e['extent'][0]
def observed_front(packet,target_d=None):
 e=packet['ego'];d=e['d_m'] if target_d is None else target_d;best=None
 for a in packet.get('memory',packet['objects']):
  age=packet['delivery_time_s']-a['capture_time_s']
  if age>1.0 or abs(a['d_m']-d)>e['extent'][1]+a['extent'][1]+.2:continue
  gap=body_gap(e,a)
  if gap>0 and (best is None or gap<best[0]):best=(gap,a)
 return best
