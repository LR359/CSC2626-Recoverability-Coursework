"""Geometric structured sensing, delayed delivery and persistent visible-track memory."""
import math,copy
from .geometry import visible,Route
class Sensor:
 def __init__(self,public):self.public=public;self.ids={};self.next_id=0;self.queue=[];self.history=[]
 def capture(self,frame,elapsed,ego,actors,occluders,applied):
  obs=[]
  for key,a in actors:
   if not visible(ego['position'][:2],a['body'],[o for o in occluders if o!=a['body']],self.public['sensor_range_m']):continue
   if key not in self.ids:self.ids[key]=self.next_id;self.next_id+=1
   obs.append(dict(track=self.ids[key],position=a['position'],velocity=a['velocity'],yaw=a['yaw'],extent=a['extent'],type='vehicle_or_static',capture_frame=frame,age_s=0.,visible=True))
  # Coverage of publicly declared potential crossing regions is independent of actual actor presence.
  coverage=True
  for x,y in self.public.get('coverage_points',[]):
   body=[[x-.01,y-.01],[x+.01,y-.01],[x+.01,y+.01],[x-.01,y+.01]]
   if not visible(ego['position'][:2],body,occluders,self.public['sensor_range_m']):coverage=False
  packet=dict(capture_frame=frame,availability_frame=frame+self.public['sensor_delay_ticks'],elapsed=elapsed,ego={k:ego[k] for k in ['position','yaw','speed','velocity','extent','route_s','route_d']},objects=obs,conflict_coverage=coverage,applied=copy.deepcopy(applied),remaining_s=self.public['horizon_s']-max(0,elapsed))
  self.queue.append(packet);return packet
 def deliver(self,frame):
  due=[x for x in self.queue if x['availability_frame']<=frame];self.queue=[x for x in self.queue if x['availability_frame']>frame];self.history.extend(due);return due[-1] if due else (self.history[-1] if self.history else None)
