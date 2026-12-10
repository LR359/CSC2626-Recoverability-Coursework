"""Bounded project-owned reactive traffic laws; no candidate IDs or future ego actions."""
import math
from .policies import Tracker
from .geometry import Route
class ReactiveActor:
 def __init__(self,law,route):self.law=law;self.route=route;self.tracker=Tracker();self.response_ticks=0;self.queue=[]
 def state(self):return dict(response_ticks=self.response_ticks,queue=self.queue,integral=self.tracker.integral,previous_steer=self.tracker.previous_steer,previous_throttle=self.tracker.previous_throttle)
 def step(self,state,ego,t,others=()):
  law=self.law;target=law['speed'];s,d,_=Route(self.route).project(ego['position'][:2]);mine,_,_=Route(self.route).project(state['position'][:2]);gap=s-mine
  observed_conflict=(-4<gap<25 and abs(d)<law.get('response_distance',2.8))
  if law['mode']=='yield' and observed_conflict:self.response_ticks+=1
  else:self.response_ticks=0
  if self.response_ticks*.05>=law.get('reaction_s',.4) and observed_conflict:target=0.
  if law['mode']=='queue':target=0. if t<law.get('release_s',999) else law['speed']
  if law['mode']=='stopped':target=0.
  # All moving actors share physical car-following emergency braking, even nonyielders.
  if 0<gap<max(7,state['speed']*1.1) and abs(d)<1.7:target=min(target,max(0,(gap-5)*.5))
  for other in others:
   os,od,heading=Route(self.route).project(other['position'][:2]);front=os-mine-state['extent'][0]-other['extent'][0]
   if front>0 and abs(od)<1.65:
    forward=max(0,other['velocity'][0]*math.cos(heading)+other['velocity'][1]*math.sin(heading))
    target=min(target,max(0,forward+.6*(front-5.-1.5*state['speed'])))
  control=self.tracker.step(state,self.route,target);delay=int(round(law.get('command_delay_s',0)/.05));self.queue.append(control)
  applied=self.queue.pop(0) if len(self.queue)>delay else dict(throttle=0.,brake=.4,steer=0.)
  return applied,dict(target_speed=target,observed_conflict=observed_conflict,response_ticks=self.response_ticks)
