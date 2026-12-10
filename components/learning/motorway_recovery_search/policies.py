"""Causal complete feedback descriptors. No scenario roles or future laws accepted."""
import math,copy
import numpy as np
from .observation import observed_front
from .control import clip
FAMILIES=['B','F','R','BR','L','RA']
DEFAULT=dict(brake_g=.8,duration=1.8,extra_delay=0.,ttc=3.5,headway=1.2,standstill=5.,stage=.6,countersteer=.3)
def descriptors():return [dict(id='reference_'+f,family=f,parameters=dict(DEFAULT,brake_g=1. if f=='B' else .8)) for f in FAMILIES]
class Policy:
 def __init__(self,descriptor,cruise):self.descriptor=copy.deepcopy(descriptor);self.p=dict(DEFAULT,**descriptor.get('parameters',{}));self.family=descriptor['family'];self.cruise=cruise;self.start=None;self.aborted=False;self.start_d=0.;self.events=[];self.cue_brake_elapsed=0.;self.cue_last_capture=None;self.cue_track=None
 def cue(self,o):
  front=observed_front(o,0.)
  if not front:return False
  gap,a=front;closing=o['ego']['speed_mps']-a['speed_mps']
  # First delivered relevant conflict cue includes an observed braking lead.
  # Waiting for the newly exposed sedan would artificially handicap braking.
  braking=a.get('observed_long_accel_mps2')
  stamp=o['capture_time_s'];fresh=self.cue_last_capture!=stamp
  braking_cue=braking is not None and braking<-2. and gap<100. and abs(a['d_m'])<1.6 and any(x['track']==a['track'] for x in o['objects'])
  if fresh:
   elapsed=0. if self.cue_last_capture is None else stamp-self.cue_last_capture
   self.cue_brake_elapsed=(self.cue_brake_elapsed+elapsed) if braking_cue and self.cue_track==a['track'] else 0.
   self.cue_last_capture=stamp;self.cue_track=a['track']
  return (closing>0 and gap/max(.01,closing)<3.5) or self.cue_brake_elapsed>=.12-1e-8
 def step(self,t,o,active):
  if o is None:return dict(ax=0.,target_d=0.,phase='await_sensor')
  e=o['ego'];v=e['speed_mps'];p=self.p;target=p.get('lane_hold',0.);phase='approach';ax=clip((self.cruise-v)*1.5,-3,3)
  if active and self.start is None:self.start=t;self.start_d=e['d_m'];self.events.append(dict(event='policy_activation',t=t))
  if self.start is None:return dict(ax=ax,target_d=target,phase=phase)
  tau=t-self.start-p['extra_delay'];f=self.family
  if tau<0:return dict(ax=ax,target_d=target,phase='declared_extra_delay')
  brake=float(np.interp(tau,[0.,.7,1.5,3.],p.get('brake_knots_g',[p['brake_g']]*4)))
  if f=='B':ax=-brake*9.80665 if v>.1 else -2.;phase='brake_hold'
  if f in ['R','BR','L','RA']:
   onset=p['stage'] if f=='BR' else 0.;u=clip((tau-onset)/p['duration'],0,1);q=u**3*(10-15*u+6*u*u);target=(-3.5 if f=='L' else 3.5)*q
   if p.get('relative_lateral_start',False):target=self.start_d+((-3.5 if f=='L' else 3.5)-self.start_d)*q
   if f=='RA' and not self.aborted and .5<e['d_m']<2.5:
    front=observed_front(o,3.5)
    center=observed_front(o,0.)
    if front and front[0]<max(8.,v) and (not center or center[0]>v*1.5):self.aborted=True;self.events.append(dict(event='abort_on_observed_receiving_conflict',t=t))
   if self.aborted:target=0.
   lat=e['road_velocity'][1];target-=clip(p['countersteer']*lat,-.7,.7)
   ax=-brake*9.80665 if tau<max(1.,p['duration']+.3) else clip((self.cruise-v)*.8,-3.,3.);phase='evasion_and_follow'
  if f=='F':phase='adaptive_follow'
  if f!='B' and p.get('secondary_response',True):
   # Monitor both occupied and receiving corridors throughout the manoeuvre.
   lanes=[e['d_m'],(-3.5 if f=='L' else 3.5)] if f in ['R','BR','L','RA'] and not self.aborted else [target]
   for lane in lanes:
    front=observed_front(o,lane)
    if not front:continue
    gap,a=front;closing=v-a['speed_mps'];desired=p['standstill']+p['headway']*v
    follow=clip(.7*(gap-desired)-1.2*closing,-brake*9.80665,3.)
    ax=min(ax,follow)
  return dict(ax=ax,target_d=target,phase=phase)
