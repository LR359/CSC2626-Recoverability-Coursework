"""Exact complete feedback policies driven solely by delivered semantic observations."""
import math,json
from .geometry import Route,wrap

def clip(x,a,b):return min(b,max(a,x))
def library(public,transfer=False):
 # Distinct state machines, not repeated parameterizations of continuous braking.
 base=[dict(kind='hold',speed=0.,delay=0.),dict(kind='proceed',speed=6.,delay=0.),dict(kind='timed',speed=6.,delay=2.),dict(kind='observe',speed=6.,delay=0.),dict(kind='abort',speed=6.,delay=0.),dict(kind='creep',speed=4.,delay=0.)]
 if transfer:base[-1]=dict(kind='creep_then_timed',speed=5.,delay=1.)
 return [dict(b,version='causal-policy-v1',path_mode=public['maneuver'],lookahead_m=4.5) for b in base]
def canonical(policy):return json.dumps(policy,sort_keys=True,separators=(',',':'))
def distinct(policies):
 result=[];seen=set()
 for p in policies:
  k=canonical(p)
  if k not in seen:seen.add(k);result.append(p)
 return result

class Tracker:
 def __init__(self):self.integral=0.;self.previous_steer=0.;self.previous_throttle=0.
 def step(self,state,path,target):
  route=Route(path);s,_,_=route.project(state['position'][:2]);ahead=route.at(min(route.length,s+max(3.5,state['speed']*.75)));dx= ahead[0]-state['position'][0];dy=ahead[1]-state['position'][1];alpha=wrap(math.atan2(dy,dx)-state['yaw']);curvature=2*math.sin(alpha)/max(3.5,math.hypot(dx,dy));steer=clip(math.atan(2.875*curvature)/math.radians(70),-.6,.6)
  steer=clip(steer,self.previous_steer-.06,self.previous_steer+.06);self.previous_steer=steer
  target=min(target,math.sqrt(3*max(0,route.length-s-8)))
  error=target-state['speed'];self.integral=clip(self.integral+error*.05,-1,1)
  if target<.15:throttle=0.;brake=.015 if state['speed']>2.5 or state['speed']<.3 else 0.
  elif error<-.35:throttle=0.;brake=min(.015,-error*.01) if state['speed']>2.5 or state['speed']<.3 else 0.
  else:throttle=clip(.15+error*.18+self.integral*.025,0,.55);brake=0.
  throttle=clip(throttle,self.previous_throttle-.025,self.previous_throttle+.08);self.previous_throttle=throttle
  if throttle>.01:brake=0.
  return dict(throttle=throttle,brake=brake,steer=steer)

class CausalPolicy:
 def __init__(self,descriptor,public):
  self.spec=descriptor;self.public=public;self.tracker=Tracker();self.phase='approach';self.committed=False;self.start=None;self.seen={};self.abort=False;self.guard_streak=0;self.release_time=None
 def state(self):return dict(phase=self.phase,committed=self.committed,abort=self.abort,guard_streak=self.guard_streak,release_time=self.release_time,tracker=dict(integral=self.tracker.integral,previous_steer=self.tracker.previous_steer,previous_throttle=self.tracker.previous_throttle),seen=self.seen)
 def remember(self,o):
  for a in o['objects']:self.seen[a['track']]=dict(position=a['position'],velocity=a['velocity'],time=o['elapsed'])
 def step(self,observation):
  o=observation;p=self.public;e=o['ego'];s=e['route_s'];t=o['elapsed'];kind=self.spec['kind'];route=p['maneuver_route'];target=self.spec['speed'];safe=True
  if self.start is None:self.start=t
  for a in o['objects']:
   self.seen[a['track']]=dict(position=a['position'],velocity=a['velocity'],time=t)
  # Delivered visible tracks plus remembered constant-velocity bounds; never actual hidden actors.
  for a in self.seen.values():
   age=t-a['time']
   if age>6:continue
   pos=[a['position'][i]+age*a['velocity'][i] for i in range(2)];ar,ad,_=Route(p['ego_route']).project(pos)
   if p['maneuver']=='merge':
    if -10<ar-s<18 and abs(ad-p['target_offset'])<2.5:safe=False
   elif p['maneuver']=='pass_return':
    if s-8<ar<p['maneuver_end_s']+35 and abs(ad-p['target_offset'])<2.6:safe=False
   else:
    cx,cy=p['conflict_center'];dist=math.hypot(pos[0]-cx,pos[1]-cy);v=math.hypot(*a['velocity'])
    # A stationary exit occupant also blocks the observation-conditioned entry.
    if dist<max(14,v*5) or (p['exit_s']-8<ar<p['exit_s']+20 and abs(ad)<2):safe=False
  if p.get('requires_coverage') and not o['conflict_coverage']:safe=False
  self.guard_streak=self.guard_streak+1 if safe else 0
  if kind=='hold':route=p['ego_route'];target=0.;self.phase='hold'
  elif kind=='timed' and t-self.start<self.spec['delay']:route=p['ego_route'];target=0.;self.phase='timed_hold'
  elif kind in ['observe','creep','creep_then_timed']:
   line=p['observation_s'] if kind.startswith('creep') else p['wait_s']
   if not self.committed:
    route=p['ego_route'];target=min(2. if kind.startswith('creep') else 5.,math.sqrt(2*max(0,line-s)))
    if s>=line-.8 and self.guard_streak>=10:
     if self.release_time is None:self.release_time=t
     if t-self.release_time>=self.spec['delay']:self.committed=True;self.phase='committed'
    else:self.phase='observe'
   if self.committed:route=p['maneuver_route'];target=self.spec['speed']
  elif kind=='abort':
   if not safe and s<p['abort_end_s']:self.abort=True
   if self.abort:route=p['ego_route'];target=min(4.,math.sqrt(2*max(0,p['wait_s']-s)));self.phase='abort'
   else:self.phase='proceed'
  else:self.phase='proceed'
  # Every complete maneuver includes observed post-maneuver car following.
  rr=Route(route);es,_,_=rr.project(e['position'][:2])
  for actor in o['objects']:
   ahead,lateral,heading=rr.project(actor['position'][:2]);gap=ahead-es-e['extent'][0]-actor['extent'][0]
   if gap>0 and abs(lateral)<1.65:
    forward=max(0,actor['velocity'][0]*math.cos(heading)+actor['velocity'][1]*math.sin(heading))
    target=min(target,max(0,forward+.6*(gap-5.-1.5*e['speed'])))
  return self.tracker.step(e,route,target)
