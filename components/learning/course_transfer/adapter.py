"""Three distinct gates: requested actions, delayed control conversion, predicted feedback.

The exact replay takes permitted recorded feedback. The prediction adapter takes
only query-time public geometry, a fixed map, model predictions and copied memory.
It does not implement CARLA vehicle physics; the frozen world model predicts state.
"""
import copy,math
from types import SimpleNamespace as NS
import numpy as np
from motorway_recovery_search.policies import Policy
from motorway_recovery_search.control import Tracker
from motorway_recovery_search.successor import Successor
from research_selection.engine.geometry import Route
from .common import *


def route():return Route(read(ROOT/'configs/mission13/route.json')['points'])

def tracker(physics):
 p=physics['ego'];pc=NS(wheels=[NS(**w) for w in p['wheels']],steering_curve=[NS(x=x,y=y) for x,y in p['steering_curve']])
 actor=NS(type_id=p['type'],get_physics_control=lambda:pc)
 return Tracker(actor,.02)

class Adapter:
 def __init__(self,job,physics):
  self.job=copy.deepcopy(job);self.policy=Policy(job['policy'],job['ego_speed_kmh']/3.6)
  self.tracker=tracker(physics);self.route=route();self.successor=Successor(job)
  self.query=None;self.release=None;self.pending=[];self.current=dict(ax=0.,target_d=0.,phase='entry_command');self.applied=dict(throttle=.65,brake=0.,steer=0.)
 def step(self,t,packet):
  conflict=self.policy.cue(packet)
  if self.query is None and conflict:self.query=t;self.release=t+self.job['command_delay']
  self.policy,switched=self.successor.step(t,packet,self.query,self.policy)
  if switched:self.release=t+self.job['command_delay']
  request=self.policy.step(t,packet,self.query is not None)
  self.pending.append(dict(generated_s=t,apply_s=t+(self.job['command_delay'] if self.query is not None else 0.),request=request))
  due=[x for x in self.pending if x['apply_s']<=t+1e-8];self.pending=[x for x in self.pending if x['apply_s']>t+1e-8]
  if due:self.current=due[-1]['request']
  info={}
  if self.query is None or t>=self.release:
   self.applied,info=self.tracker.step(packet['ego'],self.route,self.current['target_d'],self.current['ax'],self.current.get('ay'))
  return request,copy.deepcopy(self.applied),info


def replay(path,stop_before=None):
 job=read(path/'job.json')['job'];rows=trace(path);a=Adapter(job,read(path/'physics.json'))
 request_error=control_error=memory_error=queue_error=0.;query_equal=True
 for i,r in enumerate(rows):
  if stop_before is not None and i>=stop_before:return a
  request,applied,info=a.step(r['pre_time_s'],r['observation'])
  recorded=r['control_info']['ego'];pending=recorded['queue'];target=recorded.get('raw_request') or (pending[-1]['request'] if pending else recorded['request'])
  request_error=max(request_error,*[abs(request[k]-target[k]) for k in ['ax','target_d']])
  control_error=max(control_error,*[abs(applied[k]-r['applied']['ego'][k]) for k in ['throttle','brake','steer']])
  assert len(a.pending)==len(pending),'Pending queue length mismatch'
  for x,y in zip(a.pending,pending):
   queue_error=max(queue_error,abs(x['generated_s']-y['generated_s']),abs(x['apply_s']-y['apply_s']),*[abs(x['request'][k]-y['request'][k]) for k in ['ax','target_d']])
  if info:memory_error=max(memory_error,*[abs(info[k]-recorded[k]) for k in ['integral','filtered_ax']])
  query_equal &= a.query==r['policy_state']['query']
 return dict(tag=path.name,frames=len(rows),request_max_error=request_error,control_max_error=control_error,tracker_memory_max_error=memory_error,queue_max_error=queue_error,query_equal=query_equal)

class PredictedFeedback:
 """Versioned geometry approximation; no future row is accepted by this API.

 Missing oriented footprints are explicit: keep known extents and reconstruct
 road-aligned object rectangles; new track sizes use a declared generic car and
 are flagged. Ego yaw integrates predicted yaw rate, absolute s integrates speed.
 This is not an invertible decoder of the original 99-feature observation.
 """
 def __init__(self,packet,route_):
  self.route=route_;self.ego=copy.deepcopy(packet['ego']);self.last_t=packet['delivery_time_s'];self.extents={a['track']:a['extent'] for a in packet.get('memory',packet['objects'])};self.unknown_geometry=set()
 def packet(self,x,t,applied):
  e=copy.deepcopy(self.ego);dt=t-self.last_t
  assert dt>=-1e-7
  e['s_m']+=max(0.,float(x[0])*35)*max(0.,dt)
  e['yaw_rad']+=float(x[5])*max(0.,dt)
  e['d_m']=float(x[1])*7;e['speed_mps']=max(0.,float(x[0])*35)
  pos=self.route.at(e['s_m'],e['d_m']);e['position']=pos[:3];e['road_heading_rad']=pos[3]
  h0=self.route.at(e['s_m']-1);h1=self.route.at(e['s_m']+1)
  e['road_rotation_deg']=[math.degrees(math.atan2(h1[2]-h0[2],2.)),0.,math.degrees(pos[3])]
  e['road_velocity']=[math.sqrt(max(0.,e['speed_mps']**2-(float(x[2])*10)**2)),float(x[2])*10,0.]
  e['road_acceleration']=[float(x[3])*10,float(x[4])*10,0.];e['yaw_rate_radps']=float(x[5])
  memory=[];objects=[]
  for k,v in enumerate(np.asarray(x[11:]).reshape(11,8)):
   if v[7]<.5:continue
   if k not in self.extents:self.unknown_geometry.add(k)
   ext=self.extents.get(k,[2.4,1.,.8]);s=e['s_m']+float(v[0])*150;d=e['d_m']+float(v[1])*7
   p=self.route.at(s,d);h=p[3];body=[[p[0]+dx*math.cos(h)-dy*math.sin(h),p[1]+dx*math.sin(h)+dy*math.cos(h)] for dx,dy in [(-ext[0],-ext[1]),(ext[0],-ext[1]),(ext[0],ext[1]),(-ext[0],ext[1])]]
   obj=dict(track=k,capture_time_s=t-max(0.,float(v[5])*4),s_m=s,d_m=d,speed_mps=max(0.,float(v[2])*35),extent=ext,body=body,observed_long_accel_mps2=float(v[4])*10)
   memory.append(obj)
   if v[6]>=.5:objects.append(obj)
  self.ego=e;self.last_t=t
  return dict(ego=e,memory=memory,objects=objects,capture_time_s=t,delivery_time_s=t,previous_applied=copy.deepcopy(applied),remaining_horizon_s=float(x[6])*28)

def main():
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--stage',default='development');args=p.parse_args()
 from .protocol import jobs
 records=[replay(BASE/'runs'/j['tag']) for j in jobs(args.stage)]
 receipt=dict(records=records,request_gate_pass=all(r['request_max_error']<1e-9 and r['query_equal'] for r in records),control_gate_pass=all(max(r['control_max_error'],r['queue_max_error'],r['tracker_memory_max_error'])<1e-9 for r in records),gate_c='Separate approximate predicted-feedback evaluation; passing A/B does not certify forecast or geometry accuracy')
 write(BASE/('ADAPTER_'+args.stage.upper()+'.json'),receipt);print({k:v for k,v in receipt.items() if k!='records'})
if __name__=='__main__':main()
