"""Acceleration request -> coupled projection -> rate limited physical controls.
Pilot parameters are qualified before they can support a demonstration.
"""
import math
import numpy as np
from video_replica_1034.run import clip
from research_selection.engine.geometry import wrap
from .common import G

def project_request(ax,ay,budget=8.5,forward_cap=3.0):
 ax=clip(ax,-budget,forward_cap);ay=clip(ay,-budget,budget);norm=math.hypot(ax,ay)
 if norm>budget:ax*=budget/norm;ay*=budget/norm
 return ax,ay
class Tracker:
 def __init__(self,actor,dt=.02):
  self.vehicle_type=actor.type_id;self.dt=dt;self.cmd=dict(throttle=.65,brake=0.,steer=0.);self.filtered_ax=0.;self.integral=0.;self.pc=actor.get_physics_control();self.max_angle=math.radians(max(w.max_steer_angle for w in self.pc.wheels));self.curve=sorted((v.x,v.y) for v in self.pc.steering_curve);self.info={};self.budget=8.5
 def desired_lateral(self,e,route,target_d):
  speed=e['speed_mps'];look=max(6.,speed*.65);p=route.at(e['s_m']+look,target_d);alpha=wrap(math.atan2(p[1]-e['position'][1],p[0]-e['position'][0])-e['yaw_rad']);curv=2*math.sin(alpha)/max(3.,math.hypot(p[0]-e['position'][0],p[1]-e['position'][1]));return curv*max(speed**2,4.)
 def step(self,e,route,target_d,ax,ay=None):
  if ay is None:ay=self.desired_lateral(e,route,target_d)
  raw=[ax,ay]
  map_ax=ax
  for dist in [20.,40.,60.,80.,100.]:
   h0=route.at(e['s_m']+dist-2)[3];h1=route.at(e['s_m']+dist+2)[3];curv=abs(wrap(h1-h0))/4.
   if curv>.002:
    limit=math.sqrt(3./curv);need=(limit**2-e['speed_mps']**2)/(2*max(5.,dist-10.))
    if need<0:map_ax=min(map_ax,need)
  ax=map_ax
  self.budget=float(np.interp(e['speed_mps'],[0.,27.8,30.6,33.4,45.],[8.5,8.3,7.7,7.3,6.2]))
  if e['speed_mps']<12.:ax=min(ax,2.5)
  if e['speed_mps']<3.:ax=min(ax,.75)
  if self.vehicle_type=='vehicle.nissan.patrol_2021':ax=min(ax,2.)
  # Calibrated low-speed stopping regime avoids CARLA's large static-lock impulse.
  if e['speed_mps']<5. and ax<0:
   ax=max(ax,-1.2*e['speed_mps']);self.integral=max(self.integral,-.5)
  ax,ay=project_request(ax,ay,self.budget)
  # Current lateral motion consumes braking budget even while the requested turn unloads.
  lateral=max(abs(ay),abs(e['road_acceleration'][1]));remaining=math.sqrt(max(0.,self.budget**2-lateral**2));ax=clip(ax,-remaining,min(3.0,remaining))
  speed=e['speed_mps'];factor=float(np.interp(speed,[p[0] for p in self.curve],[p[1] for p in self.curve]));steer=math.atan(2.85*ay/max(speed**2,4.))/(self.max_angle*max(.35,factor));steer=clip(steer,-.5,.5)
  self.filtered_ax+=self.dt/(.12+self.dt)*(e['road_acceleration'][0]-self.filtered_ax)
  error=ax-self.filtered_ax;self.integral=clip(self.integral+error*self.dt,-4.,4.)
  repaired_npc = getattr(self, 'npc_actuator_v2', False) and self.vehicle_type in ['vehicle.bmw.grandtourer','vehicle.audi.tt']
  if repaired_npc:self.integral=clip(self.integral,-.5,1.)
  if self.vehicle_type in ['vehicle.lincoln.mkz_2020','vehicle.audi.a2']:self.integral=clip(self.integral,-.5,1.)
  # Separate drag/grade and actuator feedforward. Coefficients remain pilot values
  # until the isolated response sweep has established their errors/capability.
  grade=math.radians(e['road_rotation_deg'][0]);drag=.18+.0015*speed**2
  force=ax+G*math.sin(grade)+drag
  # Measured zero-throttle engine braking is substantial in this CARLA vehicle.
  # Braking requests may need positive throttle to avoid exceeding the cap.
  effort=.4+.011*speed+.06*ax+.025*error+.08*self.integral
  throttle=clip(effort,0.,1.);brake=clip(-effort*2.,0.,1.)
  if speed<5. and raw[0]<0:throttle=0.;brake=0.
  if self.vehicle_type in ['vehicle.lincoln.mkz_2020','vehicle.audi.a2'] and speed>5.:throttle=max(.10,throttle);brake=0.
  if self.vehicle_type=='vehicle.audi.a2':throttle=min(throttle,.78)
  if self.vehicle_type=='vehicle.nissan.patrol_2021':throttle=min(throttle,.85)
  if repaired_npc and speed<18.:throttle=min(throttle,.45)
  if speed<3.:throttle=min(throttle,.15)
  if speed<.10 and raw[0]<=0:throttle=0.;brake=.12;self.integral=0.
  self.cmd['steer']=clip(steer,self.cmd['steer']-.6*self.dt,self.cmd['steer']+.6*self.dt)
  self.cmd['throttle']=clip(throttle,self.cmd['throttle']-5*self.dt,self.cmd['throttle']+2*self.dt)
  self.cmd['brake']=clip(brake,self.cmd['brake']-4*self.dt,self.cmd['brake']+3*self.dt)
  if self.cmd['brake']>.001:self.cmd['throttle']=0.
  self.info=dict(raw_acceleration=raw,projected_acceleration=[ax,ay],projection=abs(raw[0]-ax)+abs(raw[1]-ay)>1e-6,estimated_road_wheel_angle_rad=self.cmd['steer']*self.max_angle*factor,integral=self.integral,filtered_ax=self.filtered_ax,model_force_accel=force,map_acceleration_request=map_ax)
  return dict(self.cmd),dict(self.info)
