"""Physics-enabled, explicitly scripted reconstruction of a filmed interaction.

This is a reference choreography, not a learned/autonomous emergency selector.
Only the initial velocity is seeded; every subsequent motion uses VehicleControl.
"""
import argparse,math,json,time,queue,subprocess,os,hashlib,gzip
from pathlib import Path
import numpy as np
from shapely.geometry import MultiPoint
from research_selection.engine.geometry import Route,wrap,supported_margin
from .runtime import ROOT,BASE,connect,write

def clip(x,a,b):return max(a,min(b,x))
def profile(knots,t):
 if t<=knots[0][0]:return knots[0][1]/3.6,0.
 for (a,x),(b,y) in zip(knots,knots[1:]):
  if t<=b:return (x+(y-x)*(t-a)/(b-a))/3.6,(y-x)/(b-a)/3.6
 return knots[-1][1]/3.6,0.
def lateral(spec,t):
 c=spec['lane_change'];u=clip((t-c['start_s'])/c['duration_s'],0,1)
 return c['offset_m']*u**3*(10-15*u+6*u*u)
class Controller:
 def __init__(self):self.effort=.65;self.filtered_accel=0.;self.steer=0.
 def step(self,a,state,route,target_d,vref,aref,dt,brake_override=None):
  import carla
  speed=state['speed_mps'];look=max(6.,speed*.55);p=route.at(state['s_m']+look,target_d)
  alpha=wrap(math.atan2(p[1]-state['position'][1],p[0]-state['position'][0])-state['yaw_rad'])
  curv=2*math.sin(alpha)/max(3.,math.hypot(p[0]-state['position'][0],p[1]-state['position'][1]))
  # Match the actual blueprint's speed-dependent steering authority.
  pc=a.get_physics_control();max_angle=math.radians(max(x.max_steer_angle for x in pc.wheels));curve=sorted((x.x,x.y) for x in pc.steering_curve);factor=float(np.interp(speed,[x[0] for x in curve],[x[1] for x in curve]))
  desired=clip(math.atan(2.85*curv)/(max_angle*max(.35,factor)),-.5,.5);self.steer=clip(desired,self.steer-dt*.8,self.steer+dt*.8)
  along=state['acceleration'][0]*math.cos(state['yaw_rad'])+state['acceleration'][1]*math.sin(state['yaw_rad'])
  self.filtered_accel=.5*self.filtered_accel+.5*along
  desired_accel=clip(aref+2.5*(vref-speed),-13.,5.)
  feedforward=(.4+.011*speed+.06*aref) if aref>=-5 else -(-aref-3)/15.
  self.effort=clip(feedforward+.55*(vref-speed)-.025*(self.filtered_accel-aref),-1,1)
  throttle=max(0.,self.effort);brake=max(0.,-self.effort)
  if brake_override is not None:throttle=0.;brake=brake_override
  return carla.VehicleControl(throttle=throttle,brake=brake,steer=self.steer)
def actor_state(a,route):
 tf=a.get_transform();v=a.get_velocity();acc=a.get_acceleration();s,d,h=route.project([tf.location.x,tf.location.y]);poly=MultiPoint([(v.x,v.y) for v in a.bounding_box.get_world_vertices(tf)]).convex_hull
 return dict(id=a.id,position=[tf.location.x,tf.location.y,tf.location.z],yaw_rad=math.radians(tf.rotation.yaw),road_heading_rad=h,s_m=s,d_m=d,speed_mps=math.hypot(v.x,v.y),velocity=[v.x,v.y,v.z],acceleration=[acc.x,acc.y,acc.z],body=list(poly.exterior.coords)[:-1],vertices_world=[[v.x,v.y,v.z] for v in a.bounding_box.get_world_vertices(tf)])
def main(args):
 import carla
 spec=json.loads(Path(args.config).read_text());route=Route(json.loads((ROOT/'configs/video_replica_1034/route.json').read_text())['points']);dt=spec['dt_s'];tag=args.tag or time.strftime('%Y%m%d_%H%M%S');out=BASE/'runs'/tag;out.mkdir(parents=True,exist_ok=False);write(out/'request.json',dict(spec=spec,variant=args.variant,capture=args.capture,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in list((ROOT/'video_replica_1034').glob('*.py'))+[ROOT/'research_selection/engine/geometry.py']}));w=connect().get_world();assert not [a for a in w.get_actors() if a.type_id.startswith(('vehicle.','walker.','sensor.'))]
 st=w.get_settings();st.synchronous_mode=True;st.fixed_delta_seconds=dt;st.substepping=True;st.max_substep_delta_time=.005;st.max_substeps=4;st.no_rendering_mode=not args.capture;w.apply_settings(st);w.set_weather(carla.WeatherParameters(**spec['weather']));spawned=[];sensors=[];encoders={};cameraq={};contacts=[];trace=[];start=time.time();resolved={};success=False
 definitions=[dict(role='ego',blueprint=spec['ego_blueprint'],color='48,57,72',s_offset_m=0,d_m=0,speed_kmh=spec['ego_speed_kmh'])]+spec['actors'];actors={};controls={}
 try:
  for row in definitions:
   p=route.at(spec['ego_start_s']+row['s_offset_m']-profile(row['speed_kmh'],0)[0]*spec.get('warmup_s',0),row['d_m']);bp=w.get_blueprint_library().find(row['blueprint']);bp.set_attribute('role_name','video_replica_'+row['role'])
   if bp.has_attribute('color'):bp.set_attribute('color',row['color'])
   a=w.try_spawn_actor(bp,carla.Transform(carla.Location(x=p[0],y=p[1],z=p[2]+.5),carla.Rotation(yaw=math.degrees(p[3]))));assert a is not None,'Spawn failed '+row['role'];actors[row['role']]=a;spawned.append(a);a.apply_control(carla.VehicleControl(brake=1.));controls[row['role']]=Controller()
  for _ in range(60):w.tick(120)
  for name,a in actors.items():
   ss=actor_state(a,route);wp=w.get_map().get_waypoint(a.get_location(),project_to_road=False,lane_type=carla.LaneType.Driving);assert wp is not None,'Not on driving lane '+name
   resolved[name]=dict(blueprint=a.type_id,extent=[a.bounding_box.extent.x,a.bounding_box.extent.y,a.bounding_box.extent.z],state=ss,lane_id=wp.lane_id,road_id=wp.road_id,physics=str(a.get_physics_control()))
   bp=w.get_blueprint_library().find('sensor.other.collision');sensor=w.spawn_actor(bp,carla.Transform(),attach_to=a);sensors.append(sensor);spawned.append(sensor)
   def hit(event,name=name):contacts.append(dict(role=name,frame=event.frame,other_id=event.other_actor.id,other_type=event.other_actor.type_id,impulse=[event.normal_impulse.x,event.normal_impulse.y,event.normal_impulse.z]))
   sensor.listen(hit)
  if args.capture:
   dc=spec['dashcam'];oc=spec.get('overhead',{});views=dict(dashcam=dict(width=dc['width'],height=dc['height'],fov=dc['fov'],transform=carla.Transform(carla.Location(x=dc['x'],y=dc.get('y',0.),z=dc['z']),carla.Rotation(pitch=dc['pitch']))),overhead=dict(width=oc.get('width',1280),height=oc.get('height',720),fov=85,transform=carla.Transform(carla.Location(x=10,z=48),carla.Rotation(pitch=-90,yaw=0))))
   render_settings={}
   for name,cfg in views.items():
    bp=w.get_blueprint_library().find('sensor.camera.rgb')
    for k,v in dict(image_size_x=cfg['width'],image_size_y=cfg['height'],fov=cfg['fov'],sensor_tick=dt).items():bp.set_attribute(k,str(v))
    for k,v in spec.get('camera_attributes',{}).items():
     assert bp.has_attribute(k),'Unsupported camera attribute: '+k
     bp.set_attribute(k,str(v))
    cam=w.spawn_actor(bp,cfg['transform'],attach_to=actors['ego']);spawned.append(cam);sensors.append(cam);cameraq[name]=queue.Queue(maxsize=8)
    render_settings[name]=dict(blueprint_attributes={a.id:str(a) for a in bp},spawned_attributes=dict(cam.attributes))
    def receive(im,q=cameraq[name]):
     if q.full():q.get_nowait()
     q.put_nowait(im)
    cam.listen(receive)
    enc=spec.get('encoding',{})
    encoders[name]=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','%dx%d'%(cfg['width'],cfg['height']),'-r',str(spec['capture_fps']),'-i','-','-an','-c:v','libx264','-threads',str(enc.get('threads',2)),'-preset',enc.get('preset','fast'),'-crf',str(enc.get('crf',20)),'-pix_fmt','yuv420p','-movflags','+faststart',str(out/(name+'.mp4'))],stdin=subprocess.PIPE)
   write(out/'render_settings.json',render_settings)
   for _ in range(12):w.tick(120)
   for q in cameraq.values():
    while not q.empty():q.get_nowait()
  write(out/'resolved.json',resolved)
  for row in definitions:
   a=actors[row['role']];p=route.at(spec['ego_start_s']+row['s_offset_m'],row['d_m']);v=profile(row['speed_kmh'],0)[0];a.apply_control(carla.VehicleControl());a.set_target_velocity(carla.Vector3D(x=v*math.cos(p[3]),y=v*math.sin(p[3])))
  for _ in range(int(round(spec.get('warmup_s',0)/dt))):
   for row in definitions:
    a=actors[row['role']];state=actor_state(a,route);ctrl=controls[row['role']].step(a,state,route,row['d_m'],profile(row['speed_kmh'],0)[0],0.,dt);a.apply_control(ctrl)
   w.tick(120)
  if spec.get('calibrated_initial_pose'):
   for row in definitions:
    a=actors[row['role']];old=actor_state(a,route);oldtf=a.get_transform();p=route.at(spec['ego_start_s']+row['s_offset_m'],row['d_m'])
    oldwp=w.get_map().get_waypoint(a.get_location());wp=w.get_map().get_waypoint(carla.Location(x=p[0],y=p[1],z=p[2]))
    ride_height=oldtf.location.z-oldwp.transform.location.z
    pitch=wp.transform.rotation.pitch+math.degrees(wrap(math.radians(oldtf.rotation.pitch-oldwp.transform.rotation.pitch)))
    a.set_transform(carla.Transform(carla.Location(x=p[0],y=p[1],z=wp.transform.location.z+ride_height+.01),carla.Rotation(pitch=pitch,yaw=math.degrees(p[3]))))
    v=profile(row['speed_kmh'],0)[0]
    a.set_target_velocity(carla.Vector3D(x=v*math.cos(p[3]),y=v*math.sin(p[3]),z=v*math.tan(math.radians(wp.transform.rotation.pitch))))
    a.set_target_angular_velocity(carla.Vector3D());a.apply_control(carla.VehicleControl(throttle=.7));controls[row['role']]=Controller()
   w.tick(120)
  write(out/'initialization_contacts.json',contacts)
  contacts.clear()
  from .recovery import Recovery
  recovery=Recovery(spec,args.variant) if 'recovery' in spec else None
  write(out/'initial.json',{name:actor_state(a,route) for name,a in actors.items()})
  first=None;frames={k:[] for k in cameraq};camera_geometry={k:[] for k in cameraq};minclear={name:1e9 for name in actors if name!='ego'}
  for i in range(int(round(spec['duration_s']/dt))+1):
   t=i*dt;states={name:actor_state(a,route) for name,a in actors.items()};ego=states['ego'];applied={};decision={}
   if recovery:recovery_d,recovery_v,recovery_a,recovery_override,decision=recovery.step(t,states)
   for row in definitions:
    name=row['role'];a=actors[name];ref,acc=profile(row['speed_kmh'],t);target_d=row['d_m'];override=None
    if name=='ego':
     target_d=lateral(spec,t+.35) if args.variant!='brake_only' else 0.
     if args.variant=='late_right':target_d=lateral(spec,max(0,t-.6)+.35)
     if args.variant=='brake_only' and t>=spec['lane_change']['start_s']:override=1.
    if name!='ego' and 'lane_change' in row:target_d=row['d_m']+lateral(row,t+.35)
    if name!='ego' and 'lane_return' in row:target_d+=lateral(dict(lane_change=row['lane_return']),t+.35)
    if name!='ego' and 'lane_change' in row:
     end=row.get('lane_return',row['lane_change']);end_t=end['start_s']+end['duration_s']-.35
     if t>=end_t:
      h=states[name]['road_heading_rad'];lv=-states[name]['velocity'][0]*math.sin(h)+states[name]['velocity'][1]*math.cos(h)
      target_d-=clip(.25*lv,-.4,.4)
    if name=='ego' and recovery:target_d,ref,acc,override=recovery_d,recovery_v,recovery_a,recovery_override
    if name=='ego':ego_target_d=target_d
    ctrl=controls[name].step(a,states[name],route,target_d,ref,acc,dt,override)
    # Source-calibrated sustained pedal application: affects physical controls,
    # not just lamp appearance, even when the speed tracker would coast.
    pedal=row.get('brake_floor')
    if pedal and pedal['start_s']<t<=pedal['end_s']:
     ctrl.throttle=0.;ctrl.brake=max(ctrl.brake,pedal['value'])
    a.apply_control(ctrl);applied[name]=dict(throttle=ctrl.throttle,brake=ctrl.brake,steer=ctrl.steer)
    lights=carla.VehicleLightState.Position|carla.VehicleLightState.LowBeam
    if ctrl.brake>.04:lights|=carla.VehicleLightState.Brake
    if name=='ego' and 1.7<t<5.6 and args.variant!='brake_only':lights|=carla.VehicleLightState.RightBlinker
    if name=='cutout_lead' and .6<t<3.:lights|=carla.VehicleLightState.LeftBlinker
    a.set_light_state(carla.VehicleLightState(lights))
   fid=w.tick(120)
   if first is None:first=fid
   else:assert fid==first+i,'Nonconsecutive simulator frame'
   states={name:actor_state(a,route) for name,a in actors.items()};ep=MultiPoint(states['ego']['body']).convex_hull
   for name,s in states.items():
    if name!='ego':minclear[name]=min(minclear[name],ep.distance(MultiPoint(s['body']).convex_hull))
   trace.append(dict(time_s=t,frame=fid,decision=decision,actors=states,control=applied,ego_target_speed_kmh=profile(spec['ego_speed_kmh'],t)[0]*3.6,ego_target_d_m=ego_target_d))
   if args.capture:
    for name,q in cameraq.items():
     while True:
      im=q.get(timeout=60)
      if im.frame>=fid:break
     assert im.frame==fid,'Camera frame mismatch'
     if i%2==0:
      pixels=np.frombuffer(im.raw_data,dtype=np.uint8).reshape((im.height,im.width,4))[:,:,:3].copy();encoders[name].stdin.write(pixels.tobytes());frames[name].append(dict(time_s=t,frame=fid));camera_geometry[name].append(dict(time_s=t,frame=fid,width=im.width,height=im.height,fov=views[name]['fov'],world_to_camera=im.transform.get_inverse_matrix()))
   if i%100==0:print(tag,round(t,2),'speed',round(states['ego']['speed_mps']*3.6,1),'lane',round(states['ego']['d_m'],2),flush=True)
  for name,proc in encoders.items():proc.stdin.close();assert proc.wait(60)==0
  encoders={}
  with gzip.open(str(out/'trace.jsonl.gz'),'wt') as f:
   for row in trace:f.write(json.dumps(row,allow_nan=False)+'\n')
  write(out/'camera_frames.json',frames)
  write(out/'camera_geometry.json',camera_geometry)
  if recovery:write(out/'events.json',recovery.events)
  errors=[r['actors']['ego']['speed_mps']*3.6-r['ego_target_speed_kmh'] for r in trace if r['time_s']<=7]
  ego_contacts=[r for r in contacts if r['role']=='ego'];road=route.corridor(10.5);road_edge=min(supported_margin(r['actors']['ego']['body'],road) for r in trace)
  write(out/'result.json',dict(complete=True,variant=args.variant,sim_seconds=spec['duration_s'],frames=len(trace),camera_frames={k:len(v) for k,v in frames.items()},wall_seconds=time.time()-start,ego_contacts=ego_contacts,all_contacts=contacts,min_clearance_m=minclear,min_body_road_reserve_m=road_edge,speed_rmse_kmh=float(np.sqrt(np.mean(np.square(errors)))),speed_max_error_kmh=max(abs(x) for x in errors),final_ego_d_m=trace[-1]['actors']['ego']['d_m'],max_lateral_accel_mps2=max(abs(r['actors']['ego']['acceleration'][1]) for r in trace),scope=spec['scope']));success=True
 finally:
  for s in sensors:
   try:s.stop()
   except Exception:pass
  for p in encoders.values():
   try:p.stdin.close();p.wait(20)
   except Exception:p.kill()
  for a in reversed(spawned):
   try:a.destroy()
   except Exception:pass
  w.tick(120);remaining=[a.id for a in w.get_actors() if a.type_id.startswith(('vehicle.','walker.','sensor.'))];write(out/'cleanup.json',dict(remaining_actor_ids=remaining,success=success));assert not remaining
 print('COMPLETE',out,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',default=str(ROOT/'configs/video_replica_1034/scenario.json'));p.add_argument('--variant',choices=['replica','brake_only','late_right','no_secondary_aeb'],default='replica');p.add_argument('--tag');p.add_argument('--capture',action='store_true');main(p.parse_args());os._exit(0)
