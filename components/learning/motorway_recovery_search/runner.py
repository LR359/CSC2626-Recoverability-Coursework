"""Owned CARLA executions with explicit pre/post clocks and no scored state resets."""
import os,sys,json,math,time,gzip,copy,traceback
from pathlib import Path
import numpy as np
from video_replica_1034.run import Controller as LegacyTracker,actor_state as legacy_state,profile,lateral,clip
from research_selection.engine.geometry import Route,wrap
from .runtime import connect
from .common import BASE,ROOT,write,digest,attempt
from .envelope import state,components
from .control import Tracker
from .observation import Observer
from .policies import Policy
LOADED_SOURCE_SHA256={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'motorway_recovery_search').glob('*.py')}

def route_for(world):
 p=ROOT/'configs/mission13/route.json'
 if p.exists():return Route(json.loads(p.read_text())['points'])
 src=json.loads((ROOT/'configs/video_replica_1034/route.json').read_text());pts=src['points'];import carla
 wp=world.get_map().get_waypoint(carla.Location(x=pts[-1][0],y=pts[-1][1],z=pts[-1][2]))
 for _ in range(350):
  choices=wp.next(2.)
  assert choices,'Map continuation ends'
  wp=min(choices,key=lambda w:abs(w.lane_id-wp.lane_id));loc=wp.transform.location;pts.append([loc.x,loc.y,loc.z])
 write(p,dict(points=pts,provenance='Original route followed by actual CARLA waypoint.next(2m); no extrapolation',map=world.get_map().name))
 return Route(pts)

def execute(job):
 import carla
 tag=job['tag'];attempt(tag,job.get('kind','development'),'STARTED');out=BASE/'runs'/tag;out.mkdir(parents=True,exist_ok=False)
 code={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'motorway_recovery_search').glob('*.py')};write(out/'job.json',dict(job=job,code_sha256=code,loaded_source_sha256=LOADED_SOURCE_SHA256,source_hash_note='code_sha256 snapshots disk; loaded_source_sha256 is fixed at worker import.'))
 spec=copy.deepcopy(job.get('spec') or json.loads((ROOT/'configs/mission13/research_anchor.json').read_text()));write(out/'scenario.json',spec);dt=job.get('dt',.02);duration=job.get('duration',20.);period=.02
 c=connect();w=c.get_world();assert not [a for a in w.get_actors() if a.type_id.startswith(('vehicle.','walker.','sensor.'))];settings=w.get_settings();settings.synchronous_mode=True;settings.fixed_delta_seconds=dt;settings.substepping=True;settings.max_substep_delta_time=.005;settings.max_substeps=4;settings.no_rendering_mode=not job.get('capture',False);w.apply_settings(settings);w.set_weather(carla.WeatherParameters(**spec['weather']));road=w.get_map();route=route_for(w)
 actors={};spawned=[];sensors=[];contacts=[];trace=[];success=False;started=time.time();legacy={};trackers={};resolved={};media=None
 from .live import Live
 live=Live(job,out)
 definitions=[dict(role='ego',blueprint=spec['ego_blueprint'],color='48,57,72',s_offset_m=0,d_m=0,speed_kmh=[[0,job.get('ego_speed_kmh',112.)]])]+spec['actors']
 if job.get('isolated'):definitions=definitions[:1]
 try:
  for row in definitions:
   # Slow benign ego otherwise overlaps the fast lead at PRE-WARMUP spawn.
   # Stagger only that unscored staging position; scored poses/speeds and the
   # complete assigned traffic mechanism are unchanged.
   staging_speed=max(25.,profile(row['speed_kmh'],0)[0]) if row['role']=='ego' else profile(row['speed_kmh'],0)[0]
   p=route.at(spec['ego_start_s']+row['s_offset_m']-staging_speed*3,row['d_m']);bp=w.get_blueprint_library().find(row['blueprint']);bp.set_attribute('role_name','m13_'+row['role'])
   if bp.has_attribute('color'):bp.set_attribute('color',row['color'])
   actor=w.try_spawn_actor(bp,carla.Transform(carla.Location(x=p[0],y=p[1],z=p[2]+.5),carla.Rotation(yaw=math.degrees(p[3]))));assert actor is not None,'Spawn failed '+row['role'];actors[row['role']]=actor;spawned.append(actor);actor.apply_control(carla.VehicleControl(brake=1.));legacy[row['role']]=LegacyTracker()
  for _ in range(round(1.2/dt)):w.tick(120)
  for name,a in actors.items():
   pc=a.get_physics_control();resolved[name]=dict(type=a.type_id,mass=pc.mass,drag_coefficient=pc.drag_coefficient,center_of_mass=[pc.center_of_mass.x,pc.center_of_mass.y,pc.center_of_mass.z],steering_curve=[[x.x,x.y] for x in pc.steering_curve],wheels=[dict(radius=x.radius,max_steer_angle=x.max_steer_angle,max_brake_torque=x.max_brake_torque,tire_friction=x.tire_friction,position=[x.position.x,x.position.y,x.position.z]) for x in pc.wheels],raw=str(pc))
   sensor=w.spawn_actor(w.get_blueprint_library().find('sensor.other.collision'),carla.Transform(),attach_to=a);spawned.append(sensor);sensors.append(sensor)
   def hit(event,name=name):contacts.append(dict(role=name,frame=event.frame,other_id=event.other_actor.id,other_type=event.other_actor.type_id,impulse=[event.normal_impulse.x,event.normal_impulse.y,event.normal_impulse.z]))
   sensor.listen(hit)
  if job.get('capture'):
   from .media import Media
   media=Media(w,actors['ego'],spawned,sensors,out,dt)
  for row in definitions:
   a=actors[row['role']];p=route.at(spec['ego_start_s']+row['s_offset_m'],row['d_m']);v=profile(row['speed_kmh'],0)[0];a.set_target_velocity(carla.Vector3D(x=v*math.cos(p[3]),y=v*math.sin(p[3])))
  for _ in range(round(3./dt)):
   for row in definitions:
    a=actors[row['role']];ctrl=legacy[row['role']].step(a,legacy_state(a,route),route,row['d_m'],profile(row['speed_kmh'],0)[0],0.,dt)
    if a.type_id in ['vehicle.lincoln.mkz_2020','vehicle.audi.a2'] and job.get('traffic','repaired')!='exact':ctrl.manual_gear_shift=True;ctrl.gear=2
    a.apply_control(ctrl)
   w.tick(120)
  # Last calibrated initialization BEFORE episode origin. Never repeated in scored time.
  for row in definitions:
   a=actors[row['role']];oldtf=a.get_transform();oldwp=road.get_waypoint(a.get_location());p=route.at(spec['ego_start_s']+row['s_offset_m'],row['d_m']);wp=road.get_waypoint(carla.Location(x=p[0],y=p[1],z=p[2]));height=oldtf.location.z-oldwp.transform.location.z;pitch=wp.transform.rotation.pitch+math.degrees(wrap(math.radians(oldtf.rotation.pitch-oldwp.transform.rotation.pitch)))
   a.set_transform(carla.Transform(carla.Location(x=p[0],y=p[1],z=wp.transform.location.z+height+.01),carla.Rotation(pitch=pitch,yaw=math.degrees(p[3]))));v=profile(row['speed_kmh'],0)[0];a.set_target_velocity(carla.Vector3D(x=v*math.cos(p[3]),y=v*math.sin(p[3]),z=v*math.tan(math.radians(wp.transform.rotation.pitch))));a.set_target_angular_velocity(carla.Vector3D());a.apply_control(carla.VehicleControl(throttle=.65 if v>.1 else 0.,brake=0. if v>.1 else .12,manual_gear_shift=a.type_id in ['vehicle.lincoln.mkz_2020','vehicle.audi.a2'],gear=2 if a.type_id in ['vehicle.lincoln.mkz_2020','vehicle.audi.a2'] else 1));trackers[row['role']]=Tracker(a,period);legacy[row['role']]=LegacyTracker()
  # The first post-reset acceleration is the numerical derivative of the setup
  # velocity jump. A second physical tick removes that setup sample before both
  # the feedback integrator and the scored clock begin; no reset occurs afterward.
  for _ in range(round(.04/dt)):w.tick(120)
  write(out/'initialization_contacts.json',contacts);contacts.clear();write(out/'physics.json',resolved)
  states={n:state(a,route,road) for n,a in actors.items()};first=w.get_snapshot();origin=first.timestamp.elapsed_seconds;first_frame=first.frame;write(out/'initial.json',dict(actors=states,timestamp=origin,frame=first_frame,route_length=route.length));previous=states
  observer=Observer(job.get('observation_delay',0.),period);descriptor=job.get('policy',dict(family='B',parameters={}));policy=Policy(descriptor,job.get('ego_speed_kmh',112.)/3.6);query=None;pending=[];applied={n:dict(throttle=.65,brake=0.,steer=0.) for n in actors};decision={};control_info={};events=[];lastpacket=None;last_capture=None;release=None
  from .successor import Successor
  successor=Successor(job)
  from video_replica_1034.recovery import Recovery
  reference=Recovery(spec,'replica') if descriptor['family']=='V6' else None
  # Actual feedback requests are queued. The low-level protection runs each control
  # tick on current proprioception; all arms share this contract.
  held_request=dict(ax=0.,target_d=0.,phase='entry_command');current_request=held_request
  for i in range(int(round(duration/dt))):
   frame_wall=time.perf_counter();t=i*dt;pre_frame=w.get_snapshot().frame;assert pre_frame==first_frame+i
   if i%round(period/dt)==0:
    captured,packet=observer.step(t,states,applied['ego'],duration);last_capture=captured;lastpacket=packet
    if packet is not None:
     conflict=policy.cue(packet)
     if query is None and (job.get('origin','cue')=='full' or conflict):
      query=t;release=t+job.get('command_delay',.2);events.append(dict(event='delivered_conflict_query',time_s=t,capture_time_s=packet['capture_time_s'],entry_applied=copy.deepcopy(applied['ego'])))
      live.start(query,observer.history)
     active=query is not None
     policy,pending=live.step(t,observer.history,policy,pending)
     prefix_policy=policy;policy,switched=successor.step(t,packet,query,policy)
     if switched:release=t+job.get('command_delay',.2);events.extend(prefix_policy.events);events.extend(successor.events[-1:])
     request=policy.step(t,packet,active)
    else:request=held_request
    if reference:
     d,v,aa,override,dec=reference.step(t,states);request=dict(target_d=d,ax=(-12.*override if override else aa+2.5*(v-states['ego']['speed_mps'])),phase=dec['phase']);decision=dec
    if job.get('isolated'):
     test=job['calibration'];request=dict(ax=0. if t<1. else test.get('ax',0.),target_d=0.,phase='isolated_calibration');request['ay']=0. if t<1. else test.get('ay',0.)
     if test.get('ay',0.):
      if 1.65<=t<2.3:request['ay']=-test['ay']
      if t>=2.3:request.pop('ay');request['target_d']=3.5 if test['ay']>0 else -3.5
     if test.get('follow_map'):request.pop('ay',None)
    pending.append(dict(generated_s=t,apply_s=t+(job.get('command_delay',.2) if query is not None else 0.),request=request))
    due=[x for x in pending if x['apply_s']<=t+1e-8];pending=[x for x in pending if x['apply_s']>t+1e-8]
    if due:current_request=due[-1]['request']
    for row in definitions:
     name=row['role'];e=states[name];a=actors[name]
     if name=='ego':
      if query is not None and t<release and not job.get('isolated'):
       control_info[name]=dict(held_query_entry=True,raw_request=request,queue=copy.deepcopy(pending));continue
      cmd,info=trackers[name].step(e,route,current_request['target_d'],current_request['ax'],current_request.get('ay'));info['request']=copy.deepcopy(current_request);info['queue']=copy.deepcopy(pending)
     else:
      v,aa=profile(row['speed_kmh'],t);d=row['d_m']
      if 'lane_change' in row:d+=lateral(row,t+spec.get('lead_tracking_preview_s',.35))
      if 'lane_return' in row:d+=lateral(dict(lane_change=row['lane_return']),t+.35)
      if 'lane_change' in row:
       end=row.get('lane_return',row['lane_change'])
       if t>=end['start_s']+end['duration_s']-.35:d-=clip(.25*e['road_velocity'][1],-.4,.4)
      if job.get('traffic','repaired')=='exact':
       ctrl=legacy[name].step(a,e,route,d,v,aa,period);cmd=dict(throttle=ctrl.throttle,brake=ctrl.brake,steer=ctrl.steer);info=dict(exact_v6_tracker=True)
       floor=row.get('brake_floor')
       if floor and floor['start_s']<t<=floor['end_s']:cmd['throttle']=0.;cmd['brake']=max(cmd['brake'],floor['value'])
      else:
       # Versioned post-clip continuation: background actors follow each other,
       # preventing artificial rear impacts as traffic slows for the mapped bend.
       if t>=10. or name=='left_mid_suv':
        for nn,other in states.items():
         if nn in [name,'ego']:continue
         gap=other['s_m']-e['s_m']-e['extent'][0]-other['extent'][0]
         if 0<gap<100 and abs(other['d_m']-e['d_m'])<other['extent'][1]+e['extent'][1]+.2:
          v=min(v,max(0.,other['speed_mps']+.6*(gap-5.-1.2*e['speed_mps'])))
       cmd,info=trackers[name].step(e,route,d,aa+1.5*(v-e['speed_mps']))
     if name=='ego' and job.get('isolated') and 'raw_control' in job.get('calibration',{}) and t>=1.:
      cmd=dict(job['calibration']['raw_control']);info=dict(raw_actuator_qualification=True,requested=cmd)
     if actors[name].type_id in ['vehicle.lincoln.mkz_2020','vehicle.audi.a2'] and job.get('traffic','repaired')!='exact':cmd.update(manual_gear_shift=True,gear=2)
     actors[name].apply_control(carla.VehicleControl(**cmd));applied[name]=cmd;control_info[name]=info
     lights=carla.VehicleLightState.Position|carla.VehicleLightState.LowBeam
     if cmd['brake']>.04:lights|=carla.VehicleLightState.Brake
     actors[name].set_light_state(carla.VehicleLightState(lights))
   fid=w.tick(120);post={n:state(a,route,road) for n,a in actors.items()};stamp=w.get_snapshot().timestamp.elapsed_seconds
   if media:media.frame(fid,(i+1)*dt,i)
   for n,s in post.items():
    fd=[(s['velocity'][j]-states[n]['velocity'][j])/dt for j in range(3)];s['fd_acceleration']=fd;s['fd_road_acceleration']=components(fd,s['forward'],s['road_normal'])
   trace.append(dict(pre_time_s=t,post_time_s=(i+1)*dt,pre_frame=pre_frame,post_frame=fid,actual_timestamp_s=stamp,origin_timestamp_s=origin,actors=post,applied=copy.deepcopy(applied),control_info=copy.deepcopy(control_info),observation=lastpacket if i%round(period/dt)==0 else None,captured=last_capture if i%round(period/dt)==0 else None,policy_state=dict(query=query,release=release,start=policy.start,aborted=policy.aborted),decision=decision))
   states=post
   if job.get('live'):time.sleep(max(0.,dt-(time.perf_counter()-frame_wall)))
  with gzip.open(str(out/'trace.jsonl.gz'),'wt',compresslevel=3) as f:
   for r in trace:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
  write(out/'contacts.json',contacts);write(out/'events.json',events+policy.events+(reference.events if reference else []));write(out/'execution.json',dict(complete=True,frames=len(trace),seconds=duration,dt=dt,wall_seconds=time.time()-started,query=query,route_length=route.length,final_s={n:s['s_m'] for n,s in states.items()}));success=True
 except Exception as e:
  write(out/'error.json',dict(error=str(e),traceback=traceback.format_exc()));raise
 finally:
  finalization_errors=[]
  for name,adapter in [('live',live),('media',media)]:
   if adapter is None:continue
   try:adapter.close()
   except Exception as error:finalization_errors.append(dict(adapter=name,error=str(error)));success=False
  if finalization_errors:write(out/'finalization_errors.json',finalization_errors)
  for s in sensors:
   try:s.stop()
   except Exception:pass
  for a in reversed(spawned):
   try:a.destroy()
   except Exception:pass
  w.tick(120);remaining=[a.id for a in w.get_actors() if a.type_id.startswith(('vehicle.','walker.','sensor.'))];write(out/'cleanup.json',dict(remaining=remaining,success=success));attempt(tag,job.get('kind','development'),'COMPLETE' if success else 'FAILED',remaining=remaining,wall_seconds=time.time()-started);assert not remaining
  if finalization_errors:raise RuntimeError('Artifact finalization failed; physical actors cleaned: '+str(finalization_errors))
 print('COMPLETE',tag,'wall',round(time.time()-started,2),flush=True)
 return out
if __name__=='__main__':
 job=json.loads(Path(sys.argv[1]).read_text());execute(job);sys.stdout.flush();os._exit(0)
