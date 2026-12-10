"""CARLA execution using upstream BasicScenario, behavior tree, criteria and ScenarioManager."""
import math,time,json,gzip,signal,queue,subprocess
from pathlib import Path
from .common import BASE,write,read,reserve,snapshot
from .geometry import Route

def run(parent,site,policy_index,world_mode,kind='development_and_qualification',capture=False,worker=0,selector=None,replay=None,query_frame=40,prefix_policy_index=None,event_driven=False,inference_delay_ticks=0):
 from .runtime import config,boot_map
 from .families import definition
 from recovery_benchmark.carla_adapter.runtime import bootstrap,connect
 r=config(worker);bootstrap(r)
 import carla,py_trees
 from srunner.scenarios.basic_scenario import BasicScenario
 from srunner.scenarioconfigs.scenario_configuration import ScenarioConfiguration
 from srunner.scenariomanager.scenario_manager import ScenarioManager
 from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
 from srunner.scenariomanager.scenarioatomics.atomic_criteria import Criterion
 from recovery_benchmark.scenario_runner.scenarios import actor_body
 from .policies import CausalPolicy,Tracker
 from .actors import ReactiveActor
 from .observations import Sensor
 from .evidence import Monitor
 from .events import Events
 from shapely.geometry import Polygon
 from shapely.ops import unary_union
 attempt=reserve(kind,dict(parent=parent['id'],site=site['id'],policy=policy_index,world=world_mode,capture=capture));out=BASE/'runs'/attempt;out.mkdir(parents=True);d=definition(parent,site,world_mode);public=d['public'];start=time.time();source=snapshot('execution_'+attempt);write(out/'request.json',dict(definition=d,policy_index=policy_index,attempt=attempt,source_revision=source));write(out/'status.json',dict(state='RESERVED'))
 from .semantic import audit_definition
 semantic=audit_definition(d,site);write(out/'semantic_construction.json',semantic);assert semantic['valid'],semantic
 c=boot_map(site['map'],worker);w=c.get_world();assert __import__('hashlib').sha256(w.get_map().to_opendrive().encode()).hexdigest()==site['map_hash']
 settings=w.get_settings();old_settings=w.get_settings();settings.synchronous_mode=True;settings.fixed_delta_seconds=.05;settings.substepping=True;settings.max_substeps=5;settings.max_substep_delta_time=.01;settings.no_rendering_mode=not capture;w.apply_settings(settings)
 w.set_weather(carla.WeatherParameters.ClearNoon)
 for light in w.get_actors().filter('traffic.traffic_light*'):light.set_state(carla.TrafficLightState.Green);light.freeze(True)
 CarlaDataProvider.set_client(c);CarlaDataProvider.set_world(w);CarlaDataProvider.set_traffic_manager_port(r['traffic_manager_port'])
 spawned=[];controls=[];ego=None;manager=None;scenario=None;prior_handler=signal.getsignal(signal.SIGINT)
 def transform(pose):return carla.Transform(carla.Location(x=pose[0],y=pose[1],z=pose[2]+.35),carla.Rotation(yaw=math.degrees(pose[3])))
 def spawn(blueprint,pose,role,static=False):
  bp=w.get_blueprint_library().find(blueprint)
  if bp.has_attribute('role_name'):bp.set_attribute('role_name','m06_'+role)
  if bp.has_attribute('color'):bp.set_attribute('color','180,180,180')
  spawn_pose=list(pose)
  if blueprint=='vehicle.mercedes.sprinter':spawn_pose[2]+=.7
  a=w.try_spawn_actor(bp,transform(spawn_pose))
  if a is None:raise RuntimeError('Spawn failed: '+role)
  spawned.append(a)
  if a.type_id.startswith('vehicle.'):
   a.set_simulate_physics(True);a.apply_control(carla.VehicleControl(brake=1.,manual_gear_shift=False,gear=0))
  elif static:a.set_simulate_physics(False)
  return a
 def state(a):
  t=a.get_transform();v=a.get_velocity();acc=a.get_acceleration();s,dd,yaw=Route(public['ego_route']).project([t.location.x,t.location.y]);return dict(position=[t.location.x,t.location.y,t.location.z],yaw=math.radians(t.rotation.yaw),velocity=[v.x,v.y],speed=math.hypot(v.x,v.y),acceleration=[acc.x,acc.y],body=actor_body(a),extent=[a.bounding_box.extent.x,a.bounding_box.extent.y],route_s=s,route_d=dd,heading_error=(math.radians(t.rotation.yaw)-yaw+math.pi)%(2*math.pi)-math.pi)
 def apply(a,control):controls.append(carla.command.ApplyVehicleControl(a.id,carla.VehicleControl(manual_gear_shift=False,gear=0,**control)))
 class EvidenceCriterion(Criterion):
  def __init__(self,scene):super(EvidenceCriterion,self).__init__('SemanticRecoveryEvidence',scene.ego_vehicles[0],0,terminate_on_failure=False);self.s=scene
  def update(self):self.actual_value=min(self.s.monitor.minimum.values());self.test_status='FAILURE' if self.actual_value<0 else 'RUNNING';return py_trees.common.Status.RUNNING
 class Behavior(py_trees.behaviour.Behaviour):
  def __init__(self,scene):super(Behavior,self).__init__('SemanticCausalControls');self.s=scene
  def update(self):
   s=self.s;snap=w.get_snapshot();frame=snap.frame
   if abs(snap.timestamp.delta_seconds-.05)>1e-6:s.invalid.append('measured fixed delta mismatch')
   actual=ego.get_control();actual_control=dict(throttle=actual.throttle,brake=actual.brake,steer=actual.steer,gear=actual.gear,manual_gear_shift=actual.manual_gear_shift)
   elapsed=(frame-s.first_frame-40)*.05
   if s.previous_frame is not None and frame!=s.previous_frame+1:s.invalid.append('nonconsecutive scored tick');return py_trees.common.Status.SUCCESS
   s.previous_frame=frame;e=state(ego);states=[state(a) for a in s.traffic];statics=[state(a) for a in s.static];obstacles=[a['body'] for a in states+statics]
   occluders=[a['body'] for a,rec in zip(statics,d['static']) if 'occluder' in rec['role'] or 'opaque' in rec['role']]
   packet=s.sensor.capture(frame-s.first_frame,elapsed,e,[(i,a) for i,a in enumerate(states+statics)],occluders,s.applied);delivered=s.sensor.deliver(frame-s.first_frame)
   if delivered is not None:s.policy.remember(delivered)
   if delivered is None:control=dict(throttle=0.,brake=.4,steer=0.)
   elif elapsed<0:control=s.nominal.step(delivered['ego'],public['ego_route'],6.)
   else:
    if frame-s.first_frame==40:
     s.policy.tracker.previous_throttle=s.applied['throttle'];s.policy.tracker.previous_steer=s.applied['steer']
    if frame-s.first_frame==query_frame and query_frame>40:
     old=s.policy;s.policy=CausalPolicy(d['policies'][policy_index],public);s.policy.tracker=old.tracker;s.policy.seen=old.seen
    if s.initial is None and frame-s.first_frame>=query_frame:
     s.initial=dict(frame=frame-s.first_frame,state=e,history=list(s.sensor.history),queue=[dict(remaining_ticks=x['due']-frame,control=x['control']) for x in s.command_queue],applied=s.applied,policy_state=s.policy.state());write(out/'initial.json',s.initial)
     if s.collisions:s.invalid.append('contact before operational query')
     if __import__('research_selection.engine.geometry',fromlist=['supported_margin']).supported_margin(e['body'],s.monitor.road)<public['road_reserve_m']:s.invalid.append('query footprint outside supported road')
    event=None
    if frame-s.first_frame==query_frame:event='initial'
    elif event_driven and s.initial is not None:event=s.events.update(delivered)
    if event and selector is not None:
     context=dict(history=list(s.sensor.history),public=public,candidates=d['policies'],queue=[dict(remaining_ticks=x['due']-frame,control=x['control']) for x in s.command_queue],applied=s.applied,elapsed=elapsed,event=event)
     begun=time.perf_counter();choice=selector(context);duration=time.perf_counter()-begun
     pi=int(choice['policy'] if isinstance(choice,dict) else choice);assert 0<=pi<len(d['policies'])
     decision=dict(frame=frame-s.first_frame,event=event,choice=pi,input=context,inference_wall_s=duration,delay_ticks=inference_delay_ticks,activate_frame=frame-s.first_frame+inference_delay_ticks)
     s.decisions.append(decision);s.pending_selection=(frame+inference_delay_ticks,pi)
    if s.pending_selection is not None and frame>=s.pending_selection[0]:
     pi=s.pending_selection[1];old=s.policy;s.policy=CausalPolicy(d['policies'][pi],public);s.policy.tracker=old.tracker;s.policy.seen=old.seen;s.pending_selection=None
    if s.pending_selection is not None:control=dict(s.applied)
    else:control=s.policy.step(delivered)
   if replay is not None and frame-s.first_frame<len(replay):control=replay[frame-s.first_frame]
   requested=dict(control);s.command_queue.append(dict(due=frame+public['command_delay_ticks'],control=control))
   due=[x for x in s.command_queue if x['due']<=frame];s.command_queue=[x for x in s.command_queue if x['due']>frame]
   if due:s.applied=due[-1]['control']
   apply(ego,s.applied)
   traffic_commands=[]
   for a,controller,ast in zip(s.traffic,s.actor_controls,states):
    cmd,info=controller.step(ast,e,elapsed,[x for x in states+statics+[e] if x is not ast]);apply(a,cmd);traffic_commands.append(dict(applied=cmd,info=info,memory=controller.state()))
   responses=c.apply_batch_sync(controls,False);controls.clear()
   if any(x.error for x in responses):s.invalid.append('control batch rejected')
   ev=s.monitor.update(e,obstacles,elapsed,bool(s.collisions)) if elapsed>=0 else None
   row=dict(frame=frame-s.first_frame,carla_frame=frame,simulator_time_s=snap.timestamp.elapsed_seconds,measured_dt=snap.timestamp.delta_seconds,actual_previous_control=actual_control,time_s=elapsed,scored=elapsed>=0,ego=e,actors=states,static=statics,actor_controls=traffic_commands,observation=packet,delivered_capture_frame=None if delivered is None else delivered['capture_frame'],requested=requested,applied=s.applied,pending_commands=s.command_queue,policy_memory=s.policy.state(),evidence=ev)
   s.log.write(json.dumps(row,separators=(',',':'))+'\n');s.frames+=1
   if capture:
    try:
     image=s.images.get(timeout=5)
     while image.frame<frame:image=s.images.get(timeout=5)
     if image.frame!=frame:s.invalid.append('RGB/frame mismatch')
     import numpy as np
     rgb=np.frombuffer(image.raw_data,dtype=np.uint8).reshape(image.height,image.width,4)[:,:,:3];s.encoder.stdin.write(rgb.tobytes());s.video_frames.append(dict(video_index=len(s.video_frames),carla_frame=image.frame,evaluator_frame=frame-s.first_frame))
    except queue.Empty:s.invalid.append('camera delivery timeout')
   if elapsed>=public['horizon_s']-1e-5:s.complete=True;return py_trees.common.Status.SUCCESS
   return py_trees.common.Status.RUNNING
 class Scenario(BasicScenario):
  def __init__(self,conf):
   self.events=Events(public);self.decisions=[];self.pending_selection=None;self.timeout=public['horizon_s']+10;self.first_frame=0;self.previous_frame=None;self.initial=None;self.complete=False;self.invalid=[];self.collisions=[];self.traffic=[];self.static=[];self.actor_controls=[];self.sensor=Sensor(public);self.nominal=Tracker();self.policy=CausalPolicy(d['policies'][policy_index if prefix_policy_index is None else prefix_policy_index],public);self.applied=dict(throttle=0.,brake=.4,steer=0.);self.command_queue=[];self.frames=0;self.video_frames=[];self.log=gzip.open(out/'trace.jsonl.gz','wt',compresslevel=4)
   extended=list(reversed(public.get('rear_road_points',[])))[0:-1]+public['ego_route']
   road=Route(extended).corridor(public['road_width']+.08)
   if public['maneuver']=='merge':road=Route(extended).corridor(public['road_width']+.08,end=public['closure_end_s']+Route(extended).length-Route(public['ego_route']).length)
   if public['maneuver'] in ['merge','pass_return']:road=unary_union([road,Route(site['other_route']).corridor(public['other_width']+.08)])
   # Intersection pavement corridor is union of actual crossing movement lane strips.
   if public['maneuver'] in ['cross','junction']:road=unary_union([road,Route(site['other_route']).corridor(public['other_width']+.08)])
   self.monitor=Monitor(public,road);write(out/'road_geometry.json',dict(wkt=road.wkt))
   super(Scenario,self).__init__(parent['id'],[ego],conf,w,False,False,True)
  def _initialize_environment(self,world):pass
  def _setup_scenario_trigger(self,conf):return None
  def _initialize_actors(self,conf):
   for i,rec in enumerate(d['actors']):
    a=spawn(rec['blueprint'],Route(rec['route']).at(rec['start_s']),'traffic%d'%i);self.traffic.append(a);self.other_actors.append(a);self.actor_controls.append(ReactiveActor(rec['law'],rec['route']))
   for i,rec in enumerate(d['static']):
    pose=list(rec['pose']);pose[3]+=math.radians(rec.get('rotate',0));a=spawn(rec['blueprint'],pose,'static%d'%i,True);self.static.append(a);self.other_actors.append(a)
   bp=w.get_blueprint_library().find('sensor.other.collision');sensor=w.spawn_actor(bp,carla.Transform(),attach_to=ego);spawned.append(sensor);sensor.listen(lambda event:self.collisions.append(dict(frame=event.frame,other_type=event.other_actor.type_id,impulse=[event.normal_impulse.x,event.normal_impulse.y,event.normal_impulse.z])))
   if capture:
    bp=w.get_blueprint_library().find('sensor.camera.rgb');bp.set_attribute('image_size_x','960');bp.set_attribute('image_size_y','540');bp.set_attribute('fov','100');bp.set_attribute('sensor_tick','0.05');camera=w.spawn_actor(bp,carla.Transform(carla.Location(x=-7,z=4),carla.Rotation(pitch=-15)),attach_to=ego);spawned.append(camera);self.images=queue.Queue();camera.listen(self.images.put);self.encoder=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size','960x540','-framerate','20','-i','-','-c:v','libx264','-preset','veryfast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'carla_rgb.mp4')],stdin=subprocess.PIPE)
  def _create_behavior(self):return Behavior(self)
  def _create_test_criteria(self):return [EvidenceCriterion(self)]
 try:
  ego=spawn('vehicle.tesla.model3',Route(public['ego_route']).at(public.get('ego_spawn_s',0)),'ego');conf=ScenarioConfiguration();conf.name=parent['id'];conf.route=None;conf.other_actors=[];scenario=Scenario(conf)
  # Unobserved mechanical settling is a declared episode reset, before any delivered history.
  for _ in range(40):w.tick()
  scenario.first_frame=w.get_snapshot().frame
  if capture:
   while not scenario.images.empty():scenario.images.get_nowait()
   # Current image can be read by manager's first tick; wait for the next pre-history frame.
   w.tick();scenario.first_frame=w.get_snapshot().frame
  physics=ego.get_physics_control();write(out/'resolved.json',dict(ego=state(ego),actors=[state(a) for a in scenario.traffic],static=[state(a) for a in scenario.static],physics=dict(mass=physics.mass,drag=physics.drag_coefficient,automatic_transmission=True,wheels=[dict(friction=x.tire_friction,steer=x.max_steer_angle,radius=x.radius) for x in physics.wheels]),tick_owner='upstream ScenarioManager during all delivered/scored frames',ego_writer='SemanticCausalControls',settle_ticks=40,prehistory_ticks=40,map_hash=site['map_hash'],source_revision=source))
  manager=ScenarioManager(sync_mode=True,timeout=30.);signal.signal(signal.SIGINT,lambda sig,fr:manager.stop_scenario());manager.load_scenario(scenario);manager.run_scenario();scenario.log.close()
  if capture:scenario.encoder.stdin.close();assert scenario.encoder.wait()==0;write(out/'video_frames.json',scenario.video_frames)
  from .qualification import audit_run
  physical_semantics=audit_run(out);write(out/'semantic_measured.json',physical_semantics)
  if not physical_semantics['route_valid']:scenario.invalid.append('decisive actor departed its route before ego contact')
  result=scenario.monitor.result(scenario.complete,not scenario.invalid);result.update(valid=not scenario.invalid,invalidity=scenario.invalid,world=world_mode,attempt=attempt,parent=parent['id'],site=site['id'],policy=policy_index,frames=scenario.frames,wall_s=time.time()-start,run=str(out),progress_m=state(ego)['route_s']-(scenario.initial['state']['route_s'] if scenario.initial else 0),source_revision=source)
  write(out/'decisions.json',scenario.decisions);write(out/'collisions.json',scenario.collisions);write(out/'result.json',result);write(out/'status.json',dict(state='FINISHED',wall_s=time.time()-start));return result
 except Exception as exc:
  write(out/'status.json',dict(state='INTERRUPTED',error=repr(exc),wall_s=time.time()-start));raise
 finally:
  signal.signal(signal.SIGINT,prior_handler)
  if scenario:
   scenario.log.close()
   if capture and getattr(scenario,'encoder',None) and scenario.encoder.poll() is None:scenario.encoder.stdin.close();scenario.encoder.wait(timeout=20)
  for a in reversed(spawned):
   try:
    if a.is_alive:
     if a.type_id.startswith('sensor.'):a.stop()
     a.destroy()
   except RuntimeError:pass
  CarlaDataProvider.cleanup();old_settings.synchronous_mode=False;w.apply_settings(old_settings);w.wait_for_tick(30)
  remaining=[a.id for a in w.get_actors() if a.type_id.startswith(('vehicle.','sensor.'))];write(out/'cleanup.json',dict(remaining=remaining));assert not remaining,remaining
