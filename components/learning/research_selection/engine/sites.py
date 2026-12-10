"""Discover real OpenDRIVE lane topology; all coordinates originate in the installed map."""
import json,math,hashlib
from pathlib import Path
from .common import BASE,write,read

def waypoint(w):
 t=w.transform;return dict(x=t.location.x,y=t.location.y,z=t.location.z,yaw=t.rotation.yaw,road=w.road_id,lane=w.lane_id,section=w.section_id,s=w.s,width=w.lane_width,junction=w.is_junction,junction_id=w.junction_id)
def points(ws):return [[w.transform.location.x,w.transform.location.y,w.transform.location.z] for w in ws]
def follow(w,length,back=False,allow_junction=False,preferred=None):
 ws=[w]
 for _ in range(int(length/2)):
  options=ws[-1].previous(2) if back else ws[-1].next(2)
  if not options:break
  options=sorted(options,key=lambda v:abs((v.transform.rotation.yaw-ws[-1].transform.rotation.yaw+180)%360-180));v=options[0]
  if v.is_junction and not allow_junction:break
  ws.append(v)
 return ws

def discover_map(m):
 import carla
 from shapely.geometry import LineString
 result=[];waypoints=m.generate_waypoints(5);digest=hashlib.sha256(m.to_opendrive().encode()).hexdigest();mapname=m.name.split('/')[-1]
 used=set()
 for family,opposite in [('SF01',True),('SF02',False)]:
  for w in sorted(waypoints,key=lambda w:(w.road_id,w.lane_id,w.s)):
   if w.is_junction or (family,w.road_id) in used or w.lane_width<3:continue
   adj=w.get_left_lane()
   if adj is None or adj.lane_type!=carla.LaneType.Driving or (w.lane_id*adj.lane_id<0)!=opposite:continue
   ws=follow(w,155)
   if len(ws)<76:continue
   yawspan=max(abs((v.transform.rotation.yaw-w.transform.rotation.yaw+180)%360-180) for v in ws)
   if yawspan>25:continue
   other=[];valid=True
   for v in ws:
    a=v.get_left_lane()
    if a is None or a.lane_type!=carla.LaneType.Driving or (v.lane_id*a.lane_id<0)!=opposite:valid=False;break
    other.append(a)
   if not valid:continue
   if opposite:other=list(reversed(other))
   used.add((family,w.road_id));sid='%s_%s_r%d_l%d'%(family,mapname,w.road_id,w.lane_id)
   result.append(dict(id=sid,family=family,map=mapname,map_hash=digest,ego_route=points(ws),rear_road_points=points(follow(ws[0],10,back=True)),other_route=points(other),ego_waypoints=[waypoint(v) for v in ws],other_waypoints=[waypoint(v) for v in other],width=w.lane_width,other_width=adj.lane_width,heading_change_deg=yawspan,topology='bidirectional permitted temporary pass corridor' if opposite else 'same-direction lanes with declared physical construction closure',qualified=False))
 junctions={w.junction_id:w.get_junction() for w in waypoints if w.is_junction}
 for jid,j in sorted(junctions.items()):
  pairs=j.get_waypoints(carla.LaneType.Driving)
  for a,b in pairs:
   turn=abs((b.transform.rotation.yaw-a.transform.rotation.yaw+180)%360-180)
   if turn>25:continue
   before=follow(a,40,back=True);after=follow(b,85)
   if len(before)<19 or len(after)<40:continue
   inside=follow(a,a.transform.location.distance(b.transform.location)+4,allow_junction=True)
   # Trace a unique nearly straight movement and keep the supplied junction exit.
   k=min(range(len(inside)),key=lambda k:inside[k].transform.location.distance(b.transform.location))
   if inside[k].transform.location.distance(b.transform.location)>4:continue
   ws=list(reversed(before))+inside[1:k+1]+after[1:]
   line=LineString([p[:2] for p in points(ws)])
   cross=None
   for c,d in pairs:
    delta=abs((c.transform.rotation.yaw-a.transform.rotation.yaw+180)%360-180)
    if not 60<delta<120:continue
    cb=follow(c,45,back=True);da=follow(d,50)
    if len(cb)<18 or len(da)<18:continue
    middle=follow(c,c.transform.location.distance(d.transform.location)+4,allow_junction=True)
    kk=min(range(len(middle)),key=lambda kk:middle[kk].transform.location.distance(d.transform.location))
    if middle[kk].transform.location.distance(d.transform.location)>4:continue
    cr=list(reversed(cb))+middle[1:kk+1]+da[1:];cl=LineString([p[:2] for p in points(cr)])
    inter=line.intersection(cl)
    if not inter.is_empty and inter.geom_type=='Point':cross=(cr,line.project(inter),cl.project(inter));break
   if cross is None:continue
   for fam in ['SF03','SF04']:
    sid='%s_%s_j%d_r%d_l%d'%(fam,mapname,jid,a.road_id,a.lane_id)
    result.append(dict(id=sid,family=fam,map=mapname,map_hash=digest,ego_route=points(ws),rear_road_points=points(follow(ws[0],10,back=True)),other_route=points(cross[0]),ego_waypoints=[waypoint(v) for v in ws],other_waypoints=[waypoint(v) for v in cross[0]],width=a.lane_width,other_width=cross[0][0].lane_width,junction_id=jid,conflict_s=cross[1],other_conflict_s=cross[2],junction_entry_s=sum(before[i].transform.location.distance(before[i+1].transform.location) for i in range(len(before)-1)),junction_exit_s=line.project(__import__('shapely.geometry',fromlist=['Point']).Point(b.transform.location.x,b.transform.location.y)),topology='real OpenDRIVE junction with intersecting legal lane routes; custom all-way-yield task',qualified=False))
   break
 return result

def inventory():
 from .runtime import config
 from recovery_benchmark.carla_adapter.runtime import connect
 import psutil,subprocess,platform
 from .runtime import boot_map
 c=boot_map('Town01');c.set_timeout(120);maps=c.get_available_maps();runtime=config();sr=Path(runtime['scenario_runner']);write(BASE/'runtime_manifest.json',dict(server=c.get_server_version(),client=c.get_client_version(),maps=maps,runtime=runtime,cpu=platform.processor(),logical_cpus=psutil.cpu_count(),ram=psutil.virtual_memory()._asdict(),disk=psutil.disk_usage(str(BASE))._asdict(),scenario_runner_revision=subprocess.check_output(['git','-C',str(sr),'rev-parse','HEAD'],text=True).strip(),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu','--format=csv'],text=True),historical_correction='Mission05 independent review corrects test001 to resolved empty-library; old prose retained byte-for-byte.'))
 results=[]
 for name in ['Town01','Town02','Town04','Town05']:
  if not any(x.endswith('/'+name) for x in maps):continue
  assert not any(a.type_id.startswith(('vehicle.','sensor.')) for a in c.get_world().get_actors()),'Active actors forbid a map change'
  c=boot_map(name);world=c.get_world();settings=world.get_settings();settings.no_rendering_mode=True;settings.synchronous_mode=False;world.apply_settings(settings);world.wait_for_tick(30);m=world.get_map();(BASE/'runtime'/(name+'.xodr')).write_text(m.to_opendrive());found=discover_map(m);results+=found;write(BASE/'site_candidates.json',results);print('MAP',name,{f:sum(x['family']==f for x in found) for f in ['SF01','SF02','SF03','SF04']},flush=True)
def one(name):
 from .runtime import boot_map
 c=boot_map(name);world=c.get_world();m=world.get_map();(BASE/'runtime'/(name+'.xodr')).write_text(m.to_opendrive());found=discover_map(m)
 old=read(BASE/'site_candidates.json') if (BASE/'site_candidates.json').exists() else []
 write(BASE/'site_candidates.json',[x for x in old if x['map']!=name]+found)
 print('MAP',name,{f:sum(x['family']==f for x in found) for f in ['SF01','SF02','SF03','SF04']},flush=True)
if __name__=='__main__':
 import sys
 one(sys.argv[1]) if len(sys.argv)>1 else inventory()
