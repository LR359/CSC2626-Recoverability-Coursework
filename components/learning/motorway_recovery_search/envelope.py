"""Independent raw road-tangent kinematic monitor; control mapping lives elsewhere."""
import math
import numpy as np
from .common import G

def frame(forward,normal):
 n=np.asarray(normal,dtype=float);n/=np.linalg.norm(n)
 x=np.asarray(forward,dtype=float);x-=np.dot(x,n)*n;x/=np.linalg.norm(x)
 y=np.cross(n,x);return np.stack([x,y,n])
def components(acceleration,forward,normal):return (frame(forward,normal)@np.asarray(acceleration)).tolist()
def margins(ax,ay):
 return dict(braking=ax+G,propulsion=.5*G-ax,lateral=G-abs(ay),combined=G-math.hypot(ax,ay))
def permitted(ax,ay,tol=1e-9):return min(margins(ax,ay).values())>=-tol

def state(actor,route,road):
 import carla
 tf=actor.get_transform();v=actor.get_velocity();a=actor.get_acceleration();w=actor.get_angular_velocity();s,d,h=route.project([tf.location.x,tf.location.y]);f=tf.get_forward_vector();wp=road.get_waypoint(tf.location);n=wp.transform.get_up_vector();fw=[f.x,f.y,f.z];nn=[n.x,n.y,n.z];vel=[v.x,v.y,v.z];acc=[a.x,a.y,a.z];basis=frame(fw,nn);xyz=basis@np.array(vel);aa=basis@np.array(acc);vs=actor.bounding_box.get_world_vertices(tf)
 control=actor.get_control();wheel_angles=[actor.get_wheel_steer_angle(carla.VehicleWheelLocation.FL_Wheel),actor.get_wheel_steer_angle(carla.VehicleWheelLocation.FR_Wheel)] if actor.attributes.get('role_name','').endswith('ego') else None
 # Corner order follows CARLA bbox; convex hull is evaluator's responsibility.
 from shapely.geometry import MultiPoint
 body=list(MultiPoint([(p.x,p.y) for p in vs]).convex_hull.exterior.coords)[:-1]
 return dict(id=actor.id,actual_gear=control.gear,actual_manual_gear=control.manual_gear_shift,physical_front_wheel_angles_deg=wheel_angles,position=[tf.location.x,tf.location.y,tf.location.z],rotation_deg=[tf.rotation.pitch,tf.rotation.yaw,tf.rotation.roll],forward=fw,road_normal=nn,road_rotation_deg=[wp.transform.rotation.pitch,wp.transform.rotation.yaw,wp.transform.rotation.roll],road_id=wp.road_id,lane_id=wp.lane_id,road_heading_rad=h,yaw_rad=math.radians(tf.rotation.yaw),s_m=s,d_m=d,speed_mps=math.hypot(v.x,v.y),velocity=vel,acceleration=acc,road_acceleration=aa.tolist(),road_velocity=xyz.tolist(),road_basis=basis.tolist(),yaw_rate_radps=math.radians(w.z),angular_velocity_degps=[w.x,w.y,w.z],sideslip_rad=math.atan2(xyz[1],max(.1,xyz[0])),body=body,extent=[actor.bounding_box.extent.x,actor.bounding_box.extent.y,actor.bounding_box.extent.z],vertices_world=[[p.x,p.y,p.z] for p in vs],road_s_m=s)
