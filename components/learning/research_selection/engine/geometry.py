"""Lane-path geometry independent of CARLA and constant-heading assumptions."""
import math
import numpy as np
from shapely.geometry import LineString,Point,Polygon,MultiPoint
from shapely.ops import unary_union

def wrap(a):return (a+math.pi)%(2*math.pi)-math.pi
class Route:
 def __init__(self,points):
  self.points=np.asarray(points,dtype=float);self.xy=self.points[:,:2];self.seg=np.diff(self.xy,axis=0);self.lengths=np.linalg.norm(self.seg,axis=1);assert min(self.lengths)>1e-5
  self.s=np.r_[0,np.cumsum(self.lengths)];self.length=float(self.s[-1])
 def at(self,s,d=0):
  s=max(0,min(float(s),self.length));i=min(len(self.seg)-1,int(np.searchsorted(self.s,s,side='right')-1));u=(s-self.s[i])/self.lengths[i];p=self.points[i]*(1-u)+self.points[i+1]*u;yaw=math.atan2(self.seg[i,1],self.seg[i,0]);return [float(p[0]-d*math.sin(yaw)),float(p[1]+d*math.cos(yaw)),float(p[2]) if len(p)>2 else 0.,yaw]
 def project(self,xy):
  v=np.asarray(xy)-self.xy[:-1];u=np.clip((v*self.seg).sum(1)/self.lengths**2,0,1);delta=v-u[:,None]*self.seg;i=int(np.argmin((delta**2).sum(1)));d=(self.seg[i,0]*delta[i,1]-self.seg[i,1]*delta[i,0])/self.lengths[i];return float(self.s[i]+u[i]*self.lengths[i]),float(d),math.atan2(self.seg[i,1],self.seg[i,0])
 def corridor(self,width,start=0,end=None):
  end=self.length if end is None else end;ss=np.linspace(start,end,max(2,int((end-start)/1)+1));return LineString([self.at(s)[:2] for s in ss]).buffer(width/2,cap_style=2,join_style=1)
def supported_margin(body,road):
 p=Polygon(body)
 if road.covers(p):return p.distance(road.boundary)
 return -max(Point(v).distance(road) for v in body)-1e-12

def visible(origin,body,occluders,max_range=100):
 # A declared idealized 360-degree geometric sensor: full target extent visible if any
 # center/corner ray has no opaque occluder intersection before the target.
 p=Polygon(body);targets=[(p.centroid.x,p.centroid.y)]+list(body)
 return any(math.hypot(origin[0]-t[0],origin[1]-t[1])<=max_range and all(not LineString([origin,t]).crosses(Polygon(o)) and not LineString([origin,t]).within(Polygon(o)) for o in occluders) for t in targets)

def swept_status(previous,current,obstacles,previous_obstacles,reserve=.3):
 # Conservatively reject ambiguous intervals; no interpolation collision is called sensor contact.
 eh=MultiPoint(previous+current).convex_hull.buffer(reserve+.01)
 return any(eh.intersects(MultiPoint(a+b).convex_hull.buffer(.01)) for a,b in zip(previous_obstacles,obstacles))
