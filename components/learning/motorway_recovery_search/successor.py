"""Observable events from an actually executed prefix, without state splicing."""
import copy
from .policies import Policy
class Successor:
 def __init__(self,job):self.job=job;self.track=None;self.switched=False;self.events=[]
 def step(self,t,packet,query,policy):
  if not self.job.get('continuation_policy') or self.switched or packet is None or query is None:return policy,False
  e=packet['ego']
  if self.track is None:
   candidates=[a for a in packet['objects'] if abs(a['d_m'])<.8 and a['s_m']>e['s_m']]
   if candidates:self.track=min(candidates,key=lambda a:a['s_m'])['track']
  event=self.job.get('successor_event','receiving_entry');trigger=e['d_m']>=2.625
  if event=='query_elapsed':trigger=t-query>=self.job.get('successor_after_s',1.0)-1e-8
  if event=='primary_clearance':
   target=next((a for a in packet['objects'] if a['track']==self.track),None);trigger=target is not None and e['s_m']-e['extent'][0]>target['s_m']+target['extent'][0]
  if not trigger:return policy,False
  d=copy.deepcopy(self.job['continuation_policy']);d.setdefault('parameters',{})['lane_hold']=min([-3.5,0.,3.5],key=lambda x:abs(x-e['d_m']));child=Policy(d,policy.cruise);self.switched=True;self.events.append(dict(event='executed_prefix_successor',trigger=event,time_s=t,public_target_track=self.track,ego_s_m=e['s_m'],ego_d_m=e['d_m'],continuation_descriptor=d));return child,True
