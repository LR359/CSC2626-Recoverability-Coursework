"""Async live selection while the physical world continues to advance."""
import socket,json,time,copy
from .policies import Policy
from .common import write
SOCKET='/tmp/mission13_planner.sock'
class Live:
 def __init__(self,job,out):self.job=job;self.out=out;self.enabled=bool(job.get('live'));self.socket=None;self.buffer=b'';self.response=None;self.selected=False;self.finalized=False;self.records=[];self.started=None;self.query=None
 def start(self,query,packets):
  if not self.enabled:return
  self.query=query;self.started=time.perf_counter();self.socket=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.socket.connect(SOCKET);req=dict(id=self.job['tag'],arm=self.job['live']['arm'],seed=self.job['live']['seed'],history=dict(query=query,packets=copy.deepcopy(packets[-50:]),source_run='fresh_permitted_history'))
  self.socket.sendall((json.dumps(req)+'\n').encode());self.socket.setblocking(False);self.records.append(dict(event='planner_dispatched',time_s=query,deadline_s=query+self.job.get('command_delay',.2)))
 def receive(self):
  if self.socket is None or self.response is not None:return
  try:
   b=self.socket.recv(1024*1024)
   if b:self.buffer+=b
   if b'\n' in self.buffer:
    self.response=json.loads(self.buffer.split(b'\n')[0]);self.response['observed_response_wall_s']=time.perf_counter()-self.started
  except BlockingIOError:pass
 def step(self,t,packets,policy,pending):
  if not self.enabled or self.socket is None or self.finalized:return policy,pending
  self.receive();budget=self.job.get('command_delay',.2)
  if self.response is not None and self.response['observed_response_wall_s']<=budget and t<=self.query+budget+1e-8:
   policy=Policy(self.response['descriptor'],policy.cruise);pending=[x for x in pending if x['generated_s']<self.query]
   # Selection arrived before the first queued response is due. Reconstruct only
   # already-delivered post-query requests, with actual computation time retained.
   for packet in packets:
    source=packet['delivery_time_s']
    if source+1e-8<self.query:continue
    request=policy.step(source,packet,True);pending.append(dict(generated_s=t,source_observation_s=source,apply_s=source+budget,request=request))
   self.selected=True;self.finalized=True;self.records.append(dict(event='selected_controller',time_s=t,descriptor=self.response['descriptor'],wall_latency_s=self.response['observed_response_wall_s']))
  elif t>=self.query+budget-1e-8:
   self.finalized=True;self.records.append(dict(event='deadline_fallback',time_s=t,fallback='qualified_strongest_braking',deadline_s=budget,planner_response_available=self.response is not None))
  return policy,pending
 def close(self):
  if not self.enabled:return
  self.receive()
  if self.socket:self.socket.close()
  write(self.out/'live_selection.json',dict(events=self.records,response=self.response,selected_controller_executed=self.selected,fallback_executed=self.finalized and not self.selected,query=self.query,physical_world_advanced_during_compute=True,realtime_pacing=True))
