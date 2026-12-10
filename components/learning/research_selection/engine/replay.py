"""Restore logged *controller memory*, while physically replaying every ego command.
No CARLA actor transform, velocity, sensor state, or traffic state is injected.
"""
import copy

def run_with_memory(parent,site,policy,world,prefix_rows,worker=0,kind='training_only_teacher_and_on_policy',_in_process=False):
 if not _in_process:
  from .isolated_live import execute
  return execute(dict(_execution_mode='replay',parent=parent,site=site,policy=policy,world=world,prefix_rows=prefix_rows,worker=worker,kind=kind))
 from . import policies
 from .runner import run
 original=policies.CausalPolicy;query=len(prefix_rows);lookup={t['frame']:t for t in prefix_rows};controls=[t['requested'] for t in prefix_rows]
 class MemoryReplayPolicy(original):
  def step(self,observation):
   frame=observation['availability_frame']
   if frame<query and frame in lookup and frame>=40:
    row=lookup[frame];memory=row['policy_memory'];tracker=memory['tracker']
    for key in ['integral','previous_steer','previous_throttle']:setattr(self.tracker,key,tracker[key])
    for key in ['phase','committed','abort','guard_streak','release_time']:setattr(self,key,memory[key])
    self.seen={int(k):copy.deepcopy(v) for k,v in memory['seen'].items()};return dict(row['requested'])
   return super(MemoryReplayPolicy,self).step(observation)
 policies.CausalPolicy=MemoryReplayPolicy
 try:return run(parent,site,policy,world,worker=worker,kind=kind,replay=controls,query_frame=query)
 finally:policies.CausalPolicy=original
