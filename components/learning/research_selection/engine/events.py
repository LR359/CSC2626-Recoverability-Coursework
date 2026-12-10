"""Observable, hysteretic high-level decision events; no outcome access."""
class Events:
 def __init__(self,public):self.public=public;self.origin=None;self.last=-1e9;self.seen=set();self.fired=set();self.coverage=None
 def update(self,o):
  t=o['elapsed'];s=o['ego']['route_s'];tracks={x['track'] for x in o['objects']};p=self.public
  if self.origin is None:self.origin=s;self.seen=tracks;self.coverage=o['conflict_coverage'];return None
  name=None
  if t-self.last>=1.:
   if 'evidence_update' not in self.fired and (tracks-self.seen or o['conflict_coverage']!=self.coverage):name='evidence_update'
   elif 'approach_review' not in self.fired and s>=self.origin+6:name='approach_review'
   elif 'commit_review' not in self.fired and s>=p['wait_s']-2:name='commit_review'
   elif 'stabilization' not in self.fired and s>=p['maneuver_end_s']:name='stabilization'
  self.seen|=tracks;self.coverage=o['conflict_coverage']
  if name:self.fired.add(name);self.last=t
  return name
