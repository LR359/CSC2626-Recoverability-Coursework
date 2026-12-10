"""Live selector guards include both loss and return of visible evidence."""
class LiveEvents:
 def __init__(self,p):self.p=p;self.origin=None;self.last=-1e9;self.previous=None;self.coverage=None;self.fired=set();self.evidence_count=0
 def update(self,o):
  t=o['elapsed'];s=o['ego']['route_s'];tracks={a['track'] for a in o['objects']}
  if self.origin is None:self.origin=s;self.previous=tracks;self.coverage=o['conflict_coverage'];return None
  changed=tracks!=self.previous or o['conflict_coverage']!=self.coverage;self.previous=tracks;self.coverage=o['conflict_coverage'];name=None
  if t-self.last<1:return None
  if changed and self.evidence_count<2:self.evidence_count+=1;name='evidence_update_%d'%self.evidence_count
  elif 'approach_review' not in self.fired and s>=self.origin+6:name='approach_review'
  elif 'commit_review' not in self.fired and s>=self.p['wait_s']-2:name='commit_review'
  elif 'stabilization' not in self.fired and s>=self.p['maneuver_end_s']:name='stabilization'
  if name:self.fired.add(name);self.last=t
  return name
