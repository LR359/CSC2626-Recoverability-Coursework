"""Independent continuations from exact physical prefixes; no state teleportation."""
import copy,math
from pathlib import Path
from .common import BASE,read,write
from .audit import rows,compare_initial
from .events import Events

def event_frames(record):
 d=read(Path(record['run'])/'request.json')['definition'];events=Events(d['public']);tr=list(rows(record['run']));packets={t['frame']:t['observation'] for t in tr};out=[];bad=False
 for t in tr:
  if t['time_s']<0:continue
  ev=t['evidence']
  if ev['contact']:bad=True
  frame=t['delivered_capture_frame']
  if frame is None:continue
  name=events.update(packets[frame])
  if name and not bad:
   # Controller queries run at a declared 5 Hz boundary following the observed guard.
   f=int(math.ceil(t['frame']/4))*4
   if f<len(tr)-81:out.append(dict(frame=f,guard_frame=t['frame'],event=name))
  if len(out)>=2:break
 return out

def reference_boundary(record,frame,destination):
 tr=list(rows(record['run']));by={t['frame']:t for t in tr};now=by[frame];prior=by[frame-1];history=[t['observation'] for t in tr if t['observation']['availability_frame']<=frame];history=[o for o in history if o['capture_frame']<=frame]
 write(destination/'initial.json',dict(history=history,queue=[dict(remaining_ticks=q['due']-now['carla_frame'],control=q['control']) for q in prior['pending_commands']],applied=prior['applied'],policy_state=prior['policy_memory'],frame=frame,state=now['ego'],provenance='Extracted reference boundary, not an independent execution.'))
 return [t['requested'] for t in tr if t['frame']<frame]

def acquire(worker,family,split=None):
 from .runner import run
 m=read(BASE/'acquisition_manifest.json');sites={s['id']:s for s in read(BASE/'site_candidates.json')};parents={p['id']:p for p in m['parents']}
 for pid in m['successors']:
  p=parents[pid]
  if p['family']!=family or (split and p['split']!=split):continue
  matrix=read(BASE/'matrices'/(pid+'.json'));path=BASE/'successors'/(pid+'.json');result=read(path) if path.exists() else dict(parent=p,events=[],complete=False)
  if result['complete']:continue
  for world in p['worlds']:
   record=next(r for r in matrix['records'] if r['policy']==1 and r['world']==world);events=event_frames(record)
   for number,event in enumerate(events):
    key=world+'_'+str(number)
    if any(x['key']==key and x.get('complete') for x in result['events']):continue
    ref=BASE/'successor_reference_boundaries'/pid/key;ref.mkdir(parents=True,exist_ok=True);prefix=reference_boundary(record,event['frame'],ref);entry=dict(key=key,world=world,event=event,reference_run=record['attempt'],records=[])
    for pi in read(BASE/'successor_protocol_addendum.json')['continuations'][family]:
     r=run(p,sites[p['site_id']],pi,world,kind='successor',worker=worker,replay=prefix,query_frame=event['frame'],prefix_policy_index=1);entry['records'].append(r);entry['replay_audit']=compare_initial([str(ref)]+[r['run'] for r in entry['records']]);write(BASE/'successor_partial'/(pid+'_'+key+'.json'),entry)
    entry['complete']=True;result['events'].append(entry);write(path,result)
  result['complete']=True;result['never_triggered']={w:2-sum(x['world']==w for x in result['events']) for w in p['worlds']};write(path,result);print('SUCCESSORS',pid,'events',len(result['events']),'matching',all(e['replay_audit']['match'] for e in result['events']),flush=True)
if __name__=='__main__':
 import sys
 acquire(int(sys.argv[1]),sys.argv[2],sys.argv[3] if len(sys.argv)>3 else None)
