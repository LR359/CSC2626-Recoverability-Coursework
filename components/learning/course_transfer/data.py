"""Pack actual public histories; qualify same-history comparisons before pooling."""
import numpy as np
from course_comparison.data import features,descriptor
from .common import *
from .protocol import jobs

def pack(path):
 j=read(path/'job.json')['job'];ref=read(path/'reference.json');rows=trace(path)
 q=ref['query_time_s'];qi=round(q/.02) if q is not None else 0;oq=round((ref['original_query_s'] or 0)/.02)
 indices=sorted(set(list(range(0,len(rows),5))+[qi,oq]+[oq+k for k in [25,50,100] if oq+k<len(rows)]))
 x,m=zip(*(features(rows[i]['observation'],j['command_delay']) for i in indices))
 a=[]
 for i,k in zip(indices,indices[1:]):
  ticks=[]
  for r in rows[i:k]:
   info=r['control_info']['ego'];queue=info.get('queue',[]);req=info.get('raw_request') or (queue[-1]['request'] if queue else info['request'])
   ticks.append([r['applied']['ego'][c] for c in ['throttle','brake','steer']]+[req['ax']/10,req['target_d']/7,1.])
  assert 0<len(ticks)<=5
  a.append(np.array(ticks+[[0.]*6]*(5-len(ticks)),dtype=np.float32).ravel())
 contacts=read(path/'contacts.json');first=min([r['frame'] for r in contacts] or [10**20])
 p=j.get('continuation_policy',j['policy'])
 record=dict(tag=j['tag'],group=j['course_group']['id'],context=j['course_group']['context'],split=j['course_group']['split'],query=j['course_query'],policy=p['id'],family=p['family'],novel='_' in p['id'],query_index=indices.index(qi),original_query_index=indices.index(oq),query_time=q,descriptor=descriptor(p,bool(j.get('continuation_policy'))).tolist(),raw_margin=ref['margin'],margin=float(np.clip(ref['margin'],-2,2)),components=ref['components'],status=ref['status'],resolved=ref['resolved'] and rows[qi]['pre_frame']<first,ego_contact=ref['ego_contact'],quality_failures=ref['quality_failures'],progress_m=ref['progress_m'],trace_sha256=sha(path/'trace.jsonl.gz'))
 arrays=dict(obs=np.asarray(x),mask=np.asarray(m),action=np.asarray(a),time=np.array([rows[i]['pre_time_s'] for i in indices]),valid=np.array([rows[k]['pre_frame']<first for k in indices[1:]]))
 return record,arrays,rows

def match(rows,other,end):
 tol=read(CONFIG)['profile_match_tolerance'];n=min(round(end/.02),len(rows)-1,len(other)-1)
 xs=np.array([features(r['observation'],.65)[0] for r in rows[:n+1:5]])
 ys=np.array([features(r['observation'],.65)[0] for r in other[:n+1:5]])
 cols=[11+8*i+j for i in range(11) for j in [6,7]]
 pos=speed=0.
 # Exact query proprioception/actors in pre-tick state, not the next physical step.
 left=rows[n-1]['actors'] if n else {};right=other[n-1]['actors'] if n else {}
 for name,e in left.items():
  pos=max(pos,float(np.linalg.norm(np.array(e['position'])-right[name]['position'])))
  speed=max(speed,abs(e['speed_mps']-right[name]['speed_mps']))
 memory=queue=0.
 for a,b in zip(rows[:n],other[:n]):
  aa=a['control_info']['ego'];bb=b['control_info']['ego']
  for k in ['integral','filtered_ax']:memory=max(memory,abs(aa.get(k,0)-bb.get(k,0)))
  qa=aa['queue'];qb=bb['queue']
  if len(qa)!=len(qb):queue=1e9;continue
  for u,v in zip(qa,qb):
   queue=max(queue,abs(u['apply_s']-v['apply_s']),*[abs(u['request'][k]-v['request'][k]) for k in ['ax','target_d']])
 err=float(np.max(np.abs(xs-ys)));vis=bool(np.array_equal(xs[:,cols],ys[:,cols]))
 return dict(matched=bool(pos<=tol['max_position_m'] and speed<=tol['max_speed_mps'] and err<=tol['max_normalized_observation_difference'] and vis and memory<=.05 and queue<=.05),position_max_m=pos,speed_max_mps=speed,observation_max=err,visibility_equal=vis,tracker_memory_max=memory,queue_request_max=queue)

def build(stage):
 records=[];arrays={};rows={}
 for j in jobs(stage):
  r,a,t=pack(BASE/'runs'/j['tag']);records.append(r);arrays.update({r['tag']+'_'+k:v for k,v in a.items()});rows[r['tag']]=t
 lookup={r['tag']:r for r in records}
 for r in records:
  anchor=r['context']+'_cue_BR' if r['query']=='cue' else r['context']+'_cue_'+r['policy']
  other=lookup[anchor];end=r['query_time'] or 0
  a=match(rows[r['tag']],rows[anchor],end)
  if r['query']=='cue' and abs((r['query_time'] or 0)-(other['query_time'] or 0))>.04:a['matched']=False
  r['alignment']=a;r['scored']=bool(r['resolved'] and a['matched']);r['anchor']=anchor
  if r['query']=='cue':r['anchor_index']=other['query_index']
  else:r['anchor_index']=int(np.argmin(abs(arrays[anchor+'_time']-end)))
 # Parameter-intervention pairs require their own common-history check too.
 pairs=[]
 for r in records:
  if r['query']!='cue' or not r['novel']:continue
  base=lookup[r['context']+'_cue_'+r['family']];a=match(rows[r['tag']],rows[base['tag']],r['query_time'] or 0)
  pairs.append(dict(base=base['tag'],changed=r['tag'],matched=a['matched'],alignment=a,scored=bool(r['scored'] and base['scored'] and a['matched'])))
 np.savez_compressed(str(BASE/(stage+'_data.npz')),**arrays)
 write(BASE/(stage+'_data.json'),dict(records=records,pairs=pairs,protocol_sha256=sha(CONFIG),scope='Actual public histories, approximate matching; full 28s physical margins; all exceptions retained'))
 print(stage,len(records),'scored',sum(r['scored'] for r in records))
if __name__=='__main__':
 import sys
 build(sys.argv[1] if len(sys.argv)>1 else 'development')
