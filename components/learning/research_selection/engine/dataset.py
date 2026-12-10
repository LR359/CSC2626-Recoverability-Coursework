"""Portable masked learning queries derived from fresh simulator evidence."""
import json,gzip,pickle,hashlib,copy
from pathlib import Path
import numpy as np
from .common import BASE,read,write,sha
from .audit import rows
from .features import encode,context_from_run
from .forecast import predict
from .evidence import aggregate,library_status
SCALES=np.array([.3,.5,8.,15.,1.])

def targets(record,query_time=0.,phase_seconds=4.):
 phases=[[],[]];terminal=False;progress=[];future=[];uncertain=False
 for t in rows(record['run']):
  if t['time_s']<query_time or not t['evidence']:continue
  ev=t['evidence'];uncertain|=ev['swept_uncertain'];m=ev['margins'];a=np.array([m[k] for k in ['clearance','road','operating','authority']]+[-3. if ev['contact'] else 3.])/SCALES
  phases[int(t['time_s']>=query_time+phase_seconds)].append(a)
  if t['time_s']>=query_time+4 and any(n>=81 for n in ev['terminal_counts'].values()):terminal=True
  progress.append(t['ego']['route_s'])
 a=np.stack([np.min(x,axis=0) if x else np.zeros(5) for x in phases]);return dict(phases=np.clip(np.concatenate([a,np.min(a,axis=0)[None]],0),-3,3).astype(np.float32),terminal=float(record['terminal_pass']),progress=(max(progress)-progress[0])/100 if progress else 0.,phase_complete=all(bool(x) for x in phases),uncertain=uncertain)

def prepare_group(group,forecasts=True,query_time=0.,suffix=False):
 from .evidence_v2 import rescore
 p=group['parent'];records=[rescore(r,query_time if suffix else 0.) for r in group['records']]
 context=context_from_run(records[0]['run']);x=encode(context);ys=[];mask=[];statuses=[];progress=[];terminal=[]
 for pi in range(6):
  rs=[r for r in records if r['policy']==pi];status=aggregate(p['worlds'],rs);statuses.append(status);complete=group.get('valid',False) and len(rs)==len(p['worlds']) and all(r['valid'] and r['complete'] for r in rs)
  ts=[targets(r,query_time) for r in rs if r['valid']];ys.append(np.min([t['phases'] for t in ts],axis=0) if ts else np.zeros((3,5)));terminal.append(min([t['terminal'] for t in ts] or [0.]));progress.append(min([t['progress'] for t in ts] or [0.]));mask.append(complete and status!='UNRESOLVED' and all(t['phase_complete'] for t in ts))
 item=dict(schema='final-continuation-v3',id=p['id'],root_id=p['root_id'],parent=p,features=x,phases=np.array(ys,np.float32),terminal=np.array(terminal,np.float32),progress=np.array(progress,np.float32),mask=np.array(mask,bool),statuses=statuses,library=library_status(statuses),world_model_supported=p['regime']=='K',context=context,source_runs=[r['attempt'] for r in records])
 if forecasts:
  from .forecast import VERSION
  fs=[];controls=[]
  for i in range(6):
   f,tr=predict(context,i);fs.append(encode(f));controls.append([[t['control'][k] for k in ['throttle','brake','steer']] for t in tr])
  item['forecasts']=fs;item['forecast_controls']=np.array(controls,np.float32);item['forecast_version']=VERSION
 return item

def build(split=None):
 m=read(BASE/'acquisition_manifest.json');out=BASE/'learning_data';out.mkdir(exist_ok=True)
 for p in m['parents']+m['transfer']:
  if split and p['split']!=split:continue
  path=out/(p['id']+'.pkl')
  if path.exists():continue
  gpath=BASE/'matrices'/(p['id']+'.json')
  if not gpath.exists():continue
  group=read(gpath)
  if not group.get('complete'):continue
  item=prepare_group(group);tmp=path.with_suffix('.tmp')
  with tmp.open('wb') as f:pickle.dump(item,f,protocol=4)
  tmp.replace(path);print('ENCODED',p['id'],flush=True)
 write(out/'manifest.json',dict(files={p.name:sha(p) for p in sorted(out.glob('*.pkl'))},feature_provenance='features.py receives only delivered histories, public map/law support, and causal candidate descriptors; target fields remain separate.',forecast_scope='Four-second causal nominal-controller forecast. Fixed model preserves observation masks. Learned action-conditioned rollout uses public-input nominal controls, never recorded future commands at deployment.'))

def load_items(splits=('TRAIN',),include_transfer=False):
 if 'TEST' in splits:assert (BASE/'test_unlock.json').exists(),'Fresh test outcomes are sealed until fitting and calibration finish'
 items=[]
 for path in sorted((BASE/'learning_data').glob('*.pkl')):
  # Metadata read from the frozen manifest before opening labels.
  pass
 m=read(BASE/'acquisition_manifest.json');parents=m['parents']+(m['transfer'] if include_transfer else [])
 for p in parents:
  if p['split'] not in splits:continue
  with (BASE/'learning_data'/(p['id']+'.pkl')).open('rb') as f:items.append(pickle.load(f))
 return items
if __name__=='__main__':
 import sys
 build(sys.argv[1] if len(sys.argv)>1 else None)

def dynamics_examples(group):
 """Recorded-action training targets, aligned by visible track; never deployable inputs."""
 out=[]
 for r in group['records']:
  if not r['valid']:continue
  c=context_from_run(r['run']);x=encode(c);ref=(c['history'][-1]['ego']['position'],c['history'][-1]['ego']['yaw']);query=c['history'][-1]['capture_frame'];tr=list(rows(r['run']));by={t['frame']:t for t in tr};start=read(Path(r['run'])/'initial.json')['frame'];seq=[];actions=[];om=[];initialids=x['track_ids'][-1]
  for k in range(1,21):
   f=start+4*k
   if f not in by:break
   packets=[t['observation'] for t in tr if t['observation']['availability_frame']<=f];cc=dict(c,history=packets);z=encode(cc,reference=ref);aligned=np.zeros((24,12),np.float32);valid=np.zeros(24,bool)
   for j,track in enumerate(initialids):
    inds=np.flatnonzero(z['track_ids'][-1]==track) if track>=0 else []
    if len(inds):aligned[j]=z['objects'][-1,inds[0]];valid[j]=bool(aligned[j,9])
   seq.append((z['ego'][-1],aligned));om.append(valid);controls=[by[ff]['actual_previous_control'] for ff in range(f-3,f+1)];actions.append([np.mean([u[a] for u in controls]) for a in ['throttle','brake','steer']])
  if len(seq)==20:out.append(dict(features=x,ego=np.stack([v[0] for v in seq]),objects=np.stack([v[1] for v in seq]),mask=np.stack(om),controls=np.array(actions,np.float32),run=r['attempt'],parent=group['parent']['id']))
 return out
