"""Short causal feedback diagnostics with independent full-horizon successor labels."""
import copy
import numpy as np
import torch
from .common import *
from .adapter import replay,PredictedFeedback,route
from .evaluate import load_models,metrics
from course_dynamics_repair.model import constant_velocity
from course_comparison.data import features


def causal(model,h,adapter,packet,interval_ticks):
 """No future traces, controls or simulator handles enter this function."""
 a=copy.deepcopy(adapter);geometry=PredictedFeedback(packet,a.route);q=packet['delivery_time_s'];elapsed=0;state=h.clone();feedback=copy.deepcopy(packet);actions=[]
 for n in interval_ticks:
  x=state[0,model.hidden:].detach().cpu().numpy();block=[]
  for k in range(n):
   t=q+elapsed*.02
   if elapsed==0:feedback=copy.deepcopy(packet)
   else:
    # Each neural interval starts with its prediction. Between neural updates,
    # propagate public kinematics without looking at measured future states.
    xx=x.copy();xx[1]+=x[2]*10/7*(k*.02);xx[6]-=k*.02/28
    objects=xx[11:].reshape(11,8);start=x[11:].reshape(11,8)
    objects[:,0]+=(start[:,6]*start[:,2]-x[0])*35/150*(k*.02)*start[:,7]
    objects[:,1]+=(start[:,6]*start[:,3]-(1-start[:,6])*x[2])*10/7*(k*.02)*start[:,7]
    objects[:,5]+=(1-start[:,6])*(k*.02)/4*start[:,7]
    feedback=geometry.packet(xx,t,a.applied)
   request,control,_=a.step(t,feedback)
   block.append([control[v] for v in ['throttle','brake','steer']]+[request['ax']/10,request['target_d']/7,1.]);elapsed+=1
  action=torch.as_tensor(np.array(block+[[0.]*6]*(5-n),np.float32).reshape(1,-1),device=h.device)
  _,state=model.imagine(state,action);actions.extend(block)
 return state,np.array(actions),dict(unknown_size_tracks=sorted(geometry.unknown_geometry),geometry_is_approximate=True)


def main():
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 meta=read(BASE/'development_data.json');arrays=np.load(str(BASE/'development_data.npz'));lookup={r['tag']:r for r in meta['records']};models=load_models();results=[];approx=[]
 for r in meta['records']:
  if r['query']=='cue':continue
  parent=lookup[r['anchor']];tag=parent['tag'];path=BASE/'runs'/tag;rows=trace(path)
  qi=parent['query_index'];end=r['anchor_index'];times=arrays[tag+'_time']
  # Keep the original 10 Hz history plus THIS query endpoint. Other evaluated
  # horizons must not insert additional recurrent updates into this experiment.
  keep=[i for i,t in enumerate(times[:end+1]) if i in [qi,end] or abs(t*10-round(t*10))<1e-5]
  assert keep.index(qi)==qi
  xs=arrays[tag+'_obs'][keep];blocks=[]
  for left,right in zip(keep,keep[1:]):
   ticks=arrays[tag+'_action'][left:right].reshape(-1,6);ticks=ticks[ticks[:,5]>.5]
   assert 0<len(ticks)<=5
   blocks.append(np.r_[ticks,np.zeros((5-len(ticks),6),np.float32)].ravel())
  acts=np.asarray(blocks,dtype=np.float32)
  n=[int(round((times[k]-times[j])/.02)) for j,k in zip(keep[qi:],keep[qi+1:])]
  assert abs(times[end]-r['query_time'])<1e-6
  snap=replay(path,stop_before=round(parent['query_time']/.02));packet=rows[round(parent['query_time']/.02)]['observation']
  # Gate C geometry reconstruction check with measured compact states. This is
  # diagnostic-only and NEVER supplies feedback to causal().
  aa=copy.deepcopy(snap);geo=PredictedFeedback(packet,aa.route);req_error=ctrl_error=0.
  for row in rows[round(parent['query_time']/.02):round(r['query_time']/.02)]:
   x,_=features(row['observation'],.65);o=geo.packet(x,row['pre_time_s'],aa.applied);req,cmd,_=aa.step(row['pre_time_s'],o)
   inf=row['control_info']['ego'];qu=inf['queue'];target=inf.get('raw_request') or (qu[-1]['request'] if qu else inf['request'])
   req_error=max(req_error,abs(req['ax']-target['ax']),abs(req['target_d']-target['target_d']))
   ctrl_error=max(ctrl_error,*[abs(cmd[k]-row['applied']['ego'][k]) for k in ['throttle','brake','steer']])
  approx.append(dict(tag=r['tag'],measured_compact_reconstruction_request_error=req_error,measured_compact_reconstruction_control_error=ctrl_error,unknown_geometry=sorted(geo.unknown_geometry)))
  with torch.no_grad():
   for name,model in models.items():
    if name.startswith('direct'):continue
    x=torch.tensor(xs[None],device='cuda');a=torch.tensor(acts[None],device='cuda');encoded=model.encode(x,a)
    initial=encoded[:,qi];recorded=initial.clone()
    for j in range(qi,len(keep)-1):_,recorded=model.imagine(recorded,a[:,j])
    imagined,controls,flags=causal(model,initial,snap,packet,n)
    actual_actions=arrays[tag+'_action'][qi:end].reshape(-1,6);actual_actions=actual_actions[actual_actions[:,5]>.5]
    desc=torch.tensor([r['descriptor']],device='cuda')
    for protocol,state in [('no_propagation',initial),('recorded_controls',recorded),('policy_driven_approximate',imagined),('measured_successor',encoded[:,-1])]:
     prediction=float(model.margin(state,desc).item());target=arrays[tag+'_obs'][end];mask=arrays[tag+'_mask'][end]
     obs=state[0,model.hidden:].cpu().numpy();mse=float(np.sum((obs-target)**2*mask)/max(1,mask.sum()))
     results.append(dict(r,model=name,protocol=protocol,prediction=prediction,horizon_s=float(times[end]-times[qi]),observation_mse=mse,control_mae=float(np.mean(abs(controls[:,:3]-actual_actions[:,:3]))) if protocol=='policy_driven_approximate' else None,**flags))
 summary=[]
 for model in sorted({r['model'] for r in results}):
  for protocol in sorted({r['protocol'] for r in results}):
   for h in [.5,1.,2.]:
    rs=[r for r in results if r['model']==model and r['protocol']==protocol and abs(r['horizon_s']-h)<1e-5]
    summary.append(dict(model=model,protocol=protocol,horizon_s=h,**metrics(rs),mean_observation_mse=float(np.mean([r['observation_mse'] for r in rs]))))
 write(BASE/'IMAGINATION.json',dict(results=results,summary=summary,compact_feedback_reconstruction=approx,scope='Causal controls with explicit geometry/20ms-interpolation approximation; no future truth in policy-driven function. Frozen readout evaluated on independent switched-continuation labels with original 28s horizon. Not native vehicle-physics prediction or robust hidden-mode coverage.'))
 print('Imagination results',len(results))
if __name__=='__main__':main()
