"""Batched policy-driven imagination with gradients through the learned model.

Inputs are query-time public packets, pre-query controller snapshots and declared
interval lengths. No future recorded observations or actions are accepted. The
physical controller is evaluated outside autograd; derivatives through its action
selection are intentionally omitted. Encoder/dynamics/recovery losses can still
backpropagate through every neural imagined transition. This matches the existing
causal adapter's semantics while batching neural work on CUDA.
"""
import copy
import numpy as np
import torch
from course_transfer.adapter import PredictedFeedback


def causal_batch(model, initial, snapshots, query_packets, interval_ticks):
    batch=len(snapshots)
    assert initial.ndim==2 and initial.shape[0]==batch
    assert len(query_packets)==len(interval_ticks)==batch
    assert all(all(isinstance(n,int) and 1<=n<=5 for n in counts) for counts in interval_ticks)
    adapters=[copy.deepcopy(a) for a in snapshots]
    packets=[copy.deepcopy(p) for p in query_packets]
    geometry=[PredictedFeedback(p,a.route) for p,a in zip(packets,adapters)]
    elapsed=[0]*batch;controls=[[] for _ in range(batch)];state=initial.clone()
    for step in range(max(map(len,interval_ticks),default=0)):
        # One device-to-host transfer per interval for the complete batch. The
        # model transition itself stays batched on the original tensor device.
        x=state[:,model.hidden:].detach().cpu().numpy()
        blocks=[];active=[]
        for i in range(batch):
            enabled=step<len(interval_ticks[i]);active.append(enabled)
            block=[]
            if enabled:
                n=interval_ticks[i][step]
                for k in range(n):
                    t=packets[i]['delivery_time_s']+elapsed[i]*.02
                    if elapsed[i]==0:feedback=copy.deepcopy(packets[i])
                    else:
                        xx=x[i].copy();xx[1]+=x[i,2]*10/7*(k*.02);xx[6]-=k*.02/28
                        objects=xx[11:].reshape(11,8);start=x[i,11:].reshape(11,8)
                        objects[:,0]+=(start[:,6]*start[:,2]-x[i,0])*35/150*(k*.02)*start[:,7]
                        objects[:,1]+=(start[:,6]*start[:,3]-(1-start[:,6])*x[i,2])*10/7*(k*.02)*start[:,7]
                        objects[:,5]+=(1-start[:,6])*(k*.02)/4*start[:,7]
                        feedback=geometry[i].packet(xx,t,adapters[i].applied)
                    request,command,_=adapters[i].step(t,feedback)
                    block.append([command[key] for key in ['throttle','brake','steer']]+[request['ax']/10,request['target_d']/7,1.])
                    elapsed[i]+=1
                controls[i].extend(block)
            blocks.append(block+[[0.]*6]*(5-len(block)))
        actions=torch.as_tensor(np.asarray(blocks,np.float32).reshape(batch,30),device=initial.device)
        _,proposed=model.imagine(state,actions)
        state=torch.where(torch.tensor(active,device=state.device)[:,None],proposed,state)
    flags=[dict(unknown_size_tracks=sorted(g.unknown_geometry),geometry_is_approximate=True,
                control_gradient='stop_gradient_through_physical_controller',future_recorded_inputs=False) for g in geometry]
    return state,[np.asarray(c,np.float32).reshape(-1,6) for c in controls],flags
