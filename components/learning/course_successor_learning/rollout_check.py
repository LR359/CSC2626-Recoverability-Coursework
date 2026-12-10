"""Real-history implementation check, not a new scientific fit or promotion."""
import time
import numpy as np
import torch
from .common import ROOT, BASE, read, write, trace, sha
from .audit import history_view
from .rollout import causal_batch
from course_transfer.adapter import replay
from course_transfer.imagination import causal
from course_dynamics_repair.model import WorldModel


def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device='cuda';source=ROOT/'reports/course_parameter_learning_v1'
    checkpoint=source/'models/full_seed17/model.pt';before=sha(checkpoint)
    model=WorldModel(99,8,64).to(device)
    model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=False)['state_dict'])
    # cuDNN GRU backward requires train mode. This model has no dropout or
    # batch-normalization, so this enables derivatives without updating weights.
    model.train()
    hs=[];snapshots=[];packets=[];counts=[];cases=[]
    for tag,horizon in [('pt00_occupied_cue_R',.5),('pt00_open_cue_BR',1.),('pt01_open_cue_R',2.)]:
        path=source/'runs'/tag;ref=read(path/'reference.json');rows=trace(path);q=ref['query_time_s']
        view,qi=history_view(rows,q,q+horizon)
        x=torch.tensor(view['obs'][:qi+1][None],device=device);a=torch.tensor(view['action'][:qi][None],device=device)
        hs.append(model.encode(x,a)[:,-1]);snapshots.append(replay(path,stop_before=round(q/.02)))
        packets.append(rows[round(q/.02)]['observation']);counts.append([int(n) for n in view['interval_ticks'][qi:]])
        cases.append(dict(tag=tag,horizon_s=horizon))
    initial=torch.cat(hs,dim=0)
    torch.cuda.synchronize();started=time.perf_counter()
    batched,actions,flags=causal_batch(model,initial,snapshots,packets,counts)
    torch.cuda.synchronize();batch_seconds=time.perf_counter()-started
    receipt=[];started=time.perf_counter()
    for i in range(3):
        with torch.no_grad():single,actual,single_flags=causal(model,initial[i:i+1],snapshots[i],packets[i],counts[i])
        err=float((single-batched[i:i+1]).abs().max())
        act=float(np.max(np.abs(actual-actions[i])))
        receipt.append(dict(cases[i],state_max_error=err,action_max_error=act,geometry_flags_equal=flags[i]['unknown_size_tracks']==single_flags['unknown_size_tracks']))
    torch.cuda.synchronize();single_seconds=time.perf_counter()-started
    # This checks differentiability without updating, saving or selecting weights.
    desc=torch.zeros(3,8,device=device);score=model.margin(batched,desc).square().mean()
    gradients=torch.autograd.grad(score,[model.encoder[0].weight,model.dynamics[0].weight,model.decoder.weight])
    norms=[float(g.norm()) for g in gradients]
    assert all(np.isfinite(n) and n>0 for n in norms)
    assert sha(checkpoint)==before
    passed=all(r['state_max_error']<=1e-5 and r['action_max_error']<=1e-5 and r['geometry_flags_equal'] for r in receipt)
    write(BASE/'BATCHED_CAUSAL_CHECK.json',dict(pass_=passed,absolute_tolerance=1e-5,cases=receipt,
        batch_seconds=batch_seconds,sequential_seconds=single_seconds,gradient_norms=dict(zip(['encoder','dynamics','decoder'],norms)),
        checkpoint_sha256=before,weights_unchanged=True,device=torch.cuda.get_device_name(),
        scope='Implementation/gradient equivalence on three historical TRAIN histories only. No fitting or outcome-based selection. Physical controller derivatives are omitted; model gradients propagate.'))
    print('Batched causal integration:',passed,'errors',receipt,'gradient norms',norms)


if __name__=='__main__':main()
