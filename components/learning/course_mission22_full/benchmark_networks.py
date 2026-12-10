"""Bounded engineering benchmark. Synthetic targets; discard every weight.

This measures history encoding, candidate heads and one physical transition, not
full multi-horizon training or time to scientific quality. Never unlocks power.
"""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch

from .common import REPORT, dump, sha
from .networks import ModelConfig,RecoveryNetwork


def config_for(arm,target=8_000_000):
    possibilities=[]
    for width in range(64,1025,64):
        c=ModelConfig(arm=arm,width=width,ego_dim=32,policy_obs_dim=111,policy_dim=218)
        with torch.device('meta'):m=RecoveryNetwork(c)
        n=sum(p.numel() for p in m.parameters())
        possibilities.append((abs(n-target),c,n))
    return min(possibilities,key=lambda v:v[0])[1:]


def batch(c,b,t,device):
    return {'ego':torch.randn(b,t,c.ego_dim,device=device),
        'actors':torch.randn(b,t,16,c.actor_dim,device=device),
        'actor_visible':torch.rand(b,t,16,device=device)>.2,
        'policy_obs':torch.randn(b,t,c.policy_obs_dim,device=device),
        'policy_obs_valid':torch.rand(b,t,c.policy_obs_dim,device=device)>.1,
        'time_valid':torch.ones(b,t,device=device,dtype=torch.bool),
        'relative_time_s':(torch.arange(t,device=device).float()-t+1)[None,:].expand(b,-1)*.05,
        'past_actions':torch.rand(b,t,c.action_dim,device=device)}


def loss_for(model,data,policies):
    out=model(data,policies);r=out['recovery']
    loss=r['margin_mean'].square().mean()+r['components'].square().mean()+r['progress'].square().mean()
    loss=loss+.1*torch.nn.functional.softplus(r['event_logits']).mean()
    if model.stochastic:
        a=out['aux'];qm,qs,pm,ps=(a[k] for k in ['posterior_mean','posterior_std','prior_mean','prior_std'])
        loss=loss+.01*(torch.log(ps/qs)+(qs.square()+(qm-pm).square())/(2*ps.square())-.5).mean()
    if model.decoder is not None:
        state=model.prior_step(out['state'],data['past_actions'][:,-1])
        decoded=model.decode(state,data['actors'][:,-1])
        modes=decoded['modes'] if model.config.arm=='M' else [decoded]
        for d in modes:
            loss=loss+(d['ego_mean'].square().mean()+d['actor_mean'].square().mean()+
                .1*d['ego_log_std'].square().mean()+.1*d['actor_log_std'].square().mean()+
                .1*torch.nn.functional.softplus(d['visible_logits']).mean())/len(modes)
    return loss


def gpu_status():
    return subprocess.check_output(['nvidia-smi','--query-gpu=name,power.limit,power.draw,memory.used,utilization.gpu',
                                    '--format=csv,noheader'],text=True).strip()


def run(c,b,t,precision,graph,steps):
    torch.manual_seed(22);model=RecoveryNetwork(c).cuda();data=batch(c,b,t,'cuda')
    policies=torch.randn(b,12,c.policy_dim,device='cuda')
    enabled=precision=='bf16';optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,fused=True,capturable=True)
    def step():
        optimizer.zero_grad(set_to_none=False)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=enabled):loss=loss_for(model,data,policies)
        loss.backward();optimizer.step()
        return loss
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    # Warm-up on a side stream, required before capturing the full training step.
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):loss=step()
    torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
    if graph:
        capture=torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):loss=step()
        operation=capture.replay
    else:operation=step
    torch.cuda.synchronize();setup=time.perf_counter()-start
    times=[];power=[]
    for i in range(steps):
        before=time.perf_counter();operation();torch.cuda.synchronize();times.append(time.perf_counter()-before)
        if i in [0,steps-1]:power.append(gpu_status())
    result={'batch':b,'history_ticks':t,'precision':precision,'cuda_graph':graph,
        'setup_seconds':setup,'median_step_s':statistics.median(times),
        'steps_per_s':1/statistics.median(times),'history_ticks_per_s':b*t/statistics.median(times),
        'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
        'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,
        'finite_last_loss':bool(torch.isfinite(loss).item()),'gpu_samples':power}
    del model,optimizer,data,policies,loss
    if graph:del capture
    gc.collect();torch.cuda.empty_cache()
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['G','T','F','S'])
    p.add_argument('--batches',nargs='+',type=int,default=[32,128]);p.add_argument('--ticks',type=int,default=80)
    p.add_argument('--steps',type=int,default=8);p.add_argument('--tag',default='v2')
    p.add_argument('--cell',default=None);args=p.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
    if args.cell:
        cell=json.loads(args.cell);c=ModelConfig(**cell.pop('config'))
        print(json.dumps(run(c,**cell)),flush=True)
        return
    sizes={}
    for arm in 'GTFSM PNLC'.replace(' ',''):
        sizes[arm]={}
        for target in [2_000_000,8_000_000,24_000_000]:
            c,n=config_for(arm,target)
            sizes[arm][str(target)]={'config':asdict(c),'parameters':n,'relative_target_error':(n-target)/target}
    dump(REPORT/('ARCHITECTURE_SIZES_'+args.tag+'.json'),sizes)
    report={'status':'ENGINEERING_BENCHMARK_RUNNING','torch':torch.__version__,
        'cuda':torch.version.cuda,'gpu_before':gpu_status(),'synthetic_targets':True,
        'weights_saved':False,'physical_steps_per_update':1,'candidate_policies_per_query':12,
        'not_scientific_training':True,'not_full_multi_horizon_runtime':True,
        'network_source_sha256':sha(Path(__file__).with_name('networks.py')),'cells':[]}
    path=REPORT/('ARCHITECTURE_BENCHMARK_'+'_'.join(args.arms)+'_'+args.tag+'.json')
    if path.exists():raise RuntimeError('Choose a new --tag; prior benchmark evidence is preserved')
    dump(path,report)
    for arm in args.arms:
        c,n=config_for(arm)
        for b in args.batches:
            for precision,graph in [('fp32',False),('bf16',False),('bf16',True)]:
                try:
                    cell={'config':asdict(c),'b':b,'t':args.ticks,'precision':precision,'graph':graph,'steps':args.steps}
                    child=subprocess.run([sys.executable,'-m','course_mission22_full.benchmark_networks','--cell',json.dumps(cell)],
                                         capture_output=True,text=True,timeout=300)
                    if child.returncode:
                        raise RuntimeError(child.stderr[-4000:])
                    result=json.loads(child.stdout.strip().splitlines()[-1])
                    result.update(arm=arm,parameters=n,status='PASS' if result['finite_last_loss'] else 'NONFINITE')
                except (RuntimeError,torch.cuda.OutOfMemoryError,subprocess.TimeoutExpired) as e:
                    result={'arm':arm,'batch':b,'precision':precision,'cuda_graph':graph,'status':'ERROR','error':str(e)[:2000]}
                    gc.collect();torch.cuda.empty_cache()
                report['cells'].append(result);dump(path,report);print(json.dumps(result),flush=True)
    report['status']='ENGINEERING_BENCHMARK_COMPLETE';report['gpu_after']=gpu_status();dump(path,report)


if __name__=='__main__':main()
