"""Fixed-endpoint matched fitting; validation never selects a checkpoint."""
import argparse
import time
import numpy as np
import torch
from torch.nn import functional as F
from .common import *
from .model import Predictor, ARMS, OBS, gaussian_nll, kl_divergence

class Data:
    def __init__(self,stage):
        self.meta=read(BASE/f'{stage}_data.json');self.records=self.meta['profiles']
        self.arrays=np.load(BASE/f'{stage}_data.npz')
    def batch(self,records,device='cuda',cue_only=False):
        lengths=[r['cue_index']+1 if cue_only else r['query_index']+1 for r in records]
        n=len(records);length=max(lengths)
        x=np.zeros((n,length,OBS),np.float32);m=np.zeros_like(x)
        a=np.zeros((n,max(1,length-1),30),np.float32)
        for i,(r,l) in enumerate(zip(records,lengths)):
            tag=r['id'];x[i,:l]=self.arrays[tag+'_obs'][:l];m[i,:l]=self.arrays[tag+'_mask'][:l]
            if l<length:x[i,l:]=x[i,l-1]
            a[i,:l-1]=self.arrays[tag+'_action'][:l-1]
        c=np.array([r['public_context'] for r in records],np.float32)
        tensors=[torch.as_tensor(v,device=device) for v in (x,m,a,c)]
        return (*tensors,torch.tensor([r['cue_index'] for r in records],device=device),
                torch.tensor([r['query_index'] for r in records],device=device),
                torch.tensor([round((r['query_s']-r['cue_s'])/.1) for r in records],device=device))

def prediction_loss(out,target,mask,progress):
    # Mixture log likelihood across causal samples, not oracle selection of a sample.
    nll=gaussian_nll(target[:,None],out['margin'],out['logstd'])
    mixture=-torch.logsumexp(-nll,dim=1)+np.log(nll.shape[1])
    probability=torch.sigmoid(out['support_logit']).mean(1).clamp(1e-5,1-1e-5)
    support=F.binary_cross_entropy(probability,(target>=0).float(),reduction='none')
    prog=F.smooth_l1_loss(out['progress'].mean(1)/200.,progress/200.,reduction='none')
    return ((mixture+support+prog)*mask).sum()/mask.sum().clamp_min(1)

def fit(data,arm,seed,settings,steps_override=None):
    device='cuda';torch.manual_seed(seed);np.random.seed(seed)
    records=[r for r in data.records if r['split']=='train']
    if not records:records=[r for r in data.records if r['split']=='preparation']
    assert records
    x,m,a,c,ci,qi,steps=data.batch(records)
    live=torch.arange(x.shape[1],device=device)[None]<=qi[:,None]
    weight=m*live[...,None]
    mean=(x*weight).sum((0,1))/weight.sum((0,1)).clamp_min(1)
    scale=torch.sqrt(((x-mean).square()*weight).sum((0,1))/weight.sum((0,1)).clamp_min(1)).clamp_min(.05)
    model=Predictor(arm,mean,scale).to(device)
    # Freeze TRAIN-estimated actor release mean independently of confirmation values.
    release_values=settings.get('training_release_values',[4.4]);model.release_mean.fill_(float(np.mean(release_values)))
    opt=torch.optim.Adam(model.parameters(),lr=settings['learning_rate'])
    y=torch.tensor([r['no_terminal_targets'] if arm=='no_terminal' else r['targets'] for r in records],device=device,dtype=torch.float32)
    mask=torch.tensor([r['mask'] for r in records],device=device,dtype=torch.float32)
    prog=torch.tensor([r['progress'] for r in records],device=device,dtype=torch.float32)
    py=torch.tensor([[p['no_terminal_margin'] if arm=='no_terminal' else (p['margin'] or 0.) for p in r['physical']] for r in records],device=device,dtype=torch.float32)
    pm=torch.tensor([r.get('physical_mask',[p['construction_valid'] for p in r['physical']]) for r in records],device=device,dtype=torch.float32)
    pp=torch.tensor([[p['progress_m'] for p in r['physical']] for r in records],device=device,dtype=torch.float32)
    curves=[];updates=steps_override or settings['updates'];started=time.time()
    for update in range(updates):
        idx=torch.randperm(len(records),device=device)[:settings['batch_size']]
        xx,mm,aa,cc=x[idx],m[idx],a[idx],c[idx];ii=ci[idx];qq=qi[idx];ss=steps[idx]
        # Explicit cue truncation; longer sibling padding is repeated cue state, never future history.
        cue_x=xx.clone();cue_m=mm.clone();cue_a=aa.clone()
        for row,at in enumerate(ii.tolist()):
            cue_x[row,at+1:]=cue_x[row,at];cue_m[row,at+1:]=0;cue_a[row,at:]=0
        opt.zero_grad();model.train()
        # Fixed per-update sample seeds; data minibatch RNG is separate from forecast resets.
        rng=torch.random.get_rng_state();cuda_rng=torch.cuda.get_rng_state()
        out=model.forecast(cue_x,cue_a,cc,ii,ss,samples=4 if model.stochastic else 1,noise_seed=seed*10000+update)
        torch.random.set_rng_state(rng);torch.cuda.set_rng_state(cuda_rng)
        loss=torch.zeros((),device=device);prediction=loss;kl=loss;posterior_loss=loss;pair=loss
        if arm=='scalar':
            loss=(F.binary_cross_entropy_with_logits(out['scalar_logit'],(y[idx,1]>=0).float(),reduction='none')*mask[idx,1]).sum()/mask[idx,1].sum().clamp_min(1)
        else:
            loss=prediction_loss(out,y[idx],mask[idx],prog[idx])
            physical={k:out['physical_'+k] for k in ['margin','logstd','support_logit','progress']}
            loss=loss+prediction_loss(physical,py[idx],pm[idx],pp[idx])
            if arm not in ('direct','finite_mode'):
                hs=model.encode(xx,aa,cc);rid=torch.arange(len(idx),device=device)
                h=hs[rid,qq];z,p,q=model.latent(h,xx[rid,qq])
                actual=model.head(h,z,cc);actual={k:v[:,None] for k,v in actual.items()}
                posterior_loss=prediction_loss(actual,y[idx],mask[idx],prog[idx])
                physical_actual={k:actual['physical_'+k] for k in ['margin','logstd','support_logit','progress']}
                posterior_loss=posterior_loss+prediction_loss(physical_actual,py[idx],pm[idx],pp[idx])
                # Single-step delivered-observation likelihood and predictive KL train genuine latent transitions.
                # Supervise the same post-cue interval used at deployment. The
                # feedback cruise reference is observed at the cue and must not
                # be supplied to an auxiliary transition from before that cue.
                assert bool((qq>ii).all())
                ti=ii+(torch.rand(len(idx),device=device)*(qq-ii).float()).long()
                h0=hs[rid,ti];z0,_,_=model.latent(h0,xx[rid,ti])
                elapsed=(ti-ii).float()*.1
                nh,nz,pred,prior,post,_=model.advance(h0,z0,xx[rid,ti],cc,elapsed,xx[rid,ii,0]*35.,observation=xx[rid,ti+1])
                valid=mm[rid,ti+1];error=((xx[rid,ti+1]-pred)/model.scale)
                logstd=model.obs_logstd.clamp(-4.,1.)
                prediction=((.5*(error/logstd.exp()).square()+logstd)*valid).sum()/valid.sum().clamp_min(1)
                kl=kl_divergence(post,prior).mean() if model.stochastic else loss*0
                loss=loss+posterior_loss+prediction+settings['kl_weight']*min(1.,(update+1)/100)*kl
                if arm=='full':
                    embedding=model.projection(torch.cat([h,z],-1));perm=torch.arange(len(idx)-1,-1,-1,device=device)
                    both=mask[idx]*mask[idx][perm];dist=((y[idx]-y[idx][perm]).abs()*both).max(-1).values
                    good=both.sum(-1)>0
                    pair=((torch.linalg.vector_norm(embedding-embedding[perm],dim=-1)-dist).square()*good).sum()/good.sum().clamp_min(1)
                    loss=loss+settings['profile_weight']*pair
        assert torch.isfinite(loss), (arm,seed,update)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        if update%50==0 or update==updates-1:
            row=dict(update=update+1,loss=float(loss.detach()),prediction=float(prediction.detach()),kl=float(kl.detach()),posterior=float(posterior_loss.detach()),profile=float(pair.detach()))
            curves.append(row);print(arm,seed,row,flush=True)
    return model,dict(arm=arm,seed=seed,updates=updates,curve=curves,seconds=time.time()-started,
                      train_profiles=len(records),parameters=sum(p.numel() for p in model.parameters()),
                      gradient_active_parameters=sum(p.numel() for p in model.parameters() if p.grad is not None))

def evaluate(model,data,records,seed,samples=64):
    output=[];model.eval()
    with torch.no_grad():
        for start in range(0,len(records),16):
            batch=records[start:start+16]
            x,m,a,c,ci,qi,steps=data.batch(batch,cue_only=True)
            values=model.forecast(x,a,c,ci,steps,samples=samples if model.stochastic else 1,noise_seed=seed+start)
            for i,r in enumerate(batch):
                if model.arm=='scalar':pred=dict(scalar_probability=float(values['scalar_logit'][i].sigmoid()))
                else:
                    pred={k:v[i].cpu().tolist() for k,v in values.items()}
                    pred['support_probability']=values['support_logit'][i].sigmoid().mean(0).cpu().tolist()
                    pred['margin_mean']=values['margin'][i].mean(0).cpu().tolist()
                output.append(dict(id=r['id'],group=r['group'],split=r['split'],prediction=pred))
    return output

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',default='development');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    torch.set_num_threads(4);assert torch.cuda.is_available()
    data=Data(a.stage)
    settings=dict(learning_rate=.002,updates=600,batch_size=24,kl_weight=.01,profile_weight=.1)
    if not a.smoke:raise RuntimeError('Main fits require frozen learning registration; use orchestration entry point')
    receipts=[]
    for arm in ARMS:
        model,receipt=fit(data,arm,17,settings,steps_override=2)
        out=evaluate(model,data,data.records[:2],991,samples=4)
        assert len(out)==min(2,len(data.records));receipts.append(receipt)
    write(BASE/'CUDA_SMOKE.json',dict(gpu=torch.cuda.get_device_name(),fits=receipts,scope='Preparation-only 2-update mechanics smoke; not main fits or results'))

if __name__=='__main__':main()
