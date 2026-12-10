"""Fixed-budget matched predictors; CUDA causal rollouts without future inputs."""
import argparse,time,copy
import numpy as np
import torch
from torch.nn import functional as F
from .common import ROOT,BASE,CONFIG,read,write,sha,verify
from .data import Dataset,normalization
from .model import Predictor
from course_successor_learning.learning_v2 import encode,pairs,prediction_losses,recorded_rollout
from course_successor_learning.objectives import margin_loss,profile_distance_loss
from course_successor_learning.rollout import causal_batch

def loss(model,b,weights,rng):
    hist,initial,actual=encode(model,b);zero=hist.sum()*0
    targets=b['no_terminal'] if model.arm=='equal_label_no_terminal' else b['targets']
    if model.arm=='direct_conditioned':
        m,p=model.readout(initial,b)
        values=dict(forecast_margin=margin_loss(m,targets,b['resolved']),progress=margin_loss(p,b['progress'],b['resolved']))
        return sum(values.values()),values
    imagined,_,_=causal_batch(model,initial,b['snapshots'],b['packets'],b['intervals'])
    im,ip=model.readout(imagined,b)
    if model.arm=='trained_cv_clock':
        values=dict(forecast_margin=margin_loss(im,targets,b['resolved']),progress=margin_loss(ip,b['progress'],b['resolved']))
        return sum(values.values()),values
    am,_=model.readout(actual,b)
    one,multi=prediction_losses(model,hist,b,rng)
    values=dict(actual_margin=margin_loss(am,targets,b['resolved']),imagined_margin=margin_loss(im,targets,b['resolved']),
        prediction=one,rollout=multi,actual_pair=zero,imagined_pair=zero,variance=zero,
        progress=margin_loss(ip,b['progress'],b['resolved']))
    known=b['resolved'].any(-1)
    if known.any():values['variance']=F.relu(.1-actual[known,:64].std(0,unbiased=False)).mean()
    pair=pairs(b)
    if model.arm=='full_profile_causal' and len(pair):
        values['actual_pair']=profile_distance_loss(model.projection,actual,targets,b['resolved'],pair[:,0],pair[:,1])
        values['imagined_pair']=profile_distance_loss(model.projection,imagined,targets,b['resolved'],pair[:,0],pair[:,1])
    return sum(v*weights[k] for k,v in values.items()),values

def predictions(model,b,diagnostics=True):
    _,initial,actual=encode(model,b)
    states={'forecast':initial}
    if model.arm!='direct_conditioned':states['forecast']=causal_batch(model,initial,b['snapshots'],b['packets'],b['intervals'])[0]
    if diagnostics:
        states.update(actual_history=actual,no_propagation=initial)
        if model.arm not in ['direct_conditioned','trained_cv_clock']:states['recorded_controls']=recorded_rollout(model,initial,b)
    return {k:dict(zip(['margin','progress'],[v.detach().cpu().numpy() for v in model.readout(s,b)])) for k,s in states.items()}

def evaluate(model,data):
    out=[];model.eval()
    with torch.no_grad():
        for i in range(0,len(data.profiles),12):
            b=data.batch(list(range(i,min(i+12,len(data.profiles)))));pred=predictions(model,b)
            for j,p in enumerate(b['profiles']):
                out.append(dict(id=p['id'],group=p['group'],condition=p['condition'],predictions={k:{n:a[j].tolist() for n,a in v.items()} for k,v in pred.items()}))
    return out

def load(arm,seed,device='cuda'):
    ck=torch.load(BASE/'models'/('%s_seed%d'%(arm,seed))/'model.pt',map_location=device,weights_only=False)
    state=ck['state_dict'];m=Predictor(arm,state['obs_mean'],state['obs_scale']).to(device);m.load_state_dict(state);return m.eval()

def fit(arm,seed):
    from .campaign import verify_learning
    verify_learning()
    cfg=verify()['learning'];path=BASE/'models'/('%s_seed%d'%(arm,seed))
    if (path/'RESULTS.json').exists():return
    assert not path.exists(),'Preserve incomplete fits';path.mkdir(parents=True)
    torch.set_num_threads(4);assert torch.cuda.is_available();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    train=Dataset(BASE,'train');val=Dataset(BASE,'validation');mean,scale=normalization(train)
    torch.manual_seed(seed);np.random.seed(seed);model=Predictor(arm,mean,scale).cuda();opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
    sampling=np.random.default_rng(seed);rng=torch.Generator();curve=[];start=time.time()
    for update in range(1,601):
        model.train();opt.zero_grad();ids=sampling.choice(len(train.profiles),min(24,len(train.profiles)),replace=False).tolist()
        b=train.batch(ids);rng.manual_seed(seed*100000+update);total,terms=loss(model,b,cfg['weights'],rng)
        assert torch.isfinite(total);total.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        if update%50==0:
            curve.append(dict(update=update,loss=float(total.detach()),terms={k:float(v.detach()) for k,v in terms.items()},wall_seconds=time.time()-start))
            write(path/'PROGRESS.json',curve);print(arm,seed,update,curve[-1]['loss'],flush=True)
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},arm=arm,seed=seed,update=600,protocol_sha256=sha(CONFIG)),path/'model.pt')
    reloaded=load(arm,seed)
    check=val.batch(list(range(min(4,len(val.profiles)))))
    with torch.no_grad():
        a=predictions(model.eval(),check,False)['forecast'];b=predictions(reloaded,check,False)['forecast']
    reload_error=max(float(np.max(np.abs(a[k]-b[k]))) for k in a)
    assert reload_error<=1e-6, reload_error
    result={split:evaluate(model,data) for split,data in [('train',train),('validation',val)]}
    write(path/'RESULTS.json',dict(arm=arm,seed=seed,selected_update=600,checkpoint_sha256=sha(path/'model.pt'),profiles=result,curve=curve,
        checkpoint_reload_error=reload_error,parameter_count=sum(p.numel() for p in model.parameters()),trainable_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),wall_seconds=time.time()-start))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args();fit(a.arm,a.seed)
