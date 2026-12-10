"""Prospective learning amendment: imagined objectives require positive horizon.

Physical evidence and v1 sources remain unchanged. Checkpoint selection explicitly
uses all-query actual-history validation MAE, retaining the previous population.
"""
import copy
import time
import numpy as np
import torch
from torch.nn import functional as F
from course_dynamics_repair.model import WorldModel
from .common import read, write, sha
from .objectives import margin_loss, profile_distance_loss
from .rollout import causal_batch


ARMS={
    'direct':dict(dynamics=False,probe=False,imagined_margin=False,actual_pair=False,imagined_pair=False),
    'prediction_probe':dict(dynamics=True,probe=True,imagined_margin=False,actual_pair=False,imagined_pair=False),
    'local_margin':dict(dynamics=True,probe=False,imagined_margin=False,actual_pair=False,imagined_pair=False),
    'equal_label':dict(dynamics=True,probe=False,imagined_margin=True,actual_pair=False,imagined_pair=False),
    'local_profile':dict(dynamics=True,probe=False,imagined_margin=True,actual_pair=True,imagined_pair=False),
    'imagined_profile':dict(dynamics=True,probe=False,imagined_margin=True,actual_pair=False,imagined_pair=True),
    'full':dict(dynamics=True,probe=False,imagined_margin=True,actual_pair=True,imagined_pair=True),
}


def encode(model,batch):
    history=model.encode(batch['obs'],batch['action'])
    idx=torch.arange(len(batch['profiles']),device=history.device)
    return history,history[idx,batch['query']],history[idx,batch['end']]


def head(model,states,batch):
    k=batch['descriptors'].shape[1]
    return model.margin(states[:,None,:].expand(-1,k,-1),batch['descriptors'])


def pairs(batch):
    # Only the same horizon/continuation contract; all candidate arrays aligned.
    pairs=[(i,j) for i,p in enumerate(batch['profiles']) for j,q in enumerate(batch['profiles'])
           if i<j and p['horizon_s']==q['horizon_s'] and p['policies']==q['policies']]
    if not pairs:return torch.empty((0,2),device=batch['obs'].device,dtype=torch.long)
    return torch.tensor(pairs,device=batch['obs'].device)


def prediction_losses(model,history,batch,generator):
    x=batch['obs'];a=batch['action'];valid=batch['valid'];mask=batch['mask']
    steps=x.shape[1]-1
    sample=torch.randperm(steps,generator=generator)[:min(32,steps)].to(x.device)
    predicted,_=model.imagine(history[:,sample],a[:,sample])
    weight=mask[:,sample+1]*valid[:,sample,None]
    single=((predicted-x[:,sample+1]).square()*weight).sum()/weight.sum().clamp_min(1)
    horizon=min(10,steps)
    starts=torch.randperm(steps-horizon+1,generator=generator)[:4].to(x.device)
    latent=history[:,starts];alive=torch.ones_like(valid[:,starts]);rollout=single*0
    for offset in range(horizon):
        at=starts+offset;prediction,latent=model.imagine(latent,a[:,at])
        alive=alive*valid[:,at];w=mask[:,at+1]*alive[...,None]
        rollout+=((prediction-x[:,at+1]).square()*w).sum()/w.sum().clamp_min(1)/horizon
    return single,rollout


def training_loss(model,batch,arm,weights,generator):
    options=ARMS[arm]
    history,initial,actual=encode(model,batch)
    supervised_state=actual.detach() if options['probe'] else actual
    actual_margin=margin_loss(head(model,supervised_state,batch),batch['targets'],batch['resolved'])
    zero=history.sum()*0
    values=dict(actual_margin=actual_margin,prediction=zero,rollout=zero,imagined_margin=zero,
                actual_pair=zero,imagined_pair=zero,variance=zero)
    known=batch['resolved'].any(-1)
    if known.any() and not options['probe']:
        values['variance']=F.relu(.1-actual[known,:model.hidden].std(0,unbiased=False)).mean()
    if options['dynamics']:
        values['prediction'],values['rollout']=prediction_losses(model,history,batch,generator)
    pair=pairs(batch)
    if options['actual_pair'] and len(pair):
        values['actual_pair']=profile_distance_loss(model.projection,actual,batch['targets'],batch['resolved'],pair[:,0],pair[:,1])
    successor=batch['end']>batch['query']
    if options['imagined_margin'] and successor.any():
        imagined,_,_=causal_batch(model,initial,batch['snapshots'],batch['packets'],batch['intervals'])
        # Normalize over resolved positive-horizon entries only. Zero-horizon
        # profiles retain ordinary actual-margin and observed-profile supervision.
        values['imagined_margin']=margin_loss(head(model,imagined,batch),batch['targets'],batch['resolved']&successor[:,None])
        if options['imagined_pair'] and len(pair):
            eligible=pair[successor[pair[:,0]]&successor[pair[:,1]]]
            if len(eligible):
                values['imagined_pair']=profile_distance_loss(model.projection,imagined,batch['targets'],batch['resolved'],eligible[:,0],eligible[:,1])
    total=sum(values[name]*weights[name] for name in values)
    return total,values


def recorded_rollout(model,initial,batch):
    state=initial
    for offset in range(int((batch['end']-batch['query']).max())):
        at=batch['query']+offset
        index=at.clamp_max(batch['action'].shape[1]-1)
        actions=batch['action'][torch.arange(len(at),device=at.device),index]
        _,proposed=model.imagine(state,actions)
        state=torch.where((at<batch['end'])[:,None],proposed,state)
    return state


def evaluate(model,data,arm,batch_size=12):
    model.eval();output=[]
    with torch.no_grad():
        for offset in range(0,len(data.profiles),batch_size):
            batch=data.batch(list(range(offset,min(offset+batch_size,len(data.profiles)))))
            _,initial,actual=encode(model,batch)
            states=dict(actual=actual,no_propagation=initial);control_seconds=None;flags=None
            if ARMS[arm]['dynamics']:
                states['recorded_controls']=recorded_rollout(model,initial,batch)
                torch.cuda.synchronize() if initial.is_cuda else None
                start=time.perf_counter()
                states['policy_driven'],_,flags=causal_batch(model,initial,batch['snapshots'],batch['packets'],batch['intervals'])
                torch.cuda.synchronize() if initial.is_cuda else None
                control_seconds=time.perf_counter()-start
            predictions={key:head(model,value,batch).cpu().tolist() for key,value in states.items()}
            idx=torch.arange(len(batch['profiles']),device=initial.device)
            target=batch['obs'][idx,batch['end']];mask=batch['mask'][idx,batch['end']]
            errors={key:(((state[:,model.hidden:]-target).square()*mask).sum(-1)/mask.sum(-1).clamp_min(1)).cpu().tolist() for key,state in states.items()}
            for i,p in enumerate(batch['profiles']):
                output.append(dict(p,predictions={key:val[i] for key,val in predictions.items()},
                    observation_mse={key:val[i] for key,val in errors.items()},
                    causal_batch_seconds=control_seconds,causal_batch_count=len(batch['profiles']),
                    geometry_flags=flags[i] if flags is not None else None))
    return output


def summary(profiles,mode):
    values=[]
    for p in profiles:
        if mode not in p['predictions']:continue
        for pred,target,mask in zip(p['predictions'][mode],p['targets'],p['mask']):
            values.append((pred,target,mask,p['group']))
    known=[r for r in values if r[2]]
    groups=sorted({r[3] for r in values})
    per_group=[dict(group=g,mae=float(np.mean([abs(p-y) for p,y,m,group in known if group==g])))
               for g in groups if any(r[3]==g for r in known)]
    complete=[p for p in profiles if mode in p['predictions'] and all(p['mask'])]
    return dict(assigned=len(values),resolved=len(known),unknown=len(values)-len(known),
        complete_profiles=len(complete),exact_option_sets=sum(all((v>=0)==(y>=0) for v,y in zip(p['predictions'][mode],p['targets'])) for p in complete),
        mae=float(np.mean([abs(p-y) for p,y,_,_ in known])) if known else None,
        macro_group_mae=float(np.mean([r['mae'] for r in per_group])) if per_group else None,
        false_admissions=sum(p>=0 and y<0 for p,y,_,_ in known),accepted=sum(p>=0 for p,_,_,_ in known),
        missed_supported=sum(p<0 and y>=0 for p,y,_,_ in known),supported=sum(y>=0 for _,y,_,_ in known),
        unknown_accepted=sum(p>=0 and not m for p,_,m,_ in values),groups=per_group)


def fit(collection,train,validation,arm,seed,cfg):
    path=collection/'models'/('%s_seed%d'%(arm,seed))
    assert not path.exists(), 'Preserve all fitting attempts'
    path.mkdir(parents=True)
    torch.manual_seed(seed);np.random.seed(seed)
    model=WorldModel(99,8,cfg['hidden']).to(train.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
    sampling=np.random.default_rng(seed);rng=torch.Generator().manual_seed(seed)
    best=float('inf');state=None;curve=[];started=time.perf_counter()
    for update in range(1,cfg['updates']+1):
        model.train();optimizer.zero_grad()
        # Identical independent streams across arms; loss branches cannot change
        # the next minibatch or the sampled prediction transitions.
        indices=sampling.choice(len(train.profiles),size=min(cfg['batch_size'],len(train.profiles)),replace=False).tolist()
        batch=train.batch(indices)
        rng.manual_seed(seed*100000+update)
        loss,terms=training_loss(model,batch,arm,cfg['weights'],rng)
        assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        if update%cfg['validation_every']==0 or update==cfg['updates']:
            rows=evaluate(model,validation,arm)
            score=summary(rows,'actual')['macro_group_mae']
            curve.append(dict(update=update,loss=float(loss.detach()),validation_macro_group_actual_history_all_query_mae=score,
                terms={key:float(value.detach()) for key,value in terms.items()}))
            if score<best:
                best=score;best_update=update;state=copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})
            write(path/'progress.json',dict(curve=curve,wall_seconds=time.perf_counter()-started))
            print(arm,seed,update,'validation actual MAE',score,flush=True)
    assert state is not None
    model.load_state_dict(state)
    torch.save(dict(state_dict=state,arm=arm,seed=seed,config=cfg,
        train_data_sha256=sha(collection/'train_data.json'),validation_data_sha256=sha(collection/'validation_data.json')),path/'model.pt')
    results={split:evaluate(model,data,arm) for split,data in [('train',train),('validation',validation)]}
    write(path/'results.json',dict(arm=arm,seed=seed,selected_update=best_update,selection_score=best,
        selection_population='All validation query profiles, including zero horizon; macro independent-base-group actual-history resolved-label MAE. Earliest minimum at fixed cadence.',
        profiles=results,curve=curve,wall_seconds=time.perf_counter()-started,checkpoint_sha256=sha(path/'model.pt'),
        controls='Physical policy/controller actions detached; gradients through every neural transition.',
        architecture='Deterministic recurrent residual model; no stochastic-latent claim.'))
    return path
