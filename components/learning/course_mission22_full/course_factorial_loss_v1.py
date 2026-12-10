"""Equal-label four-arm objective, with semantic cross-history profile pairing.

No model architecture, optimizer or experiment registration is implicit here.
Every arm supervises the SAME observed initial and successor entries. The
consistency arm adds only the imagined-state gradient path to successor labels.
"""
import math
import torch
from torch.nn import functional as F

ARMS={'O00':(False,False),'O10':(True,False),'O01':(False,True),'O11':(True,True)}


def targets(profiles,device='cpu'):
    n=len(profiles);width=max((len(p['entries']) for p in profiles),default=0)
    value=torch.zeros(n,width,device=device);numeric=torch.zeros(n,width,dtype=torch.bool,device=device)
    support=torch.zeros_like(value);classified=torch.zeros_like(numeric)
    for i,p in enumerate(profiles):
        if not p['public_history_qualified']:continue
        for j,e in enumerate(p['entries']):
            numeric[i,j]=e['margin_valid'];classified[i,j]=e['classification_valid']
            if e['margin_valid']:
                assert e['margin'] is not None and math.isfinite(e['margin'])
                value[i,j]=e['margin']
            if e['classification_valid']:
                assert e['status'] in ['SUPPORTED','REFUTED'];support[i,j]=float(e['status']=='SUPPORTED')
    return dict(margin=value,margin_valid=numeric,support=support,classification_valid=classified)


def row_mean(values,mask):
    """Each qualified profile has equal weight, irrespective of library length."""
    clean=torch.where(mask,values,torch.zeros_like(values))
    counts=mask.sum(-1);valid=counts>0
    means=clean.sum(-1)/counts.clamp_min(1)
    return torch.where(valid,means,torch.zeros_like(means)).sum()/valid.sum().clamp_min(1)


def supervised(prediction,target):
    mean=prediction['margin_mean'].float();logstd=prediction['margin_log_std'].float()
    assert mean.shape==target['margin'].shape==logstd.shape==prediction['support_logits'].shape
    # Missing targets never participate, even if a caller uses a NaN sentinel.
    value=torch.where(target['margin_valid'],target['margin'],mean.detach())
    error=mean-value
    nll=.5*error.square()*torch.exp(-2*logstd)+logstd+.5*math.log(2*math.pi)
    labels=torch.where(target['classification_valid'],target['support'],torch.zeros_like(target['support']))
    bce=F.binary_cross_entropy_with_logits(prediction['support_logits'].float(),labels,reduction='none')
    return row_mean(nll,target['margin_valid'])+row_mean(bce,target['classification_valid'])


def profile_distance(projection,target,pairs,clip=1.):
    """Pairs hold independently aligned column indices for exact shared programs."""
    assert clip>0
    losses=[];coverage=[]
    for pair in pairs:
        i,j=pair['left'],pair['right']
        indices=torch.as_tensor(pair['entry_indices'],device=projection.device,dtype=torch.long)
        ai,bi=indices[:,0],indices[:,1]
        mask=target['margin_valid'][i,ai]&target['margin_valid'][j,bi]
        a=target['margin'][i,ai].clamp(-clip,clip)
        b=target['margin'][j,bi].clamp(-clip,clip)
        difference=torch.where(mask,(a-b).abs(),torch.zeros_like(a)).max()
        distance=(projection[i].float()-projection[j].float()).square().sum().clamp_min(1e-12).sqrt()/math.sqrt(projection.shape[-1])
        losses.append(torch.where(mask.any(),(distance-difference).square(),distance*0))
        coverage.append(mask.any())
    if not losses:return projection.sum()*0,0
    valid=torch.stack(coverage)
    return torch.stack(losses).sum()/valid.sum().clamp_min(1),int(valid.sum().detach().cpu())


def variance_regularizer(projection):
    if len(projection)<2:return projection.sum()*0
    return F.relu(1.-torch.sqrt(projection.float().var(0,unbiased=False)+1e-4)).mean()


def objective(arm,observed_prediction,observed_target,projection,pairs,
              successor_prediction,successor_target,imagined_prediction,physical_loss,
              pair_weight=1.,consistency_weight=1.,variance_weight=.01):
    distance_on,consistency_on=ARMS[arm]
    initial=supervised(observed_prediction,observed_target)
    successor=supervised(successor_prediction,successor_target)
    variance=variance_regularizer(projection)
    shared=initial+successor+physical_loss+variance_weight*variance
    distance,coverage=profile_distance(projection,observed_target,pairs)
    imagined=supervised(imagined_prediction,successor_target) if consistency_on else shared*0
    total=shared+(pair_weight*distance if distance_on else shared*0)+consistency_weight*imagined
    return dict(total=total,shared=shared,initial=initial,observed_successor=successor,
        pair=distance if distance_on else shared*0,imagined_successor=imagined,
        variance=variance,pairs_with_resolved_shared_entries=coverage,
        observed_label_count=int(observed_target['margin_valid'].sum()+observed_target['classification_valid'].sum()),
        successor_label_count=int(successor_target['margin_valid'].sum()+successor_target['classification_valid'].sum()))
