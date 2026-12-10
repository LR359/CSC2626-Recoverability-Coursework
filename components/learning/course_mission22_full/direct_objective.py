"""Equal-profile, policy-family-balanced native recovery supervision."""
import math
import torch
from torch.nn import functional as F


def row_average(value, valid, weight):
    w = torch.where(valid, weight, torch.zeros_like(weight))
    clean = torch.where(valid, value, torch.zeros_like(value))
    return (clean*w).sum(-1)/w.sum(-1).clamp_min(1e-12), valid.any(-1)


def native_profile_loss(pred, target, candidate_weight, row_valid):
    # Force likelihood/reduction arithmetic to FP32 even inside BF16 autocast.
    mean = pred['margin_mean'].float(); scale = pred['margin_log_std'].float()
    known = target['margin_valid']
    numeric = torch.where(known, target['margin'].float(), mean.detach())
    gaussian = .5*(mean-numeric).square()*torch.exp(-2*scale)+scale+.5*math.log(2*math.pi)
    terms = {'margin':row_average(gaussian, known, candidate_weight)}
    upper_valid = target['upper_bound_valid'] & ~known
    upper = torch.where(upper_valid, target['upper_bound'].float(), mean.detach())
    terms['bound'] = row_average(F.relu(mean-upper).square(), upper_valid, candidate_weight)
    for name, prediction, truth, valid in [
        ('components',pred['components'].float(),target['components'].float(),target['component_valid']),
        ('events',pred['event_logits'].float(),target['events'].float(),target['event_valid'])]:
        truth = torch.where(valid,truth,torch.zeros_like(truth))
        raw = F.smooth_l1_loss(prediction,truth,reduction='none') if name=='components' else F.binary_cross_entropy_with_logits(prediction,truth,reduction='none')
        per_candidate = torch.where(valid,raw,torch.zeros_like(raw)).sum(-1)/valid.sum(-1).clamp_min(1)
        terms[name] = row_average(per_candidate,valid.any(-1),candidate_weight)
    # Only resolved numerical pairs separated by the full 0.06-wide noise band.
    difference = numeric[:,:,None]-numeric[:,None,:]
    pairs = known[:,:,None]&known[:,None,:]&(difference.abs()>.06)
    pairs = torch.triu(pairs, diagonal=1)
    pair_weight = candidate_weight[:,:,None]*candidate_weight[:,None,:]
    rank = F.softplus(-difference.sign()*(mean[:,:,None]-mean[:,None,:]))
    terms['ranking'] = row_average(rank.flatten(1),pairs.flatten(1),pair_weight.flatten(1))
    total = mean.new_zeros(())
    metrics = {}
    for name,(values,has_target) in terms.items():
        included = has_target & row_valid
        value = torch.where(included,values,torch.zeros_like(values)).sum()/included.sum().clamp_min(1)
        metrics[name] = value
        total = total + (.25 if name=='ranking' else 1.)*value
    return total, metrics
