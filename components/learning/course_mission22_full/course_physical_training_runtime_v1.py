"""Actual six-second prior/posterior physical optimization for the course model."""
import torch

from .course_physical_targets_v1 import pack_examples
from .course_tensor_encoder_v1 import batch
from .course_physical_loss_v1 import observation_loss


def prepare(examples,normalizer,device='cpu'):
    inputs,target,records=pack_examples(examples,normalizer,device)
    future=batch([e['supervision']['observed_future'] for e in examples],normalizer,device)
    return inputs,target,future,records


def move(value,device):
    if isinstance(value,dict):return {k:move(v,device) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(move(v,device) for v in value)
    return value.to(device) if isinstance(value,torch.Tensor) else value


def objective(model,inputs,target,future,sample=True):
    encoded=model.encode(inputs['history'],sample=sample)
    prior=model.forecast(encoded['state'],inputs['controls'],inputs['dt'],inputs['transition_valid'],
        inputs['track_queries'],inputs['known_tracks'],sample=sample)
    posterior=model.posterior_forecast(encoded['state'],inputs['controls'],inputs['dt'],inputs['transition_valid'],
        future,inputs['track_queries'],inputs['known_tracks'],sample=sample)
    first=observation_loss(prior,target,inputs['known_tracks'])
    second=observation_loss(posterior,target,inputs['known_tracks'])
    history_kl=encoded['history_kl'][inputs['history']['time_valid']].mean()
    future_kl=posterior['kl'][target['valid']].mean()
    loss=first['total']+second['total']+.01*(history_kl+future_kl)
    return dict(total=loss,prior=first['total'],posterior=second['total'],history_kl=history_kl,future_kl=future_kl,
        prior_components=first['components'],posterior_components=second['components'])


def scalar_metrics(result):
    return {k:float(v.detach()) for k,v in result.items() if isinstance(v,torch.Tensor)}


def update(model,optimizer,inputs,target,future):
    optimizer.zero_grad(set_to_none=True)
    result=objective(model,inputs,target,future,sample=True)
    if not bool(torch.isfinite(result['total'])):raise ValueError('Nonfinite course physical loss')
    result['total'].backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return dict(scalar_metrics(result),gradient_norm=float(norm.detach()))
