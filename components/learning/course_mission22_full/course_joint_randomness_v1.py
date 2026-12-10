"""Outcome-independent stochastic streams for paired objective experiments.

No global RNG advancement leaks between phases, paths or checkpoint attempts.
The caller supplies the registered fit seed and accepted optimizer-update index.
"""
from contextlib import contextmanager
import hashlib
import json

import torch


def stream_seed(fit_seed, update_index, phase, identity=''):
    if type(fit_seed) is not int or type(update_index) is not int or update_index < 0:
        raise ValueError('Integer fit seed and nonnegative accepted-update index required')
    if phase not in {'initial_history', 'successor_history', 'physical', 'causal_path'}:
        raise ValueError('Undeclared stochastic phase')
    if phase == 'causal_path' and not identity:
        raise ValueError('A causal path requires its public query/action/clock key')
    message=json.dumps(['course_joint_rng_v1',fit_seed,update_index,phase,identity],separators=(',',':'))
    return int.from_bytes(hashlib.sha256(message.encode()).digest()[:8],'big') % (2**63-1)


@contextmanager
def stream(model,fit_seed,update_index,phase,identity=''):
    device=next(model.parameters()).device
    devices=([device.index if device.index is not None else torch.cuda.current_device()]
             if device.type=='cuda' else [])
    if device.type not in {'cpu','cuda'}:raise ValueError('Qualified devices are CPU and CUDA only')
    seed=stream_seed(fit_seed,update_index,phase,identity)
    with torch.random.fork_rng(devices=devices):
        # Unlike torch.manual_seed, this does not modify unrelated CUDA devices.
        torch.random.default_generator.manual_seed(seed)
        for index in devices:torch.cuda.default_generators[index].manual_seed(seed)
        yield seed
