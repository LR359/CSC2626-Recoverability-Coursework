"""Bounded inference cache; stochastic prefixes keyed by actual RNG states.

Each entry retains the state after encoding and the RNG positions after encoding.
Native controller replay is deliberately outside this cache. Standard parameter
updates/load_state_dict are rejected; bypassing Tensor versioning via .data is
unsupported. Construct a fresh cache after any model/input change.
"""
from collections import OrderedDict
import hashlib
import json

import torch
from .course_causal_rollout_v1 import observed_track_keys
from .course_history_tensor_v1 import encode
from .course_physical_targets_v1 import query_inputs


def fingerprint(value):
    # Unlike the public semantic digest, retain every field, including IDs.
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def model_signature(model):
    tensors=list(model.named_parameters())+list(model.named_buffers())
    return tuple((n,id(t),t.data_ptr(),t._version,tuple(t.shape),t.dtype,t.device)
                 for n,t in tensors)


def clone_tree(value):
    if isinstance(value,torch.Tensor):return value.clone()
    if isinstance(value,dict):return {k:clone_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [clone_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(clone_tree(v) for v in value)
    return value


def execution_signature():
    return (tuple((d,torch.is_autocast_enabled(d),torch.get_autocast_dtype(d))
                  for d in ('cpu','cuda')),torch.get_float32_matmul_precision(),
            torch.backends.mha.get_fastpath_enabled(),torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark,
            torch.are_deterministic_algorithms_enabled())


class ObservedPrefixCache:
    def __init__(self,model,capsule,normalizer,max_entries=64):
        if type(max_entries) is not int or max_entries<1:raise ValueError('Positive cache capacity required')
        self.model=model;self.capsule=capsule;self.normalizer=normalizer
        self.signature=model_signature(model)
        self.execution_signature=execution_signature()
        self.input_signature=(fingerprint(capsule),fingerprint(normalizer))
        self.device=next(model.parameters()).device
        if self.device.type not in ('cpu','cuda'):raise ValueError('CPU/CUDA only')
        if any(p.device!=self.device for p in model.parameters()):raise ValueError('Single-device model required')
        self.entries=OrderedDict();self.max_entries=max_entries
        self.inputs=None;self.identities=None;self.hits=0;self.misses=0

    def rng(self):
        return (torch.get_rng_state().clone(),
                torch.cuda.get_rng_state(self.device).clone() if self.device.type=='cuda' else None)

    def prepare(self,model,capsule,normalizer,sample):
        if torch.is_grad_enabled():raise RuntimeError('Prefix cache is inference-only; use torch.no_grad')
        if any(m.training for m in model.modules()):raise RuntimeError('Every model module must be in eval mode')
        if model is not self.model or capsule is not self.capsule or normalizer is not self.normalizer:
            raise ValueError('Cache is bound to one model and input pair')
        if model_signature(model)!=self.signature:raise ValueError('Model changed; create a fresh cache')
        if execution_signature()!=self.execution_signature:raise ValueError('Execution settings changed')
        if (fingerprint(capsule),fingerprint(normalizer))!=self.input_signature:
            raise ValueError('Observed inputs changed; create a fresh cache')
        if type(sample) is not bool:raise ValueError('Explicit Boolean sample mode required')
        if self.inputs is None:
            associations,self.identities=observed_track_keys(capsule)
            self.inputs=query_inputs([encode(capsule)],[associations],normalizer,self.device)
        before=self.rng()
        key=(sample,)+tuple(None if s is None else s.numpy().tobytes() for s in before)
        if key in self.entries:
            state,after=self.entries.pop(key);self.entries[key]=(state,after)
            torch.set_rng_state(after[0])
            if after[1] is not None:torch.cuda.set_rng_state(after[1],self.device)
            self.hits+=1
        else:
            state=clone_tree(model.encode(self.inputs['history'],sample=sample)['state'])
            after=self.rng();self.entries[key]=(state,after);self.misses+=1
            if len(self.entries)>self.max_entries:self.entries.popitem(last=False)
        return self.inputs,list(self.identities),clone_tree(state)
