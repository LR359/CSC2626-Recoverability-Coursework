"""GPU-resident qualified profile batches and resettable captured training steps."""
import copy
from dataclasses import asdict
import json

import numpy as np
import torch

from .common import sha
from .direct_archive_data import OUT
from .direct_objective import native_profile_loss
from .networks import ModelConfig, RecoveryNetwork


class ProfileCache:
    def __init__(self, device='cuda', verify=True):
        folder = OUT / 'cache'
        self.receipt = json.loads((folder/'RECEIPT.json').read_text())
        if verify:
            for name, digest in self.receipt['artifacts'].items():
                assert sha(folder/name)==digest, name
        self.profiles=json.loads((folder/'profiles.json').read_text())
        self.rows=json.loads((folder/'rows.json').read_text())
        self.arrays={p.stem:torch.as_tensor(np.load(p,allow_pickle=False),device=device) for p in folder.glob('*.npy')
                     if p.stem not in {'sampling_weight','train'}}
        self.weights=np.load(folder/'sampling_weight.npy')
        self.train=np.load(folder/'train.npy')
        self.device=device
        lengths=self.arrays['obs_time_valid'].long().sum(1)
        at=torch.arange(len(lengths),device=device)
        self.last={k[4:]:v[at,lengths-1][:,None].contiguous() for k,v in self.arrays.items() if k.startswith('obs_')}

    def configuration(self,arm,target=8_000_000):
        a=self.arrays
        candidates=[]
        for width in range(64,1537,64):
            cfg=ModelConfig(arm=arm,width=width,ego_dim=a['obs_ego'].shape[-1],actor_dim=a['obs_actors'].shape[-1],
                policy_obs_dim=a['obs_policy_obs'].shape[-1],policy_dim=a['policies'].shape[-1],
                components=a['target_components'].shape[-1],events=a['target_events'].shape[-1])
            with torch.device('meta'):model=RecoveryNetwork(cfg)
            count=sum(p.numel() for p in model.parameters())
            candidates.append((abs(count-target),cfg,count))
        _,cfg,count=min(candidates,key=lambda x:x[0])
        return cfg,count

    def batch(self,indices,arm):
        ix=torch.as_tensor(indices,device=self.device,dtype=torch.long)
        if arm=='C':
            observations={'ego':torch.zeros((len(ix),1,self.arrays['obs_ego'].shape[-1]),device=self.device)}
        elif arm=='L':
            observations={k:v.index_select(0,ix) for k,v in self.last.items()}
        else:
            observations={k[4:]:v.index_select(0,ix) for k,v in self.arrays.items() if k.startswith('obs_')}
        targets={k[7:]:v.index_select(0,ix) for k,v in self.arrays.items() if k.startswith('target_')}
        return observations,self.arrays['policies'].index_select(0,ix),targets,self.arrays['candidate_weight'].index_select(0,ix)


class TrainStep:
    def __init__(self,model,example,lr=3e-4,graph=True):
        self.model=model
        self.lr=torch.tensor(lr,device='cuda')
        self.optimizer=torch.optim.AdamW(model.parameters(),lr=self.lr,weight_decay=.01,fused=True,capturable=True)
        self.observations,self.policies,self.targets,self.weight=example
        self.row_valid=torch.ones(len(self.policies),device='cuda',dtype=torch.bool)
        self.graph=None
        if graph:
            initial=copy.deepcopy(model.state_dict())
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):self.operation()
            torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):self.operation()
            model.load_state_dict(initial)
            for state in self.optimizer.state.values():
                for value in state.values():
                    if isinstance(value,torch.Tensor):value.zero_()
            self.optimizer.zero_grad(set_to_none=False)
            torch.cuda.synchronize()
            del initial

    def operation(self):
        self.optimizer.zero_grad(set_to_none=False)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            output=self.model(self.observations,self.policies,sample=False)
        self.loss,self.metrics=native_profile_loss(output['recovery'],self.targets,self.weight,self.row_valid)
        self.loss.backward()
        self.norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),5.,foreach=True)
        self.optimizer.step()

    def step(self,example,lr=None,valid=None):
        observation,policies,targets,weight=example
        for key in self.observations:self.observations[key].copy_(observation[key])
        self.policies.copy_(policies);self.weight.copy_(weight)
        for key in self.targets:self.targets[key].copy_(targets[key])
        if lr is not None:self.lr.fill_(lr)
        if valid is None:self.row_valid.fill_(True)
        else:self.row_valid.copy_(valid)
        if self.graph is None:self.operation()
        else:self.graph.replay()
        return self.loss

    def restore(self,checkpoint):
        """Copy into captured storage; never replace captured optimizer tensors."""
        self.model.load_state_dict(checkpoint['model'])
        saved=checkpoint['optimizer']
        for group,old in zip(self.optimizer.param_groups,saved['param_groups']):
            for parameter,old_id in zip(group['params'],old['params']):
                # Unused projection/progress parameters have no Adam state.
                for key,value in saved['state'].get(old_id,{}).items():
                    self.optimizer.state[parameter][key].copy_(value)


def configurations(cache):
    return {arm:dict(config=asdict(cache.configuration(arm)[0]),parameters=cache.configuration(arm)[1]) for arm in ['G','T','L','C']}
