"""Explicit train/evaluation views of full neural transfer caches.

Training erases every non-TRAIN candidate's targets, validity bits, descriptor
and weight. Evaluation retains the original candidate population and panel IDs.
Metadata and source identifiers are never returned as model inputs.
"""
import numpy as np
import torch

from .common import BULK,sha
from .course_core_preflight import read
from .direct_archive_runtime import ProfileCache
from .program_sampling import current_training_runs
from .transfer_neural_data_v3 import OUT,STUDIES


def restrict(targets,policies,weights,allowed):
    assert allowed.dtype==torch.bool and allowed.shape==weights.shape==policies.shape[:2]
    cleaned={}
    for key,value in targets.items():
        mask=allowed.reshape(*allowed.shape,*([1]*(value.ndim-2)))
        cleaned[key]=torch.where(mask,value,torch.zeros((),dtype=value.dtype,device=value.device))
    return cleaned,torch.where(allowed[...,None],policies,torch.zeros_like(policies)),torch.where(allowed,weights,torch.zeros_like(weights))


class TransferProfileCache(ProfileCache):
    def __init__(self,study,device='cpu'):
        assert study in STUDIES
        folder=OUT/study;self.study=study;self.folder=folder;self.device=device
        self.receipt=read(folder/'RECEIPT.json');assert self.receipt['study']==study
        for p,h in self.receipt['sources'].items():assert sha(p)==h,p
        for name,h in self.receipt['artifacts'].items():assert sha(folder/name)==h,name
        self.profiles=read(folder/'profiles.json');self.rows=read(folder/'rows.json');self.panel_names=read(folder/'panel_names.json')
        self.arrays={p.stem:torch.as_tensor(np.load(p,allow_pickle=False),device=device) for p in folder.glob('*.npy')
                     if p.stem not in {'sampling_weight','train'}}
        self.train=np.load(folder/'train.npy',allow_pickle=False);self.weights=np.load(folder/'sampling_weight.npy',allow_pickle=False)
        self.allowed_runs,_=current_training_runs(study)
        assert set(read(folder/'permitted_training_runs.json'))==self.allowed_runs
        normalizer=BULK/'normalization_v1'/(study+'.json')
        assert sha(normalizer)==self.receipt['normalizer_sha256']
        assert set(read(normalizer)['training_runs'])==self.allowed_runs
        assert all(p['reference_run'] in self.allowed_runs for p,use in zip(self.profiles,self.train) if use)
        assert np.all(self.weights[~self.train]==0) and np.isclose(self.weights.sum(),1)
        for r in read(folder/'training_reference_checks.json'):
            assert r['reference_run'] in self.allowed_runs and set(r['run_ids'])<=self.allowed_runs
        length=self.arrays['obs_time_valid'].long().sum(1);assert bool((length>0).all())
        at=torch.arange(len(length),device=device)
        self.last={k[4:]:v[at,length-1][:,None].contiguous() for k,v in self.arrays.items() if k.startswith('obs_')}

    def batch(self,*args,**kwargs):
        raise RuntimeError('Choose training_batch or evaluation_batch explicitly; archive defaults are unsafe for transfer')

    def training_batch(self,indices,arm):
        indices=np.asarray(indices,np.int64)
        assert len(indices)>0 and self.train[indices].all(),'Held profile in training batch'
        obs,policies,targets,weight=ProfileCache.batch(self,indices,arm)
        ix=torch.as_tensor(indices,device=self.device,dtype=torch.long)
        allowed=self.arrays['train_allowed'].index_select(0,ix)&self.arrays['candidate_valid'].index_select(0,ix)
        targets,policies,weight=restrict(targets,policies,weight,allowed)
        assert bool((weight.sum(-1)>0).all())
        return obs,policies,targets,weight

    def evaluation_batch(self,indices,arm):
        return ProfileCache.batch(self,indices,arm)

    def panel_mask(self,indices,panel):
        assert panel in self.panel_names
        ix=torch.as_tensor(indices,device=self.device,dtype=torch.long)
        return self.arrays['panel_code'].index_select(0,ix)==self.panel_names.index(panel)
