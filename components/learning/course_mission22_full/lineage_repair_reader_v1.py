"""Explicit, role-guarded readers for the independently repaired populations."""
import json
from pathlib import Path

import numpy as np
import torch

from .common import BULK, REPORT, sha
from .direct_archive_runtime import ProfileCache
from .transfer_neural_reader_v1 import restrict
from .trajectory_batches import TrajectoryCache
from .transfer_trajectory_reader_v1 import NormalizedField

BASE=BULK/'lineage_repair_data_v1'
PROFILES=BASE/'profile_cache_v2'


def read(path):return json.loads(Path(path).read_text())


def population(study):
    paths=sorted((BASE/'training_runs').glob('*.json'))
    assert study in {p.stem for p in paths},'Unknown repaired population'
    regpath=REPORT/'LINEAGE_REPAIR_DATA_V1.json';reg=read(regpath)
    verification=read(REPORT/'LINEAGE_REPAIR_DATA_VERIFICATION_V1.json')
    assert verification['status']=='PASS_ALL_EIGHT_POPULATIONS_POLICY_BOUNDS_AND_UNCHANGED_TARGETS'
    assert sha(regpath)==verification['registration_sha256']
    assert sha(BASE/'candidate_runs.json')==reg['outputs']['candidate_runs.json']
    relative=f'training_runs/{study}.json'
    assert sha(BASE/relative)==reg['outputs'][relative]
    return set(read(BASE/relative))


def normalizer(study):
    path=BASE/'normalization_v1'/f'{study}.json'
    regpath=REPORT/'LINEAGE_REPAIR_NORMALIZATION_V1.json';reg=read(regpath)
    verification=read(REPORT/'LINEAGE_REPAIR_NORMALIZATION_VERIFICATION_V1.json')
    assert verification['status']=='PASS_ALL_EIGHT_NORMALIZERS_FROM_SOURCE_OBSERVATIONS'
    assert sha(regpath)==verification['normalizer_registration_sha256']
    assert sha(path)==reg['outputs'][study]['sha256']
    data=read(path);assert set(data['training_runs'])==population(study)
    return path,data


def check_profile_indices(indices,train,length,training):
    indices=np.asarray(indices)
    assert indices.ndim==1 and indices.size and indices.dtype.kind in 'iu','Integer vector required'
    assert np.all((indices>=0)&(indices<length)),'Profile index outside population'
    if training:assert train[indices].all(),'Held profile in training batch'
    return indices.astype(np.int64,copy=False)


class RepairedProfileCache(ProfileCache):
    def __init__(self,study,device='cpu'):
        folder=PROFILES/study;self.folder=folder;self.study=study;self.device=device
        campaign=read(REPORT/'LINEAGE_REPAIR_PROFILE_CACHES_V2.json')
        assert sha(folder/'RECEIPT.json')==campaign['sources'][str(folder/'RECEIPT.json')]
        self.receipt=read(folder/'RECEIPT.json');assert self.receipt['study']==study
        for p,h in self.receipt['sources'].items():assert sha(p)==h,p
        for name,h in self.receipt['artifacts'].items():assert sha(folder/name)==h,name
        self.allowed_runs=population(study);path,norm=normalizer(study)
        assert set(read(folder/'permitted_training_runs.json'))==self.allowed_runs
        self.profiles=read(folder/'profiles.json');self.rows=read(folder/'rows.json')
        self.panel_names=read(folder/'panel_names.json')
        self.train=np.load(folder/'train.npy',allow_pickle=False)
        self.weights=np.load(folder/'sampling_weight.npy',allow_pickle=False)
        self.arrays={p.stem:torch.as_tensor(np.load(p,allow_pickle=False),device=device)
            for p in folder.glob('*.npy') if p.stem not in {'train','sampling_weight'}}
        assert np.all(self.weights[~self.train]==0) and np.isclose(self.weights.sum(),1.)
        assert all(p['reference_run'] in self.allowed_runs for p,use in zip(self.profiles,self.train) if use)
        for r in read(folder/'training_reference_checks.json'):
            assert r['reference_run'] in self.allowed_runs and set(r['run_ids'])<=self.allowed_runs
        lengths=self.arrays['obs_time_valid'].long().sum(1);assert bool((lengths>0).all())
        at=torch.arange(len(lengths),device=device)
        self.last={k[4:]:v[at,lengths-1][:,None].contiguous() for k,v in self.arrays.items() if k.startswith('obs_')}
        self.source_freeze={str(folder/'RECEIPT.json'):sha(folder/'RECEIPT.json'),str(path):sha(path)}

    def batch(self,*args,**kwargs):
        raise RuntimeError('Repaired readers require explicit training_batch or evaluation_batch')

    def training_batch(self,indices,arm):
        ix=check_profile_indices(indices,self.train,len(self.profiles),True)
        obs,policies,targets,weight=ProfileCache.batch(self,ix,arm)
        index=torch.as_tensor(ix,device=self.device,dtype=torch.long)
        permitted=self.arrays['train_allowed'].index_select(0,index)&self.arrays['candidate_valid'].index_select(0,index)
        targets,policies,weight=restrict(targets,policies,weight,permitted)
        assert bool((weight.sum(-1)>0).all())
        return obs,policies,targets,weight

    def evaluation_batch(self,indices,arm):
        ix=check_profile_indices(indices,self.train,len(self.profiles),False)
        return ProfileCache.batch(self,ix,arm)

    def panel_mask(self,indices,panel):
        ix=check_profile_indices(indices,self.train,len(self.profiles),False)
        assert panel in self.panel_names
        index=torch.as_tensor(ix,device=self.device,dtype=torch.long)
        return self.arrays['panel_code'].index_select(0,index)==self.panel_names.index(panel)


class RepairedTrajectoryCache(TrajectoryCache):
    def __init__(self,study,*,role='train',verify=False):
        assert role in {'train','evaluation'}
        super().__init__(BULK/'trajectory_native_units_v1',verify=verify)
        self.study=study;self.role=role;self.allowed=population(study)
        path,norm=normalizer(study);identity=read(self.receipt['normalizer_path'])
        assert not identity['training_runs'] and identity['policy_observation_names']==norm['policy_observation_names']
        assert all(not any(v['mean']) and all(x==1 for x in v['std']) for v in identity['statistics'].values())
        assignments={r['run_id']:r for r in read(BASE/'candidate_runs.json')}
        self.rows=[{**r,'component_id':assignments[r['run_id']]['component_id'],
                    'split':assignments[r['run_id']]['split_candidate']} for r in self.rows]
        self.runs={r['run_id']:r for r in self.rows}
        self.normalization=norm['statistics'];raw=dict(self.arrays)
        for key in ['ego','actors','policy_obs']:self.arrays[key]=NormalizedField(key,raw,self.normalization)
        self.source_freeze={str(self.folder/'RECEIPT.json'):sha(self.folder/'RECEIPT.json'),
                            str(BASE/'candidate_runs.json'):sha(BASE/'candidate_runs.json'),str(path):sha(path)}

    def check(self,queries):
        assert len(queries)>0,'Empty trajectory query'
        for rid,q in queries:
            assert rid in self.runs,'Unknown trajectory'
            assert isinstance(q,(int,np.integer)) and not isinstance(q,bool),'Integer tick required'
            assert 0<=q<self.runs[rid]['length'],'Tick outside trajectory'
            if self.role=='train':assert rid in self.allowed,'Held trajectory in training'

    def history(self,queries,*args,**kwargs):
        self.check(queries);return super().history(queries,*args,**kwargs)

    def future(self,queries,*args,**kwargs):
        self.check(queries);return super().future(queries,*args,**kwargs)

    def generations(self,queries,*args,**kwargs):
        self.check(queries);return super().generations(queries,*args,**kwargs)
