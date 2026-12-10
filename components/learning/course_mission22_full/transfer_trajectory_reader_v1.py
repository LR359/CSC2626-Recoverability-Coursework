"""Role-aware trajectory windows with exact per-protocol TRAIN normalization.

One native-unit cache backs all protocols. No inversion of the archive normalizer
or transductive fitted statistics enters an exclusion experiment.
"""
import numpy as np

from .common import BULK,sha
from .course_core_preflight import read
from .trajectory_batches import TrajectoryCache
from .trajectory_native_units_v1 import OUT
from .program_sampling import current_training_runs
from .transfer_neural_data_v3 import STUDIES


class NormalizedField:
    def __init__(self,key,raw,statistics):
        self.key=key;self.raw=raw
        self.mean=np.asarray(statistics[key]['mean'],np.float32)
        self.std=np.asarray(statistics[key]['std'],np.float32)

    def __getitem__(self,index):
        value=np.asarray(self.raw[self.key][index]);mask=np.ones(value.shape,bool)
        if self.key=='ego':
            mask[...,5:9]=value[...,9,None]>.5
            mask[...,10:19]=value[...,19:28]>.5
            mask[...,28]=value[...,29]>.5
            mask[...,30]=value[...,31]>.5
        elif self.key=='actors':
            mask[...,:7]=np.asarray(self.raw['actor_visible'][index])[...,None]
            mask[...,9]=value[...,10]>.5
        elif self.key=='policy_obs':mask=np.asarray(self.raw['policy_obs_valid'][index],bool)
        else:raise ValueError(self.key)
        return np.where(mask,(value-self.mean)/self.std,0).astype(np.float32)


class TransferTrajectoryCache(TrajectoryCache):
    def __init__(self,study,*,role='train',verify=False):
        assert study in STUDIES and role in ['train','evaluation']
        super().__init__(OUT,verify=verify)
        self.study=study;self.role=role;self.allowed,_=current_training_runs(study)
        path=BULK/'normalization_v1'/(study+'.json');normalizer=read(path)
        assert set(normalizer['training_runs'])==self.allowed
        identity=read(self.receipt['normalizer_path'])
        assert normalizer['policy_observation_names']==identity['policy_observation_names']
        assert all(not any(s['mean']) and all(x==1 for x in s['std']) for s in identity['statistics'].values())
        assert not identity['training_runs']
        self.normalization=normalizer['statistics'];raw=dict(self.arrays)
        for key in ['ego','actors','policy_obs']:self.arrays[key]=NormalizedField(key,raw,self.normalization)
        self.source_freeze={str(OUT/'RECEIPT.json'):sha(OUT/'RECEIPT.json'),str(path):sha(path)}

    def check(self,queries):
        assert queries
        assert all(rid in self.runs for rid,q in queries)
        if self.role=='train':assert all(rid in self.allowed for rid,q in queries),'Held trajectory in training'

    def history(self,queries,*args,**kwargs):
        self.check(queries);return super().history(queries,*args,**kwargs)

    def future(self,queries,*args,**kwargs):
        self.check(queries);return super().future(queries,*args,**kwargs)

    def generations(self,queries,*args,**kwargs):
        self.check(queries);return super().generations(queries,*args,**kwargs)
