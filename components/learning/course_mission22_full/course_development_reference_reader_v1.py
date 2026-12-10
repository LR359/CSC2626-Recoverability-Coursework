"""Strict development-only public queries and separately requested references."""
import copy
import gzip
import json

from .common import sha
from .course_core_preflight import read
from .course_development_profiles_v1 import OUT
from .course_public_history_v1 import digest
from .course_history_tensor_v1 import encode
from .course_tensor_encoder_v1 import batch
from .course_joint_factorial_runtime_v3 import policies
from .course_factorial_bounds_v1 import targets


class DevelopmentReferences:
    def __init__(self,snapshot='full01',*,engineering_partial=False):
        assert snapshot and all(c.isalnum() or c in '-_' for c in snapshot)
        table=OUT/(snapshot+'.json');links=OUT/(snapshot+'_links.json')
        self.table=read(table);self.linked=read(links)
        assert all(p['split']=='development' for p in self.table['profiles'])
        assert self.table['training_use_prohibited'] and self.linked['training_use_prohibited']
        assert not self.table['confirmation_accessed'] and not self.linked['confirmation_accessed']
        self.complete=self.table['status']=='COMPLETE_DEVELOPMENT_REFERENCE_ACCOUNTING'
        if not engineering_partial:
            assert self.complete and not any(self.table['pending'].values()),'Partial data cannot release selection'
        self.freeze={str(table):sha(table),str(links):sha(links)}
        for source in [self.table,self.linked]:
            for path,h in source['sources'].items():
                assert sha(path)==h,path
                self.freeze[path]=h
        self.engineering_partial=engineering_partial

    def verify(self):
        for path,h in self.freeze.items():assert sha(path)==h,path

    def history(self,index):
        p=self.table['profiles'][index]
        assert p['split']=='development' and p['public_history_qualified'] and p['history']
        h=p['history'];assert sha(h['path'])==h['sha256']
        with gzip.open(h['path'],'rt') as f:cap=json.load(f)
        assert digest(cap)==h['public_history_sha256']
        return cap

    def observed_inputs(self,indices,normalizer,device='cpu'):
        """Histories and executable descriptors only; no recovery target reads."""
        profiles=[self.table['profiles'][i] for i in indices]
        return batch([encode(self.history(i)) for i in indices],normalizer,device),policies(profiles,device)

    def causal_inputs(self,indices):
        result=[]
        for i in indices:
            link=self.linked['links'][i]
            result.append(dict(capsule=self.history(link['initial_profile_index']),
                definition=copy.deepcopy(link['initial_program']['program']['definition']),
                steps=link['rollout_steps'],rng_identity=link['same_initial_action_clock_key']))
        return result

    def reference_targets(self,indices,device='cpu'):
        """Explicit evaluation target access; never called by causal_inputs."""
        return targets([self.table['profiles'][i] for i in indices],device)
