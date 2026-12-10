"""V2 inference cache for policy-parameter causal successor profiles.

Only the observed initial history and executable policy definitions are inputs.
No recorded successor, hidden world, reference label or future control is read.
"""
import copy
import gzip
import json
import numpy as np
import torch
from .common import sha
from .course_public_history_v1 import digest
from .course_teacher_scoring_v1 import validate_public,HEADS
from .course_parameter_search_v2 import programs_from_points
from .course_tensor_encoder_v1 import policy_vector
from .course_cached_belief_rollout_v1 import rollout
from .observed_prefix_cache_v1 import ObservedPrefixCache


class CausalParameterProfiles:
    def __init__(self,model,query,box,successor_candidates,normalizer,steps):
        validate_public(query)
        assert query['query_kind']=='initial', 'Successor search needs its separately bound prefix program'
        assert query['family']==box['family'] and query['split']=='train'
        assert not model.training and not any(p.grad is not None for p in model.parameters())
        assert type(steps) is int and steps>0
        assert successor_candidates and len({c['name'] for c in successor_candidates})==len(successor_candidates)
        for c in successor_candidates:
            assert set(c)=={'name','program','program_key'} and digest(c['program'])==c['program_key']
        self.model=model;self.query=copy.deepcopy(query);self.box=copy.deepcopy(box)
        self.candidates=copy.deepcopy(successor_candidates);self.normalizer=normalizer;self.steps=steps
        h=query['history'];assert sha(h['path'])==h['sha256']
        with gzip.open(h['path'],'rt') as f:self.capsule=json.load(f)
        assert digest(self.capsule)==h['public_history_sha256'] and len(self.capsule['records'])==h['ticks']
        dt=self.capsule['controller_constants']['dt']
        assert h['query_s']+steps*dt<=self.capsule['public_task']['horizon_end_s']+1.e-8
        self.cache=ObservedPrefixCache(model,self.capsule,normalizer)
        self.device=next(model.parameters()).device
        self.descriptors=torch.as_tensor(np.stack([policy_vector(c['program'],True) for c in successor_candidates]),device=self.device)[None]

    @torch.no_grad()
    def evaluate(self,points,sample_keys,*,progress=None):
        keys=np.asarray(sample_keys)
        assert keys.ndim==1 and keys.dtype==np.int64 and len(keys) in (1,32)
        assert np.all(keys>=0) and len(set(keys.tolist()))==len(keys)
        programs=programs_from_points(self.box,points);sample=len(keys)==32
        shape=(len(programs),len(keys),len(self.candidates))
        predictions={name:np.full(shape,np.nan,dtype=np.float32) for name in HEADS}
        valid=np.zeros(shape[:2],dtype=bool);paths=[]
        indices=[self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type=='cuda' else []
        assert self.device.type in ('cpu','cuda')
        original=digest(self.capsule)
        for proposal,program in enumerate(programs):
            for sample_index,key in enumerate(keys):
                # Reset to the same registered stochastic stream for each
                # proposal; this never advances the caller's RNG state.
                with torch.random.fork_rng(devices=indices):
                    torch.random.default_generator.manual_seed(int(key))
                    for index in indices:torch.cuda.default_generators[index].manual_seed(int(key))
                    path=rollout(self.model,self.capsule,program['definition'],self.normalizer,self.steps,cache=self.cache,sample=sample)
                complete=path['status']=='COMPLETE_GENERATED_BELIEF_PATH' and path['valid_steps']==self.steps
                assert 0<=path['valid_steps']<=self.steps and len(path['records'])==path['valid_steps']
                assert path['requested_steps']==self.steps and max(path['prefix_errors'].values())<=1.e-9
                assert (path['invalid'] is None)==complete
                if complete:
                    values=self.model.recovery(path['features'][:,-1],self.descriptors)
                    assert set(values)==HEADS
                    for name,value in values.items():
                        array=value[0].float().cpu().numpy()
                        assert array.shape==(len(self.candidates),) and np.isfinite(array).all()
                        predictions[name][proposal,sample_index]=array
                    valid[proposal,sample_index]=True
                feature=path['features'].detach().float().cpu().numpy()
                record=dict(proposal=proposal,sample_index=sample_index,sample_key=int(key),
                    program_key=digest(program),status=path['status'],requested_steps=self.steps,
                    valid_steps=path['valid_steps'],invalid=path['invalid'],prefix_errors=path['prefix_errors'],
                    binding=path['binding'],generated_tracks=path['generated_tracks'],records=path['records'],
                    features=feature,valid_for_successor_readout=complete)
                paths.append(record)
            if progress is not None:progress(dict(completed_proposals=proposal+1,requested_proposals=len(programs),
                completed_path_requests=len(paths),completed_paths=int(valid.sum()),
                requested_steps=len(paths)*self.steps,valid_steps=sum(p['valid_steps'] for p in paths)))
        assert digest(self.capsule)==original
        return dict(predictions=predictions,valid=valid,paths=paths,programs=programs,
            history_key=original,successor_program_keys={c['name']:c['program_key'] for c in self.candidates},
            samples_per_proposal=len(keys),proposal_evaluations=len(programs),path_requests=len(paths),
            completed_paths=int(valid.sum()),requested_steps=len(paths)*self.steps,
            valid_steps=sum(p['valid_steps'] for p in paths),physical_reference_checks=0,
            physical_executions=0,training_release=False)


def engineering_maximum(result):
    """API fixture reduction, not a released production selection objective.

    It measures the largest predicted successor margin within the common bank.
    It does not check prefix constraint violations or establish physical support.
    """
    values=np.max(result['predictions']['margin_mean'],axis=-1)
    assert values.shape==result['valid'].shape
    assert np.isfinite(values[result['valid']]).all()
    return dict(values=values,valid=result['valid'].copy())
