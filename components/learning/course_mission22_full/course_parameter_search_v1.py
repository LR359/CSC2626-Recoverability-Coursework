"""TRAIN-derived policy boxes and public-history predictive search scoring.

This is observed-query posterior sampling, not action-conditioned imagination.
Physical reference outcomes are not accepted by this module.
"""
import copy
import gzip
import json
import numpy as np
import torch
from .common import sha
from .course_public_history_v1 import digest
from .course_teacher_scoring_v1 import validate_public
from .course_history_tensor_v1 import encode
from .course_tensor_encoder_v1 import batch,policy_vector
from .parameter_icem_v1 import array_digest


def fit_box(public,family,mode):
    assert public and all(q['split']=='train' for q in public)
    programs=[]
    for q in public:
        validate_public(q)
        if q['family']!=family:continue
        for c in q['candidates']:
            definition=c['program']['definition']
            if definition.get('family',definition.get('mode'))==mode:programs.append(c['program'])
    assert programs
    template=copy.deepcopy(min(programs,key=digest))
    definitions=[p['definition'].get('parameters',p['definition']) for p in programs]
    assert all(set(d)==set(definitions[0]) for d in definitions)
    names=[];lower=[];upper=[]
    for name in sorted(definitions[0]):
        values=[d[name] for d in definitions]
        if all(type(v) in (int,float) for v in values):
            assert np.isfinite(values).all()
            if min(values)<max(values):names.append(name);lower.append(min(values));upper.append(max(values))
        else:assert all(v==values[0] for v in values)
    assert names,'No varying TRAIN policy parameters'
    return dict(family=family,mode=mode,template=template,names=names,lower=lower,upper=upper,
        source_program_keys=sorted({digest(p) for p in programs}),
        scope='Coordinatewise TRAIN policy ranges; interpolated combinations require physical checking.')


def programs_from_points(box,points):
    points=np.asarray(points)
    assert points.ndim==2 and points.shape[1]==len(box['names']) and np.isfinite(points).all()
    assert np.all(points>=box['lower']) and np.all(points<=box['upper'])
    result=[]
    for point in points:
        program=copy.deepcopy(box['template']);definition=program['definition']
        params=definition.get('parameters',definition)
        for key,value in zip(box['names'],point):
            assert type(params[key]) in (int,float), 'Never interpolate categorical or Boolean controls'
            params[key]=float(value)
        assert np.isfinite(policy_vector(program)).all()
        result.append(program)
    return result


@torch.no_grad()
def posterior_features(model,history,keys):
    """Explicit common CPU-generated posterior noise; no future observations.

    Uses the existing observed-prefix recurrence with a deterministic prior
    advance and sampled posterior at each delivered frame. Each key is an
    independent complete observed-history latent draw, shared across proposals.
    """
    assert history['time_valid'].shape[0]==1 and bool(history['time_valid'].all())
    frames=model.frames(history);count=len(keys);steps=frames.shape[1]
    noise=np.stack([np.random.default_rng(int(key)).standard_normal((steps,model.latent)) for key in keys])
    noise=torch.as_tensor(noise,dtype=frames.dtype,device=frames.device)
    controls=history['dense'][...,model.incoming_indices]*model.incoming_scale+model.incoming_mean
    assert bool(history['dense_known'][...,model.incoming_indices].all())
    state=dict(h=frames.new_zeros((count,model.width)),z=frames.new_zeros((count,model.latent)))
    for i in range(steps):
        incoming=controls[0,i].expand(count,-1)
        advanced=model.transition(state,incoming[:,:3],incoming[:,3],False)[0] if i else state
        state=model.assimilate(advanced,frames[:,i].expand(count,-1),True,noise[:,i])[0]
    return model.state_feature(state)


class PublicParameterScorer:
    def __init__(self,model,query,box,normalizer):
        validate_public(query)
        assert query['family']==box['family'] and not model.training
        assert not any(p.grad is not None for p in model.parameters())
        self.model=model;self.query=query;self.box=box;self.calls=0;self.program_evaluations=0;self.sample_evaluations=0
        self.device=next(model.parameters()).device;self.keys=None;self.features=None
        h=query['history'];assert sha(h['path'])==h['sha256']
        with gzip.open(h['path'],'rt') as stream:cap=json.load(stream)
        assert digest(cap)==h['public_history_sha256'] and len(cap['records'])==h['ticks']
        self.history=batch([encode(cap)],normalizer,self.device)

    @torch.no_grad()
    def __call__(self,points,keys):
        assert len(keys) in (1,32)
        if self.keys is None:
            self.keys=keys.copy()
            self.features=(self.model.encode(self.history,sample=False)['features'] if len(keys)==1
                           else posterior_features(self.model,self.history,keys))
        else:assert np.array_equal(self.keys,keys)
        programs=programs_from_points(self.box,points)
        descriptors=np.stack([policy_vector(p,self.query['query_kind']=='successor') for p in programs])
        policies=torch.as_tensor(descriptors,device=self.device)[None].expand(len(keys),-1,-1)
        prediction=self.model.recovery(self.features,policies)['margin_mean']
        values=prediction.T.float().cpu().numpy().copy()  # materializes/synchronizes GPU work
        self.calls+=1;self.program_evaluations+=len(programs);self.sample_evaluations+=values.size
        assert values.shape==(len(programs),len(keys)) and np.isfinite(values).all()
        assert not any(p.grad is not None for p in self.model.parameters())
        return dict(values=values,valid=np.ones_like(values,dtype=bool))

    def receipt(self):
        return dict(mode='observed_history_mean' if len(self.keys)==1 else 'observed_history_posterior_samples',
            query=self.query['id'],history_key=self.query['history']['public_history_sha256'],
            calls=self.calls,program_evaluations=self.program_evaluations,sample_value_evaluations=self.sample_evaluations,
            common_sample_keys_sha256=array_digest(self.keys),future_frames=0,physical_reference_checks=0,
            action_conditioned_imagination=False)
