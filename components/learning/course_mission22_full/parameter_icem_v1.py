"""Fixed-budget iCEM adaptation for bounded causal-policy parameters.

Clipped Gaussian sampling, retained elites and an evaluated final mean; no
temporal noise or shifted action sequences across unrelated policy parameters.
Every retained proposal is re-evaluated and charged. No physical reference input.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
import math
import time
import numpy as np


@dataclass(frozen=True)
class SearchConfig:
    iterations: int = 4
    population: int = 256
    elites: int = 32
    retained_elites: int = 10
    momentum: float = .1
    initial_std_fraction: float = .5
    minimum_std_fraction: float = .01
    samples: int = 1

    def validate(self):
        assert self.iterations==4 and self.population==256, 'Preserve the registered 1,024 proposal budget'
        assert type(self.elites) is int and 2<=self.elites<self.population
        assert type(self.retained_elites) is int and 0<=self.retained_elites<=self.elites
        assert self.samples in (1,32) and type(self.samples) is int
        assert math.isfinite(self.momentum) and 0<=self.momentum<1
        assert math.isfinite(self.minimum_std_fraction) and math.isfinite(self.initial_std_fraction)
        assert 0<self.minimum_std_fraction<=self.initial_std_fraction<=1


def array_digest(value):
    value=np.ascontiguousarray(value)
    h=hashlib.sha256()
    h.update(json.dumps([value.dtype.str,list(value.shape)],separators=(',',':')).encode())
    h.update(value.tobytes());return h.hexdigest()


def random_inputs(seed,dimensions,config):
    config.validate()
    assert type(seed) is int and 0<=seed<2**63 and type(dimensions) is int and dimensions>0
    # CPU-generated common random inputs are identical for every model/device.
    rng=np.random.default_rng(seed)
    noise=rng.standard_normal((config.iterations,config.population,dimensions))
    sample_keys=rng.integers(0,2**63-1,size=config.samples,dtype=np.int64)
    assert len(set(sample_keys.tolist()))==config.samples
    return noise,sample_keys


def search(lower,upper,score,*,seed,config=SearchConfig()):
    """Maximize a predictive sample mean; return an evaluated proposal or abstain.

    score(points, sample_keys) must evaluate all N x S requests and return float
    values and a Boolean validity mask of that shape. It must synchronize any
    accelerator work before returning; score time is measured around the call.
    All S predictions must be valid for a proposal to enter the elite set.
    Keys are common across proposals and iterations. They are model-randomness
    seeds, never hidden-world reference labels. No inference threshold is chosen.
    """
    config.validate();lower=np.asarray(lower,dtype=np.float64);upper=np.asarray(upper,dtype=np.float64)
    assert lower.ndim==upper.ndim==1 and lower.shape==upper.shape and len(lower)>0
    assert np.isfinite(lower).all() and np.isfinite(upper).all() and np.all(lower<upper)
    noise,keys=random_inputs(seed,len(lower),config)
    mean=(lower+upper)/2.;width=upper-lower;std=width*config.initial_std_fraction
    retained=np.empty((0,len(lower)),dtype=np.float64);records=[];best=None;started=time.monotonic()
    for iteration in range(config.iterations):
        mean_before=mean.copy();std_before=std.copy()
        population=np.clip(mean+noise[iteration]*std,lower,upper)
        count=len(retained)
        if count:population[-count:]=retained
        if iteration==config.iterations-1:population[0]=mean
        expected=population.copy();key_copy=keys.copy();before=time.monotonic()
        output=score(population.copy(),key_copy)
        elapsed=time.monotonic()-before
        assert np.array_equal(key_copy,keys), 'Scorer mutated common sample keys'
        assert set(output)=={'values','valid'}, 'Scores must be separated from reference outcomes'
        values=np.asarray(output['values']);valid=np.asarray(output['valid'])
        assert values.dtype.kind=='f' and valid.dtype==np.bool_
        assert values.shape==valid.shape==(config.population,config.samples)
        assert np.isfinite(values[valid]).all(), 'Nonfinite value marked valid'
        usable=valid.all(axis=1)
        aggregate=np.full(config.population,-np.inf,dtype=np.float64)
        aggregate[usable]=values[usable].mean(axis=1,dtype=np.float64)
        assert np.isfinite(aggregate[usable]).all()
        indices=np.flatnonzero(usable)
        ranked=indices[np.argsort(-aggregate[indices],kind='stable')]
        elite_indices=ranked[:config.elites]
        if len(ranked):
            index=int(ranked[0]);candidate=dict(iteration=iteration,index=index,value=float(aggregate[index]),parameters=expected[index].copy())
            if best is None or candidate['value']>best['value']:best=candidate
            elites=expected[elite_indices]
            mean=config.momentum*mean+(1-config.momentum)*elites.mean(axis=0)
            std=np.maximum(config.momentum*std+(1-config.momentum)*elites.std(axis=0),width*config.minimum_std_fraction)
            retained=elites[:config.retained_elites].copy()
        else:
            # Preserve the distribution and all-invalid record. No invented
            # conservative success and no outcome-dependent budget shortening.
            retained=np.empty((0,len(lower)),dtype=np.float64)
        records.append(dict(iteration=iteration,population=expected,values=values.copy(),valid=valid.copy(),
            aggregate=aggregate,elite_indices=elite_indices,mean_before=mean_before,std_before=std_before,
            mean_after=mean.copy(),std_after=std.copy(),retained_evaluations=count,
            scored_proposals=config.population,sample_value_evaluations=config.population*config.samples,
            usable_proposals=int(usable.sum()),score_wall_s=elapsed))
    summary=dict(status='PREDICTED_BEST_ONLY' if best is not None else 'ABSTAIN_ALL_PREDICTIONS_INVALID',
        configuration=asdict(config),seed=seed,dimensions=len(lower),proposal_evaluations=config.population*config.iterations,
        sample_value_evaluations=config.population*config.iterations*config.samples,
        scoring_batches=config.iterations,retained_proposal_evaluations=sum(r['retained_evaluations'] for r in records),
        usable_proposal_evaluations=sum(r['usable_proposals'] for r in records),
        distinct_parameter_vectors=len({p.tobytes() for r in records for p in r['population']}),
        common_noise_sha256=array_digest(noise),common_sample_keys_sha256=array_digest(keys),
        initial_population_sha256=array_digest(records[0]['population']),
        selected=None if best is None else dict(iteration=best['iteration'],index=best['index'],
            predictive_value=best['value'],parameters=best['parameters'].tolist()),
        physical_reference_checks=0,physical_executions=0,recovery_support_claim=False,
        score_wall_s=sum(r['score_wall_s'] for r in records),total_wall_s=time.monotonic()-started)
    return dict(summary=summary,records=records,sample_keys=keys)
