"""V3 joint objective with independent stochastic streams for matched experiments.

Every arm consumes identical observed labels and recorded physical futures. Only
distance and imagined-consistency terms differ. Distance covers initial AND
successor histories, paired only within the same initialization contract.
No architecture, optimizer, sampling budget or final experiment is registered here.
"""
import numpy as np
import torch

from .course_history_tensor_v1 import encode
from .course_tensor_encoder_v1 import batch,policy_vector,POLICY_DIM
from .course_profile_table_v1 import pairs
from .course_factorial_bounds_v1 import targets
from .course_factorial_loss_v1 import ARMS,profile_distance
from .course_factorial_coverage_v1 import objective as coverage_objective
from .course_physical_training_runtime_v1 import prepare as prepare_physical,objective as physical_objective
from .course_belief_rollout_v4 import rollout
from .course_public_history_v1 import digest
from .course_joint_randomness_v1 import stream


def policies(profiles,device='cpu'):
    width=max(len(p['entries']) for p in profiles)
    values=np.zeros((len(profiles),width,POLICY_DIM),np.float32)
    for i,p in enumerate(profiles):
        for j,entry in enumerate(p['entries']):
            values[i,j]=policy_vector(entry['program'],p['query_kind']=='successor')
    return torch.as_tensor(values,device=device)


def prepare(initial,successor,initial_capsules,successor_capsules,links,physical_examples,normalizer,device='cpu'):
    size=len(initial)
    assert size>0 and len(successor)==len(initial_capsules)==len(successor_capsules)==len(links)==size
    keys=[]
    for earlier,later,cap,later_cap,link in zip(initial,successor,initial_capsules,successor_capsules,links):
        assert earlier['split']==later['split']=='train','Joint gradients accept TRAIN only'
        assert earlier['query_kind']=='initial' and later['query_kind']=='successor'
        assert earlier['id']==link['initial_profile'] and later['id']==link['successor_profile']
        assert earlier['public_history_qualified'] and later['public_history_qualified']
        assert earlier['base_group']==later['base_group']==link['base_group']
        assert digest(cap)==earlier['history']['public_history_sha256']
        assert digest(later_cap)==later['history']['public_history_sha256']
        keys.append(link['same_initial_action_clock_key'])
    if len(set(keys))!=len(keys):
        raise ValueError('One-to-many initial/action/clock targets require an uncertainty-class objective; never select a hidden-world target')
    assert physical_examples and all(e['provenance']['split']=='train' for e in physical_examples)
    data=dict(initial_history=batch([encode(c) for c in initial_capsules],normalizer,device),
        successor_history=batch([encode(c) for c in successor_capsules],normalizer,device),
        initial_target=targets(initial,device),successor_target=targets(successor,device),
        initial_policies=policies(initial,device),successor_policies=policies(successor,device),
        initial_pairs=pairs(initial),successor_pairs=pairs(successor),
        physical=prepare_physical(physical_examples,normalizer,device)[:3],
        # Causal policy calls receive only these public capsules and executable
        # definitions. Observed later capsules and recorded controls stay outside.
        causal_inputs=[dict(capsule=cap,definition=link['initial_program']['program']['definition'],
                            steps=link['rollout_steps'],rng_identity=link['same_initial_action_clock_key']) for cap,link in zip(initial_capsules,links)])
    return data


def combine_distances(initial_value,initial_count,successor_value,successor_count):
    count=initial_count+successor_count
    return (initial_value*initial_count+successor_value*successor_count)/max(count,1)


def objective(model,data,normalizer,arm,*,sample=False,pair_weight=1.,consistency_weight=1.,variance_weight=.01,fit_seed=11,update_index=0):
    assert arm in ARMS
    with stream(model,fit_seed,update_index,'initial_history'):
        observed=model.encode(data['initial_history'],sample=sample)
    with stream(model,fit_seed,update_index,'successor_history'):
        later=model.encode(data['successor_history'],sample=sample)
    first=model.recovery(observed['features'],data['initial_policies'])
    second=model.recovery(later['features'],data['successor_policies'])
    with stream(model,fit_seed,update_index,'physical'):
        physical=physical_objective(model,*data['physical'],sample=sample)
    predicted=[];valid=[];records=[]
    for i,query in enumerate(data['causal_inputs']):
        with stream(model,fit_seed,update_index,'causal_path',query['rng_identity']):
            result=rollout(model,query['capsule'],query['definition'],normalizer,query['steps'],sample=sample)
        complete=result['status']=='COMPLETE_GENERATED_BELIEF_PATH' and result['valid_steps']==query['steps']
        valid.append(complete)
        prediction=(model.recovery(result['features'][:,-1],data['successor_policies'][i:i+1]) if complete
                    else {k:torch.zeros_like(v[i:i+1]) for k,v in second.items()})
        predicted.append(prediction)
        records.append(dict(status=result['status'],valid_steps=result['valid_steps'],
            requested_steps=result['requested_steps'],invalid=result['invalid']))
    imagined={k:torch.cat([p[k] for p in predicted]) for k in second}
    complete=torch.tensor(valid,device=first['margin_mean'].device,dtype=torch.bool)
    result=coverage_objective(arm,first,data['initial_target'],observed['projection'],data['initial_pairs'],
        second,data['successor_target'],imagined,complete,physical['total'],
        pair_weight,consistency_weight,variance_weight)
    # Extend the distance term to all observed query types. Never pair an
    # initial policy with a differently initialized successor merely by name.
    initial_distance,initial_count=profile_distance(observed['projection'],data['initial_target'],data['initial_pairs'])
    successor_distance,successor_count=profile_distance(later['projection'],data['successor_target'],data['successor_pairs'])
    distance=combine_distances(initial_distance,initial_count,successor_distance,successor_count)
    if ARMS[arm][0]:
        result['total']=result['total']+pair_weight*(distance-result['pair'])
        result['pair']=distance
    result.update(initial_pair_diagnostic=initial_distance,successor_pair_diagnostic=successor_distance,
        initial_pairs_with_labels=initial_count,successor_pairs_with_labels=successor_count,
        all_pairs_with_labels=initial_count+successor_count,
        physical_total=physical['total'],physical_prior=physical['prior'],physical_posterior=physical['posterior'],
        physical_future_ticks=int(data['physical'][0]['transition_valid'].sum()))
    if not bool(torch.isfinite(result['total'])):raise ValueError('Nonfinite joint course objective')
    return result,records
