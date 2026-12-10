"""Deterministic DEVELOPMENT recovery readouts and causal/no-propagation contrast.

This is an evaluation primitive, not a model-selection or acceptance-calibration
registration. It always accounts for every supplied profile and causal link.
"""
import torch

from .course_joint_factorial_runtime_v3 import policies
from .course_belief_rollout_v7 import rollout
from .course_recovery_evaluation_metrics_v1 import entries,grouped


def numbers(prediction):
    return {k:v.detach().float().cpu().reshape(-1).tolist() for k,v in prediction.items()}


@torch.no_grad()
def evaluate_all(models,reader,normalizer,acceptance):
    assert set(models)=={p['family'] for p in reader.table['profiles']}
    if any(model.training for model in models.values()):raise ValueError('Recovery evaluation requires model.eval()')
    rows=[];states={};paths=[]
    for i,p in enumerate(reader.table['profiles']):
        model=models[p['family']];device=next(model.parameters()).device
        prediction=None
        if p['public_history_qualified']:
            history,descriptors=reader.observed_inputs([i],normalizer,device)
            features=model.encode(history,sample=False)['features']
            prediction=numbers(model.recovery(features,descriptors))
            if p['query_kind']=='initial':states[i]=features
        rows.extend(entries(p,prediction,mode='observed_'+p['query_kind'],assignment=p['id'],acceptance=acceptance))
    for i,link in enumerate(reader.linked['links']):
        model=models[link['family']];device=next(model.parameters()).device
        later=reader.table['profiles'][link['successor_profile_index']]
        assert later['split']=='development' and later['public_history_qualified']
        assert link['initial_profile_index'] in states
        descriptors=policies([later],device)
        # Fixed initial features, queried with the very same successor policy
        # descriptors. No observed successor feature or oracle action enters.
        unchanged=numbers(model.recovery(states[link['initial_profile_index']],descriptors))
        assignment='link/'+str(i)+'/'+link['successor_profile']
        rows.extend(entries(later,unchanged,mode='no_propagation',assignment=assignment,acceptance=acceptance))
        query=reader.causal_inputs([i])[0]
        result=rollout(model,query['capsule'],query['definition'],normalizer,query['steps'],sample=False)
        complete=result['status']=='COMPLETE_GENERATED_BELIEF_PATH' and result['valid_steps']==query['steps']
        imagined=numbers(model.recovery(result['features'][:,-1],descriptors)) if complete else None
        rows.extend(entries(later,imagined,mode='imagined_successor',assignment=assignment,acceptance=acceptance))
        paths.append(dict(assignment=assignment,family=link['family'],base_group=link['base_group'],
            status=result['status'],complete=complete,requested_steps=query['steps'],valid_steps=result['valid_steps'],
            invalid=result['invalid'],prefix_errors=result['prefix_errors']))
    reader.verify()
    profile_entries=sum(len(p['entries']) for p in reader.table['profiles'])
    linked_entries=sum(len(reader.table['profiles'][l['successor_profile_index']]['entries']) for l in reader.linked['links'])
    assert len(rows)==profile_entries+2*linked_entries
    assert not any(p.grad is not None for model in models.values() for p in model.parameters()),'Evaluation must not carry optimizer gradients'
    return dict(status='COMPLETE_SUPPLIED_DEVELOPMENT_RECOVERY_EVALUATION',rows=rows,metrics=grouped(rows),paths=paths,
        supplied_profiles=len(reader.table['profiles']),supplied_links=len(reader.linked['links']),
        omitted_reference_profiles=reader.linked['omitted'],one_to_many_groups=reader.linked['one_to_many_groups'],
        complete_development_accounting=reader.complete,acceptance=dict(acceptance),
        training_performed=False,selection_performed=False,confirmation_accessed=False,scientific_fit_credit=0,
        scope='Deterministic latent-mean recovery diagnostics. No-propagation uses unchanged initial features with successor-bound policy descriptors. Observed-successor inference is diagnostic access to actual observations, not a causal prediction. Invalid paths retain their full assignment denominator. Stochastic uncertainty and prospective model/threshold selection are separate requirements.')
