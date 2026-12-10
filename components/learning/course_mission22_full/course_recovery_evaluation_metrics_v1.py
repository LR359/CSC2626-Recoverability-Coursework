"""Recovery metrics with explicit unresolved-reference and invalid-path coverage.

Acceptance is a supplied, frozen head/threshold rule. This module never chooses
a threshold, relabels unknowns, or treats invalid imagination as a refuted truth.
"""
import collections
import math


def divide(a,b):return a/b if b else None


def sigmoid(x):
    return 1/(1+math.exp(-x)) if x>=0 else math.exp(x)/(1+math.exp(x))


def entries(profile,prediction,*,mode,assignment,acceptance):
    assert acceptance['head'] in ['support_logits','margin_mean']
    assert math.isfinite(acceptance['threshold'])
    assert profile['split']=='development'
    rows=[]
    if prediction is not None:
        assert set(prediction)=={'margin_mean','margin_log_std','support_logits'}
        assert all(len(v)==len(profile['entries']) and all(math.isfinite(x) for x in v) for v in prediction.values())
    for i,e in enumerate(profile['entries']):
        assert e['status'] in ['SUPPORTED','REFUTED','UNRESOLVED']
        assert e['classification_valid']==(e['status']!='UNRESOLVED')
        numeric=e['margin_valid'] and profile['public_history_qualified']
        if numeric:assert e['margin'] is not None and math.isfinite(e['margin'])
        valid=prediction is not None
        value={k:v[i] for k,v in prediction.items()} if valid else None
        rows.append(dict(family=profile['family'],base_group=profile['base_group'],profile=profile['id'],
            mode=mode,assignment=assignment,program_key=e['program_key'],policy_name=e['policy_name'],
            reference_status=e['status'],reference_classified=e['classification_valid'] and profile['public_history_qualified'],
            reference_numeric=numeric,reference_margin=e['margin'] if numeric else None,
            reference_upper_bound=e.get('observed_upper_bound') if not numeric and profile['public_history_qualified'] else None,
            prediction_valid=valid,prediction=value,
            accepted=valid and value[acceptance['head']]>=acceptance['threshold']))
    return rows


def summary(rows):
    assert rows
    keys=[(r['assignment'],r['program_key']) for r in rows]
    assert len(keys)==len(set(keys)),'Repeated assignments would change the denominator'
    classified=[r for r in rows if r['reference_classified']]
    supported=[r for r in classified if r['reference_status']=='SUPPORTED']
    refuted=[r for r in classified if r['reference_status']=='REFUTED']
    accepted=[r for r in rows if r['accepted']]
    resolved_accepted=[r for r in accepted if r['reference_classified']]
    false_accepted=[r for r in resolved_accepted if r['reference_status']=='REFUTED']
    numeric=[r for r in rows if r['reference_numeric']]
    predicted_numeric=[r for r in numeric if r['prediction_valid']]
    predicted_classified=[r for r in classified if r['prediction_valid']]
    errors=[abs(r['prediction']['margin_mean']-r['reference_margin']) for r in predicted_numeric]
    brier=[(sigmoid(r['prediction']['support_logits'])-float(r['reference_status']=='SUPPORTED'))**2 for r in predicted_classified]
    bounds=[r for r in rows if r['prediction_valid'] and r['reference_upper_bound'] is not None]
    return dict(assigned_entries=len(rows),valid_predictions=sum(r['prediction_valid'] for r in rows),
        invalid_predictions=sum(not r['prediction_valid'] for r in rows),classified_reference_entries=len(classified),
        unclassified_reference_entries=len(rows)-len(classified),supported_reference_entries=len(supported),
        refuted_reference_entries=len(refuted),numeric_reference_entries=len(numeric),scored_numeric_entries=len(predicted_numeric),
        accepted_entries=len(accepted),accepted_resolved_entries=len(resolved_accepted),
        accepted_unclassified_entries=len(accepted)-len(resolved_accepted),false_admitted_entries=len(false_accepted),
        retained_supported_entries=sum(r['accepted'] for r in supported),
        prediction_coverage=divide(sum(r['prediction_valid'] for r in rows),len(rows)),
        numeric_prediction_coverage=divide(len(predicted_numeric),len(numeric)),
        false_admission_among_accepted_resolved=divide(len(false_accepted),len(resolved_accepted)),
        accepted_unclassified_fraction=divide(len(accepted)-len(resolved_accepted),len(accepted)),
        feasible_action_retention=divide(sum(r['accepted'] for r in supported),len(supported)),
        refuted_action_admission=divide(len(false_accepted),len(refuted)),
        margin_mae_conditional_on_valid_prediction=divide(math.fsum(errors),len(errors)),
        margin_rmse_conditional_on_valid_prediction=(math.sqrt(math.fsum(x*x for x in errors)/len(errors)) if errors else None),
        support_brier_conditional_on_valid_prediction=divide(math.fsum(brier),len(brier)),
        partial_bound_predictions=len(bounds),
        partial_bound_mean_positive_violation=divide(math.fsum(max(0.,r['prediction']['margin_mean']-r['reference_upper_bound']) for r in bounds),len(bounds)))


def grouped(rows):
    """Every mode/family keeps its own denominator and independent group unit."""
    blocks=collections.defaultdict(list)
    for row in rows:blocks[(row['mode'],row['family'])].append(row)
    result=[]
    rates=['prediction_coverage','numeric_prediction_coverage','false_admission_among_accepted_resolved',
        'accepted_unclassified_fraction','feasible_action_retention','refuted_action_admission',
        'margin_mae_conditional_on_valid_prediction','margin_rmse_conditional_on_valid_prediction',
        'support_brier_conditional_on_valid_prediction','partial_bound_mean_positive_violation']
    for (mode,family),members in sorted(blocks.items()):
        by=collections.defaultdict(list)
        for row in members:by[row['base_group']].append(row)
        groups={g:summary(v) for g,v in sorted(by.items())}
        macro={}
        for key in rates:
            values=[s[key] for s in groups.values() if s[key] is not None]
            macro[key]=dict(mean=divide(math.fsum(values),len(values)),defined_groups=len(values),assigned_groups=len(groups))
        result.append(dict(mode=mode,family=family,micro=summary(members),groups=groups,group_macro=macro))
    return result
