"""Equal observed labels even when a causal imagined path cannot be completed.

Invalid generated geometry supplies neither a refuted label nor an observed-state
substitute. It removes only that path's imagined consistency term; the full
observed initial/successor supervision remains in every arm. Coverage is explicit.
"""
import torch

from . import course_factorial_loss_v1 as base
from . import course_factorial_bounds_v1 as bounds


def masked_imagination_target(target, valid):
    assert valid.dtype==torch.bool and valid.shape==(len(target['margin']),)
    out=dict(target)
    for name in ['margin_valid','classification_valid','upper_bound_valid']:
        out[name]=target[name]&valid[:,None]
    return out


def objective(arm,observed_prediction,observed_target,projection,pairs,
              successor_prediction,successor_target,imagined_prediction,imagined_valid,physical_loss,
              pair_weight=1.,consistency_weight=1.,variance_weight=.01):
    distance_on,consistency_on=base.ARMS[arm]
    target=masked_imagination_target(successor_target,imagined_valid)
    # Keep the unchanged observed objective and all observed successor labels.
    out=bounds.objective('O10' if distance_on else 'O00',observed_prediction,observed_target,
        projection,pairs,successor_prediction,successor_target,None,physical_loss,
        pair_weight,consistency_weight,variance_weight)
    if consistency_on:
        assert imagined_prediction is not None
        for value in imagined_prediction.values():
            if not bool(torch.isfinite(value).all()):
                raise ValueError('Nonfinite imagined readout is an optimization failure, not missing-geometry coverage')
        loss=base.supervised(imagined_prediction,target)
        upper=bounds.upper_loss(imagined_prediction,target)
        out['total']=out['total']+consistency_weight*(loss+upper)
        out['imagined_successor']=loss;out['imagined_upper_bound']=upper
    out.update(imagined_profiles_assigned=len(imagined_valid),
        imagined_profiles_complete=int(imagined_valid.sum()),
        imagined_profiles_invalid=int((~imagined_valid).sum()),
        imagined_numeric_entries=int(target['margin_valid'].sum()),
        imagined_classified_entries=int(target['classification_valid'].sum()),
        imagined_bound_entries=int(target['upper_bound_valid'].sum()),
        invalid_imagination_is_not_reference_refutation=True)
    return out
