"""Recovery-profile objectives shared by observed and imagined representations."""
import torch
from torch.nn import functional as F


def profile_targets(margins, resolved, left, right):
    """Distances use only entries independently qualified in both profiles.

    Candidate descriptors/order must be aligned by the data loader, before this
    function. Unknown entries never become numerical zero targets.
    """
    common=resolved[left]&resolved[right]
    valid=common.any(-1)
    distance=(margins[left]-margins[right]).abs().masked_fill(~common,-torch.inf).amax(-1)
    return distance[valid],valid


def profile_distance_loss(projection, states, margins, resolved, left, right):
    targets,valid=profile_targets(margins,resolved,left,right)
    if not valid.any():return states.sum()*0
    first=projection(states[left[valid]]);second=projection(states[right[valid]])
    return (torch.linalg.vector_norm(first-second,dim=-1)-targets).square().mean()


def margin_loss(predictions,targets,resolved):
    if not resolved.any():return predictions.sum()*0
    return F.smooth_l1_loss(predictions[resolved],targets[resolved])


def successor_losses(model,actual,imagined,descriptors,margins,resolved,pairs):
    """Return separate terms so a factorial comparison can switch only one.

    Actual and imagined states represent the same declared query/horizon; both
    heads see exactly the same candidate descriptors and independent labels.
    This function accepts no recorded future states as model inputs.
    """
    n,k=descriptors.shape[:2]
    actual_prediction=model.margin(actual[:,None,:].expand(-1,k,-1),descriptors)
    imagined_prediction=model.margin(imagined[:,None,:].expand(-1,k,-1),descriptors)
    left,right=pairs[:,0],pairs[:,1]
    return dict(actual_margin=margin_loss(actual_prediction,margins,resolved),
        imagined_margin=margin_loss(imagined_prediction,margins,resolved),
        actual_profile=profile_distance_loss(model.projection,actual,margins,resolved,left,right),
        imagined_profile=profile_distance_loss(model.projection,imagined,margins,resolved,left,right))
