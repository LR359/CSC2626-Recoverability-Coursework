"""Preserve the anchored model's public query state in posterior search features.

Version 1 remains frozen with its failed posterior qualification. Only the anchor
attachment is repaired; proposals, scores, native encoder and budgets are unchanged.
"""
import numpy as np
import torch
from . import course_parameter_search_v1 as prior
from .course_parameter_search_v1 import fit_box,programs_from_points


@torch.no_grad()
def posterior_features(model,history,keys):
    # The native anchored encoder attaches the final observed state only after
    # recurrent assimilation. Its learned channels do not depend on the anchor.
    sampled=prior.posterior_features(model,history,keys)
    native=model.encode(history,sample=False)['features']
    assert sampled.shape==(len(keys),model.feature_width)
    assert native.shape==(1,model.feature_width) and model.feature_width>model.width
    return torch.cat([sampled[:,:model.width],native[:,model.width:].expand(len(keys),-1)],dim=-1)


class PublicParameterScorer(prior.PublicParameterScorer):
    @torch.no_grad()
    def __call__(self,points,keys):
        if self.keys is None and len(keys)==32:
            self.features=posterior_features(self.model,self.history,keys)
            self.keys=keys.copy()
        return super().__call__(points,keys)

    def receipt(self):
        result=super().receipt()
        result['public_anchor_source']='Original native encoder on the identical delivered public history'
        return result
