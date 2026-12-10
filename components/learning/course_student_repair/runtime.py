"""Explicit TRAIN affine transform avoids cancellation from folding large offsets."""
import numpy as np
from course_selector.runtime import NumpySelector

class StandardizedSelector(NumpySelector):
    def __init__(self,path):
        super().__init__(path)
        self.mean=self.w.get('input_mean',np.zeros(100,np.float32))
        self.scale=self.w.get('input_scale',np.ones(100,np.float32))
        assert np.all(self.scale>0)
    def step(self,x):
        return super().step((np.asarray(x,np.float32)-self.mean)/self.scale)

def probabilities(path,x,head):
    model=StandardizedSelector(path)
    for row in x:p=model.step(row)
    if head==1:
        v=model.w['successor_head.weight']@model.hidden+model.w['successor_head.bias'];p=np.exp(v-v.max());p/=p.sum()
    return p
