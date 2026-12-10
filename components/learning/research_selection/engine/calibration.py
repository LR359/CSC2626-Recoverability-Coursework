"""CALIBRATION-only retained-support operating points, without probability claims."""
import numpy as np
from .common import BASE,write
from .learning import rank

def calibrate(items,predictions,target=.9):
 grid=sorted(set([0.,1.01]+[float(v) for p in predictions for v in p['score']]));rows=[]
 for threshold in grid:
  selected=[]
  for x,p in zip(items,predictions):
   i=rank(p['score'],p['progress'],threshold)
   if i is not None:selected.append(x['statuses'][i])
  supported=sum(s=='SUPPORTED' for s in selected);rate=supported/len(selected) if selected else None;rows.append(dict(threshold=threshold,selected=len(selected),supported=supported,retained_support=rate,coverage=len(selected)/len(items)))
 eligible=[r for r in rows if r['selected']>=5 and r['retained_support']>=target];chosen=max(eligible,key=lambda r:(r['selected'],-r['threshold'])) if eligible else dict(threshold=1.01,selected=0,supported=0,retained_support=None,coverage=0.)
 return dict(target=target,chosen=chosen,attained=bool(eligible),queries=len(items),sweep=rows,interpretation='Empirical calibration operating point with at least five selected histories. Unknown outcomes do not count as verified support. No test guarantee and no joint-probability interpretation.')
