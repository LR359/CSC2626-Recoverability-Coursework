#!/usr/bin/env python3
"""Replay the paper's frozen statistics with NumPy only (no training or CARLA).
Run: python3 scripts/reproduce_statistics.py
All reads are relative to this package; writes no experimental evidence.
"""
import collections,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
REPLAY=ROOT/'replay'
checks=0
def close(actual, expected):
 global checks
 np.testing.assert_allclose(actual,expected,rtol=1e-7,atol=1e-8);checks+=1

def groups(rows,known,y,pred):
 histories=collections.defaultdict(list)
 for i,row in enumerate(rows):
  if known[i]:histories[(row['component_id'],row['history_id'])].append(abs(pred[i]-y[i]))
 grouped=collections.defaultdict(list)
 for (component,_),errors in histories.items():grouped[component].append(np.mean(errors))
 return {key:float(np.mean(errors)) for key,errors in sorted(grouped.items())}

def admissions(pred,labels):
 classified=labels['classified'].copy();support=labels['supported'].copy()
 witnessed=labels['upper_valid']&(labels['upper']<-.03)
 classified|=witnessed;support[witnessed]=False
 admit=pred>=.03
 return dict(admitted_entries=int(admit.sum()),admitted_resolved_entries=int((admit&classified).sum()),
  admitted_refuted_entries=int((admit&classified&~support).sum()),
  admitted_unresolved_or_unknown_entries=int((admit&~classified).sum()),
  false_admission_rate_among_resolved_admissions=float((admit&classified&~support).sum()/(admit&classified).sum()),
  supported_entry_retention=float((admit&classified&support).sum()/(classified&support).sum()))

def archive():
 data=np.load(REPLAY/'archive_test_predictions.npz',allow_pickle=False)
 rows=json.loads((REPLAY/'archive_test_rows.json').read_text())
 result=json.loads((REPLAY/'DIRECT_ARCHIVE_RESULTS_V1.json').read_text())
 config=json.loads((REPLAY/'archive_config.json').read_text())
 errors={}
 for key,fit in result['fits'].items():
  g=groups(rows,data['complete'],data['y'],data[key]);assert set(g)==set(result['group_errors'][key])
  for group,val in g.items():close(val,result['group_errors'][key][group])
  for metric,val in admissions(data[key],data).items():close(val,fit['panels']['retrospective_test']['including_witnessed_refutations'][metric])
  errors[key]=g
 keys=sorted(next(iter(errors.values())))
 assert len(keys)==104 and len(rows)==2658 and int(data['complete'].sum())==1749
 values={a:np.array([[errors[f'{a}_{s}'][k] for k in keys] for s in config['seeds']]) for a in config['arms']}
 controls={}
 for arm in ['extra_trees','policy_trees','boosted_trees','nearest','program_mean','constant']:
  g=groups(rows,data['complete'],data['y'],data[arm]);controls[arm]=np.array([g[k] for k in keys])
 rng=np.random.default_rng(config['evaluation']['bootstrap_seed']);n=config['evaluation']['interval_bootstrap_draws']
 gd=rng.integers(len(keys),size=(n,len(keys)));sd=rng.integers(len(config['seeds']),size=(n,len(config['seeds'])))
 for arm,v in values.items():
  close(v.mean(1),result['summary'][arm]['seed_mae']);close(v.mean(),result['summary'][arm]['mean_mae'])
  close(np.quantile(v[sd[:,:,None],gd[:,None,:]].mean((1,2)),[.025,.975]),result['summary'][arm]['interval_95'])
  for other,w in {**values,**controls}.items():
   if other==arm:continue
   delta=v-w;expected=result['paired_deltas'][arm+'_minus_'+other]
   close(delta.mean(),expected['mean'])
   close(np.quantile(delta[sd[:,:,None],gd[:,None,:]].mean((1,2)),[.025,.975]),expected['interval_95'])
 print('Archive: 20 fits, 2,658 entries, 104 groups; all group errors, admission statistics and 36 paired intervals reproduced.')
 for arm in config['arms']+['extra_trees']:
  vv=values.get(arm,controls.get(arm))
  metrics=[admissions(data[f'{arm}_{seed}'],data) for seed in config['seeds']] if arm in values else [admissions(data[arm],data)]
  fa=np.mean([m['false_admission_rate_among_resolved_admissions'] for m in metrics])*100
  retain=np.mean([m['supported_entry_retention'] for m in metrics])*100
  unknown=np.mean([m['admitted_unresolved_or_unknown_entries'] for m in metrics])
  print(f'  {arm}: MAE {vv.mean():.7f}; false admission {fa:.2f}%; retention {retain:.2f}%; unknown admissions {unknown:.1f}')

def controlled():
 for filename,rngseed,field,ci in [('motorway_predictions.json',170018,'comparisons','interval'),('pedestrian_predictions.json',18017,'paired_comparisons_from_source','interval95')]:
  data=json.loads((ROOT/'data'/filename).read_text())
  for row in data[field].values():
   diffs=np.array([row['group_differences'][g] for g in sorted(row['group_differences'])])
   rng=np.random.default_rng(rngseed);draws=diffs[rng.integers(len(diffs),size=(10000,len(diffs)))].mean(1)
   close(diffs.mean(),row['mean']);close(np.quantile(draws,[.025,.975]),row[ci])
 print('Controlled studies: all packaged paired effects and 10,000-draw group-bootstrap intervals reproduced.')

if __name__=='__main__':
 archive();controlled();print(f'PASS: {checks} numerical comparisons; no simulation or fitting performed.')
