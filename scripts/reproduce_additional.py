#!/usr/bin/env python3
"""Independent reductions of preserved additional report evidence; NumPy only."""
from pathlib import Path
import json,collections,math,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/'results/coursework'
def read(p):return json.loads((ROOT/p).read_text())
def main():
 report=read('registrations/MOTORWAY_TUNER_SELECTION_V1.json');cells=read('development/selection_rows.json');assert len(cells)==28
 for name,rows in cells.items():
  expected=report['metrics'][name];groups=collections.defaultdict(list)
  for r in rows:
   if r['progress_gap_m'] is not None:groups[r['base_group']].append(r['progress_gap_m'])
  assert len(rows)==expected['contexts']==64 and len(groups)==8
  np.testing.assert_allclose(np.mean([np.mean(v) for v in groups.values()]),expected['conditional_group_mean_progress_gap_m'],atol=1e-10)
  assert dict(collections.Counter(r['chosen'] or '(abstained)' for r in rows))==expected['chosen_counts']
  assert sum(r['selection_candidate_checks'] for r in rows)==expected['selection_candidate_checks']
 ev=read('development/evaluation.json');maes={}
 for mode in ['no_propagation','imagined_successor']:
  groups=collections.defaultdict(list)
  for r in ev['rows']:
   if r['mode']==mode and r['reference_numeric'] and r['prediction_valid']:groups[r['base_group']].append(abs(r['prediction']['margin_mean']-r['reference_margin']))
  assert len(groups)==8;maes[mode]=float(np.mean([np.mean(v) for v in groups.values()]))
 np.testing.assert_allclose(maes['no_propagation'],9.0151,atol=.0001);np.testing.assert_allclose(maes['imagined_successor'],5.5184,atol=.0001)
 profiles=[json.loads(p.read_text()) for p in (ROOT/'structured_profiles').glob('*.json')];assert len(profiles)==36
 for p in profiles:
  for o in p['outcomes']:
   assert o['reconstruction_max_error']<1e-7
 assert list(csv.DictReader((ROOT/'data/broad_profile_example_data.csv').open()))
 print(json.dumps(dict(status='PASS',selection_cells=28,contexts_each=64,remaining_margin_mae=maes,structured_profiles=len(profiles),scope='historical saved reference/prediction reductions; no new simulation'),indent=2))
if __name__=='__main__':main()
