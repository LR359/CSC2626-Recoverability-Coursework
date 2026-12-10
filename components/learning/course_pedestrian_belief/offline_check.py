"""Standard-library replay of published profile counts, MAE and Brier scores."""
import json
import math
from pathlib import Path

def main():
    base=Path(__file__).resolve().parents[1]/'reports/course_pedestrian_belief_v1'
    read=lambda p:json.loads(p.read_text())
    results=read(base/'RESULTS.json');predictions=read(base/'PREDICTIONS.json');n=0
    for key,rows in predictions.items():
        for scope in ['all_horizons','later']:
            subset=[r for r in rows if scope=='all_horizons' or r['target']['horizon']=='later'];groups={};assigned=qualified=0
            for row in subset:
                target=row['target'];p=row['prediction'];group=groups.setdefault(row['group'],dict(mae=[],brier=[]))
                for i in ([1] if 'margin' not in p else range(3)):
                    assigned+=1
                    if not target['mask'][i]:continue
                    qualified+=1;y=target['targets'][i];group['brier'].append((p['probability'][i]-(y>=0))**2)
                    if 'margin' in p:group['mae'].append(abs(p['margin'][i]-y))
            expected=results['models'][key][scope]
            assert assigned==expected['assigned'] and qualified==expected['qualified'],key
            for metric in ['mae','brier']:
                values=[sum(g[metric])/len(g[metric]) for g in groups.values() if g[metric]]
                value=sum(values)/len(values) if values else None
                assert (value is None and expected[metric] is None) or abs(value-expected[metric])<1e-10,(key,scope,metric)
                n+=1
    total=0
    for stage,wanted in [('development',720),('confirmation',432)]:
        data=read(base/(stage+'_data.json'));refs=data['references'];assert len(refs)==wanted
        for status in ['SUPPORTED','REFUTED','UNRESOLVED']:
            assert sum(r['status']==status for r in refs)==data['summary']['statuses'][status]
        total+=len(refs)
    fit=read(base/'MODEL_FREEZE.json');reg=read(base/'LEARNING_REGISTRATION.json')
    assert len(fit['fits'])==len(reg['arms'])*3
    result=dict(pass_all=True,main_references=total,fits=len(fit['fits']),recomputed_metrics=n,
        scope='Stored public predictions and targets; no simulator replay or raw-trace relabeling')
    print(json.dumps(result));return result

if __name__=='__main__':main()
