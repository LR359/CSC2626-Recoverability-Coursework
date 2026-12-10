"""Balanced complete-mode-pair scores and outcome-interval update diagnostics."""
import numpy as np
from course_pedestrian_belief.common import *
from course_pedestrian_belief.analysis import scores,bootstrap

def main():
    assert read(BASE/'confirmation_data.json')['summary']['completed']==432
    predictions=read(BASE/'PREDICTIONS.json');balanced={};updates={};classification={}
    for key,rows in predictions.items():
        counts=dict(assigned=0,resolved=0,extra_labels_without_margin=0,supported=0,refuted=0,
            false_admissions_at_half=0,missed_supports_at_half=0,conservative_false_admissions=0,conservative_missed_supports=0)
        grouped={}
        for row in rows:
            if row['target']['horizon']!='later':continue
            t=row['target'];p=row['prediction'];indices=[1] if 'margin' not in p else range(3)
            for i in indices:
                counts['assigned']+=1
                valid=t['status'][i]!='UNRESOLVED'
                if key.endswith('_physical'):valid &= bool(t['mask'][i])
                if not valid:continue
                y=t['status'][i]=='SUPPORTED';prob=p['probability'][i]
                counts['resolved']+=1;counts['extra_labels_without_margin']+=int(not t['mask'][i])
                counts['supported' if y else 'refuted']+=1
                counts['false_admissions_at_half']+=int(prob>=.5 and not y)
                counts['missed_supports_at_half']+=int(prob<.5 and y)
                grouped.setdefault(row['group'],[]).append((prob-y)**2)
                if 'q05' in p:
                    admit=prob>=.95 and p['q05'][i]>=0
                    counts['conservative_false_admissions']+=int(admit and not y)
                    counts['conservative_missed_supports']+=int(not admit and y)
        classification[key]=dict(counts,group_macro_brier=float(np.mean([np.mean(v) for v in grouped.values()])) if grouped else None,
            scope='Classifications use resolved statuses; a valid counterexample can refute robustness even when its numerical minimum is unresolved')
        if not key.endswith('_physical'):continue
        lookup={(r['group'],r['target']['delay'],r['target']['prefix'],r['target']['horizon'],r['target']['mode']):r for r in rows}
        rr=[]
        for row in rows:
            t=row['target'];pair=[lookup[(row['group'],t['delay'],t['prefix'],t['horizon'],mode)] for mode in MODES]
            mask=[all(r['target']['mask'][i] for r in pair) for i in range(3)]
            rr.append(dict(row,target=dict(t,mask=mask)))
        later=[r for r in rr if r['target']['horizon']=='later']
        nominal=[dict(r,target=dict(r['target'],mask=[False,r['target']['mask'][1],False])) for r in later]
        nominal_result=scores(nominal);nominal_result['assigned']=len(later);nominal_result['scope']='Nominal response only'
        balanced[key]=dict(all_horizons=scores(rr),later=scores(later),nominal_later=nominal_result)
        if '_cue_' not in key:continue
        query={r['id']:r for r in predictions[key.replace('_cue_','_query_')]};records=[]
        for row in later:
            after=query[row['id']];a=row['prediction'];b=after['prediction'];t=row['target']
            for i in range(3):
                if not t['mask'][i]:continue
                y=t['targets'][i];wa=a['q95'][i]-a['q05'][i];wb=b['q95'][i]-b['q05'][i]
                records.append(dict(id=row['id'],group=row['group'],action=OPTIONS[i],distinguished=t['mode_distinguished'],
                    width_before=wa,width_after=wb,contracted=wb<wa,
                    target_covered_before=a['q05'][i]<=y<=a['q95'][i],target_covered_after=b['q05'][i]<=y<=b['q95'][i],
                    brier_before=(a['probability'][i]-(y>=0))**2,brier_after=(b['probability'][i]-(y>=0))**2))
        summaries={}
        for label,subset in [('all',records),('distinguished',[r for r in records if r['distinguished']]),('indistinguishable',[r for r in records if not r['distinguished']])]:
            summaries[label]=dict(count=len(subset),contracted=sum(r['contracted'] for r in subset),
                contracted_and_covers_target=sum(r['contracted'] and r['target_covered_after'] for r in subset),
                contracted_and_excludes_target=sum(r['contracted'] and not r['target_covered_after'] for r in subset),
                coverage_lost=sum(r['target_covered_before'] and not r['target_covered_after'] for r in subset),
                brier_improved=sum(r['brier_after']<r['brier_before'] for r in subset))
        updates[key]=dict(summary=summaries,records=records)
    comparisons={}
    for preferred,baseline in [('stochastic','deterministic'),('stochastic','finite_mode'),('full','stochastic'),('no_terminal','stochastic')]:
        if f'{preferred}_17_cue_physical' not in balanced:continue
        for scope in ['later','nominal_later']:
            for metric in ['nll','brier','mae']:
                groups=balanced[f'{baseline}_17_cue_physical'][scope]['group_means']
                delta=[];excluded=[]
                for group in sorted(groups):
                    pairs=[(balanced[f'{preferred}_{s}_cue_physical'][scope]['group_means'][group][metric],balanced[f'{baseline}_{s}_cue_physical'][scope]['group_means'][group][metric]) for s in (17,29,43)]
                    if any(a is None or b is None for a,b in pairs):excluded.append(group);continue
                    delta.append(float(np.mean([a-b for a,b in pairs])))
                comparison=bootstrap(delta) if delta else dict(mean=None,interval95=[None,None],independent_groups=0)
                comparisons[f'{preferred}_minus_{baseline}_{scope}_{metric}']=dict(comparison,excluded_groups=excluded)
    out=dict(complete_pair_scores=balanced,paired_group_comparisons=comparisons,outcome_interval_updates=updates,
        classification_resolved=classification,
        scope='Complete mode pairs preserve equal 50:50 weights among resolved pairs. Available-label scores remain in RESULTS.json. Exclusion is response-specific and identical for every model, determined only by reference masks. These are recovery-outcome intervals, not identified hidden-mode probabilities. Contraction without target coverage is retained as a failure diagnostic. Direct/finite query readouts have different auxiliary supervision and are descriptive.',
        prospective_clarification_sha256=sha(BASE/'PROBABILISTIC_EVALUATION_NOTE.json'))
    write(BASE/'PROBABILISTIC_DIAGNOSTICS.json',out)
    print('Balanced physical-mode and interval-update diagnostics written')

if __name__=='__main__':main()
