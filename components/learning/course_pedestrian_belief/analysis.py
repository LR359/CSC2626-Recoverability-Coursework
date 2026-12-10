"""All-assigned, base-group metrics; forecasts are prospective saved artifacts."""
import itertools
import math
import numpy as np
from scipy.special import expit
from .common import *

def prediction(row):
    if 'scalar_logit' in row:return dict(probability=[None,float(expit(np.array(row['scalar_logit'])).mean()),None])
    margin=np.array(row['margin'])[0];std=np.exp(np.array(row['logstd'])[0])
    prob=expit(np.array(row['support_logit'])[0]).mean(0)
    rng=np.random.default_rng(18017)
    draw=margin[np.arange(4096)%len(margin)]+std[np.arange(4096)%len(margin)]*rng.normal(size=(4096,3))
    return dict(margin=margin.mean(0).tolist(),probability=prob.tolist(),
        progress=np.array(row['progress'])[0].mean(0).tolist(),
        q05=np.quantile(draw,.05,axis=0).tolist(),q95=np.quantile(draw,.95,axis=0).tolist(),
        latent_margin_std=margin.std(0).tolist(),mixture_means=margin.tolist(),mixture_std=std.tolist())

def scores(rows):
    groups={};counts=dict(qualified=0,assigned=0,false_admissions=0,missed_supports=0,
                          sign_false_admissions=0,sign_missed_supports=0,exact_sets=0,complete_profiles=0,
                          supported=0,refuted=0,admitted=0,admission_false=0,admission_missed=0)
    for r in rows:
        target=r['target'];pred=r['prediction'];scalar='margin' not in pred
        ids=[1] if scalar else range(3);g=groups.setdefault(r['group'],dict(mae=[],brier=[],logloss=[],progress_mae=[],coverage90=[],nll=[]))
        complete=all(target['mask']);exact=True
        if complete and not scalar:counts['complete_profiles']+=1
        for i in ids:
            counts['assigned']+=1
            if not target['mask'][i]:continue
            counts['qualified']+=1;y=target['targets'][i];support=y>=0;p=pred['probability'][i]
            counts['supported' if support else 'refuted']+=1
            counts['false_admissions']+=int(p>=.5 and not support);counts['missed_supports']+=int(p<.5 and support)
            g['brier'].append((p-support)**2);g['logloss'].append(-math.log(max(1e-9,p if support else 1-p)))
            if scalar:continue
            admitted=p>=.95 and pred['q05'][i]>=0
            counts['admitted']+=int(admitted)
            counts['admission_false']+=int(admitted and not support)
            counts['admission_missed']+=int(not admitted and support)
            mu=pred['margin'][i];g['mae'].append(abs(mu-y))
            g['progress_mae'].append(abs(pred['progress'][i]-target['progress'][i]))
            g['coverage90'].append(float(pred['q05'][i]<=y<=pred['q95'][i]))
            means=np.array(pred['mixture_means'])[:,i];std=np.array(pred['mixture_std'])[:,i]
            ll=-.5*((y-means)/std)**2-np.log(std)-.5*np.log(2*np.pi)
            best=ll.max();g['nll'].append(float(-(best+np.log(np.exp(ll-best).mean()))))
            counts['sign_false_admissions']+=int(mu>=0 and not support);counts['sign_missed_supports']+=int(mu<0 and support)
            exact &= (mu>=0)==support
        if complete and exact and not scalar:counts['exact_sets']+=1
    gm={g:{k:float(np.mean(v)) if v else None for k,v in values.items()} for g,values in groups.items()}
    aggregate={k:float(np.mean([v[k] for v in gm.values() if v[k] is not None])) if any(v[k] is not None for v in gm.values()) else None for k in ['mae','brier','logloss','progress_mae','coverage90','nll']}
    return dict(**counts,group_means=gm,**aggregate,
                classification_threshold=.5,
                admission_rule=None if all('margin' not in r['prediction'] for r in rows) else 'probability >= 0.95 and q05 >= 0',
                naming_note='false_admissions/missed_supports use probability 0.5; admission_false/admission_missed use the registered conservative admission rule')

def transitions(rows):
    lookup={(r['group'],r['target']['mode'],r['target']['prefix'],r['target']['delay'],r['target']['horizon']):r for r in rows}
    out={k:dict(count=0,correct_both=0) for k in ['gain','loss','unchanged']};unknown=0
    for key,r in lookup.items():
        if key[-1]!='early' or 'margin' not in r['prediction']:continue
        later=lookup.get(key[:-1]+('later',))
        if not later:continue
        for i in range(3):
            if not r['target']['mask'][i] or not later['target']['mask'][i]:unknown+=1;continue
            a=r['target']['targets'][i]>=0;b=later['target']['targets'][i]>=0
            kind='gain' if b and not a else 'loss' if a and not b else 'unchanged'
            out[kind]['count']+=1;out[kind]['correct_both']+=int((r['prediction']['margin'][i]>=0)==a and (later['prediction']['margin'][i]>=0)==b)
    return dict(**out,unknown=unknown)

def select(target,candidates):
    good=[i for i in candidates if target['status'][i]=='SUPPORTED']
    if not good:return None
    best=max(target['progress'][i] for i in good)
    near=[i for i in good if target['progress'][i]>=best-.1]
    return sorted(near,key=lambda i:(i!=0,OPTIONS[i]))[0]

def rank(pred):
    good=[i for i in [1,2] if pred['probability'][i]>=.95 and pred['q05'][i]>=0]
    return sorted(good,key=lambda i:(-pred['progress'][i],OPTIONS[i]))[0] if good else sorted([1,2],key=lambda i:(-pred['margin'][i],OPTIONS[i]))[0]

def bootstrap(differences):
    values=np.array(differences,float);rng=np.random.default_rng(18017)
    boot=values[rng.integers(0,len(values),(10000,len(values)))].mean(1)
    return dict(mean=float(values.mean()),interval95=np.quantile(boot,[.025,.975]).tolist(),independent_groups=len(values))

def main():
    cfg=read(CONFIG/'study_v1.json');frozen=read(BASE/'MODEL_FREEZE.json')
    confirm=read(BASE/'confirmation_data.json');dev=read(BASE/'development_data.json')
    assert confirm['summary']['completed']==432
    all_rows={}
    for target in confirm['profiles']:
        source=target['physical'][1]['tag']
        for phase in ['cue','query']:
            record=read(BASE/'B04/runs'/source/f'forecast_{phase}.json')
            assert record['inference']['freeze_sha256']==sha(BASE/'MODEL_FREEZE.json')
            for out in record['inference']['outputs']:
                key=f"{out['arm']}_{out['seed']}_{phase}"
                all_rows.setdefault(key,[]).append(dict(id=target['id'],group=target['group'],target=target,prediction=prediction(out['prediction'])))
                if 'physical_margin' in out['prediction']:
                    physical_prediction={k:out['prediction']['physical_'+k] for k in ['margin','logstd','support_logit','progress']}
                    physical_target=dict(target,mask=target['physical_mask'],
                        targets=[p['margin'] or 0. for p in target['physical']],
                        status=[p['status'] for p in target['physical']],progress=[p['progress_m'] for p in target['physical']])
                    all_rows.setdefault(key+'_physical',[]).append(dict(id=target['id'],group=target['group'],target=physical_target,prediction=prediction(physical_prediction)))
    results={k:dict(later=scores([r for r in v if r['target']['horizon']=='later']),
                   all_horizons=scores(v),transitions=transitions(v)) for k,v in all_rows.items()}
    train=[r for r in dev['profiles'] if r['split']=='train' and r['horizon']=='later']
    fixed=[]
    for alt in [1,2]:
        choices=[select(t,[0,alt]) for t in train];supported=sum(c is not None for c in choices)
        progress=[t['progress'][c] for t,c in zip(train,choices) if c is not None]
        fixed.append((supported,float(np.mean(progress)) if progress else -1e9,OPTIONS[alt],alt))
    fixed_alt=sorted(fixed,key=lambda x:(-x[0],-x[1],x[2]))[0][3]
    assert ['immediate',OPTIONS[fixed_alt]]==read(BASE/'LEARNING_REGISTRATION.json')['fixed_shortlist']
    teachers={}
    for k,rows in all_rows.items():
        if k.startswith('scalar_') or k.endswith('_physical'):continue
        outcomes=[]
        for r in rows:
            t=r['target']
            if t['horizon']!='later':continue
            choice=select(t,[0,rank(r['prediction'])]);fixed_choice=select(t,[0,fixed_alt]);ceiling=select(t,[0,1,2])
            optimum=max([t['progress'][i] for i in range(3) if t['status'][i]=='SUPPORTED'],default=None)
            outcomes.append(dict(id=r['id'],group=r['group'],choice=None if choice is None else OPTIONS[choice],
                supported=choice is not None,progress=None if choice is None else t['progress'][choice],
                regret=None if choice is None or optimum is None else optimum-t['progress'][choice],
                optimal_supported_progress=optimum,
                fixed_choice=None if fixed_choice is None else OPTIONS[fixed_choice],
                fixed_progress=None if fixed_choice is None else t['progress'][fixed_choice],
                exhaustive_progress=None if ceiling is None else t['progress'][ceiling],
                mode_branch_checks=2*len(t['compatible_modes'])))
        teachers[k]=dict(supported=sum(r['supported'] for r in outcomes),assigned=len(outcomes),
            mean_supported_progress=float(np.mean([r['progress'] for r in outcomes if r['supported']])) if any(r['supported'] for r in outcomes) else None,
            records=outcomes)
    comparisons={}
    for preferred,baseline in [('stochastic','deterministic'),('stochastic','finite_mode'),('full','stochastic')]:
        for metric in ['mae','brier','progress_mae']:
            diffs=[]
            for group in sorted({t['group'] for t in confirm['profiles']}):
                diffs.append(np.mean([results[f'{preferred}_{seed}_cue']['later']['group_means'][group][metric]-results[f'{baseline}_{seed}_cue']['later']['group_means'][group][metric] for seed in [17,29,43]]))
            comparisons[f'{preferred}_minus_{baseline}_{metric}']=bootstrap(diffs)
    out=dict(physical=confirm['summary'],models=results,paired_group_comparisons=comparisons,
             fixed_shortlist=['immediate',OPTIONS[fixed_alt]],fixed_training_candidates=fixed,
             teacher_comparisons=teachers,scope='Reference-backed selection; no new student driving campaign. Later posterior readouts use extra observations and are separate from original-cue forecasting.',
             freeze_sha256=sha(BASE/'MODEL_FREEZE.json'))
    write(BASE/'RESULTS.json',out);write(BASE/'PREDICTIONS.json',all_rows)
    lines=['# Mission 18 results','', 'Original-cue forecasting and later-history posterior diagnostics are separate information conditions.','',
           '| Predictor | Later margin MAE | Later support Brier | Progress MAE m |','|---|---:|---:|---:|']
    for arm in read(BASE/'LEARNING_REGISTRATION.json')['arms']:
        values=[results[f'{arm}_{seed}_cue']['later'] for seed in [17,29,43]]
        avg=lambda k:'n/a' if values[0][k] is None else f"{np.mean([v[k] for v in values]):.5f}"
        lines.append(f"| {arm} | {avg('mae')} | {avg('brier')} | {avg('progress_mae')} |")
    lines+=['','Confirmation references: '+json.dumps(confirm['summary'])+'.','',
             'TRAIN-selected fixed shortlist: '+', '.join(out['fixed_shortlist'])+'.',
             'Negative or mixed results remain valid experimental outcomes. Completion and claim interpretation require the separate closure audit and demonstration verification.']
    (BASE/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('Analysis written',len(results),'arm/seed/information conditions')

if __name__=='__main__':main()
