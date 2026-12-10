"""Descriptive audits of the frozen experiment; no tuning or checkpoint selection."""
from collections import Counter
import numpy as np
from .common import *
from .analysis import prediction,scores,select,rank,bootstrap
from course_pedestrian.contract import aggregate_modes

def average(values):
    values=[v for v in values if v is not None]
    return float(np.mean(values)) if values else None

def calibration(rows,nominal_only=False):
    points=[];width=[]
    for r in rows:
        p=r['prediction'];t=r['target']
        ids=[1] if nominal_only or 'margin' not in p else range(3)
        for i in ids:
            if not t['mask'][i]:continue
            points.append((p['probability'][i],float(t['targets'][i]>=0)))
            if 'q05' in p:width.append(p['q95'][i]-p['q05'][i])
    bins=[]
    for k in range(10):
        sample=[v for v in points if min(9,int(v[0]*10))==k]
        bins.append(dict(lower=k/10,upper=(k+1)/10,count=len(sample),
            predicted=average([p for p,y in sample]),observed=average([y for p,y in sample])))
    return dict(count=len(points),bins=bins,mean_interval_width=average(width),
        brier=average([(p-y)**2 for p,y in points]),
        ece=sum(b['count']*abs(b['predicted']-b['observed']) for b in bins if b['count'])/max(1,len(points)))

def development(data,arms):
    out={}
    lookup={r['id']:r for r in data['profiles']}
    for arm in arms:
        for seed in (17,29,43):
            saved=read(BASE/'models'/f'{arm}_{seed}'/'development_predictions.json')
            rows=[]
            for r in saved:
                raw=r['prediction']
                if arm=='scalar':p=dict(probability=[None,raw['scalar_probability'],None])
                else:p=prediction({k:[raw[k]] for k in ['margin','logstd','support_logit','progress']})
                rows.append(dict(group=r['group'],target=lookup[r['id']],prediction=p))
            out[f'{arm}_{seed}']={s:scores([r for r in rows if r['target']['split']==s and r['target']['horizon']=='later']) for s in ['train','validation']}
    return out

def commitment(data,predictions,fixed_alt):
    lookup={(t['group'],t['mode'],t['delay'],t['prefix'],t['horizon']):t for t in data['profiles']}
    gates={(g['group'],g['delay'],g['prefix'],g['horizon']):g for g in data['gates']}
    targets={};excluded=[]
    for t in data['profiles']:
        if t['horizon']!='later':continue
        g=gates[(t['group'],t['delay'],t['prefix'],t['horizon'])]
        ev=g['distinguishing_evidence']
        both=g['common_mode']['matched'] or (ev['distinguished'] and ev['first_difference_s']>t['cue_s'])
        singleton=ev['distinguished'] and ev['first_difference_s']<=t['cue_s']
        if not (both or singleton):excluded.append(t['id']);continue
        modes=list(MODES) if both else [t['mode']]
        physical=[lookup[(t['group'],m,t['delay'],t['prefix'],t['horizon'])] for m in modes]
        status=[];margins=[];mask=[];progress=[]
        for i in range(3):
            evidence={p['mode']:dict(status=p['physical'][i]['status'] if p['physical_mask'][i] else 'UNRESOLVED',
                                     margin=p['physical'][i]['margin']) for p in physical}
            agg=aggregate_modes(evidence,modes)
            status.append(agg['status']);margins.append(agg['margin'] or 0.);mask.append(agg['margin_resolved'])
            progress.append(min(p['physical'][i]['progress_m'] for p in physical))
        targets[t['id']]=dict(t,compatible_modes=modes,status=status,targets=margins,mask=mask,progress=progress)
    selectors={}
    for key,rows in predictions.items():
        if not key.endswith('_cue') or key.startswith('scalar_'):continue
        outcomes=[]
        for r in rows:
            if r['id'] not in targets:continue
            t=targets[r['id']];alt=rank(r['prediction']);chosen=select(t,[0,alt]);fixed=select(t,[0,fixed_alt]);all_choice=select(t,[0,1,2])
            progress=lambda c:None if c is None else t['progress'][c]
            optimum=max([t['progress'][i] for i in range(3) if t['status'][i]=='SUPPORTED'],default=None)
            outcomes.append(dict(id=t['id'],group=t['group'],compatible_modes_at_cue=t['compatible_modes'],
                selected_alternative=OPTIONS[alt],choice=None if chosen is None else OPTIONS[chosen],
                fixed_choice=None if fixed is None else OPTIONS[fixed],
                exhaustive_choice=None if all_choice is None else OPTIONS[all_choice],
                progress=progress(chosen),fixed_progress=progress(fixed),exhaustive_progress=progress(all_choice),
                regret=None if chosen is None or optimum is None else optimum-progress(chosen),
                optimal_supported_progress=optimum,
                charged_mode_branches=2*len(t['compatible_modes']),exhaustive_mode_branches=3*len(t['compatible_modes'])))
        selectors[key]=dict(assigned=len(outcomes),supported=sum(r['choice'] is not None for r in outcomes),
            fixed_supported=sum(r['fixed_choice'] is not None for r in outcomes),
            exhaustive_supported=sum(r['exhaustive_choice'] is not None for r in outcomes),
            mean_regret_when_supported=average([r['regret'] for r in outcomes]),
            fixed_matches_exhaustive=sum(r['fixed_choice']==r['exhaustive_choice'] for r in outcomes),records=outcomes)
    return dict(scope='Cue commitment checks every originally compatible physical branch. Learned rankings forecast future history-conditioned profiles; these rankings do not themselves certify cue robustness. Duplicate mode-conditioned rows remain clustered by base group.',
        excluded_invalid_information=excluded,targets=list(targets.values()),selectors=selectors)

def main():
    dev=read(BASE/'development_data.json');confirm=read(BASE/'confirmation_data.json')
    reg=read(BASE/'LEARNING_REGISTRATION.json');results=read(BASE/'RESULTS.json');pred=read(BASE/'PREDICTIONS.json')
    train=[r for r in dev['profiles'] if r['split']=='train' and r['mask'][1]]
    constant=float(np.mean([r['targets'][1]>=0 for r in train]))
    scalar={};reliability={};information={};posterior={};latent={}
    for key,rows in pred.items():
        later=[r for r in rows if r['target']['horizon']=='later']
        if not key.endswith('_physical'):
            scalar[key]=calibration(later,True)
            scalar[key]['pooled_brier']=scalar[key]['brier']
            scalar[key]['brier']=scores([dict(r,prediction=dict(probability=r['prediction']['probability'])) for r in later])['brier']
            scalar[key]['brier_aggregation']='Equal weight per independent base group; pooled bins are descriptive'
            if key.endswith('_cue'):
                qkey=key[:-3]+'query'
                if qkey in pred:
                    posterior[key]=dict(cue=results['models'][key]['later'],query=results['models'][qkey]['later'],
                        scope='Additional delivered history is available at query; direct/finite readouts lack matched query auxiliary supervision')
        reliability[key]=calibration(later)
        information[key]={s:scores([r for r in later if r['target']['mode_distinguished']==v])
                          for s,v in [('indistinguishable',False),('distinguished',True)]}
    constant_rows=[]
    for t in confirm['profiles']:
        if t['horizon']=='later':constant_rows.append(dict(group=t['group'],target=t,prediction=dict(probability=[None,constant,None])))
    for f in read(BASE/'MODEL_FREEZE.json')['fits']:
        key=f"{f['arm']}_{f['seed']}";receipt=read(BASE/'models'/key/'receipt.json')
        rows=[]
        for t in confirm['profiles']:
            if t['horizon']!='later':continue
            forecast=read(BASE/'B04/runs'/t['physical'][1]['tag']/'forecast_cue.json')['inference']['outputs']
            out=next(x['prediction'] for x in forecast if x['arm']==f['arm'] and x['seed']==f['seed'])
            if 'latent_sample' not in out:continue
            z=np.array(out['latent_sample'])[0];obs=np.array(out['successor_observation'])[0]
            rows.append(dict(id=t['id'],latent_sample_variance=float(z.var(0).mean()),
                decoded_feature_variance=float(obs.var(0).mean()),
                margin_sample_variance=float(np.array(out['margin'])[0].var(0).mean())))
        latent[key]=dict(training_seconds=receipt['seconds'],parameters=receipt['parameters'],
            gradient_active_parameters=receipt['gradient_active_parameters'],final_curve=receipt['curve'][-1],
            mean_latent_variance=average([r['latent_sample_variance'] for r in rows]),
            mean_decoded_variance=average([r['decoded_feature_variance'] for r in rows]),
            mean_margin_sample_variance=average([r['margin_sample_variance'] for r in rows]),records=rows)
    components={}
    terminal={}
    for split,data in [('development',dev),('confirmation',confirm)]:
        rr=data['references'];qualified=[r for r in rr if r['construction_valid']]
        components[split]=dict(assigned=len(rr),qualified=len(qualified),
            statuses=dict(Counter(r['status'] for r in rr)),
            limiting=dict(Counter(r['limiting_component'] for r in qualified)),
            supported_limiting=dict(Counter(r['limiting_component'] for r in qualified if r['status']=='SUPPORTED')),
            failures=dict(Counter(f for r in qualified for f in r['failures'])),
            unresolved=[dict(tag=r['tag'],failures=r['failures'],pedestrian_path_valid=r['pedestrian_path_valid'],
                other_contacts=r['other_contacts'],other_road_failure=r['other_road_failure']) for r in rr if not r['construction_valid']])
        terminal[split]=dict(changed_qualified_references=[r['tag'] for r in qualified if r['terminal_target_changed']],
            changed_groups=sorted({r['group'] for r in qualified if r['terminal_target_changed']}),
            qualified_terminal_failures=sum(not r['terminal_ok'] for r in qualified))
    no_terminal_comparison={}
    if 'no_terminal' in reg['arms']:
        for metric in ['mae','brier']:
            deltas=[]
            for group in sorted({r['group'] for r in confirm['profiles']}):
                deltas.append(average([results['models'][f'no_terminal_{seed}_cue']['later']['group_means'][group][metric]-results['models'][f'stochastic_{seed}_cue']['later']['group_means'][group][metric] for seed in (17,29,43)]))
            no_terminal_comparison[metric]=bootstrap(deltas)
    prefix_motion={}
    for stage,data in [('development',dev),('confirmation',confirm)]:
        arrays=np.load(BASE/f'{stage}_data.npz');pairs={};records=[]
        for t in data['profiles']:
            pairs.setdefault((t['group'],t['mode'],t['delay'],t['horizon']),{})[t['prefix']]=t
        for key,pair in pairs.items():
            assert set(pair)=={'nominal','pulse'}
            nominal=arrays[pair['nominal']['id']+'_obs'][-1];pulse=arrays[pair['pulse']['id']+'_obs'][-1]
            records.append(dict(group=key[0],mode=key[1],delay=key[2],horizon=key[3],
                pulse_minus_nominal_speed_mps=float((pulse[0]-nominal[0])*35),
                pulse_minus_nominal_position_m=float((pulse[99]-nominal[99])*200)))
        prefix_motion[stage]=dict(pairs=len(records),records=records,
            position_change_range_m=[min(r['pulse_minus_nominal_position_m'] for r in records),max(r['pulse_minus_nominal_position_m'] for r in records)],
            indistinguishable_within_001_m_and_mps=sum(abs(r['pulse_minus_nominal_position_m'])<.01 and abs(r['pulse_minus_nominal_speed_mps'])<.01 for r in records))
    out=dict(development=development(dev,reg['arms']),components=components,terminal=terminal,
        paired_prefix_motion=prefix_motion,
        terminal_gate=reg['terminal_identifiable'],no_terminal_minus_full_terminal=no_terminal_comparison,
        scalar=dict(train_constant_probability=constant,training_target_constant=constant in (0.,1.),
            train_nominal_profiles=len(train),constant_confirmation=scores(constant_rows),models=scalar),
        calibration=reliability,information_conditions=information,prior_posterior=posterior,latent=latent,
        latent_interpretation='Nonzero sampled variance and KL establish mechanics, not semantic mode coverage. Latent dimensions are not behavior IDs; no identifiable probability of each behavior is claimed. Physical-outcome likelihood and calibration are reported separately.',
        commitment=commitment(confirm,pred,OPTIONS.index(results['fixed_shortlist'][1])))
    write(BASE/'DIAGNOSTICS.json',out)
    print('Diagnostics written; no fitted artifact modified',flush=True)

if __name__=='__main__':main()
