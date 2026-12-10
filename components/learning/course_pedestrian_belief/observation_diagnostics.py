"""Held-out public-state forecast diagnostics, separate from hidden mode claims."""
import numpy as np
from .common import *
from .audit import load

def main():
    meta=read(BASE/'confirmation_data.json');arrays=np.load(BASE/'confirmation_data.npz');records={};track_slots={};cue_keys={}
    for target in meta['profiles']:
        if target['horizon']!='later':continue
        path=BASE/'B04/runs'/target['physical'][1]['tag'];rows=load(path);slots={};end=round(target['query_s']/.02)
        for r in rows[:end+1]:
            for actor in sorted(r['observations'],key=lambda a:tuple(a['position'][:2])):
                if actor['id'] not in slots:slots[actor['id']]=len(slots)
        slot=slots.get(rows[0]['actors']['pedestrian_0']['id'])
        key=(target['group'],target['delay'],target['prefix'])
        track_slots.setdefault(key,{})[target['mode']]=slot
        cue_keys.setdefault(key,{})[target['mode']]=read(path/'forecast_cue.json')['request_key']
    for target in meta['profiles']:
        if target['horizon']!='later':continue
        path=BASE/'B04/runs'/target['physical'][1]['tag'];rows=load(path)
        end=round(target['query_s']/.02);slots={}
        for r in rows[:end+1]:
            for actor in sorted(r['observations'],key=lambda a:tuple(a['position'][:2])):
                if actor['id'] not in slots:slots[actor['id']]=len(slots)
        # Identity is used only to score an already delivered track, never as an input.
        ped_id=rows[0]['actors']['pedestrian_0']['id'];own_slot=slots.get(ped_id)
        key=(target['group'],target['delay'],target['prefix'])
        candidates={s for s in track_slots[key].values() if s is not None}
        slot=next(iter(candidates)) if len(candidates)==1 else None
        actual=arrays[target['id']+'_obs'][-1];mask=arrays[target['id']+'_mask'][-1]
        outputs=read(path/'forecast_cue.json')['inference']['outputs']
        for output in outputs:
            raw=output['prediction']
            if 'successor_observation' not in raw:continue
            samples=np.array(raw['successor_observation'])[0];mean=samples.mean(0)
            row=dict(id=target['id'],group=target['group'],mode=target['mode'],delay=target['delay'],prefix=target['prefix'],
                distinguished=target['mode_distinguished'],
                ego_speed_error_mps=abs(mean[0]-actual[0])*35.,
                ego_position_error_m=abs(mean[99]-actual[99])*200.,
                public_feature_mae=float((np.abs(mean-actual)*mask).sum()/mask.sum()),
                decoded_sample_variance=float(samples.var(0).mean()),pedestrian_slot=slot,
                scoring_slot_from_counterpart=slot is not None and own_slot is None,
                identical_cue_inputs_across_modes=len(set(cue_keys[key].values()))==1)
            if slot is not None:
                s=11+slot*8
                # This is the probability of observable moving-pedestrian evidence,
                # not the probability of the unobserved cross/wait behavior itself.
                event=(samples[:,s+6]>.5)&(samples[:,s+7]>.5)&(samples[:,s+2]*35.>.5)
                y=bool(actual[s+6]>.5 and actual[s+7]>.5 and actual[s+2]*35.>.5)
                probability=float(event.mean())
                row.update(moving_evidence_probability=probability,moving_evidence_observed=y,
                    moving_evidence_brier=(probability-y)**2,
                    delivered_visibility_brier=float((np.clip(samples[:,s+6],0,1).mean()-actual[s+6])**2))
                if mask[s+1]:row['pedestrian_lateral_error_m']=abs(mean[s+1]-actual[s+1])*7.
                if mask[s]:row['pedestrian_forward_error_m']=abs(mean[s]-actual[s])*150.
            records.setdefault(f"{output['arm']}_{output['seed']}",[]).append(row)
    summary={}
    metrics=['ego_speed_error_mps','ego_position_error_m','public_feature_mae','decoded_sample_variance',
             'moving_evidence_brier','delivered_visibility_brier','pedestrian_lateral_error_m','pedestrian_forward_error_m']
    for key,rows in records.items():
        groups={}
        for group in sorted({r['group'] for r in rows}):
            subset=[r for r in rows if r['group']==group]
            groups[group]={m:float(np.mean([r[m] for r in subset if m in r])) if any(m in r for r in subset) else None for m in metrics}
        summary[key]=dict(group_means=groups,group_macro={m:float(np.mean([g[m] for g in groups.values() if g[m] is not None])) if any(g[m] is not None for g in groups.values()) else None for m in metrics},
            profiles=len(rows),pedestrian_observable_for_scoring=sum(r['pedestrian_slot'] is not None for r in rows),
            moving_evidence_recall_denominator=sum(r.get('moving_evidence_observed',False) for r in rows),
            predicted_moving_evidence=sum(r.get('moving_evidence_probability',0)>=.5 for r in rows))
    alternatives={}
    for key,rows in records.items():
        pairs={};out=[]
        for r in rows:pairs.setdefault((r['group'],r['delay'],r['prefix']),{})[r['mode']]=r
        for context,pair in pairs.items():
            if set(pair)!=set(MODES):continue
            a,b=[pair[m] for m in MODES]
            if not all('moving_evidence_observed' in r and r['identical_cue_inputs_across_modes'] for r in (a,b)):continue
            if a['moving_evidence_observed']==b['moving_evidence_observed']:continue
            assert a['moving_evidence_probability']==b['moving_evidence_probability']
            p=a['moving_evidence_probability']
            out.append(dict(group=context[0],delay=context[1],prefix=context[2],probability=p,
                both_observable_categories_sampled=0<p<1,balanced_event_brier=((1-p)**2+p*p)/2,
                balanced_event_logloss=float(-.5*np.log(max(1e-6,p))-.5*np.log(max(1e-6,1-p)))))
        alternatives[key]=dict(informative_identical_cue_pairs=len(out),both_categories_sampled=sum(r['both_observable_categories_sampled'] for r in out),
            balanced_event_brier=float(np.mean([r['balanced_event_brier'] for r in out])) if out else None,records=out)
    write(BASE/'OBSERVATION_DIAGNOSTICS.json',dict(summary=summary,records=records,observable_alternative_coverage=alternatives,
        scope='Descriptive later-query public-state diagnostics; no model selection. Pedestrian identity/slot mapping uses either matched reference branch ONLY FOR EVALUATION. Absence in the other branch is scored from its public known/visible bits; no hidden mode enters the predictor. Moving-evidence probabilities are empirical sample proportions, not identified hidden-behavior probabilities or certificates. Direct/deterministic have one propagated path, finite-mode two, stochastic 64; category coverage is descriptive and does not establish coherent mode trajectories. Direct retains cue features without a dynamics decoder objective.'))
    print('Public observation diagnostics written',flush=True)

if __name__=='__main__':main()
