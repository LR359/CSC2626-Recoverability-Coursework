"""Evaluate frozen models on exactly the archived baseline candidate cohort."""
import collections
import json
from pathlib import Path

import numpy as np
import torch

from .common import BULK, REPORT, dump, sha
from .direct_archive_study import REG, OUT, verify, predict_profiles
from .direct_archive_runtime import ProfileCache
from .networks import ModelConfig, RecoveryNetwork
from .native_baselines import metric


def refutation_aware(data):
    result={k:v.copy() for k,v in data.items()}
    refuted=result['upper_valid']&(result['upper']<-.03)
    result['classified'] |= refuted
    result['supported'][refuted]=False
    return result


def component_errors(rows,known,truth,prediction):
    histories=collections.defaultdict(list)
    for i,row in enumerate(rows):
        if known[i]:histories[(row['component_id'],row['history_id'])].append(abs(prediction[i]-truth[i]))
    groups=collections.defaultdict(list)
    for (component,_),values in histories.items():groups[component].append(np.mean(values))
    return {key:float(np.mean(values)) for key,values in sorted(groups.items())}


def uncertainty_metrics(data,mean,log_std):
    known=data['complete'];n=int(known.sum())
    if not n:return {'entries':0}
    error=mean[known]-data['y'][known];scale=np.exp(log_std[known])
    return {'entries':n,'gaussian_nll':float(np.mean(.5*(error/scale)**2+log_std[known]+.5*np.log(2*np.pi))),
            'coverage_95':float(np.mean(np.abs(error)<=1.96*scale)),
            'average_interval_width_95':float(np.mean(3.92*scale)),
            'scope':'Entry-weighted predictive-head diagnostic; not a coverage guarantee or epistemic uncertainty estimate.'}


def main():
    torch.set_num_threads(4);torch.set_float32_matmul_precision('high');torch.backends.mha.set_fastpath_enabled(False)
    reg=verify();config=reg['config'];freeze=json.loads((OUT/'CHECKPOINT_FREEZE.json').read_text())
    assert freeze['status']=='FROZEN_BEFORE_TEST' and freeze['registration_sha256']==sha(REG)
    assert len(freeze['models'])==len(config['arms'])*len(config['seeds'])
    cache=ProfileCache();rows=cache.rows
    native=collections.defaultdict(list)
    mapping={'y':'margin','complete':'margin_valid','classified':'classification_valid','supported':'support_label',
             'upper':'upper_bound','upper_valid':'upper_bound_valid'}
    for key,target in mapping.items():
        source=cache.arrays['target_'+target].cpu().numpy()
        native[key]=np.array([source[r['profile_index'],r['candidate_index']] for r in rows])
    native=dict(native)
    # Independently ensure the old controls and neural models score identical labels.
    baseline=dict(np.load(BULK/'native_baselines_v2/archive/data.npz',allow_pickle=False))
    for key in native:np.testing.assert_array_equal(native[key],baseline[key])
    aware=refutation_aware(native);test=np.array([r['panel']=='retrospective_test' for r in rows])
    result_path=REPORT/'DIRECT_ARCHIVE_RESULTS_V1.json'
    if result_path.exists():raise FileExistsError('Preserve results; inspect a partial run before any retry')
    result={'status':'RUNNING','registration_sha256':sha(REG),'checkpoint_freeze_sha256':sha(OUT/'CHECKPOINT_FREEZE.json'),
            'scope':'Retrospective initial-query native reference evidence; no fresh driving or objective-attribution claim.',
            'fits':{},'group_errors':{}}
    dump(result_path,result)
    for arm in config['arms']:
        for seed in config['seeds']:
            key=f'{arm}_{seed}';folder=OUT/'fits'/key;checkpoint=folder/'best.pt'
            assert sha(checkpoint)==freeze['models'][key]['best_sha256']
            payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
            model=RecoveryNetwork(ModelConfig(**payload['config'])).cuda().eval();model.load_state_dict(payload['model'])
            ids=np.arange(len(cache.profiles));pred=predict_profiles(model,cache,ids,config['evaluation_batch_size'])
            model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model'])
            repeated=predict_profiles(model,cache,ids,config['evaluation_batch_size'])
            for name in pred:np.testing.assert_array_equal(pred[name],repeated[name])
            flat={name:np.array([values[r['profile_index'],r['candidate_index']] for r in rows]) for name,values in pred.items()}
            output=folder/'predictions.npz';np.savez_compressed(output,**flat)
            panels={}
            for panel in ['train','validation','retrospective_test']:
                use=np.array([r['panel']==panel for r in rows]);rr=[r for r,u in zip(rows,use) if u]
                dd={k:v[use] for k,v in native.items()};aa={k:v[use] for k,v in aware.items()}
                panels[panel]={'complete_only':metric(rr,dd,flat['margin_mean'][use]),
                    'including_witnessed_refutations':metric(rr,aa,flat['margin_mean'][use]),
                    'uncertainty':uncertainty_metrics(dd,flat['margin_mean'][use],flat['margin_log_std'][use]),'by_case':{},'by_engine':{}}
                for field in ['case','engine']:
                    for value in sorted({r[field] for r in rr}):
                        sub=np.array([r[field]==value for r in rr])
                        panels[panel]['by_'+field][value]=metric([r for r,u in zip(rr,sub) if u],{k:v[sub] for k,v in aa.items()},flat['margin_mean'][use][sub])
            result['fits'][key]={'arm':arm,'seed':seed,'selected_pass':payload['best_pass'],'validation_mae':payload['best_score'],
                'reload_predictions_exact':True,'predictions_sha256':sha(output),'model_sha256':sha(checkpoint),'panels':panels}
            result['group_errors'][key]=component_errors([r for r,u in zip(rows,test) if u],native['complete'][test],native['y'][test],flat['margin_mean'][test])
            dump(result_path,result)
            print(json.dumps({'fit':key,'test_mae':panels['retrospective_test']['complete_only']['mae_component_equal'],'reload_exact':True}),flush=True)
            del model,payload,pred,repeated;torch.cuda.empty_cache()
    # Paired resampling of provenance-connected groups and matched training seeds.
    keys=sorted(next(iter(result['group_errors'].values())))
    values={arm:np.array([[result['group_errors'][f'{arm}_{seed}'][k] for k in keys] for seed in config['seeds']]) for arm in config['arms']}
    controls={}
    for arm in ['extra_trees','policy_trees','boosted_trees','nearest','program_mean','constant']:
        pred=np.load(BULK/'native_baselines_v2/archive'/f'{arm}_predictions.npy')
        errors=component_errors([r for r,u in zip(rows,test) if u],native['complete'][test],native['y'][test],pred[test])
        controls[arm]=np.array([errors[k] for k in keys])
    rng=np.random.default_rng(config['evaluation']['bootstrap_seed']);n=config['evaluation']['interval_bootstrap_draws']
    group_draws=rng.integers(len(keys),size=(n,len(keys)));seed_draws=rng.integers(len(config['seeds']),size=(n,len(config['seeds'])))
    result['summary']={};result['paired_deltas']={}
    for arm,v in values.items():
        samples=v[seed_draws[:,:,None],group_draws[:,None,:]].mean((1,2))
        result['summary'][arm]={'seed_mae':v.mean(1).tolist(),'mean_mae':float(v.mean()),
            'interval_95':np.quantile(samples,[.025,.975]).tolist(),'groups':len(keys),'parameters':reg['configurations'][arm]['parameters']}
        for other,w in {**values,**controls}.items():
            if other==arm:continue
            delta=v-w;sample=delta[seed_draws[:,:,None],group_draws[:,None,:]].mean((1,2))
            result['paired_deltas'][arm+'_minus_'+other]={'mean':float(delta.mean()),'interval_95':np.quantile(sample,[.025,.975]).tolist(),
                'scope':'Exploratory paired retrospective MAE difference; negative favors first. No adjusted confirmatory superiority claim.'}
    result['status']='COMPLETE';result['scientific_direct_fits_completed']=len(result['fits']);dump(result_path,result)


if __name__=='__main__':main()
