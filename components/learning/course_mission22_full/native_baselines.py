"""Registered strong non-neural native-profile controls and transfer panels."""
import argparse
import collections
import copy
import json
import os
from pathlib import Path
import time

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .baseline_features import history_features
from .common import ROOT,BULK,DATA,REPORT,dump,sha
from .profile_batches import NativeProfileStore
from .program_sampling import current_training_runs

CONFIG=ROOT/'configs/mission22_full/native_baselines_v1.json'
OUT=BULK/'native_baselines_v2'
REG=REPORT/'NATIVE_BASELINES_REGISTRATION_V2.json'


def dependencies():
    files=[CONFIG,Path(__file__),Path(__file__).with_name('baseline_features.py'),
           Path(__file__).with_name('profile_batches.py'),Path(__file__).with_name('data_loading.py'),
           Path(__file__).with_name('observations.py'),Path(__file__).with_name('program_sampling.py'),
           Path(__file__).with_name('common.py'),DATA/'runs.jsonl.gz',DATA/'feature_spec.json',
           REPORT/'SEQUENCE_READBACK.json',REPORT/'CAUSAL_ENRICHMENT.json',
           BULK/'target_eligibility_v4/profiles.json',BULK/'split_candidates_v2/runs.json',
           BULK/'policy_programs_v1/programs.json',BULK/'policy_programs_v1/vectors.npy',
           BULK/'transfer_protocols_v2/run_roles.json']
    files+=sorted((BULK/'normalization_v1').glob('*.json'))
    files+=sorted((BULK/'family_protocols_v1').glob('*.json'))
    return {str(p):sha(p) for p in files}


def verify_registration():
    r=json.loads(REG.read_text())
    assert r['dependencies']==dependencies(),'Registered input/source changed; preserve run and amend explicitly'
    return json.loads(CONFIG.read_text())


def panel_for(study,scene_split,entry,roles):
    if study=='archive':return 'train' if scene_split=='train' else scene_split
    ids=entry['run_ids']
    if not ids or any(r not in roles for r in ids):return 'unavailable_role'
    if study.startswith('family_'):
        values={roles[r]['role'] for r in ids}
        return next(iter(values)) if len(values)==1 else 'mixed_roles'
    field='composition_role' if study=='composition' else 'parameter_role'
    values={roles[r][field] for r in ids}
    if len(values)!=1:return 'mixed_roles'
    role=next(iter(values))
    if role=='not_applicable':role='policy_train'
    if role=='policy_train':
        return {'train':'train','validation':'validation_seen_policy','retrospective_test':'test_seen_policy_new_scene'}[scene_split]
    if role=='policy_validation':
        return 'validation_new_policy' if scene_split!='retrospective_test' else 'test_development_policy_new_scene'
    return {'train':'test_new_policy_seen_scene','validation':'test_new_policy_validation_scene',
            'retrospective_test':'test_new_policy_new_scene'}[scene_split]


def fit_weights(rows):
    tree={}
    for row in rows:
        node=tree
        for key in [row['engine'],row['case'],row['component_id'],row['history_id']]:node=node.setdefault(key,{})
        node[row['row_id']]=1
    weights=[]
    for row in rows:
        node=tree;weight=1.
        for key in [row['engine'],row['case'],row['component_id'],row['history_id'],row['row_id']]:
            weight/=len(node);node=node[key]
        weights.append(weight)
    weights=np.asarray(weights);return weights/weights.mean()


def build(study):
    config=verify_registration();folder=OUT/study
    if folder.exists():raise FileExistsError('Preserve existing dataset: '+str(folder))
    store=NativeProfileStore(study);allowed,_=current_training_runs(study)
    roles={}
    if study in {'composition','policy_parameter'}:
        roles={r['run_id']:r for r in json.loads((BULK/'transfer_protocols_v2/run_roles.json').read_text())}
    elif study.startswith('family_'):
        roles={r['run_id']:r for r in json.loads((BULK/'family_protocols_v1'/(study[7:]+'.json')).read_text())}
    xs=[];ys=[];complete=[];classified=[];support=[];upper=[];upper_valid=[];rows=[]
    coverage=collections.Counter();reference_replacements=[]
    for hid,p0 in sorted(store.profiles.items()):
        if p0['reference_run'] not in store.sequences.runs:
            coverage['profiles_without_sequence_reference']+=1;continue
        p=copy.deepcopy(p0)
        training=[e for e in p['entries'] if panel_for(study,p['split_candidate'],e,roles)=='train'
                  and (e['complete_continuous_margin_candidate'] or e['incomplete_upper_bound_candidate'])
                  and set(e['run_ids'])<=allowed]
        if training and p['reference_run'] not in allowed:
            replacement=min(r for e in training for r in e['run_ids'])
            reference_replacements.append({'history_id':hid,'original':p['reference_run'],'training_reference':replacement,
                'basis':'Each selected entry was audited numerically compatible with the original reference inputs.'})
            p['reference_run']=replacement
        store.profiles[hid]=p
        obs,policies,valid,target,pids,_=store.batch([hid],context_s=config['context_s'])
        history=history_features(obs,0)
        count=0
        for col,e in enumerate(p['entries']):
            if not valid[0,col]:coverage['entries_without_single_source_bound_program']+=1;continue
            panel=panel_for(study,p['split_candidate'],e,roles)
            if panel=='train' and (p['reference_run'] not in allowed or not set(e['run_ids'])<=allowed):
                panel='unavailable_training_reference'
            row={'row_id':len(rows),'history_id':hid,'component_id':p['component_id'], 'case':p['case'],
                 'engine':store.sequences.runs[p['reference_run']]['engine'],'program_id':pids[0][col],
                 'panel':panel,'original_policy_name_reference_only':e['policy_name']}
            rows.append(row);xs.append(np.concatenate([history,policies[0,col]]))
            ys.append(target['margin'][0,col]);complete.append(target['margin_valid'][0,col])
            classified.append(target['classification_valid'][0,col]);support.append(target['support_label'][0,col])
            upper.append(target['upper_bound'][0,col]);upper_valid.append(target['upper_bound_valid'][0,col]);count+=1
        coverage['profiles_with_candidate_rows']+=int(count>0)
        coverage['profiles_without_candidate_rows']+=int(count==0)
    x=np.stack(xs).astype(np.float32);panel=np.array([r['panel'] for r in rows])
    train=(panel=='train')&np.asarray(complete)
    assert train.any() and np.isfinite(x).all()
    # Fold exclusion includes normalization. Verify the exact input population.
    norm=json.loads((BULK/'normalization_v1'/(study+'.json')).read_text())
    assert set(norm['training_runs'])==allowed
    weights=np.zeros(len(rows),np.float64);weights[train]=fit_weights([r for r,use in zip(rows,train) if use])
    folder.mkdir(parents=True)
    np.savez_compressed(folder/'data.npz',x=x,y=np.asarray(ys,np.float32),complete=np.asarray(complete),
        classified=np.asarray(classified),supported=np.asarray(support),upper=np.asarray(upper,np.float32),
        upper_valid=np.asarray(upper_valid),train=train,weight=weights)
    dump(folder/'rows.json',rows);dump(folder/'reference_replacements.json',reference_replacements)
    receipt={'study':study,'rows':len(rows),'training_exact_entries':int(train.sum()),'feature_dim':x.shape[1],
             'policy_dim':policies.shape[-1],'coverage':dict(coverage),'reference_replacements':len(reference_replacements),
             'panels':dict(collections.Counter(panel)),'registration_sha256':sha(REG),
             'outputs':{p.name:sha(p) for p in folder.iterdir() if p.is_file()}}
    dump(folder/'DATA_RECEIPT.json',receipt);print(json.dumps(receipt),flush=True)


def metric(rows,data,pred,bootstrap=False):
    known=data['complete'];classified=data['classified'];truth=data['supported'];admit=pred>=.03
    n=int(known.sum());errors=np.abs(pred-data['y'])
    profiles=collections.defaultdict(list)
    for i,r in enumerate(rows):profiles[r['history_id']].append(i)
    decisions=collections.Counter();profile_errors=[];cluster_errors=collections.defaultdict(list)
    for hid,ix in profiles.items():
        ix=np.asarray(ix);chosen=min(ix,key=lambda i:(-float(pred[i]),rows[i]['program_id']))
        status='supported' if classified[chosen] and truth[chosen] else 'refuted' if classified[chosen] else 'unknown'
        decisions['top_'+status]+=1
        decisions['admitted_'+status if admit[chosen] else 'abstained']+=1
        oracle=bool(np.any(classified[ix]&truth[ix]));decisions['profiles_with_supported_reference']+=oracle
        decisions['missed_supported_profile_by_abstention']+=int(oracle and not admit[chosen])
        kk=ix[known[ix]]
        if len(kk):
            error=float(errors[kk].mean());profile_errors.append(error)
            cluster_errors[rows[ix[0]]['component_id']].append(error)
    cluster=np.asarray([np.mean(v) for v in cluster_errors.values()])
    result={'entries':len(rows),'profiles':len(profiles),'known_numerical_entries':n,
        'unknown_numerical_entries':int((~known).sum()),'mae_entry':float(errors[known].mean()) if n else None,
        'rmse_entry':float(np.sqrt(np.square(pred[known]-data['y'][known]).mean())) if n else None,
        'mae_profile_equal':float(np.mean(profile_errors)) if profile_errors else None,
        'mae_component_equal':float(cluster.mean()) if len(cluster) else None,
        'independent_split_components_scored':len(cluster),
        'admitted_entries':int(admit.sum()),'admitted_resolved_entries':int((admit&classified).sum()),
        'admitted_refuted_entries':int((admit&classified&~truth).sum()),
        'admitted_unresolved_or_unknown_entries':int((admit&~classified).sum()),
        'false_admission_rate_among_resolved_admissions':float((admit&classified&~truth).sum()/(admit&classified).sum()) if (admit&classified).any() else None,
        'supported_entry_retention':float((admit&classified&truth).sum()/(classified&truth).sum()) if (classified&truth).any() else None,
        'incomplete_bounds_scored':int(data['upper_valid'].sum()),
        'incomplete_bound_violations':int((data['upper_valid']&(pred>data['upper'])).sum()),
        'selection':dict(decisions)}
    if bootstrap and len(cluster):
        rng=np.random.default_rng(2026)
        samples=np.mean(cluster[rng.integers(len(cluster),size=(1000,len(cluster)))],axis=1)
        result['component_mae_bootstrap_95_interval']=np.quantile(samples,[.025,.975]).tolist()
    return result


def predict_saved(bundle,x,rows):
    mode=bundle['mode']
    if mode=='constant':return np.full(len(x),bundle['mean'])
    if mode=='program_mean':return np.array([bundle['means'].get(r['program_id'],bundle['mean']) for r in rows])
    if mode=='nearest':
        distances,indices=bundle['model'].kneighbors(bundle['scaler'].transform(x))
        weights=bundle['weights'][indices]/np.maximum(distances,1e-6)
        return (weights*bundle['targets'][indices]).sum(1)/weights.sum(1)
    xx=x[:,-bundle['policy_dim']:] if mode=='policy_trees' else x
    model=bundle['model']
    # Parallel tree accumulation is not bitwise deterministic. Keep fitting
    # parallel, but use fixed tree order for scoring and exact reload checks.
    if mode in {'extra_trees','policy_trees'}:
        original=model.n_jobs;model.n_jobs=1
        try:return model.predict(xx)
        finally:model.n_jobs=original
    return model.predict(xx)


def fit(study):
    config=verify_registration();folder=OUT/study
    receipt=json.loads((folder/'DATA_RECEIPT.json').read_text())
    for name,digest in receipt['outputs'].items():assert sha(folder/name)==digest
    rows=json.loads((folder/'rows.json').read_text());data=dict(np.load(folder/'data.npz',allow_pickle=False))
    x=data.pop('x');train=data['train'];y=data['y'];weight=data['weight']
    models_dir=folder/'models';models_dir.mkdir(exist_ok=True)
    report_path=REPORT/('NATIVE_BASELINES_V2_'+study.upper()+'.json')
    if report_path.exists():raise FileExistsError('Do not overwrite prior fitted results')
    report={'study':study,'status':'RUNNING','scope':'Retrospective native archive; not physical confirmation',
            'registration_sha256':sha(REG),'dataset_receipt_sha256':sha(folder/'DATA_RECEIPT.json'),
            'training_entries':int(train.sum()),'arms':{}}
    dump(report_path,report)
    mean=float(np.average(y[train],weights=weight[train]))
    for name,options in config['models'].items():
        start=time.monotonic();bundle={'mode':name,'mean':mean,'policy_dim':receipt['policy_dim']}
        if name=='program_mean':
            ids=collections.defaultdict(list)
            for i,r in enumerate(rows):
                if train[i]:ids[r['program_id']].append(i)
            bundle['means']={p:float(np.average(y[ix],weights=weight[ix])) for p,ix in ids.items()}
        elif name in {'extra_trees','policy_trees'}:
            params={k:v for k,v in options.items() if k!='features'}
            model=ExtraTreesRegressor(random_state=config['seed'],**params)
            xx=x[:,-receipt['policy_dim']:] if name=='policy_trees' else x
            model.fit(xx[train],y[train],sample_weight=weight[train]);bundle['model']=model
        elif name=='boosted_trees':
            model=HistGradientBoostingRegressor(random_state=config['seed'],**options)
            with threadpool_limits(8):model.fit(x[train],y[train],sample_weight=weight[train])
            bundle['model']=model
        elif name=='nearest':
            scaler=StandardScaler().fit(x[train],sample_weight=weight[train])
            model=NearestNeighbors(n_neighbors=min(options['n_neighbors'],int(train.sum())),algorithm='brute',n_jobs=8)
            model.fit(scaler.transform(x[train]));bundle.update(model=model,scaler=scaler,targets=y[train],weights=weight[train])
        with threadpool_limits(8):pred=predict_saved(bundle,x,rows)
        assert np.isfinite(pred).all()
        dest=models_dir/(name+'.joblib');joblib.dump(bundle,dest,compress=3)
        loaded=joblib.load(dest)
        with threadpool_limits(8):reloaded=predict_saved(loaded,x,rows)
        np.testing.assert_array_equal(pred,reloaded)
        np.save(folder/(name+'_predictions.npy'),pred,allow_pickle=False)
        panels={};panel_names=sorted({r['panel'] for r in rows if r['panel']!='train'})
        for panel in panel_names:
            use=np.asarray([r['panel']==panel for r in rows]);rr=[r for r,u in zip(rows,use) if u]
            dd={k:v[use] for k,v in data.items()}
            panels[panel]=metric(rr,dd,pred[use],bootstrap=True)
            panels[panel]['by_case']={}
            for case in sorted({r['case'] for r in rr}):
                cc=np.asarray([r['case']==case for r in rr])
                panels[panel]['by_case'][case]=metric([r for r,c in zip(rr,cc) if c],{k:v[cc] for k,v in dd.items()},pred[use][cc])
        report['arms'][name]={'seconds':time.monotonic()-start,'reload_predictions_exact':True,
            'model_sha256':sha(dest),'predictions_sha256':sha(folder/(name+'_predictions.npy')),'panels':panels}
        dump(report_path,report);print(json.dumps({'study':study,'model':name,'seconds':report['arms'][name]['seconds']}),flush=True)
    report['status']='COMPLETE';dump(report_path,report)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['register','build','fit'])
    parser.add_argument('--study');args=parser.parse_args()
    if args.phase=='register':
        if REG.exists():raise FileExistsError('Registration exists; amend rather than overwrite')
        dump(REG,{'status':'FROZEN_BEFORE_BASELINE_FITTING','scope':'Native archive non-neural controls only; whole mission remains incomplete',
                  'sklearn':sklearn.__version__,'dependencies':dependencies(),'registered_at_unix':time.time(),
                  'amendment_sha256':sha(REPORT/'NATIVE_BASELINES_AMENDMENT_V2.json')})
        print('Registered baseline configuration, source and inputs')
    elif args.phase=='build':build(args.study)
    else:fit(args.study)


if __name__=='__main__':main()
