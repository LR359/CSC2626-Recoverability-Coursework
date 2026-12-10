"""Full neural history/profile caches for the seven existing transfer protocols.

Reconstruct each baseline's exact candidate population and training-reference
replacements. Use that protocol's frozen TRAIN-only normalization. Store original
targets for retrospective evaluation, with a separate strict training view.
"""
import argparse
import collections
import copy
import gc
from pathlib import Path
import time

import numpy as np

from .common import BULK,REPORT,dump,sha
from .course_core_preflight import read
from .profile_batches import NativeProfileStore
from .program_sampling import current_training_runs
from .direct_archive_data import hierarchical_weights
from .native_baselines import panel_for,dependencies,verify_registration
from .baseline_features import history_features

OUT=BULK/'transfer_neural_data_v3'
STUDIES=['family_stopping_squeeze','family_lateral_escape','family_occluded_vulnerable',
         'family_merge_interaction','family_narrow_overtake','composition','policy_parameter']


def training_targets(arrays,allowed):
    """Erase excluded values as well as masks; no held label reaches a loss."""
    result={}
    for key,value in arrays.items():
        if not key.startswith('target_'):continue
        mask=allowed.reshape(allowed.shape+(1,)*(value.ndim-2))
        result[key[7:]]=np.where(mask,value,np.zeros((),dtype=value.dtype))
    return result


def build(study):
    assert study in STUDIES
    folder=OUT/study;assert not folder.exists(),'Preserve previous cache'
    verify_registration();allowed,_=current_training_runs(study)
    normalizer=BULK/'normalization_v1'/(study+'.json')
    assert set(read(normalizer)['training_runs'])==allowed
    baseline=BULK/'native_baselines_v2'/study
    baseline_receipt=read(baseline/'DATA_RECEIPT.json')
    for name,h in baseline_receipt['outputs'].items():assert sha(baseline/name)==h
    expected=read(baseline/'rows.json');replacements=read(baseline/'reference_replacements.json')
    roles_path=(BULK/'family_protocols_v1'/(study[7:]+'.json') if study.startswith('family_')
                else BULK/'transfer_protocols_v2/run_roles.json')
    roles={r['run_id']:r for r in read(roles_path)}
    sources=dependencies();sources.update({str(p):sha(p) for p in [Path(__file__),normalizer,roles_path,
        baseline/'DATA_RECEIPT.json',baseline/'rows.json',baseline/'reference_replacements.json',baseline/'data.npz']})
    store=NativeProfileStore(study);ids=sorted({r['history_id'] for r in expected})
    replace={r['history_id']:r for r in replacements}
    for hid,row in replace.items():
        p=copy.deepcopy(store.profiles[hid]);assert p['reference_run']==row['original']
        assert row['training_reference'] in allowed;p['reference_run']=row['training_reference'];store.profiles[hid]=p
    folder.mkdir(parents=True)
    dump(folder/'STARTED.json',dict(study=study,pid=__import__('os').getpid(),created_unix=time.time(),sources=sources))
    try:
        obs,policies,valid,target,pids,metadata=store.batch(ids,context_s=4.)
        panels=np.full(valid.shape,-1,np.int16)
        names=sorted({r['panel'] for r in expected});lookup={name:i for i,name in enumerate(names)}
        candidate_weight=np.zeros(valid.shape,np.float32);train_allowed=np.zeros(valid.shape,bool)
        programs={p['program_id']:p for p in read(BULK/'policy_programs_v1/programs.json')}
        rows=[];reference_checks=[]
        for i,(hid,m) in enumerate(zip(ids,metadata)):
            p=store.profiles[hid];m['engine']=store.sequences.runs[p['reference_run']]['engine']
            m['reference_run']=p['reference_run'];m['study']=study
            candidates=[]
            for j,e in enumerate(p['entries']):
                if not valid[i,j]:continue
                panel=panel_for(study,p['split_candidate'],e,roles)
                eligible_reference=p['reference_run'] in allowed and set(e['run_ids'])<=allowed
                if panel=='train' and not eligible_reference:panel='unavailable_training_reference'
                panels[i,j]=lookup[panel];train_allowed[i,j]=panel=='train'
                if panel=='train':
                    assert eligible_reference
                    candidates.append(dict(family=programs[pids[i][j]]['family'],program=pids[i][j],column=j))
                    reference_checks.append(dict(history_id=hid,reference_run=p['reference_run'],run_ids=e['run_ids']))
                rows.append(dict(row_id=len(rows),history_id=hid,component_id=m['component_id'],case=m['case'],engine=m['engine'],
                    program_id=pids[i][j],panel=panel,original_policy_name_reference_only=e['policy_name'],
                    profile_index=i,candidate_index=j))
            if candidates:
                for c,w in zip(candidates,hierarchical_weights(candidates,['family','program'])):candidate_weight[i,c['column']]=w
        assert [{k:v for k,v in r.items() if k not in ['profile_index','candidate_index']} for r in rows]==expected
        train=(train_allowed & (target['margin_valid']|target['upper_bound_valid'])).any(1)
        weight=np.zeros(len(ids),np.float64)
        weight[train]=hierarchical_weights([m for m,use in zip(metadata,train) if use],['engine','case','component_id'])
        assert abs(weight.sum()-1)<1.e-10
        # Independent baseline readback: neural histories must reconstruct the
        # already qualified non-neural features and exactly the same targets.
        with np.load(baseline/'data.npz',allow_pickle=False) as archive:
            prior={key:archive[key] for key in archive.files}
            features={i:history_features(obs,i) for i in range(len(ids))};maximum_error=0.
            for row in rows:
                i,j,n=row['profile_index'],row['candidate_index'],row['row_id']
                x=np.concatenate([features[i],policies[i,j]])
                assert x.shape==prior['x'][n].shape
                error=float(np.max(np.abs(x-prior['x'][n])));maximum_error=max(maximum_error,error)
                assert error==0.,(study,n,error)
                for key,old in [('margin','y'),('margin_valid','complete'),('classification_valid','classified'),
                                ('support_label','supported'),('upper_bound','upper'),('upper_bound_valid','upper_valid')]:
                    assert np.asarray(target[key][i,j],dtype=prior[old].dtype)==prior[old][n],(key,n)
            assert int((train_allowed & target['margin_valid']).sum())==int(prior['train'].sum())
        arrays={**{'obs_'+k:v for k,v in obs.items()},**{'target_'+k:v for k,v in target.items()},
            'policies':policies,'candidate_valid':valid,'candidate_weight':candidate_weight,'train_allowed':train_allowed,
            'panel_code':panels,'train':train,'sampling_weight':weight}
        shapes={};conversion_error={}
        for key,value in arrays.items():
            if value.dtype.kind=='f' and key!='sampling_weight':
                original=value;value=value.astype(np.float32)
                conversion_error[key]=float(np.max(np.abs(original.astype(np.float64)-value.astype(np.float64))))
            assert np.isfinite(value).all(),key
            np.save(folder/(key+'.npy'),value,allow_pickle=False)
            shapes[key]=dict(shape=list(value.shape),dtype=str(value.dtype),bytes=value.nbytes)
        dump(folder/'profiles.json',metadata);dump(folder/'rows.json',rows);dump(folder/'panel_names.json',names)
        dump(folder/'training_reference_checks.json',reference_checks)
        permitted=sorted(allowed);dump(folder/'permitted_training_runs.json',permitted)
        for p,h in sources.items():assert sha(p)==h,p
        result=dict(status='COMPLETE_TRANSFER_NEURAL_CACHE_PENDING_READER_QUALIFICATION',study=study,sources=sources,
            profiles=len(ids),candidate_entries=len(rows),training_profiles=int(train.sum()),
            training_exact_entries=int((train_allowed & target['margin_valid']).sum()),
            training_bound_entries=int((train_allowed & target['upper_bound_valid']).sum()),
            permitted_training_trajectories=len(allowed),reference_replacements=len(replacements),
            baseline_features_max_abs_error=maximum_error,baseline_all_targets_exact_after_declared_float32_conversion=True,
            panels=dict(collections.Counter(r['panel'] for r in rows)),normalizer_sha256=sha(normalizer),
            arrays=shapes,float32_conversion_max_abs_error=conversion_error,total_array_bytes=sum(r['bytes'] for r in shapes.values()),
            artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()},
            scientific_fit_credit=0,training_released=False,
            scope='Existing retrospective archive transfer protocols only. No fresh confirmation or full-project physical certification.')
        dump(folder/'RECEIPT.json',result);dump(REPORT/('TRANSFER_NEURAL_DATA_V3_'+study.upper()+'.json'),result)
        print({k:result[k] for k in ['study','profiles','candidate_entries','training_profiles','training_exact_entries','training_bound_entries','total_array_bytes']},flush=True)
        del store,obs,target,arrays;gc.collect()
        return result
    except Exception as exc:
        dump(folder/'FAILED.json',dict(status='FAILED',error=repr(exc),scientific_fit_credit=0));raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',choices=STUDIES+['all'],default='all');a=p.parse_args()
    results=[build(s) for s in (STUDIES if a.study=='all' else [a.study])]
    if a.study=='all':dump(REPORT/'TRANSFER_NEURAL_DATA_CAMPAIGN_V3.json',dict(status='COMPLETE_ALL_SEVEN_TRANSFER_CACHES',
        results=[{k:r[k] for k in ['study','profiles','candidate_entries','training_profiles','training_exact_entries','training_bound_entries']} for r in results],
        scientific_fit_credit=0,training_released=False))


if __name__=='__main__':main()
