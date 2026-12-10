"""Fit all nested subset normalizers from native-unit TRAIN observations only."""
import collections
import json
from pathlib import Path
import time

import numpy as np

from .common import ROOT,BULK,REPORT,dump,sha
from .data_loading import MaskedMoments,EGO_CONTINUOUS,ACTOR_CONTINUOUS
from .data_scaling_selection_v1 import OUT,REG,read
from .trajectory_batches import TrajectoryCache


def raw_masks(raw,sl):
    values={k:np.asarray(raw[k][sl]) for k in ['ego','actors','policy_obs']}
    masks={k:np.ones(v.shape,bool) for k,v in values.items()}
    ego=values['ego'];m=masks['ego']
    m[...,5:9]=ego[...,9,None]>.5
    m[...,10:19]=ego[...,19:28]>.5
    m[...,28]=ego[...,29]>.5;m[...,30]=ego[...,31]>.5
    masks['actors'][...,:7]=np.asarray(raw['actor_visible'][sl])[...,None]
    masks['actors'][...,9]=values['actors'][...,10]>.5
    masks['policy_obs']=np.asarray(raw['policy_obs_valid'][sl],bool)
    return values,masks


def main():
    output=OUT/'normalization_v1';assert not output.exists()
    selection=read(OUT/'SELECTION.json');registration=read(REG)
    for p,h in registration['sources'].items():assert sha(p)==h,p
    subsets={name:read(d['path']) for name,d in selection['subsets'].items()}
    for name,d in selection['subsets'].items():assert sha(d['path'])==d['sha256']
    allowed={name:set(d['eligible_trajectory_runs']) for name,d in subsets.items()}
    full=read(BULK/'normalization_v1/archive.json');names=full['policy_observation_names']
    cache=TrajectoryCache(BULK/'trajectory_native_units_v1',verify=True)
    identity=read(cache.receipt['normalizer_path'])
    assert identity['policy_observation_names']==names and not identity['training_runs']
    assert all(not any(v['mean']) and all(x==1 for x in v['std']) for v in identity['statistics'].values())
    output.mkdir()
    sources=[Path(__file__),REG,OUT/'SELECTION.json',BULK/'trajectory_native_units_v1/RECEIPT.json',
        Path(__file__).with_name('data_loading.py')]
    dump(output/'REGISTRATION.json',dict(sources={str(p):sha(p) for p in sources},
        selection_sha256=sha(OUT/'SELECTION.json'),method='Masked population moments of every selected native TRAIN tick once',
        held_values_used=False,original_full_normalizer_changed=False))
    stats={name:{key:MaskedMoments(n) for key,n in [('ego',32),('actors',11),('policy_obs',len(names))]} for name in allowed}
    counts={name:collections.Counter() for name in allowed};visited=[];start=time.monotonic()
    selected=set.union(*allowed.values())
    for number,rid in enumerate(sorted(selected,key=lambda r:cache.runs[r]['start']),1):
        run=cache.runs[rid];assert run['split']=='train'
        sl=slice(run['start'],run['start']+run['length'])
        values,masks=raw_masks(cache.arrays,sl)
        local={k:MaskedMoments(v.shape[-1]) for k,v in values.items()}
        for key in local:local[key].add(values[key],masks[key])
        for name,ids in allowed.items():
            if rid in ids:
                assert run['component_id'] in subsets[name]['selected_components']
                for key in local:stats[name][key].merge(local[key])
                counts[name]['runs']+=1;counts[name]['ticks']+=run['length']
        visited.append(rid)
        if number%1000==0:print(json.dumps(dict(runs=number,total=len(selected),seconds=time.monotonic()-start)),flush=True)
    assert set(visited)==selected and len(visited)==len(selected)
    results={}
    for name in subsets:
        assert counts[name]['runs']==len(allowed[name])
        path=output/f'{name}.json'
        document=dict(study='data_scaling_'+name,policy_observation_names=names,
            statistics={k:m.export(EGO_CONTINUOUS if k=='ego' else ACTOR_CONTINUOUS if k=='actors' else None) for k,m in stats[name].items()},
            training_runs=sorted(allowed[name]),counts=dict(counts[name]),subset_sha256=selection['subsets'][name]['sha256'],
            normalizer_registration_sha256=sha(output/'REGISTRATION.json'),no_clipping=True,
            unobserved_or_constant_std=1.,label_values_used=False,held_or_omitted_training_values_used=False)
        dump(path,document);results[name]=dict(path=str(path),sha256=sha(path),**counts[name])
    receipt=dict(status='ALL_THREE_SUBSET_TRAIN_ONLY_NORMALIZERS_FITTED_VERIFICATION_PENDING',subsets=results,
        unique_runs_read=len(visited),seconds=time.monotonic()-start,scientific_fit_credit=0,
        training_released=False,sources={str(p):sha(p) for p in sources})
    dump(output/'RECEIPT.json',receipt);dump(REPORT/'DATA_SCALING_NORMALIZATION_V1.json',receipt)
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=='__main__':main()
