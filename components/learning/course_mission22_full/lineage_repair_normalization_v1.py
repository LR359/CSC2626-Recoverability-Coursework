"""Fit eight corrected observation normalizers from unchanged native-unit data."""
import collections
import json
from pathlib import Path
import time

import numpy as np

from .common import BULK, REPORT, dump, sha
from .data_loading import ACTOR_CONTINUOUS, EGO_CONTINUOUS, MaskedMoments
from .data_scaling_normalization_v1 import raw_masks
from .trajectory_batches import TrajectoryCache

OUT=BULK/'lineage_repair_data_v1/normalization_v1'
REG=REPORT/'LINEAGE_REPAIR_NORMALIZATION_V1.json'


def main():
    assert not OUT.exists() and not REG.exists(),'Preserve normalization attempts'
    base=OUT.parent;read=lambda p:json.loads(Path(p).read_text())
    check=REPORT/'LINEAGE_REPAIR_DATA_VERIFICATION_V1.json'
    assert read(check)['status']=='PASS_ALL_EIGHT_POPULATIONS_POLICY_BOUNDS_AND_UNCHANGED_TARGETS'
    source_reg=REPORT/'LINEAGE_REPAIR_DATA_V1.json';registration=read(source_reg)
    assert sha(source_reg)==read(check)['registration_sha256']
    for name,h in registration['outputs'].items():assert sha(base/name)==h,name
    allowed={p.stem:set(read(p)) for p in sorted((base/'training_runs').glob('*.json'))}
    assert len(allowed)==8 and all(ids<=allowed['archive'] for ids in allowed.values())
    cache=TrajectoryCache(BULK/'trajectory_native_units_v1',verify=True)
    identity=read(cache.receipt['normalizer_path']);names=identity['policy_observation_names']
    assert not identity['training_runs']
    assert all(not any(v['mean']) and all(x==1 for x in v['std']) for v in identity['statistics'].values())
    paths=[Path(__file__),check,source_reg,Path(__file__).with_name('data_loading.py'),
           Path(__file__).with_name('data_scaling_normalization_v1.py'),
           BULK/'trajectory_native_units_v1/RECEIPT.json',Path(cache.receipt['normalizer_path'])]
    sources={str(p):sha(p) for p in paths};OUT.mkdir()
    dump(OUT/'REGISTRATION.json',dict(sources=sources,created_unix=time.time(),
        fitted_population='Each revised permitted TRAIN native observation tick exactly once',
        targets_read=False,heldout_values_read=False,training_release=False))
    stats={s:{k:MaskedMoments(n) for k,n in [('ego',32),('actors',11),('policy_obs',len(names))]} for s in allowed}
    counts={s:collections.Counter() for s in allowed};start=time.monotonic()
    for number,rid in enumerate(sorted(allowed['archive'],key=lambda r:cache.runs[r]['start']),1):
        r=cache.runs[rid]
        sl=slice(r['start'],r['start']+r['length'])
        values,masks=raw_masks(cache.arrays,sl)
        local={k:MaskedMoments(v.shape[-1]) for k,v in values.items()}
        for key in local:local[key].add(values[key],masks[key])
        for study,ids in allowed.items():
            if rid not in ids:continue
            for key in local:stats[study][key].merge(local[key])
            counts[study]['runs']+=1;counts[study]['ticks']+=r['length']
        if number%2000==0:print(json.dumps(dict(runs=number,total=len(allowed['archive']),seconds=time.monotonic()-start)),flush=True)
    outputs={}
    for study in allowed:
        assert counts[study]['runs']==len(allowed[study])
        path=OUT/f'{study}.json'
        dump(path,dict(study=study,policy_observation_names=names,training_runs=sorted(allowed[study]),
            statistics={k:m.export(EGO_CONTINUOUS if k=='ego' else ACTOR_CONTINUOUS if k=='actors' else None) for k,m in stats[study].items()},
            counts=dict(counts[study]),registration_sha256=sha(OUT/'REGISTRATION.json'),
            no_clipping=True,constant_unobserved_std=1.,heldout_values_used=False))
        outputs[study]=dict(path=str(path),sha256=sha(path),**counts[study])
    for p,h in sources.items():assert sha(p)==h,p
    result=dict(status='EIGHT_REPAIRED_TRAIN_NORMALIZERS_FITTED_INDEPENDENT_VERIFICATION_PENDING',
        sources=sources,outputs=outputs,seconds=time.monotonic()-start,training_release=False,
        scientific_fit_credit=0,hold_remains=True)
    dump(REG,result);print(json.dumps(result['outputs'],indent=2),flush=True)


if __name__=='__main__':main()
