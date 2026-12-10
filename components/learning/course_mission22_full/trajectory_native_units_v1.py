"""Contiguous native-unit trajectories for strictly fold-specific normalization."""
import collections
import json
from pathlib import Path
import time

import numpy as np

from .common import ROOT,BULK,REPORT,dump,sha
from .data_loading import Normalizer,pack_history,policy_schema
from .observations import SequenceStore

OUT=BULK/'trajectory_native_units_v1'
FIELDS=('ego','actors','actor_visible','policy_obs','policy_obs_valid','past_actions')


def build():
    if OUT.exists():raise FileExistsError('Preserve trajectory cache')
    OUT.mkdir();store=SequenceStore();normalizer_path=OUT/'identity_normalizer.json'
    names=policy_schema(store)
    identity=dict(policy_observation_names=list(names),statistics={
        key:dict(mean=[0.]*size,std=[1.]*size) for key,size in [('ego',32),('actors',11),('policy_obs',len(names))]},
        scope='Fixed identity transform, no fitted statistics or training population',training_runs=[])
    dump(normalizer_path,identity);norm=Normalizer.load(normalizer_path)
    split={r['run_id']:r for r in json.loads((BULK/'split_candidates_v2/runs.json').read_text())}
    metadata=[];offset=0
    for rid in sorted(store.runs,key=lambda key:(store.runs[key]['shard'],key)):
        r=store.runs[rid]
        metadata.append({'run_id':rid,'start':offset,'length':r['length'],'engine':r['engine'],'case':r['case'],
            'component_id':split[rid]['component_id'],'split':split[rid]['split_candidate'],'source_shard':r['shard']})
        offset+=r['length']
    first=store.history(metadata[0]['run_id'],metadata[0]['length']-1)
    values,masks=pack_history(first,norm.names);values=norm.transform(values,masks)
    arrays={name:np.lib.format.open_memmap(OUT/(name+'.npy'),mode='w+',dtype=values[name].dtype,
             shape=(offset,)+values[name].shape[1:]) for name in FIELDS}
    arrays['t']=np.lib.format.open_memmap(OUT/'t.npy',mode='w+',dtype=np.float32,shape=(offset,))
    arrays['generation']=np.lib.format.open_memmap(OUT/'generation.npy',mode='w+',dtype=np.int32,shape=(offset,16))
    start=time.monotonic();coverage=collections.Counter()
    for number,row in enumerate(metadata):
        rid=row['run_id'];sl=slice(row['start'],row['start']+row['length']);source=store.arrays(rid)
        # One whole causal pass retains prior controller/track memory. Query
        # windows later reset their local first-dt field, matching history_batch.
        history=store.history(rid,row['length']-1)
        packed,masks=pack_history(history,norm.names);packed=norm.transform(packed,masks)
        for name in FIELDS:
            assert np.isfinite(packed[name]).all();arrays[name][sl]=packed[name]
        arrays['t'][sl]=source['t']
        arrays['generation'][sl]=np.cumsum(source['actor_free_new'],axis=0,dtype=np.int32)
        coverage[row['engine']+':'+row['case']+':'+row['split']]+=row['length']
        if (number+1)%2000==0:print(json.dumps({'runs':number+1,'ticks':row['start']+row['length'],'seconds':time.monotonic()-start}),flush=True)
    for value in arrays.values():value.flush()
    dump(OUT/'runs.json',metadata)
    sources=[Path(__file__),Path(__file__).with_name('data_loading.py'),Path(__file__).with_name('observations.py'),
        Path(__file__).with_name('trajectory_batches.py'),normalizer_path,BULK/'split_candidates_v2/runs.json',
        REPORT/'SEQUENCE_READBACK.json',REPORT/'CAUSAL_ENRICHMENT.json',REPORT/'REAL_DATA_INTERFACE_VERIFICATION.json']
    receipt={'status':'BUILT_NOT_YET_QUERY_VERIFIED','runs':len(metadata),'ticks':offset,'normalizer_path':str(normalizer_path),
        'seconds':time.monotonic()-start,'normalization':'Native units; fixed identity transform with no fitted population. Fold statistics apply only in the role-aware reader.',
        'coverage_ticks':dict(coverage),'arrays':{key:{'shape':list(a.shape),'dtype':str(a.dtype),'bytes':a.nbytes} for key,a in arrays.items()},
        'total_array_bytes':sum(a.nbytes for a in arrays.values()),'dependencies':{str(p):sha(p) for p in sources},
        'artifacts':{p.name:sha(p) for p in OUT.iterdir() if p.is_file()},
        'scope':'Causal observations and generation metadata, no model weights or robust labels; future supervision is a separate API.'}
    dump(OUT/'RECEIPT.json',receipt);dump(REPORT/'TRAJECTORY_NATIVE_UNITS_V1.json',receipt)
    print(json.dumps({k:receipt[k] for k in ['status','runs','ticks','total_array_bytes','seconds']}),flush=True)


if __name__=='__main__':build()
