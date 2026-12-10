"""Bounded-memory inference transport; full path hashes retain replay identity.

Only worker transport/storage changes. The serial path computation is unchanged.
Full controls/features are hashed before release, not silently called saved traces.
"""
import concurrent.futures
import hashlib
import json
import numpy as np
from . import parallel_parameter_profiles_v1 as base
from .parallel_parameter_profiles_v2 import ParallelParameterProfiles


def json_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def array_sha(value):
    a=np.ascontiguousarray(value)
    h=hashlib.sha256(json.dumps([a.dtype.str,list(a.shape)],separators=(',',':')).encode())
    h.update(a.tobytes());return h.hexdigest()


def compact(result):
    receipts=[]
    for p in result['paths']:
        features=p['features'];assert features.ndim==3 and features.shape[:2]==(1,p['valid_steps'])
        assert len(p['records'])==p['valid_steps'] and np.isfinite(features).all()
        receipt={k:v for k,v in p.items() if k not in ['features','records']}
        receipt.update(features_sha256=array_sha(features),feature_shape=list(features.shape),feature_dtype=features.dtype.str,
            records_sha256=json_sha(p['records']))
        # Proposal indices are local to a worker chunk and are rebound on gather.
        receipt['path_content_sha256']=json_sha({k:v for k,v in receipt.items() if k!='proposal'})
        receipts.append(receipt)
    output={k:v for k,v in result.items() if k!='paths'}
    output.update(path_receipts=receipts,full_paths_retained=False)
    return output


def evaluate_chunk(start,points,keys):
    result=base.evaluate_chunk(start,points,keys)
    result['result']=compact(result['result'])
    return result


def combine(chunks,proposals,samples):
    if not chunks:raise ValueError('No compact chunks')
    chunks=sorted(chunks,key=lambda x:x['start']);offset=0;results=[];receipts=[]
    for chunk in chunks:
        if chunk['start']!=offset:raise ValueError('Missing, overlapping or duplicate chunk')
        r=chunk['result'];n=r['proposal_evaluations']
        if n<=0 or r['samples_per_proposal']!=samples or r['valid'].shape!=(n,samples):raise ValueError('Changed work layout')
        if len(r['programs'])!=n or len(r['path_receipts'])!=n*samples:raise ValueError('Incomplete path receipts')
        if r['full_paths_retained']:raise ValueError('Unexpected full-path transport')
        if results:
            for k in ['history_key','successor_program_keys']:
                if r[k]!=results[0][k]:raise ValueError('Mixed query or continuation bank')
        for i,p in enumerate(r['path_receipts']):
            if (p['proposal'],p['sample_index'])!=divmod(i,samples):raise ValueError('Changed sample order')
            expected=json_sha({k:v for k,v in p.items() if k not in ['proposal','path_content_sha256']})
            if expected!=p['path_content_sha256']:raise ValueError('Changed path receipt')
            receipt=dict(p);receipt['proposal']+=offset;receipts.append(receipt)
        results.append(r);offset+=n
    if offset!=proposals:raise ValueError('Incomplete proposal accounting')
    valid=np.concatenate([r['valid'] for r in results],0)
    return dict(predictions={k:np.concatenate([r['predictions'][k] for r in results],0) for k in results[0]['predictions']},
        valid=valid,path_receipts=receipts,full_paths_retained=False,
        programs=[p for r in results for p in r['programs']],history_key=results[0]['history_key'],
        successor_program_keys=results[0]['successor_program_keys'],samples_per_proposal=samples,
        proposal_evaluations=proposals,path_requests=proposals*samples,completed_paths=int(valid.sum()),
        requested_steps=sum(r['requested_steps'] for r in results),valid_steps=sum(r['valid_steps'] for r in results),
        physical_reference_checks=sum(r['physical_reference_checks'] for r in results),
        physical_executions=sum(r['physical_executions'] for r in results),training_release=False)


class CompactParallelProfiles(ParallelParameterProfiles):
    def replay_proposal(self,result,points,sample_keys,index):
        """Reconstruct one already-scored proposal, charged separately from search."""
        if self.closed:raise RuntimeError('Closed inference pool')
        if type(index) is not int or not 0<=index<result['proposal_evaluations']:raise ValueError('Invalid replay index')
        points=np.asarray(points);keys=np.asarray(sample_keys)
        if len(points)!=result['proposal_evaluations'] or len(keys)!=result['samples_per_proposal']:
            raise ValueError('Replay population/sample mismatch')
        chunk=self.pool.submit(base.evaluate_chunk,0,points[index:index+1].copy(),keys.copy()).result()
        full=chunk['result'];summary=compact(full);n=len(keys)
        if full['programs']!=[result['programs'][index]]:raise ValueError('Replay executable differs')
        for k in ['history_key','successor_program_keys']:
            if full[k]!=result[k]:raise ValueError('Replay source differs')
        for key,value in full['predictions'].items():
            if not np.array_equal(value,result['predictions'][key][index:index+1],equal_nan=True):raise ValueError('Replay score differs')
        if not np.array_equal(full['valid'],result['valid'][index:index+1]):raise ValueError('Replay validity differs')
        for got,wanted in zip(summary['path_receipts'],result['path_receipts'][index*n:(index+1)*n]):
            expected=dict(wanted);expected['proposal']=0
            if got!=expected:raise ValueError('Replay generated path differs from receipt')
        return dict(result=full,original_proposal_index=index,replay_path_requests=n,
            replay_native_steps=full['requested_steps'],used_for_search_ranking=False,exact_receipt_match=True)

    def evaluate_compact(self,points,sample_keys,*,progress=None):
        if self.closed:raise RuntimeError('Closed inference pool')
        points=np.asarray(points);keys=np.asarray(sample_keys)
        if points.ndim!=2 or not len(points) or not np.isfinite(points).all():raise ValueError('Finite proposal matrix required')
        if keys.ndim!=1 or keys.dtype!=np.int64 or len(keys) not in (1,32) or np.any(keys<0) or len(set(keys.tolist()))!=len(keys):
            raise ValueError('Unchanged deterministic or32-sample keys required')
        # Each worker materializes at most4 proposals, regardless of CEM population.
        futures=[self.pool.submit(evaluate_chunk,i,points[i:i+4].copy(),keys.copy()) for i in range(0,len(points),4)]
        chunks=[]
        try:
            for f in concurrent.futures.as_completed(futures):
                chunks.append(f.result())
                if progress is not None:progress(dict(completed_proposals=sum(c['result']['proposal_evaluations'] for c in chunks),requested_proposals=len(points)))
            self.last_workers=[{k:v for k,v in c.items() if k!='result'} for c in chunks]
            return combine(chunks,len(points),len(keys))
        except BaseException:
            for f in futures:f.cancel()
            raise
