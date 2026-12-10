"""Inference-only proposal parallelism with process-local CUDA/RNG/native state.

All proposals retain all registered samples. No batch-size change inside model
operations, no shared random generator, and no change to the serial adapter.
"""
import concurrent.futures
import copy
import multiprocessing
import os
import time
import numpy as np
import torch
from .common import sha
from .course_core_preflight import read
from .course_anchored_world_v1 import CourseAnchoredWorld
from .causal_parameter_profiles_v2 import CausalParameterProfiles

_ADAPTER=None


def initialize(config):
    global _ADAPTER
    for path,expected in config['sources'].items():
        if sha(path)!=expected:raise ValueError('Changed parallel inference source: '+path)
    torch.set_num_threads(config['cpu_threads']);torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_device(config['device'])
    torch.cuda.set_per_process_memory_fraction(config['memory_limit_gib']*2**30/torch.cuda.get_device_properties(config['device']).total_memory)
    normalizer=read(config['normalizer_path'])
    saved=torch.load(config['checkpoint'],map_location='cpu',weights_only=False)
    assert saved['normalizer_sha256']==sha(config['normalizer_path'])
    model=CourseAnchoredWorld(normalizer,width=config['width'],latent=config['latent']).to('cuda').eval()
    model.load_state_dict(saved['model']);del saved
    _ADAPTER=CausalParameterProfiles(model,config['query'],config['box'],config['successor_candidates'],normalizer,config['steps'])


def evaluate_chunk(start,points,keys):
    if _ADAPTER is None:raise RuntimeError('Uninitialized inference worker')
    cpu=torch.get_rng_state().clone();gpu=torch.cuda.get_rng_state().clone();tick=time.monotonic()
    result=_ADAPTER.evaluate(points,keys)
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
    return dict(start=start,result=result,pid=os.getpid(),elapsed_s=time.monotonic()-tick,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,caller_rng_unchanged=True)


def combine(chunks,proposals,samples):
    """Restore original proposal/sample order without changing accounting."""
    if not chunks:raise ValueError('No completed proposal chunks')
    chunks=sorted(chunks,key=lambda x:x['start']);offset=0;results=[];paths=[]
    for chunk in chunks:
        if chunk['start']!=offset:raise ValueError('Gap, overlap or duplicate proposal chunk')
        r=chunk['result'];n=r['proposal_evaluations']
        if n<=0 or r['samples_per_proposal']!=samples:raise ValueError('Changed proposal/sample count')
        if r['valid'].shape!=(n,samples) or len(r['programs'])!=n or len(r['paths'])!=n*samples:
            raise ValueError('Incomplete proposal chunk')
        if results:
            for key in ['history_key','successor_program_keys']:
                if r[key]!=results[0][key]:raise ValueError('Mixed query or successor bank')
        for i,p in enumerate(r['paths']):
            if (p['proposal'],p['sample_index'])!=divmod(i,samples):raise ValueError('Changed sample ordering')
            item=dict(p);item['proposal']+=offset;paths.append(item)
        offset+=n;results.append(r)
    if offset!=proposals:raise ValueError('Incomplete proposal coverage')
    predictions={k:np.concatenate([r['predictions'][k] for r in results],axis=0) for k in results[0]['predictions']}
    valid=np.concatenate([r['valid'] for r in results],axis=0)
    result=dict(predictions=predictions,valid=valid,paths=paths,
        programs=[p for r in results for p in r['programs']],history_key=results[0]['history_key'],
        successor_program_keys=results[0]['successor_program_keys'],samples_per_proposal=samples,
        proposal_evaluations=proposals,path_requests=proposals*samples,completed_paths=int(valid.sum()),
        requested_steps=sum(r['requested_steps'] for r in results),valid_steps=sum(r['valid_steps'] for r in results),
        physical_reference_checks=sum(r['physical_reference_checks'] for r in results),
        physical_executions=sum(r['physical_executions'] for r in results),training_release=False)
    assert result['valid_steps']==sum(p['valid_steps'] for p in paths)
    return result


class ParallelParameterProfiles:
    def __init__(self,config,workers=4):
        if type(workers) is not int or not 1<=workers<=4:raise ValueError('One to four registered workers required')
        if config['device']!=0 or config['cpu_threads']!=2 or config['memory_limit_gib']!=1.:
            raise ValueError('Only qualified device/thread/memory settings supported')
        self.config=copy.deepcopy(config);self.workers=workers;self.closed=False;self.last_workers=[]
        for path,h in config['sources'].items():
            if sha(path)!=h:raise ValueError('Changed inference source: '+path)
        self.pool=concurrent.futures.ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(self.config,))

    def evaluate(self,points,sample_keys,*,progress=None):
        if self.closed:raise RuntimeError('Closed inference pool')
        points=np.asarray(points);keys=np.asarray(sample_keys)
        if points.ndim!=2 or not len(points) or not np.isfinite(points).all():raise ValueError('Finite nonempty proposal matrix required')
        if keys.ndim!=1 or keys.dtype!=np.int64 or len(keys) not in (1,32) or np.any(keys<0) or len(set(keys.tolist()))!=len(keys):
            raise ValueError('Unchanged deterministic or32-sample keys required')
        futures=[];start=0
        for indices in np.array_split(np.arange(len(points)),min(len(points),self.workers)):
            part=points[indices].copy();futures.append(self.pool.submit(evaluate_chunk,start,part,keys.copy()));start+=len(part)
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

    def close(self):
        if not self.closed:self.pool.shutdown(wait=True,cancel_futures=True);self.closed=True

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
