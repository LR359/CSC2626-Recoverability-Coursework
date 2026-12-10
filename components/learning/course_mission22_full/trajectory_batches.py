"""Vectorized window gathering with separate observation and future APIs."""
import json
from pathlib import Path

import numpy as np

from .common import BULK,sha
from .data_loading import HORIZONS_S

CACHE=BULK/'trajectory_cache_v1'


class TrajectoryCache:
    def __init__(self,folder=CACHE,verify=False):
        self.folder=folder;self.receipt=json.loads((folder/'RECEIPT.json').read_text())
        self.normalization=json.loads(Path(self.receipt['normalizer_path']).read_text())['statistics']
        if verify:
            for name,digest in self.receipt['artifacts'].items():assert sha(folder/name)==digest,name
        self.rows=json.loads((folder/'runs.json').read_text());self.runs={r['run_id']:r for r in self.rows}
        self.arrays={p.stem:np.load(p,mmap_mode='r',allow_pickle=False) for p in folder.glob('*.npy')}

    def history(self,queries,context_s=4.,max_ticks=None):
        """Only run ID/tick selectors are accepted; no future controls or targets."""
        windows=[]
        for rid,q in queries:
            run=self.runs[rid];q=int(q);assert 0<=q<run['length']
            t=self.arrays['t'][run['start']:run['start']+run['length']]
            lo=0 if context_s is None else int(np.searchsorted(t,t[q]-context_s-1e-5))
            windows.append((run['start']+lo,run['start']+q,run['start']))
        lengths=np.array([end-start+1 for start,end,_ in windows]);size=int(lengths.max()) if max_ticks is None else max_ticks
        if lengths.max()>size:raise ValueError('No silent history truncation')
        valid=np.arange(size)[None,:]<lengths[:,None]
        ix=np.array([w[0] for w in windows])[:,None]+np.arange(size)[None,:]
        ix=np.minimum(ix,np.array([w[1] for w in windows])[:,None])
        values={}
        for name in ['ego','actors','actor_visible','policy_obs','policy_obs_valid','past_actions']:
            a=np.asarray(self.arrays[name][ix]);mask=valid.reshape(valid.shape+(1,)*(a.ndim-2))
            values[name]=np.where(mask,a,0)
        # pack_history marks its first local dt as unknown even if prior ticks
        # exist outside this context; preserve that exact input convention.
        values['ego'][:,0,30:32]=0.
        clock=np.asarray(self.arrays['t'][ix]);query_time=np.array([self.arrays['t'][w[1]] for w in windows])
        values['relative_time_s']=np.where(valid,clock-query_time[:,None],0).astype(np.float32)
        # Recompute local dt from the same float32 relative clock as pack_history;
        # subtracting a different query origin can change the final rounding bit.
        dt=np.zeros(valid.shape,np.float32);dt[:,1:]=np.diff(values['relative_time_s'],axis=1)
        dt_valid=valid.copy();dt_valid[:,0]=False
        stats=self.normalization['ego']
        values['ego'][...,30]=np.where(dt_valid,(dt-np.float32(stats['mean'][30]))/np.float32(stats['std'][30]),0)
        values['ego'][...,31]=dt_valid
        values['time_valid']=valid
        return values

    def future(self,queries,max_horizon_s=6.,max_ticks=None):
        """Supervision only. Next-row applied_past equals each outgoing interval
        control for both engines, after the cache's audited causal alignment.
        """
        windows=[];times=[]
        for rid,q in queries:
            run=self.runs[rid];q=int(q);assert 0<=q<run['length']-1
            t=self.arrays['t'][run['start']:run['start']+run['length']]
            end=min(len(t)-1,int(np.searchsorted(t,t[q]+max_horizon_s+1e-5,side='right')-1))
            assert end>q
            windows.append((run['start']+q+1,run['start']+end,run['start']+q))
            times.append(t[q])
        lengths=np.array([end-start+1 for start,end,_ in windows]);size=int(lengths.max()) if max_ticks is None else max_ticks
        if lengths.max()>size:raise ValueError('No silent future truncation')
        valid=np.arange(size)[None,:]<lengths[:,None]
        ix=np.array([w[0] for w in windows])[:,None]+np.arange(size)[None,:]
        ix=np.minimum(ix,np.array([w[1] for w in windows])[:,None])
        clock=np.asarray(self.arrays['t'][ix]);relative=clock-np.asarray(times)[:,None]
        previous=np.concatenate([np.asarray(times)[:,None],clock[:,:-1]],axis=1)
        visibility=np.asarray(self.arrays['actor_visible'][ix])&valid[...,None]
        ego=np.asarray(self.arrays['ego'][ix])[...,:5];actors=np.asarray(self.arrays['actors'][ix])
        output={'ego':np.where(valid[...,None],ego,0),'actors':np.where(visibility[...,None],actors[...,:7],0),
            'actor_visible':visibility,'actor_new':(actors[...,8]>0)&valid[...,None],
            'applied_controls':np.where(valid[...,None],self.arrays['past_actions'][ix],0),
            'dt_s':np.where(valid,clock-previous,0).astype(np.float32),
            'relative_time_s':np.where(valid,relative,0).astype(np.float32),
            'transition_valid':valid,'terminal_known':np.zeros(valid.shape,bool)}
        horizon_indices=[];horizon_valid=[]
        for i,length in enumerate(lengths):
            rel=relative[i,:length];indices=np.searchsorted(rel,np.asarray(HORIZONS_S)-1e-5)
            mask=indices<len(rel);safe=np.minimum(indices,len(rel)-1)
            mask &= np.abs(rel[safe]-np.asarray(HORIZONS_S))<=.051
            horizon_indices.append(np.where(mask,indices,-1));horizon_valid.append(mask)
        output['horizon_indices']=np.stack(horizon_indices);output['horizon_valid']=np.stack(horizon_valid)
        return output

    def generations(self,queries,context_s=4.,max_horizon_s=6.):
        """Identity metadata for target assignment only, never neural features."""
        result=[]
        for rid,q in queries:
            r=self.runs[rid];sl=slice(r['start'],r['start']+r['length']);t=self.arrays['t'][sl]
            lo=int(np.searchsorted(t,t[q]-context_s-1e-5));end=min(len(t)-1,int(np.searchsorted(t,t[q]+max_horizon_s+1e-5,side='right')-1))
            result.append({'history':np.asarray(self.arrays['generation'][r['start']+lo:r['start']+q+1]),
                'query':np.asarray(self.arrays['generation'][r['start']+q]),
                'future':np.asarray(self.arrays['generation'][r['start']+q+1:r['start']+end+1])})
        return result
