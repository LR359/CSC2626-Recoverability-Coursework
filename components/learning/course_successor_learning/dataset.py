"""Independent continuation profiles and horizon-specific public-history views.

The causal controller cache contains only history up to the ORIGINAL query. The
learned model never receives scene labels, actor names, future controls or the
reference margin as an input. Recorded future actions remain separately named
training targets / diagnostic inputs, never inputs to causal_batch.
"""
import copy
import numpy as np
from .common import read, write, sha, trace
from .audit import history_view
from course_comparison.data import descriptor, FEATURES, DESC
from course_transfer import data as matching
from course_transfer.adapter import replay


def pack(collection, config, split):
    cfg=read(config)
    jobs=[j for j in cfg['jobs'] if j['course_group']['split']==split and not j.get('repeat_of')]
    assert jobs, split
    output=collection/(split+'_data.json')
    assert not output.exists(), 'Preserve packed datasets; use a new version'
    assert all((collection/'runs'/j['tag']/'reference.json').exists() for j in jobs)
    old_config=matching.CONFIG;matching.CONFIG=config
    arrays={};profiles={};records=[];cache={};snapshots={}
    try:
        for job in jobs:
            path=collection/'runs'/job['tag'];ref=read(path/'reference.json');rows=trace(path)
            anchor=job['anchor_tag'];anchor_path=collection/'runs'/anchor
            if anchor not in cache:
                cache[anchor]=(trace(anchor_path),read(anchor_path/'reference.json'))
            parent,parent_ref=cache[anchor]
            start=parent_ref['original_query_s'];h=job['successor_horizon_s']
            q=ref['query_time_s'];valid_query=q is not None and start is not None
            alignment=matching.match(rows,parent,q) if valid_query else dict(matched=False,reason='Missing query')
            if valid_query:
                alignment['matched'] &= abs(ref['original_query_s']-start)<=.04 and abs(q-start-h)<=1e-6
                frame=rows[round(q/.02)]['pre_frame']
                prefix_contact=any(c['frame']<=frame for c in ref['source_evaluator']['ego_contacts'])
            else:prefix_contact=False
            control=replay(path)
            assert control['query_equal'] and max(control[k] for k in ['request_max_error','control_max_error','tracker_memory_max_error','queue_max_error'])<=1e-9
            policy=job.get('continuation_policy',job['policy'])
            record=dict(tag=job['tag'],group=job['course_group']['id'],context=job['course_group']['context'],
                split=split,anchor=anchor,prefix=job['prefix_id'],horizon_s=h,policy=policy['id'],
                complete=len(rows)==round(job['duration']/job['dt']) and abs(rows[-1]['post_time_s']-job['duration'])<1e-6 and ref['horizon_end_s']==job['duration'],
                physical_resolved=ref['resolved'],status=ref['status'],quality_failures=ref['quality_failures'],
                raw_margin=ref['margin'],margin=float(np.clip(ref['margin'],-2,2)),components=ref['components'],
                progress_m=ref['progress_m'],ego_contact=ref['ego_contact'],
                alignment=alignment,prefix_contact=prefix_contact,has_query=valid_query,
                resolved=bool(ref['resolved'] and alignment['matched'] and not prefix_contact),
                descriptor=descriptor(policy,h>0).tolist(),control_replay=control,
                trace_sha256=sha(path/'trace.jsonl.gz'),reference_sha256=sha(path/'reference.json'))
            records.append(record)
            if not valid_query:continue
            key=job.get('profile_id',anchor+'_h'+str(h))
            if key not in profiles:
                view,qi=history_view(parent,start,start+h)
                first_impact=min([c['frame'] for c in parent_ref['source_evaluator']['ego_contacts']] or [10**20])
                view['valid']=np.asarray([parent[round(float(t)/.02)]['pre_frame']<first_impact for t in view['time'][1:]],np.float32)
                arrays.update({key+'_'+k:v for k,v in view.items()})
                profiles[key]=dict(id=key,group=record['group'],context=record['context'],split=split,
                    anchor=anchor,prefix=record['prefix'],horizon_s=h,query_index=qi,
                    successor_index=len(view['time'])-1,members=[],policies=[],descriptors=[],targets=[],mask=[])
                if anchor not in snapshots:
                    snapshots[anchor]=dict(adapter=replay(anchor_path,stop_before=round(start/.02)),
                        packet=copy.deepcopy(parent[round(start/.02)]['observation']),
                        query_time_s=start,trace_sha256=sha(anchor_path/'trace.jsonl.gz'))
            profile=profiles[key]
            profile['members'].append(job['tag']);profile['policies'].append(policy['id'])
            profile['descriptors'].append(record['descriptor']);profile['targets'].append(record['margin']);profile['mask'].append(record['resolved'])
            print('PACKED',job['tag'],'qualified',record['resolved'],flush=True)
    finally:matching.CONFIG=old_config
    np.savez_compressed(str(collection/(split+'_data.npz')),**arrays)
    # Local trusted cache; never load arbitrary downloaded pickle/controller data.
    import pickle
    with (collection/(split+'_controllers.pkl')).open('wb') as f:pickle.dump(snapshots,f)
    write(output,dict(records=records,profiles=list(profiles.values()),features=FEATURES,descriptor_fields=DESC,
        config_sha256=sha(config),arrays_sha256=sha(collection/(split+'_data.npz')),
        controllers_sha256=sha(collection/(split+'_controllers.pkl')),
        causal_input_scope='Query packet and pre-query controller memory only; future observations/actions separated in arrays.',
        assigned=len(jobs),qualified=sum(r['resolved'] for r in records),
        missing_queries=sum(not r['has_query'] for r in records)))
    return output


class Dataset:
    def __init__(self, collection, split, device='cuda'):
        import pickle
        self.collection=collection;self.split=split;self.device=device
        self.meta=read(collection/(split+'_data.json'))
        for suffix,key in [('data.npz','arrays_sha256'),('controllers.pkl','controllers_sha256')]:
            assert sha(collection/(split+'_'+suffix))==self.meta[key]
        self.arrays=np.load(str(collection/(split+'_data.npz')),allow_pickle=False)
        with (collection/(split+'_controllers.pkl')).open('rb') as f:self.controllers=pickle.load(f)
        self.profiles=self.meta['profiles']

    def batch(self, indices):
        import torch
        profiles=[self.profiles[i] for i in indices]
        n=len(profiles);length=max(p['successor_index']+1 for p in profiles)
        k=len(profiles[0]['policies'])
        assert all(p['policies']==profiles[0]['policies'] for p in profiles), 'Compare aligned candidate libraries only'
        x=np.zeros((n,length,99),np.float32);m=x.copy()
        a=np.zeros((n,length-1,30),np.float32);valid=np.zeros((n,length-1),np.float32)
        intervals=[];snapshots=[];packets=[]
        for i,p in enumerate(profiles):
            tag=p['id'];end=p['successor_index'];q=p['query_index'];size=end+1
            x[i,:size]=self.arrays[tag+'_obs'];m[i,:size]=self.arrays[tag+'_mask']
            a[i,:end]=self.arrays[tag+'_action'];valid[i,:end]=self.arrays[tag+'_valid']
            intervals.append([int(v) for v in self.arrays[tag+'_interval_ticks'][q:]])
            c=self.controllers[p['anchor']];snapshots.append(c['adapter']);packets.append(c['packet'])
        def tensor(value,dtype=None):return torch.as_tensor(value,device=self.device,dtype=dtype)
        return dict(obs=tensor(x),mask=tensor(m),action=tensor(a),valid=tensor(valid),
            query=tensor([p['query_index'] for p in profiles]),end=tensor([p['successor_index'] for p in profiles]),
            descriptors=tensor(np.asarray([p['descriptors'] for p in profiles],np.float32)),
            targets=tensor(np.asarray([p['targets'] for p in profiles],np.float32)),
            resolved=tensor(np.asarray([p['mask'] for p in profiles],bool)),
            intervals=intervals,snapshots=snapshots,packets=packets,profiles=profiles)
