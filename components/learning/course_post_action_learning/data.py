"""Qualified six-action profiles; separate original-cue and successor histories."""
import copy,pickle,collections,time,subprocess,fcntl
import numpy as np
from .common import ROOT,BASE,CONFIG,read,write,sha,trace,verify
from course_post_action.analyze import prefix_hash,timing_audit
from course_post_action.interface import snapshot
from course_successor_students.two_decision import history
from course_successor_learning.audit import history_view
from course_successor_learning.prefix_validity import inspect_anchor
from course_successor_students.aggregation import prefix_flags
from course_successor_learning.dataset import Dataset as OriginalDataset
from course_comparison.data import descriptor,FEATURES,DESC

def student_history(rows,q,end,pi):
    x,times=history(rows,q,end)
    context=np.asarray([[float(pi==0),float(pi==1),max(0.,t-q)/2.] for t in times],np.float32)
    return np.concatenate([x,context],axis=1)

def _pack(split):
    cfg=verify();output=BASE/(split+'_data.json');assert not output.exists()
    jobs=[j for j in read(BASE/'JOBS.json') if j['mission17']['split']==split]
    grouped=collections.defaultdict(list)
    for j in jobs:grouped[j['mission17']['profile']].append(j)
    arrays={};student_arrays={};profiles=[];controllers={};records=[];pair_hashes={}
    lookup={p['id']:p for p in cfg['library']}
    for key,members in grouped.items():
        while not all((BASE/'runs'/j['tag']/'provenance.json').exists() for j in members):
            service='course-m17-development.service' if split in ['train','validation'] else 'course-m17-confirmation.service'
            state=subprocess.check_output(['systemctl','--user','show',service,'-p','ActiveState','--value'],text=True).strip()
            assert state in ['active','activating'], 'Collection stopped before profile completion: '+key
            time.sleep(10)
        anchor=next(j for j in members if j['mission17']['action']=='B');path=BASE/'runs'/anchor['tag']
        prov=read(path/'provenance.json');rows=trace(path);ref=read(path/'reference.json')
        q=ref['original_query_s'];event=prov['replay']['event'];end=event['time_s']
        timing=timing_audit(rows,event,q)
        if anchor['timing_condition']=='post_action':assert timing['post_action_pass'],key
        flags=prefix_flags(inspect_anchor(path),end)
        digest=prefix_hash(rows,end);pair_digest=prefix_hash(rows,q+1.)
        pair_key=key.rsplit('_',1)[0] if key.endswith('_early') else key[:-len('_post_action')]
        if pair_key in pair_hashes:assert pair_hashes[pair_key]==pair_digest
        else:pair_hashes[pair_key]=pair_digest
        view,qi=history_view(rows,q,end)
        first=min([int(k) for k in flags['invalid']] or [10**20])
        view['valid']=np.asarray([round(float(t)/.02)<=first for t in view['time'][1:]],np.float32)
        arrays.update({key+'_'+k:v for k,v in view.items()})
        student_arrays[key]=student_history(rows,q,end,anchor['mission17']['plan_index'])
        descriptors=[];targets=[];masks=[];progress=[];no_terminal=[];outcomes=[]
        for action in cfg['actions']:
            job=next(j for j in members if j['mission17']['action']==action);child=BASE/'runs'/job['tag']
            r=read(child/'reference.json');pr=read(child/'provenance.json');rr=trace(child)
            aligned=prefix_hash(rr,end)==digest;assert aligned,job['tag']
            assert len(rr)==1400 and abs(rr[-1]['post_time_s']-28.)<1e-8
            assert max(pr['replay']['maximum_errors'].values())<=1e-9
            mask=bool(r['resolved'] and aligned and flags['physical_valid'] and flags['safety_valid'])
            target=float(np.clip(r['margin'],-2,2))
            nt=float(np.clip(min(v for k,v in r['components'].items() if k not in ['terminal_spacing','terminal_stability']),-2,2))
            p=copy.deepcopy(lookup[action]);p['parameters']['relative_lateral_start']=True
            descriptors.append(descriptor(p,True).tolist());targets.append(target);masks.append(mask);progress.append(r['progress_m']/500.);no_terminal.append(nt)
            record=dict(profile=key,tag=job['tag'],group=job['course_group']['id'],split=split,action=action,status=r['status'],qualified=mask,
                raw_margin=r['margin'],target=target,no_terminal_target=nt,progress_m=r['progress_m'],components=r['components'],contact=r['ego_contact'],
                quality_failures=r['quality_failures'],trace_sha256=sha(child/'trace.jsonl.gz'),reference_sha256=sha(child/'reference.json'),aligned=aligned)
            records.append(record);outcomes.append(record)
        a=snapshot(anchor,read(path/'physics.json'),rows,q)
        controllers[anchor['tag']]=dict(adapter=a,packet=copy.deepcopy(rows[round(q/.02)]['observation']),query_time_s=q,trace_sha256=sha(path/'trace.jsonl.gz'))
        profiles.append(dict(id=key,group=anchor['course_group']['id'],context=anchor['course_group']['context'],split=split,anchor=anchor['tag'],
            prefix=anchor['mission17']['plan'],plan_index=anchor['mission17']['plan_index'],condition=anchor['timing_condition'],corridor=anchor['mission17']['corridor'],
            horizon_s=round(end-q,8),query_index=qi,successor_index=len(view['time'])-1,policies=cfg['actions'],descriptors=descriptors,targets=targets,mask=masks,
            progress=progress,no_terminal=no_terminal,members=[o['tag'] for o in outcomes],outcomes=outcomes,prefix_sha256=digest,early_prefix_sha256=pair_digest,timing=timing,prefix_validity=flags))
        print('PACKED',key,sum(masks),flush=True)
    np.savez_compressed(BASE/(split+'_data.npz'),**arrays)
    np.savez_compressed(BASE/(split+'_students.npz'),**student_arrays)
    with (BASE/(split+'_controllers.pkl')).open('wb') as f:pickle.dump(controllers,f)
    write(output,dict(profiles=profiles,records=records,features=FEATURES,descriptor_fields=DESC,
        arrays_sha256=sha(BASE/(split+'_data.npz')),controllers_sha256=sha(BASE/(split+'_controllers.pkl')),
        student_arrays_sha256=sha(BASE/(split+'_students.npz')),assigned=len(jobs),qualified=sum(r['qualified'] for r in records),
        no_terminal_changed_targets=sum(r['target']!=r['no_terminal_target'] for r in records),protocol_sha256=sha(CONFIG)))


def pack(split):
    # A streaming packer may overlap physical collection. A final campaign call
    # waits on the same lock and reuses the complete, checksum-verified dataset.
    with (BASE/(split+'_pack.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (BASE/(split+'_data.json')).exists():
            meta=read(BASE/(split+'_data.json'))
            assert sha(BASE/(split+'_data.npz'))==meta['arrays_sha256']
            assert sha(BASE/(split+'_controllers.pkl'))==meta['controllers_sha256']
            return
        _pack(split)


class Dataset(OriginalDataset):
    def batch(self,indices):
        import torch
        b=super().batch(indices);ps=b['profiles']
        b['context']=torch.tensor([[float(p['plan_index']==0),float(p['plan_index']==1),p['horizon_s']/2.] for p in ps],device=self.device)
        for key in ['progress','no_terminal']:b[key]=torch.tensor([p[key] for p in ps],device=self.device)
        return b

def normalization(data):
    x=np.concatenate([data.arrays[p['id']+'_obs'] for p in data.profiles]).astype(np.float64)
    mean=x.mean(0);scale=np.maximum(x.std(0),.01)
    binary=[11+i*8+j for i in range(11) for j in [6,7]]
    mean[binary]=0.;scale[binary]=1.
    return mean.astype(np.float32),scale.astype(np.float32)

if __name__=='__main__':
    import sys
    pack(sys.argv[1])
