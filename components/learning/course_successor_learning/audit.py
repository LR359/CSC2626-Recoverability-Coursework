"""Engineering qualification, full control replay and prefix-alignment audit."""
import copy
import datetime
import numpy as np
from .common import ROOT, BASE, CONFIG, read, write, sha, trace, verify
from .protocol import jobs
from course_transfer.adapter import replay
from course_transfer import data as matching
from course_comparison.data import features, descriptor


def history_view(rows,query_time,successor_time):
    """One horizon per view: other queried endpoints cannot change recurrent history."""
    qi=int(round(query_time/.02));si=int(round(successor_time/.02))
    assert 0<=qi<=si<len(rows)
    indices=sorted(set(range(0,si+1,5))|{qi,si})
    obs,mask=zip(*(features(rows[i]['observation'],.65) for i in indices))
    blocks=[];tick_counts=[]
    for left,right in zip(indices,indices[1:]):
        block=[]
        for r in rows[left:right]:
            inf=r['control_info']['ego'];req=inf.get('raw_request') or (inf['queue'][-1]['request'] if inf['queue'] else inf['request'])
            block.append([r['applied']['ego'][k] for k in ['throttle','brake','steer']]+[req['ax']/10,req['target_d']/7,1.])
        assert 0<len(block)<=5
        tick_counts.append(len(block));blocks.append(block+[[0.]*6]*(5-len(block)))
    return dict(obs=np.asarray(obs,np.float32),mask=np.asarray(mask,np.float32),
        action=np.asarray(blocks,np.float32).reshape(-1,30),time=np.asarray([rows[i]['pre_time_s'] for i in indices]),
        interval_ticks=np.asarray(tick_counts,np.int64)),indices.index(qi)


def main():
    verify();cfg=read(CONFIG);assigned=jobs()
    assert all((BASE/'runs'/j['tag']/'reference.json').exists() for j in assigned),'Pilot must finish before qualification'
    matching.CONFIG=CONFIG
    anchor_rows={};anchor_refs={};records=[];profiles={};arrays={}
    for j in assigned:
        if j['course_query']=='cue':
            anchor_rows[j['tag']]=trace(BASE/'runs'/j['tag'])
            anchor_refs[j['tag']]=read(BASE/'runs'/j['tag']/'reference.json')
    for j in assigned:
        path=BASE/'runs'/j['tag'];ref=read(path/'reference.json');rows=trace(path)
        controls=replay(path);parent=anchor_rows[j['anchor_tag']];parent_ref=anchor_refs[j['anchor_tag']]
        q=ref['query_time_s'];start=ref['original_query_s'];has_query=q is not None and start is not None
        if has_query:
            alignment=matching.match(rows,parent,q)
            alignment['matched'] &= abs(start-parent_ref['original_query_s'])<=.04
        else:alignment=dict(matched=False,reason='Query not reached')
        contacts=read(path/'contacts.json');end_frame=rows[int(round(q/.02))]['pre_frame'] if has_query else -1
        prefix_contact=any(c['frame']<=end_frame for c in contacts if c.get('actor')=='ego' or c.get('other')=='ego')
        # Contact schemas vary; retain the original evaluator's authoritative ego-contact list.
        prefix_contact=any(c['frame']<=end_frame for c in ref['source_evaluator']['ego_contacts']) if has_query else False
        exact_time=has_query and abs(q-start-j['successor_horizon_s'])<=1e-6
        complete=len(rows)==1400 and abs(rows[-1]['post_time_s']-28.)<1e-6 and ref['horizon_end_s']==28.
        r=dict(tag=j['tag'],anchor=j['anchor_tag'],prefix=j['prefix_id'],horizon_s=j['successor_horizon_s'],
            continuation=j.get('continuation_policy',j['policy'])['id'],corridor=j['course_group']['context'].split('_')[-1],
            query_time=q,original_query_time=start,complete=complete,exact_successor_time=exact_time,
            physical_resolved=ref['resolved'],status=ref['status'],margin=ref['margin'],clipped_margin=float(np.clip(ref['margin'],-2,2)),
            prefix_ego_contact=prefix_contact,alignment=alignment,control_replay=controls,
            prospective_label=bool(ref['resolved'] and alignment['matched'] and not prefix_contact),
            prefix_violations_retained=ref['prefix_violations_retained'],repeat_of=j.get('repeat_of'),
            trace_sha256=sha(path/'trace.jsonl.gz'),reference_sha256=sha(path/'reference.json'))
        records.append(r)
        if j['course_query']=='successor' and not j.get('repeat_of') and has_query:
            key=j['anchor_tag']+'_h'+str(j['successor_horizon_s'])
            if key not in profiles:
                view,qi=history_view(parent,parent_ref['original_query_s'],q)
                arrays.update({key+'_'+k:v for k,v in view.items()})
                profiles[key]=dict(id=key,anchor=j['anchor_tag'],prefix=j['prefix_id'],horizon_s=j['successor_horizon_s'],
                    original_query_index=qi,successor_index=len(view['time'])-1,members=[],policy_order=[],descriptors=[],margins=[],mask=[])
            p=profiles[key];p['members'].append(j['tag']);p['policy_order'].append(r['continuation'])
            p['descriptors'].append(descriptor(j['continuation_policy'],True).tolist());p['margins'].append(r['clipped_margin']);p['mask'].append(r['prospective_label'])
        print('AUDITED',j['tag'],r['status'],'matched',alignment['matched'],'prefix_contact',prefix_contact,flush=True)
    lookup={r['tag']:r for r in records};repeats=[]
    for r in records:
        if r['repeat_of']:
            original=lookup[r['repeat_of']]
            repeats.append(dict(tag=r['tag'],original=r['repeat_of'],same_status=r['status']==original['status'],
                same_physical_qualification=r['physical_resolved']==original['physical_resolved'],
                clipped_margin_difference=abs(r['clipped_margin']-original['clipped_margin'])))
    gates=dict(all_complete=all(r['complete'] for r in records),all_successor_times_exact=all(r['exact_successor_time'] for r in records),
        physical_qualification=sum(r['physical_resolved'] for r in records)/len(records)>=cfg['gate']['min_physical_qualification'],
        prefix_matching=sum(r['alignment']['matched'] for r in records)/len(records)>=cfg['gate']['min_prefix_match'],
        requests=all(r['control_replay']['request_max_error']<=1e-9 and r['control_replay']['query_equal'] for r in records),
        controls_and_memory=all(max(r['control_replay'][k] for k in ['control_max_error','tracker_memory_max_error','queue_max_error'])<=1e-9 for r in records),
        repeats=all(r['same_status'] and r['same_physical_qualification'] and r['clipped_margin_difference']<=.02 for r in repeats))
    np.savez_compressed(str(BASE/'pilot_profiles.npz'),**arrays)
    write(BASE/'pilot_profiles.json',dict(profiles=list(profiles.values()),scope='Engineering-only data, excluded from main fitting and confirmation',protocol_sha256=sha(CONFIG)))
    write(BASE/'PILOT_AUDIT.json',dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),records=records,repeats=repeats,gates=gates,
        pass_=all(gates.values()),qualified=sum(r['physical_resolved'] for r in records),matched=sum(r['alignment']['matched'] for r in records),
        prospective_labels=sum(r['prospective_label'] for r in records),prefix_impacts=sum(r['prefix_ego_contact'] for r in records),
        total=len(records),profile_count=len(profiles),frames_replayed=sum(r['control_replay']['frames'] for r in records),
        profile_data_sha256=sha(BASE/'pilot_profiles.npz'),scope='Engineering readiness only; no learning, new confirmation or Stage 2 effectiveness claim'))
    print('PILOT GATES',gates,flush=True)
    verify()


if __name__=='__main__':main()
