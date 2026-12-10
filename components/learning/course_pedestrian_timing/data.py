"""Finite-mode profiles, public 99-feature histories and recorded control intervals."""
import json
import itertools
import numpy as np
from research_selection.engine.geometry import Route
from course_comparison.data import FEATURES, features
from course_pedestrian.contract import aggregate_modes
from course_pedestrian.smoke_audit import compare
from course_pedestrian.prepare import support_contact
from .jobs import ROOT,BASE,CONFIG,write,sha
from .audit import load,arrays
from .terminal_review import measure
from .control import OPTIONS

TOL=dict(time_tolerance_s=.020001,ego_position_tolerance_m=.3,ego_speed_tolerance_mps=.2,normalized_feature_max_difference=.02,command_max_difference=.02)


def encode(rows,spec,result):
    route=Route(spec['routes']['ego']);slots={};memory={};previous={};xs=[];ms=[]
    qs=next(r['time_s'] for r in rows if r['public_policy']['new_query'])
    oq=next(i for i,r in enumerate(rows) if r['actors']['ego']['s_m']>=90.)
    qi=round(qs/.02);indices=sorted(set(list(range(0,len(rows),5))+[qi,oq]))
    for r in rows:
        fresh=[]; stamp=r['observation_delivery']['capture_time_s']
        for a in sorted(r['observations'],key=lambda a:tuple(a['position'][:2])):
            if a['id'] not in slots:slots[a['id']]=len(slots)
            k=slots[a['id']];s,d,_=route.project(a['position'][:2]);old=memory.get(k)
            acc=None
            if old is not None and stamp>old['capture_time_s']+1e-8:acc=(a['speed_mps']-old['speed_mps'])/(stamp-old['capture_time_s'])
            memory[k]=dict(track=k,s_m=s,d_m=d,speed_mps=a['speed_mps'],velocity=a['velocity'],observed_long_accel_mps2=acc,capture_time_s=stamp)
            fresh.append(memory[k])
        assert len(slots)<=11
        packet=dict(ego=r['actors']['ego'],remaining_horizon_s=28-r['time_s'],previous_applied=previous,objects=fresh,memory=list(memory.values()),delivery_time_s=r['time_s'])
        x,m=features(packet,spec['timing']['observation_delay_s']);xs.append(x);ms.append(m)
        previous=r['commands']['ego']['applied']
    contacts=[c['frame'] for c in result['contacts'] if not support_contact(c)];first=min(contacts or [float('inf')])
    actions=[];valid=[]
    for i,j in zip(indices,indices[1:]):
        assert 0<j-i<=5
        a=np.zeros((5,6),np.float32)
        for k,r in enumerate(rows[i:j]):
            c=r['commands']['ego']['applied'];p=r['public_policy']
            a[k]=[c['throttle'],c['brake'],c['steer'],p['ax']/10,p['target_d']/7,1]
        actions.append(a.ravel());valid.append(rows[j]['post_frame']<first)
    return dict(obs=np.array(xs)[indices],mask=np.array(ms)[indices],action=np.array(actions),valid=np.array(valid,np.float32),
                query_index=indices.index(qi),original_query_index=indices.index(oq),indices=indices,time=np.array([rows[i]['time_s'] for i in indices]))


def matched(a,b,end,include_hidden=True):
    out=compare(a['public'],b['public'],end,TOL)
    n=min(round(end/.02),len(a['rows'])-1,len(b['rows'])-1)
    # Query observation is known before query-frame control submission.
    qerr=float(np.max(np.abs(a['public']['obs'][n]-b['public']['obs'][n])))
    memory=max(abs(x['commands']['ego']['request'][k]-y['commands']['ego']['request'][k]) for x,y in zip(a['rows'][:n],b['rows'][:n]) for k in ['integral','filtered_ax'])
    state=max(np.linalg.norm(np.array(x['actors'][name]['position'])-y['actors'][name]['position']) for x,y in zip(a['rows'][:n+1],b['rows'][:n+1]) for name in x['actors'] if include_hidden or name!='pedestrian_0')
    out.update(query_feature_max=qerr,controller_memory_max=memory,physical_position_max_m=float(state))
    out['matched']=bool(out['matched'] and qerr<=.02 and memory<=.02 and state<=.3 and abs(a['ref']['query_s']-b['ref']['query_s'])<=.020001)
    return out


def distinguish(a,b,end):
    """Finite deterministic sensing/actor hypotheses, NOT a generic intent classifier.

    A moving delivered pedestrian in one world and absent/stationary pedestrian
    in the other supplies a distinguishable history. Background and ego must
    still match; numerical differences alone cannot eliminate a mode.
    """
    n=min(round(end/.02)+1,len(a['rows']),len(b['rows'])); first=None; other_error=0.
    for i,(x,y) in enumerate(zip(a['rows'][:n],b['rows'][:n])):
        for name in ('ego','screen_van'):
            other_error=max(other_error,float(np.linalg.norm(np.array(x['actors'][name]['position'])-y['actors'][name]['position'])))
        ax=next((q for q in x['observations'] if q['id']==x['actors']['pedestrian_0']['id']),None)
        by=next((q for q in y['observations'] if q['id']==y['actors']['pedestrian_0']['id']),None)
        move_a=ax is not None and ax['speed_mps']>.5;move_b=by is not None and by['speed_mps']>.5
        if move_a!=move_b and first is None:first=i
    before=compare(a['public'],b['public'],first*.02,TOL) if first else dict(matched=False)
    return dict(distinguished=bool(first is not None and before['matched'] and other_error<=.3),first_difference_s=None if first is None else first*.02,background_position_max_m=other_error,
                explanation='Delivered moving pedestrian versus absence/stationary under exactly two fixed deterministic laws; includes negative information only under this declared sensing contract')


def build():
    cfg=json.loads((CONFIG/'study_v1.json').read_text());cache={};allrefs=[];tensors={};records=[];profiles=[];gates=[]
    for j in cfg['jobs']:
        p=BASE/'B04/runs'/j['tag'];spec=json.loads((p/'scenario.json').read_text());result=json.loads((p/'result.json').read_text())
        rows=load(p);ref=measure(p,cfg['qualification']);write(p/'qualification.json',ref);allrefs.append(ref)
        cache[j['tag']]=dict(job=j,spec=spec,rows=rows,ref=ref,public=arrays(rows,28),encoded=encode(rows,spec,result))
    for group in cfg['groups']:
        for query in ('cue','successor'):
            for condition in ('early','late'):
                worlds={}
                for mode in ('cross_then_pause','wait_on_sidewalk'):
                    entries=[cache[j['tag']] for j in cfg['jobs'] if j['group']==group['id'] and j['query']==query and j['condition']==condition and j['mode']==mode]
                    anchor=next(e for e in entries if e['job']['response']=='nominal');end=anchor['ref']['query_s']
                    matches=[matched(anchor,e,min(end,e['ref']['query_s'])) for e in entries]
                    prefix=None
                    if query=='successor':
                        prior=next(e for e in cache.values() if e['job']['group']==group['id'] and e['job']['query']=='cue' and e['job']['mode']==mode and e['job']['condition']==condition and e['job']['response']=='nominal')
                        prefix=matched(anchor,prior,end)
                        # Their declared query times intentionally differ; only the shared nominal history must match.
                        prefix['matched']=bool(prefix['prequery_match'] if 'prequery_match' in prefix else prefix['categories_equal'] and prefix['masks_equal'] and prefix['normalized_feature_max']<=.02 and prefix['query_feature_max']<=.02 and prefix['controller_memory_max']<=.02 and prefix['physical_position_max_m']<=.3 and prefix['command_max']<=.02 and prefix['ego_speed_max_mps']<=.2 and prefix['time_max_s']<=.020001)
                    worlds[mode]=dict(entries=entries,anchor=anchor,matched=all(m['matched'] for m in matches) and (prefix is None or prefix['matched']),matches=matches,prefix=prefix)
                cross,wait=[worlds[m]['anchor'] for m in ('cross_then_pause','wait_on_sidewalk')]
                end=min(cross['ref']['query_s'],wait['ref']['query_s'])
                common=matched(cross,wait,end,include_hidden=False)
                evidence=distinguish(cross,wait,end) if not common['matched'] else dict(distinguished=False)
                shared=common['matched']; compatible=shared or evidence['distinguished']
                partitions=[list(worlds)] if shared else [[m] for m in worlds]
                for modes in partitions:
                    name=group['id']+'_'+query+'_'+condition+'_'+('both' if len(modes)==2 else modes[0])
                    anchor=worlds[modes[0]]['anchor']; enc=anchor['encoded'];members=[];targets=[];masks=[];status=[]
                    for option in OPTIONS:
                        local={}
                        for mode in modes:
                            e=next(e for e in worlds[mode]['entries'] if e['job']['response']==option)
                            good=worlds[mode]['matched'] and compatible
                            local[mode]=dict(status=e['ref']['status'] if good else 'UNRESOLVED',margin=e['ref']['margin'])
                        agg=aggregate_modes(local,modes);tag=name+'_'+option
                        # All counterfactual options share one actual public history;
                        # use each executed continuation only for dynamics after query.
                        e=next(e for e in worlds[modes[0]]['entries'] if e['job']['response']==option)
                        data=e['encoded'];desc=[0. if option=='nominal' else 7/9.81,0.,e['spec']['timing']['observation_delay_s'],0.,float(option=='conditioned'),float(option=='immediate'),0.,0.]
                        for k in ('obs','mask','action','valid','time'):tensors[tag+'_'+k]=data[k]
                        target=agg['margin'] if agg['margin_resolved'] else 0.
                        records.append(dict(tag=tag,source_tag=e['job']['tag'],group=group['id'],context=name,query=query,split=group['split'],descriptor=desc,
                                            query_time=e['ref']['query_s'],query_index=data['query_index'],original_query_index=data['original_query_index'],margin=target,raw_margin=agg['margin'],resolved=agg['margin_resolved'],status=agg['status'],compatible_modes=modes))
                        members.append(tag);targets.append(target);masks.append(agg['margin_resolved']);status.append(agg['status'])
                    profiles.append(dict(id=name,group=group['id'],context=name,query=query,split=group['split'],anchor=members[1],members=members,margins=targets,mask=masks,status=status,
                                         query_index=enc['query_index'],alignment=dict(within_policy={m:worlds[m]['matches'] for m in modes},nominal_prefix={m:worlds[m]['prefix'] for m in modes},common_mode=common,mode_evidence=evidence),compatible_modes=modes))
                gates.append(dict(group=group['id'],query=query,condition=condition,mode_history_matched=shared,distinguishing_evidence=evidence,within_policy_matched=all(w['matched'] for w in worlds.values())))
    np.savez_compressed(BASE/'dataset_v1.npz',**tensors)
    names=list(FEATURES);names[7]='known_observation_delivery_delay_s'
    meta=dict(features=names,records=records,profiles=profiles,groups=cfg['groups'],mode_gates=gates,
              scope='Finite declared actor laws and ideal deterministic sensing; same hidden histories share robust targets; all related alternatives share a lineage split',
              source_sha256={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'course_pedestrian_timing').glob('*.py')},
              dataset_sha256=sha(BASE/'dataset_v1.npz'),protocol_sha256=sha(CONFIG/'study_v1.json'))
    write(BASE/'dataset_v1.json',meta);write(BASE/'STUDY_PHYSICAL_RESULTS.json',dict(runs=allrefs))
    print(json.dumps(dict(records=len(records),profiles=len(profiles),resolved=sum(r['resolved'] for r in records),mode_gates=len(gates))))


if __name__=='__main__':build()
