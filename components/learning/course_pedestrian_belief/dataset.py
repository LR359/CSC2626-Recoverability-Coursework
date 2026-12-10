"""Public histories, independent matching, finite-mode robust targets."""
import argparse
import itertools
import numpy as np
from .common import *
from .audit import load, arrays
from course_pedestrian_timing.data import matched
from .encoding import encode
from course_pedestrian.smoke_audit import compare
from course_pedestrian.contract import aggregate_modes

def summarize(path):
    j=read(path/'scenario.json');r=read(path/'qualification.json');rows=load(path)
    terminal=read(path/'terminal_review.json')
    components=dict(clearance=(r['minimum_clearance_m']-.5)/5,
                    envelope=r['envelope_margin_mps2']/9.81,
                    contact=-1. if r['contacts'] else 1.,
                    road=-1. if 'ROAD' in r['failures'] else 1.,
                    terminal=1. if r['terminal_ok'] else -1.)
    raw=min(components.values());without=min(v for k,v in components.items() if k!='terminal')
    cue=next(x['public_policy']['original_cue_s'] for x in rows if x['public_policy']['original_cue_s'] is not None)
    query=r['query_s'];qi=round(query/.02);ci=round(cue/.02)
    pulse=[x for x in rows[ci:qi] if x['public_policy']['pulse_active']]
    first_measured=next((x['time_s'] for x in rows[ci:qi] if x['actors']['ego']['road_acceleration'][0]<-.5),None)
    r.update(raw_margin=raw,components=components,limiting_component=min(components,key=components.get),
             no_terminal_margin=float(np.clip(without,-1,1)),cue_s=cue,
             measured_prefix_braking_s=first_measured,pulse_samples=len(pulse),
             terminal_target_changed=abs(float(np.clip(raw,-1,1))-float(np.clip(without,-1,1)))>1e-9)
    # Physical counterexamples and sampled times remain separate from min-component identity.
    r['first_envelope_failure_s']=next((x['time_s'] for x in rows if
        min(x['actors']['ego']['road_acceleration'][0]+9.81,4.905-x['actors']['ego']['road_acceleration'][0],
            9.81-abs(x['actors']['ego']['road_acceleration'][1]),
            9.81-np.linalg.norm(x['actors']['ego']['road_acceleration'][:2]))<0),None)
    return dict(spec=j,ref=r,rows=rows,public=arrays(rows,28.),
                encoded=encode(rows,j,read(path/'result.json')))

def evidence(a,b,end):
    """Only matching histories before delivered behavioral evidence permit elimination."""
    rows_a,rows_b=a['rows'],b['rows'];first=None
    for i,(x,y) in enumerate(zip(rows_a,rows_b)):
        if x['time_s']>end+1e-8:break
        ax=next((q for q in x['observations'] if q['id']==x['actors']['pedestrian_0']['id']),None)
        by=next((q for q in y['observations'] if q['id']==y['actors']['pedestrian_0']['id']),None)
        if (ax is not None and ax['speed_mps']>.5)!=(by is not None and by['speed_mps']>.5):first=i;break
    if first is None:return dict(distinguished=False,first_difference_s=None)
    from course_pedestrian_timing.data import TOL
    pre=compare(a['public'],b['public'],rows_a[first]['time_s'],TOL)
    return dict(distinguished=bool(pre['matched']),first_difference_s=rows_a[first]['time_s'],pre_evidence_match=pre)

def process_context(pair):
    key,js=pair
    profiles=[];refs=[];gates=[];tensors={}
    if not all((BASE/'B04/runs'/j['tag']/'qualification.json').exists() for j in js):return None
    entries={j['tag']:summarize(BASE/'B04/runs'/j['tag']) for j in js}
    refs.extend(e['ref'] for e in entries.values())
    worlds={}
    for mode in MODES:
        local={j['response']:entries[j['tag']] for j in js if j['mode']==mode}
        anchor=local['nominal'];end=anchor['ref']['query_s']
        matches=[matched(anchor,e,end) for e in local.values()]
        worlds[mode]=dict(local=local,anchor=anchor,matched=all(m['matched'] for m in matches),matches=matches)
    a,b=[worlds[m]['anchor'] for m in MODES];end=min(a['ref']['query_s'],b['ref']['query_s'])
    common=matched(a,b,end,include_hidden=False);ev=evidence(a,b,end)
    information_valid=common['matched'] or ev['distinguished']
    gate=dict(group=key[0],delay=key[1],prefix=key[2],horizon=key[3],
              common_mode=common,distinguishing_evidence=ev,
              within_policy={m:worlds[m]['matches'] for m in MODES},
              information_valid=bool(information_valid),
              policies_matched=all(w['matched'] for w in worlds.values()))
    gates.append(gate)
    for mode in MODES:
        anchor=worlds[mode]['anchor'];enc=anchor['encoded'];spec=anchor['spec']
        modes=list(MODES) if common['matched'] else [mode]
        tag=f'{key[0]}_d{int(key[1])}_{key[2]}_{key[3]}_{mode}'
        targets=[];no_terminal=[];mask=[];status=[];progress=[];physical=[]
        for action in OPTIONS:
            local={m:dict(status=worlds[m]['local'][action]['ref']['status'] if
                              information_valid and worlds[m]['matched'] else 'UNRESOLVED',
                          margin=worlds[m]['local'][action]['ref']['margin']) for m in modes}
            agg=aggregate_modes(local,modes);targets.append(agg['margin'] or 0.)
            mask.append(agg['margin_resolved']);status.append(agg['status'])
            no_terminal.append(min(worlds[m]['local'][action]['ref']['no_terminal_margin'] for m in modes))
            progress.append(min(worlds[m]['local'][action]['ref']['progress_m'] for m in modes))
            physical.append(worlds[mode]['local'][action]['ref'])
        q=enc['query_index'];c=enc['original_query_index']
        # Only the nominal shared prefix through query is used as model input/successor supervision.
        for name in ['obs','mask','time']:
            tensors[tag+'_'+name]=enc[name][:q+1].astype(np.float32)
        # Public map position and light state are required by causal imagined feedback.
        extra=np.array([[anchor['rows'][i]['actors']['ego']['s_m']/200.,
                        float(anchor['rows'][i]['public_policy']['red_light_observed'])]
                       for i in enc['indices'][:q+1]],np.float32)
        tensors[tag+'_obs']=np.concatenate([tensors[tag+'_obs'],extra],axis=1)
        tensors[tag+'_mask']=np.concatenate([tensors[tag+'_mask'],np.ones_like(extra)],axis=1)
        tensors[tag+'_action']=enc['action'][:q].astype(np.float32)
        profiles.append(dict(id=tag,group=key[0],split=spec['timing']['split'],mode=mode,
            delay=key[1],prefix=key[2],horizon=key[3],query_index=q,cue_index=c,
            cue_s=anchor['ref']['cue_s'],query_s=anchor['ref']['query_s'],
            compatible_modes=modes,mask=mask,targets=targets,no_terminal_targets=no_terminal,
            status=status,progress=progress,physical=physical,
            physical_mask=[bool(worlds[mode]['matched'] and p['construction_valid']) for p in physical],
            mode_distinguished=bool(ev['distinguished']),
            public_context=[key[1]/3.,float(key[2]=='pulse'),spec['belief']['query_offset_s']/3.]))
    return profiles,refs,gates,tensors


def build(manifest,stage):
    from concurrent.futures import ProcessPoolExecutor
    cfg=read(manifest);jobs=cfg['jobs'];profiles=[];refs=[];gates=[];tensors={}
    keys=sorted(set((j['group'],j['delay'],j['prefix'],j['horizon']) for j in jobs))
    assignments=[(key,[j for j in jobs if (j['group'],j['delay'],j['prefix'],j['horizon'])==key]) for key in keys]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for result in pool.map(process_context,assignments):
            if result is None:continue
            pp,rr,gg,tt=result
            profiles.extend(pp);refs.extend(rr);gates.extend(gg);tensors.update(tt)
    np.savez_compressed(BASE/f'{stage}_data.npz',**tensors)
    summary=dict(assigned=len(jobs),completed=len(refs),profiles=len(profiles),
                 statuses={s:sum(r['status']==s for r in refs) for s in ['SUPPORTED','REFUTED','UNRESOLVED']},
                 policy_mismatches=sum(not g['policies_matched'] for g in gates),
                 invalid_information=sum(not g['information_valid'] for g in gates),
                 indistinguishable=sum(g['common_mode']['matched'] for g in gates),
                 distinguished=sum(g['distinguishing_evidence']['distinguished'] for g in gates),
                 pulse_prefixes_without_measured_braking=sum(r['pulse_samples']>0 and r['measured_prefix_braking_s'] is None for r in refs),
                 terminal_changed_groups=sorted(set(r['group'] for r in refs if r['construction_valid'] and r['terminal_target_changed'])),
                 limiting_components={k:sum(r['construction_valid'] and r['limiting_component']==k for r in refs) for k in ['clearance','envelope','contact','road','terminal']})
    write(BASE/f'{stage}_data.json',dict(profiles=profiles,gates=gates,references=refs,summary=summary,
         protocol_sha256=sha(manifest),array_sha256=sha(BASE/f'{stage}_data.npz')))
    print(json.dumps(summary),flush=True)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',default=str(CONFIG/'preparation_v2.json'));p.add_argument('--stage',default='preparation')
    a=p.parse_args();build(a.manifest,a.stage)
