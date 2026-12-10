"""Recompute temporal components without mutating the original evaluator or labels."""
import itertools
import math
import numpy as np
from shapely.geometry import MultiPoint
from research_selection.engine.geometry import Route, supported_margin, wrap
from motorway_recovery_search.envelope import margins
from .common import ROOT, BASE, OLD, read, write, sha, trace
G=9.80665
LOCAL=['envelope','clearance','road','stability','contact']

def combine(committed,continuation,global_constraints):
    result={k:min(committed[k],continuation[k]) for k in LOCAL}
    result['road']=min(result['road'],global_constraints['native_road_override'])
    result.update({k:global_constraints[k] for k in ['terminal_spacing','terminal_stability']})
    return result

def first_application(rows,decision):
    start=next(i for i,r in enumerate(rows) if r['pre_time_s']>=decision-1e-8)
    first=next(i for i in range(start,len(rows)) if not rows[i]['control_info']['ego'].get('held_query_entry',False))
    assert first>start
    assert all(r['control_info']['ego'].get('held_query_entry',False) for r in rows[start:first])
    return first

def terminal_values(rows,duration):
    spacing=[];stable=[];checks=[]
    for r in rows:
        if r['post_time_s']<duration-3:continue
        e=r['actors']['ego'];smallest=1e9
        for n,s in r['actors'].items():
            if n=='ego' or abs(s['d_m']-e['d_m'])>s['extent'][1]+e['extent'][1]+.3:continue
            ds=s['s_m']-e['s_m'];gap=abs(ds)-s['extent'][0]-e['extent'][0]
            if ds>=0:req=max(3.+.2*e['speed_mps']+max(0,e['speed_mps']**2-s['speed_mps']**2)/17.,e['speed_mps'])
            else:req=3.+.2*s['speed_mps']+max(0,s['speed_mps']**2-e['speed_mps']**2)/17.
            smallest=min(smallest,gap-req)
        heading=abs(wrap(e['yaw_rad']-e['road_heading_rad']))
        okay=abs(e['road_velocity'][1])<.4 and heading<.1 and abs(e['sideslip_rad'])<.1 and min(abs(e['d_m']-d) for d in [-3.5,0,3.5])<.35
        spacing.append(smallest/5.);checks.append(okay and smallest>=0)
    # Original reference intentionally uses last 150 rows for this component.
    for r in rows[-150:]:
        e=r['actors']['ego'];heading=abs(wrap(e['yaw_rad']-e['road_heading_rad']))
        stable.extend([(0.4-abs(e['road_velocity'][1]))/.4,(.1-heading)/.1,(.1-abs(e['sideslip_rad']))/.1,(.35-min(abs(e['d_m']-d) for d in [-3.5,0,3.5]))/.35])
    return min(spacing),min(stable),len(checks)>=150 and all(checks)

def run_profile(profile):
    results=[]
    for outcome in profile['outcomes']:
        path=OLD/'runs'/outcome['tag'];pr=read(path/'provenance.json')
        for name in ['trace','reference','job']:
            filename={'trace':'trace.jsonl.gz','reference':'reference.json','job':'job.json'}[name]
            assert sha(path/filename)==pr[name+'_sha256']
        rows=trace(path);ref=read(path/'reference.json');initial=read(path/'initial.json');contacts=read(path/'contacts.json');job=read(path/'job.json')['job']
        first=first_application(rows,profile['decision_s']);previous=initial['actors'];road=Route(read(ROOT/'configs/mission13/route.json')['points']).corridor(10.5)
        local=[dict(envelope=1e9,clearance=1e9,road=1e9,stability=1e9,contact=1.),dict(envelope=1e9,clearance=1e9,road=1e9,stability=1e9,contact=1.)]
        lastcmd=None;rates=[dict(throttle=0.,brake=0.,steer=0.),dict(throttle=0.,brake=0.,steer=0.)]
        for i,r in enumerate(rows):
            part=int(i>=first);v=local[part];states=r['actors'];e=states['ego']
            # Preserve previous state across split: a boundary-crossing sweep is not dropped.
            hull=MultiPoint(previous['ego']['body']+e['body']).convex_hull
            v['road']=min(v['road'],supported_margin(list(hull.exterior.coords)[:-1],road)-.05)
            v['envelope']=min(v['envelope'],min(list(margins(*e['road_acceleration'][:2]).values())+list(margins(*e['fd_road_acceleration'][:2]).values()))/G)
            v['stability']=min(v['stability'],(.2-abs(e['sideslip_rad']))/.2)
            for name,s in states.items():
                if name!='ego':v['clearance']=min(v['clearance'],hull.distance(MultiPoint(previous[name]['body']+s['body']).convex_hull)-.30)
            if lastcmd is not None:
                for k in rates[part]:rates[part][k]=max(rates[part][k],abs(r['applied']['ego'][k]-lastcmd[1][k])/(r['post_time_s']-lastcmd[0]))
            lastcmd=(r['post_time_s'],r['applied']['ego']);previous=states
        ego_contacts=[c for c in contacts if c['role']=='ego' or c['other_id']==initial['actors']['ego']['id']]
        boundary_frame=rows[first]['post_frame']
        for c in ego_contacts:local[int(c['frame']>=boundary_frame)]['contact']=-1.
        spacing,stability,terminal_pass=terminal_values(rows,job['duration'])
        global_constraints=dict(native_road_override=-.05 if ref['native_road'].get('failed_by_actor',{}).get('ego',0) else 1e9,
            terminal_spacing=spacing,terminal_stability=stability,terminal_pass=terminal_pass,
            native_scope='Preserved full-horizon native-road override; historical receipt does not localize all failures. Not an offline native-map recheck.')
        reconstructed=combine(*local,global_constraints)
        errors={k:abs(v-ref['components'][k]) for k,v in reconstructed.items()}
        margin=min(reconstructed.values());status='UNRESOLVED' if not ref['resolved'] else ('REFUTED' if margin<0 else 'SUPPORTED')
        progress=rows[-1]['actors']['ego']['s_m']-initial['actors']['ego']['s_m']
        assert max(errors.values())<=1e-9,(outcome['tag'],errors)
        assert abs(margin-ref['margin'])<=1e-9 and status==ref['status']
        assert terminal_pass==ref['terminal_pass'] and abs(progress-ref['progress_m'])<=1e-9
        assert max(abs(max(rates[0][k],rates[1][k])-ref['source_evaluator']['command_rate_max'][k]) for k in rates[0])<=1e-9
        # Retain global native uncertainty for action-dependent vector too.
        future=dict(local[1]);future['road']=min(future['road'],global_constraints['native_road_override'])
        future.update(terminal_spacing=spacing,terminal_stability=stability)
        results.append(dict(action=outcome['action'],tag=outcome['tag'],qualified=outcome['qualified'],status=status,original_margin=ref['margin'],
            original_components=ref['components'],committed=local[0],continuation=local[1],global_constraints=global_constraints,
            future_constraints=future,future_margin=min(future.values()),reconstructed_components=reconstructed,
            reconstruction_max_error=max(errors.values()),progress_m=progress,quality_failures=ref['quality_failures'],
            first_application_s=rows[first]['pre_time_s'],first_application_index=first,boundary_swept_transition=[rows[first]['pre_time_s'],rows[first]['post_time_s']],
            control_rate_by_interval=rates,source_hashes={name:sha(path/name) for name in ['initial.json','contacts.json','reference.json','trace.jsonl.gz','job.json']}))
    output=dict(id=profile['id'],group=profile['group'],split=profile['split'],outcomes=results)
    write(BASE/'profiles'/(profile['id']+'.json'),output)
    print('AUDITED',profile['id'],len(results),flush=True)
    return output

def summarize(profiles,cfg):
    pairs=[];rows=[]
    for p in profiles:
        good=[o for o in p['outcomes'] if o['qualified'] and o['status']=='SUPPORTED']
        for a,b in itertools.combinations(good,2):
            pairs.append(dict(profile=p['id'],group=p['group'],originally_tied=abs(a['original_margin']-b['original_margin'])<=cfg['tie_tolerance'],
                scalar_separated=abs(a['future_margin']-b['future_margin'])>=cfg['meaningful_component_separation'],
                vector_separated=max(abs(a['future_constraints'][k]-b['future_constraints'][k]) for k in cfg['vector_components'])>=cfg['meaningful_component_separation'],
                progress_difference=abs(a['progress_m']-b['progress_m']),
                rank_sign=int(np.sign((a['future_margin']-b['future_margin'])*(a['progress_m']-b['progress_m']))) ))
        rows.extend(p['outcomes'])
    tied=[p for p in pairs if p['originally_tied']]
    denominator=len(tied);fraction=sum(p['vector_separated'] for p in tied)/denominator if denominator else 0.
    return dict(profiles=len(profiles),assigned=len(rows),qualified=sum(o['qualified'] for o in rows),supported=sum(o['status']=='SUPPORTED' for o in rows),
        supported_pairs=len(pairs),originally_tied_pairs=denominator,vector_separated_tied_pairs=sum(p['vector_separated'] for p in tied),
        scalar_separated_tied_pairs=sum(p['scalar_separated'] for p in tied),vector_separated_fraction=fraction,
        scalar_progress_rank_counts={str(k):sum(p['rank_sign']==k for p in pairs) for k in [-1,0,1]},
        maximum_reconstruction_error=max(o['reconstruction_max_error'] for o in rows),
        future_positive_but_full_refuted=sum(o['future_margin']>=0 and o['status']=='REFUTED' for o in rows),
        information_gate=bool(fraction>=cfg['minimum_separated_originally_tied_supported_pair_fraction'] and sum(o['qualified'] for o in rows)/len(rows)>=cfg['minimum_qualified_fraction']),
        pairs=pairs)
