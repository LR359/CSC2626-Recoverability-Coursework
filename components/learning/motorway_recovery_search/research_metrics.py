"""Recorded profile, failure, screening, progress and budget summaries."""
import json, collections, csv
import numpy as np
from .common import ROOT,BASE,write,resolve_run,open_trace
from .reporting import collect
from .archive import build,group_status

def stats(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),mean=float(a.mean()),min=float(a.min()),median=float(np.median(a)),max=float(a.max())) if len(a) else None

def run():
    runs=collect();byid={r['id']:r for r in runs};manifest=json.loads((ROOT/'configs/mission13/frozen_manifest.json').read_text());archive=build();groups={};contacts=collections.Counter();missing=[]
    for kind in sorted({r['job'].get('kind','development') for r in runs}):
        rr=[r for r in runs if r['job'].get('kind','development')==kind];oo=[r['outcome'] for r in rr if r['outcome']]
        groups[kind]=dict(attempts=len(rr),outcomes=len(oo),status=dict(collections.Counter(o['status'] for o in oo)),contact_free_refutations=sum(o['status']=='REFUTED' and not o['ego_contacts'] for o in oo),raw_ego_cap_violations=sum(o['envelope']['ego']['violating_samples']>0 for o in oo),failures=dict(collections.Counter(f for o in oo for f in o['failures'])),scene_failures=dict(collections.Counter(f for o in oo for f in o['scene_quality_failures'])),projection_fraction=stats([o['projected_fraction'] for o in oo]),physical_execution_seconds=sum(r['execution']['wall_seconds'] for r in rr if r['execution']),progress_m=stats([o['progress_m'] for o in oo]))
    from .profiles import run as profiles
    profile_rows=profiles();profile_status={(p['lineage'],p['coordinate']):p['status'] for p in profile_rows};screening=[];cost=[]
    for l in manifest['lineages']:
        sp=BASE/'search'/(l['id']+'_U.json')
        if not sp.exists():missing.append(l['id']);continue
        s=json.loads(sp.read_text());states=[]
        for i,c in enumerate(s['shortlist']):
            oo=[byid.get(resolve_run(w['id']+'_search_U_%02d'%i),{}).get('outcome') for w in l['worlds']];state=profile_status[l['id'],'local_U_%02d'%i];states.append(state);prediction=c['prediction'];screen_safe=not prediction['uncertain'] and not prediction['contact'] and prediction['road']>=.05
            screening.append(dict(lineage=l['id'],rank=i,family=c['descriptor']['family'],screen_safe=screen_safe,physical_status=state,audit_rejected=bool(c.get('audit_rejected')),predicted=prediction,measured_envelope_margin=min((o['margins']['envelope'] for o in oo if o),default=None),measured_clearance_margin=min((o['margins']['clearance'] for o in oo if o),default=None)))
        first=next((i+1 for i,s in enumerate(states) if s=='SUPPORTED'),None);cost.append(dict(lineage=l['id'],required_worlds=len(l['worlds']),rank_statuses=states,first_supported_shortlist_rank=first,physical_calls_until_first_supported=first*len(l['worlds']) if first else None,model_rollouts=s['model_rollouts'],model_wall_seconds=s['wall_seconds']))
    panels=[]
    for panel in sorted({l['coordinates']['panel'] for l in manifest['lineages']}):
        for family in ['B','F','R','BR','L','RA']:
            pp=[p for p in archive['parents'] if p['panel']==panel and p['coordinate']=='reference_'+family]
            oo=[byid[e['run']]['outcome'] for p in pp for e in p['evidence'] if e['run'] in byid and byid[e['run']]['outcome']]
            panels.append(dict(panel=panel,family=family,lineages=len(pp),statuses=dict(collections.Counter(profile_status[p['lineage'],p['coordinate']] for p in pp)),candidate_conditioned_statuses=dict(collections.Counter(p['status'] for p in pp)),scope='Statuses condition on the shared registered reference-B input; candidate-conditioned statuses separately retain own-prefix evidence. Progress/projection are raw executed diagnostics, not support-weighted utility.',progress_m=stats([o['progress_m'] for o in oo]),projection_fraction=stats([o['projected_fraction'] for o in oo])))
    diagnostics=[]
    for r in runs:
        if r['job'].get('kind') in ['delay_panel','observation_delay_panel','committed_successor','full_approach','uniform_control','media','steering_qualification','steady_turn_qualification','anchor_numerical_confirmation','live_interface_qualification']:
            o=r['outcome'];diagnostics.append(dict(run=r['id'],kind=r['job']['kind'],family=r['job'].get('policy',{}).get('family'),delay=r['job'].get('command_delay',.2),observation_delay=r['job'].get('observation_delay',0),status=o['status'] if o else 'MISSING',margins=o['margins'] if o else None,query=r['execution'].get('query') if r['execution'] else None))
    result=dict(groups=groups,screening=screening,screening_table={str(pred):dict(collections.Counter(s['physical_status'] for s in screening if s['screen_safe']==pred)) for pred in [False,True]},screening_scope='Conditional on the frozen physical shortlist, not unbiased population false-positive/negative rates. Uncertain is not a negative.',search_cost=cost,cost_curve=[dict(calls_per_world=k,supported_lineages=sum('SUPPORTED' in c['rank_statuses'][:k] for c in cost),assigned_lineages=len(manifest['lineages'])) for k in range(1,9)],panel_reference_results=panels,diagnostics=diagnostics,missing_search=missing)
    write(BASE/'research_metrics.json',result);print('METRICS',len(runs),len(screening),flush=True)

def visibility(tag='media_anchor_B'):
    p=BASE/'runs'/tag;initial=json.loads((p/'initial.json').read_text());previous=initial['actors'];first={n:dict(first_in_range_s=None,first_geometrically_visible_s=None,first_delivered_s=None) for n in previous if n!='ego'};track_roles={};query=None;first_motion=None
    with open_trace(p/'trace.jsonl.gz') as f:
        for line in f:
            r=json.loads(line);t=r['pre_time_s'];e=previous['ego']
            for n,s in previous.items():
                if n=='ego':continue
                if first[n]['first_in_range_s'] is None and np.linalg.norm(np.array(s['position'][:2])-e['position'][:2])<=150:first[n]['first_in_range_s']=t
            cap=r.get('captured')
            if cap:
                for a in cap['objects']:
                    name=min(first,key=lambda n:np.linalg.norm(np.array(a['position'])-previous[n]['position']));distance=np.linalg.norm(np.array(a['position'])-previous[name]['position']);assert distance<.001
                    track_roles[a['track']]=name
                    if first[name]['first_geometrically_visible_s'] is None:first[name]['first_geometrically_visible_s']=cap['capture_time_s']
            packet=r.get('observation')
            if packet:
                for a in packet['objects']:
                    name=track_roles[a['track']]
                    if first[name]['first_delivered_s'] is None:first[name]['first_delivered_s']=packet['delivery_time_s']
            if query is None and r['policy_state']['query'] is not None:query=r['policy_state']['query']
            previous=r['actors']
    write(BASE/'visibility_events.json',dict(run=tag,actors=first,delivered_conflict_query_s=query,scope='Evaluator-only actor correspondence derived from exact captured positions; semantic roles never fed back into the policy. First range/visibility/delivery are separate from the sustained braking/TTC conflict predicate.'))

if __name__=='__main__':run();visibility()
