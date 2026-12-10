"""Frozen all-assigned analysis, grouped uncertainty and complete physical audit."""
import collections,itertools,json
import numpy as np
from .common import ROOT,BASE,CONFIG,read,write,sha,trace,verify
from .selection import proposals,checked

def metric(profiles,pred):
    assigned=resolved=false=missed=accepted=supported=unknown_accepted=sets=exact=0;errors=[];progress=[];bygroup=collections.defaultdict(list)
    for p in profiles:
        v=pred[p['id']];mask=np.asarray(p['mask'],bool);target=np.asarray(p['targets']);estimate=np.asarray(v['margin'])
        assigned+=6;resolved+=int(mask.sum());accepted+=int((estimate>=0).sum());supported+=int(((target>=0)&mask).sum())
        false+=int(((estimate>=0)&(target<0)&mask).sum());missed+=int(((estimate<0)&(target>=0)&mask).sum());unknown_accepted+=int(((estimate>=0)&~mask).sum())
        e=np.abs(estimate-target)[mask];errors.extend(e.tolist());bygroup[p['group']].extend(e.tolist())
        progress.extend((500*np.abs(np.asarray(v['progress'])-np.asarray(p['progress']))[mask]).tolist())
        if mask.all():sets+=1;exact+=int(np.array_equal(estimate>=0,target>=0))
    groups={g:float(np.mean(v)) for g,v in bygroup.items() if v}
    return dict(assigned=assigned,resolved=resolved,unknown=assigned-resolved,mae=float(np.mean(errors)) if errors else None,
        group_macro_mae=float(np.mean(list(groups.values()))) if groups else None,group_mae=groups,
        false_admissions=false,missed_supported=missed,predicted_accepted=accepted,reference_supported=supported,
        unknown_accepted=unknown_accepted,complete_profiles=sets,exact_support_sets=exact,progress_mae_m=float(np.mean(progress)) if progress else None)

def transitions(profiles,pred):
    paired=collections.defaultdict(dict)
    for p in profiles:paired[(p['context'],p['prefix'])][p['condition']]=p
    outcomes=[]
    for key,items in paired.items():
        e=items['early'];l=items['post_action'];pe=pred[e['id']]['margin'];pl=pred[l['id']]['margin']
        for i,a in enumerate(e['policies']):
            if not (e['mask'][i] and l['mask'][i]):continue
            early=e['targets'][i];late=l['targets'][i];gained=early<0<=late;lost=late<0<=early
            kind='gain' if gained else ('loss' if lost else 'unchanged')
            outcomes.append(dict(group=e['group'],context=e['context'],prefix=e['prefix'],action=a,kind=kind,
                endpoints_correct=bool((pe[i]>=0)==(early>=0) and (pl[i]>=0)==(late>=0)),margin_change_error=abs((pl[i]-pe[i])-(late-early))))
    return dict(qualified_pairs=len(outcomes),by_kind={k:dict(count=sum(o['kind']==k for o in outcomes),
        correct_endpoints=sum(o['kind']==k and o['endpoints_correct'] for o in outcomes),
        mean_margin_change_error=float(np.mean([o['margin_change_error'] for o in outcomes if o['kind']==k])) if any(o['kind']==k for o in outcomes) else None) for k in ['gain','loss','unchanged']},rows=outcomes)

def bootstrap(group_differences,cfg):
    values=np.asarray(list(group_differences.values()));n=len(values)
    if not n:return dict(groups=0,mean=None,interval=None)
    rng=np.random.default_rng(cfg['bootstrap_seed']);draw=values[rng.integers(0,n,(cfg['bootstrap_samples'],n))].mean(1)
    return dict(groups=n,mean=float(values.mean()),interval=np.quantile(draw,[.025,.975]).tolist(),unit='Independent base group; all siblings and seeds clustered',differences=group_differences)

def physical_outcomes():
    rows=[]
    profiles={x['id']:x for x in read(BASE/'confirmation_data.json')['profiles']}
    for j in read(BASE/'STUDENTS_JOBS.json'):
        p=BASE/'runs'/j['tag'];r=read(p/'reference.json');provenance=read(p/'provenance.json');ev=provenance['replay']['event'];meta=j['mission17']
        assert provenance['replay']['frames']==1400 and max(provenance['replay']['maximum_errors'].values())<=1e-9
        prefix=profiles[meta['profile']]['prefix_validity']
        qualified=bool(r['resolved'] and prefix['physical_valid'] and prefix['safety_valid'])
        qualified_status=r['status'] if qualified else 'UNRESOLVED'
        selected_reference=next(o for o in profiles[meta['profile']]['outcomes'] if o['action']==ev['selected'])
        parent=BASE/'runs'/selected_reference['tag']
        reference_status_match=r['status']==selected_reference['status']
        margin_difference=abs(r['margin']-selected_reference['raw_margin'])
        # Fresh physical outcomes remain authoritative, including a failed
        # repeat of a checked reference. Report disagreements rather than hide
        # them or turn a scientific failure into an omitted assignment.
        rows.append(dict(tag=j['tag'],group=j['course_group']['id'],profile=meta['profile'],stage=meta['stage'],teacher=meta.get('teacher'),seed=meta.get('seed'),mode=meta.get('mode'),baseline=meta.get('baseline'),
            status=qualified_status,raw_status=r['status'],qualified=qualified,supported=qualified_status=='SUPPORTED',contact=r['ego_contact'],margin=r['margin'],progress_m=r['progress_m'],
            components=r['components'],quality_failures=r['quality_failures'],selected=ev['selected'],checks=0 if meta.get('mode')=='raw' or meta.get('baseline')=='always_B' else (meta.get('verification') or {}).get('checks',0),
            selected_reference=selected_reference['tag'],reference_status_match=reference_status_match,reference_margin_difference=margin_difference,
            source_sha256=sha(p/'reference.json'),trace_sha256=sha(p/'trace.jsonl.gz')))
    assert len(rows)==936
    grouped=collections.defaultdict(list)
    for r in rows:grouped[r['baseline'] or (r['teacher']+'/'+r['mode'])].append(r)
    summary={}
    for name,rs in grouped.items():
        good=[r for r in rs if r['supported']]
        summary[name]=dict(assigned=len(rs),supported=len(good),refuted=sum(r['status']=='REFUTED' for r in rs),unresolved=sum(r['status']=='UNRESOLVED' for r in rs),reference_status_disagreements=sum(not r['reference_status_match'] for r in rs),reference_margin_disagreements=sum(r['reference_margin_difference']>.02 for r in rs),contacts=sum(r['contact'] for r in rs),
            supported_progress_mean_m=float(np.mean([r['progress_m'] for r in good])) if good else None,
            failed_components={k:sum(r['components'][k]<0 for r in rs) for k in rs[0]['components']},charged_checks=sum(r['checks'] for r in rs))
    return dict(rows=rows,summary=summary)


def student_comparisons(physical,cfg):
    rows=physical['rows'];groups=collections.defaultdict(dict)
    for r in rows:
        name=r['baseline'] or (r['teacher']+'/'+r['mode'])
        groups[name][(r['profile'],r['seed'])]=r
    result={}
    for left,right in [('equal_label_causal/raw','fixed_train_shortlist/raw'),('full_profile_causal/raw','equal_label_causal/raw'),
                       ('equal_label_causal/checked','equal_label_causal/raw'),('equal_label_causal/raw','always_B')]:
        changes=collections.defaultdict(list);progress=collections.defaultdict(list);joint=0;assigned=0
        for key,a in groups[left].items():
            b=groups[right][(key[0],None) if right=='always_B' else key]
            assigned+=1;changes[a['group']].append(float(a['supported'])-float(b['supported']))
            if a['supported'] and b['supported']:
                joint+=1;progress[a['group']].append(a['progress_m']-b['progress_m'])
        result[left+' minus '+right]=dict(assigned_pairs=assigned,jointly_supported_pairs=joint,
            support_difference=bootstrap({g:float(np.mean(v)) for g,v in changes.items()},cfg),
            jointly_supported_progress_difference_m=bootstrap({g:float(np.mean(v)) for g,v in progress.items()},cfg))
    return result


def first_failures():
    # Per-tick acceleration/stability checks use physical quantities; terminal
    # predicates remain end-of-horizon conditions, not invented early events.
    rows=[]
    for j in read(BASE/'JOBS.json')+read(BASE/'STUDENTS_JOBS.json'):
        path=BASE/'runs'/j['tag'];ref=read(path/'reference.json');rr=trace(path)
        contacts=ref['source_evaluator']['ego_contacts'];first_contact=min([(c['frame']-rr[0]['pre_frame'])*.02 for c in contacts] or [None])
        first_envelope=None
        for r in rr:
            e=r['actors']['ego']
            if np.linalg.norm(e['road_acceleration'])>9.80665:
                first_envelope=r['post_time_s'];break
        rows.append(dict(tag=j['tag'],first_contact_s=first_contact,first_acceleration_norm_over_g_s=first_envelope,
            first_native_road_failure_s=ref['native_road'].get('first_failure_time_by_actor',{}).get('ego'),
            note='Acceleration norm is a separate timestamp diagnostic; scalar reference components and terminal predicates remain authoritative.'))
    write(BASE/'FIRST_FAILURE_TIMING.json',rows)

def main():
    cfg=verify();allmetrics={};temporal={};teachers=[];post_by_arm=collections.defaultdict(lambda:collections.defaultdict(list))
    # More-informed / recorded-control diagnostics are evaluated only after
    # prospective primary forecasts and all physical assignments are complete.
    import torch
    from .data import Dataset
    from .learning import load,evaluate
    torch.set_num_threads(4)
    diagnostic_data=Dataset(BASE,'confirmation');diagnostics={}
    for arm,seed in itertools.product(cfg['learning']['arms'],cfg['learning']['seeds']):
        name='%s_seed%d'%(arm,seed);path=BASE/'diagnostics'/(name+'.json')
        if path.exists():diagnostics[name]=read(path)
        else:
            records=evaluate(load(arm,seed),diagnostic_data)
            modes=records[0]['predictions'].keys()
            summary={mode:metric(diagnostic_data.profiles,{r['id']:r['predictions'][mode] for r in records}) for mode in modes}
            diagnostics[name]=dict(profiles=records,metrics=summary,scope='Post-confirmation diagnostics; recorded controls and actual later observations are not causal forecasting inputs.')
            write(path,diagnostics[name])
    data={s:read(BASE/(s+'_data.json'))['profiles'] for s in ['train','validation','confirmation']}
    for arm,seed in itertools.product(cfg['learning']['arms'],cfg['learning']['seeds']):
        name='%s_seed%d'%(arm,seed);dev=read(BASE/'models'/name/'RESULTS.json')['profiles'];allmetrics[name]={};temporal[name]={}
        for split,ps in data.items():
            pred=({r['id']:r['predictions']['forecast'] for r in dev[split]} if split!='confirmation' else
                {p['id']:read(BASE/'prospective'/p['id']/'cue_predictions.json')['models'][name] for p in ps})
            allmetrics[name][split]={}
            for subset,selected in [('all',ps),('post_action',[p for p in ps if p['condition']=='post_action']),
                    ('contrast',[p for p in ps if p['corridor'] in ['occupied','intermediate']]),('benign',[p for p in ps if p['corridor']=='open'])]:
                allmetrics[name][split][subset]=metric(selected,pred)
            temporal[name][split]=transitions(ps,pred)
            if split=='confirmation':
                for g,v in allmetrics[name][split]['post_action']['group_mae'].items():post_by_arm[arm][g].append(v)
            if arm in cfg['student']['teachers']:
                for p in ps:
                    if p['condition']!='post_action':continue
                    v=pred[p['id']];r=checked(p,proposals(cfg['actions'],v['margin'],v['progress']))
                    teachers.append(dict(name=name,split=split,id=p['id'],group=p['group'],**r))
    fixed=read(BASE/'TEACHERS.json')['fixed_shortlist']
    for split,ps in data.items():
        for p in ps:
            if p['condition']!='post_action':continue
            for name,choices in [('fixed_train_shortlist',fixed),('frozen_pilot_shortlist',cfg['teacher']['frozen_pilot']),('always_B',['B']),('single_B_g06',['B_g06']),('exhaustive_reference',cfg['actions'])]:
                teachers.append(dict(name=name,split=split,id=p['id'],group=p['group'],**checked(p,choices)))
    differences={}
    for arm,control in [('equal_label_causal','direct_conditioned'),('equal_label_causal','trained_cv_clock'),('full_profile_causal','equal_label_causal'),('equal_label_no_terminal','equal_label_causal')]:
        groups=set(post_by_arm[arm])&set(post_by_arm[control]);d={g:float(np.mean(post_by_arm[arm][g])-np.mean(post_by_arm[control][g])) for g in sorted(groups)}
        differences[arm+' minus '+control]=bootstrap(d,cfg['reporting'])
    physical=physical_outcomes();physical['paired_comparisons']=student_comparisons(physical,cfg['reporting']);first_failures()
    cost_jobs=read(BASE/'JOBS.json')+read(BASE/'STUDENTS_JOBS.json')
    simulation_wall=sum(read(BASE/'runs'/j['tag']/'execution.json')['wall_seconds'] for j in cost_jobs)
    fit_wall=sum(read(BASE/'models'/('%s_seed%d'%(a,z))/'RESULTS.json')['wall_seconds'] for a in cfg['learning']['arms'] for z in cfg['learning']['seeds'])
    cost=dict(scored_executions=1944,scored_ticks=1944*1400,simulator_execution_wall_seconds_sum=simulation_wall,predictor_fit_wall_seconds_sum=fit_wall,
        interpretation='Summed job wall time excludes server startup and audit; concurrent sums are neither campaign elapsed time nor on-road latency.',
        learned_predictor_train_reference_executions=432,fixed_teacher_design_reference_executions=216,teacher_query_checks=3,checked_student_query_checks=3,raw_student_query_checks=0,exhaustive_query_checks=6)
    references=[r for s in data for r in read(BASE/(s+'_data.json'))['records']]
    result=dict(complete=True,scored_assignments=len(references)+len(physical['rows']),reference_assignments=len(references),student_and_baseline_assignments=len(physical['rows']),
        predictor_fits=15,student_fits=12,cost=cost,diagnostics={k:v['metrics'] for k,v in diagnostics.items()},prediction=allmetrics,transitions=temporal,paired_post_action_mae=differences,teachers=teachers,physical=physical,
        independent_confirmation_groups=6,no_terminal_changed_targets={s:read(BASE/(s+'_data.json'))['no_terminal_changed_targets'] for s in data},
        scope='Deterministic motorway family, two prescribed prefixes, six continuations, finite actor law; no stochastic-belief or broad safety guarantee.',protocol_sha256=sha(CONFIG))
    assert result['scored_assignments']==1944
    write(BASE/'RESULTS.json',result)
    lines=['# Mission 17 results','', 'All 1,944 scored executions, 15 predictor fits and 12 continuation-student fits are accounted for.','',
        'Six independent confirmation base groups; sibling contexts and seeds are clustered. Confidence intervals below concern forecast MAE, not a safety certificate.','',
        '| Comparison (lower MAE is better) | Mean difference | 95% grouped interval |','|---|---:|---|']
    for k,v in differences.items():lines.append('| %s | %s | %s |'%(k,v['mean'],v['interval']))
    lines+=['','| Physical policy | Supported / assigned | Contacts | Supported progress (m) |','|---|---:|---:|---:|']
    for k,v in physical['summary'].items():lines.append('| %s | %d / %d | %d | %s |'%(k,v['supported'],v['assigned'],v['contacts'],v['supported_progress_mean_m']))
    lines+=['','Compare support, contacts and progress together. Checked students pay three simulation checks; the exhaustive baseline pays six. Raw and checked results are separate.','',
        'The original pilot gate remains failed. This experiment retains benign controls. No-terminal targets changed: '+json.dumps(result['no_terminal_changed_targets'])+'.',
        '','Stochastic latent dynamics, scalar-head comparison and second-family successor evidence remain separate coursework commitments.']
    (BASE/'FINDINGS.md').write_text('\n'.join(lines)+'\n');print('ANALYSIS COMPLETE',flush=True)
if __name__=='__main__':main()
