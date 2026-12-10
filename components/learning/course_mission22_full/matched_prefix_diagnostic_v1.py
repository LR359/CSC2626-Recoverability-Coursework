"""Outcome-blind prefix pairing and paired-group diagnostic summaries."""
import collections
import copy
import math
import numpy as np


def prefix_pairs(profiles,links):
    groups=collections.defaultdict(list)
    for i,l in enumerate(links):
        p=profiles[l['successor_profile_index']]
        if p['query_kind']!='successor' or p['split']!='development':raise ValueError('Development successors required')
        key=(l['initial_profile'],l['initial_history']['public_history_sha256'],l['feedback_interval_s'],l['rollout_steps'])
        groups[key].append(i)
    mapping={}
    for indices in groups.values():
        if len(indices)!=2:raise ValueError('Exactly two matched prefixes required')
        a,b=indices;la,lb=links[a],links[b]
        if {la['initial_program']['program']['definition']['family'],lb['initial_program']['program']['definition']['family']}!={'B','BR'}:
            raise ValueError('Expected the frozen B/BR prefix pair')
        pa,pb=[profiles[l['successor_profile_index']] for l in [la,lb]]
        if {e['program_key'] for e in pa['entries']}!={e['program_key'] for e in pb['entries']}:
            raise ValueError('Mismatched continuation banks')
        if la['base_group']!=lb['base_group'] or la['initial_query_s']!=lb['initial_query_s'] or abs(la['successor_query_s']-lb['successor_query_s'])>1.e-9:
            raise ValueError('Mismatched physical query clock')
        mapping[a]=b;mapping[b]=a
    if len(mapping)!=len(links):raise ValueError('Incomplete prefix mapping')
    return mapping


def swapped_rows(evaluation,links,mapping):
    original={(r['assignment'],r['program_key']):r for r in evaluation['rows'] if r['mode']=='imagined_successor'}
    output=[]
    for i,l in enumerate(links):
        target='link/'+str(i)+'/'+l['successor_profile'];j=mapping[i]
        source='link/'+str(j)+'/'+links[j]['successor_profile']
        rows=[r for (assignment,_),r in original.items() if assignment==target]
        for row in rows:
            other=original[source,row['program_key']];item=copy.deepcopy(row)
            item.update(mode='swapped_prefix',prediction=copy.deepcopy(other['prediction']),
                        prediction_valid=other['prediction_valid'],accepted=other['accepted'],prediction_source_assignment=source)
            output.append(item)
    if len(output)!=len(original):raise ValueError('Incomplete swapped-prediction coverage')
    return output


def paired_group_error(rows,left,right,*,draws=2000,seed=22061):
    index={(r['mode'],r['assignment'],r['program_key']):r for r in rows}
    if len(index)!=len(rows):raise ValueError('Duplicate diagnostic row')
    by_assignment=collections.defaultdict(list);omitted=[]
    for r in rows:
        if r['mode']!=left:continue
        key=(right,r['assignment'],r['program_key'])
        if key not in index:raise ValueError('Unpaired diagnostic row')
        other=index[key]
        if (r['reference_margin'],r['reference_numeric'],r['base_group'])!=(other['reference_margin'],other['reference_numeric'],other['base_group']):
            raise ValueError('Reference or group mismatch')
        if not r['reference_numeric']:continue
        if not(r['prediction_valid'] and other['prediction_valid']):
            omitted.append([r['assignment'],r['program_key']]);continue
        truth=r['reference_margin']
        delta=abs(r['prediction']['margin_mean']-truth)-abs(other['prediction']['margin_mean']-truth)
        by_assignment[r['base_group'],r['assignment']].append(delta)
    group=collections.defaultdict(list)
    for (g,a),values in by_assignment.items():group[g].append(math.fsum(values)/len(values))
    means={g:math.fsum(v)/len(v) for g,v in group.items()}
    if not means:raise ValueError('No paired numeric group')
    values=np.array([means[g] for g in sorted(means)],dtype=np.float64)
    rng=np.random.default_rng(seed);boot=values[rng.integers(0,len(values),(draws,len(values)))].mean(axis=1)
    return dict(left=left,right=right,meaning='Left absolute margin error minus right; negative favors left',
        group_differences=means,group_equal_mean=float(values.mean()),
        descriptive_group_bootstrap_95_interval=np.quantile(boot,[.025,.975]).tolist(),
        groups=len(means),bootstrap_draws=draws,bootstrap_seed=seed,omitted_invalid_entries=omitted,
        complete_numeric_cohort=not omitted,scope='Fixed checkpoint DEVELOPMENT diagnostic; uncertainty resamples base groups, not frames, policies or model seeds')
