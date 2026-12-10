"""Cross-world public-history and numerical-step diagnostics from raw records."""
import json, collections
import numpy as np
from .common import ROOT, BASE, write, open_trace, resolve_run

def prefix(tag, until=4.):
    rows=[]
    with open_trace(BASE/'runs'/resolve_run(tag)/'trace.jsonl.gz') as f:
        for line in f:
            r=json.loads(line)
            if r['post_time_s']>until+1e-8:break
            rows.append(r)
    return rows

def compare(a,b):
    result=dict(position_m=0.,speed_mps=0.,controls=0.,public_position_m=0.,public_speed_mps=0.,track_set_equal=True,query_equal=True,samples=len(a))
    for x,y in zip(a,b):
        for name,s in x['actors'].items():
            v=y['actors'][name]
            result['position_m']=max(result['position_m'],float(np.max(np.abs(np.array(s['position'])-v['position']))))
            result['speed_mps']=max(result['speed_mps'],float(np.max(np.abs(np.array(s['velocity'])-v['velocity']))))
        result['controls']=max(result['controls'],max(abs(x['applied']['ego'][k]-y['applied']['ego'][k]) for k in ['throttle','brake','steer']))
        result['query_equal'] &= x['policy_state']['query']==y['policy_state']['query']
        for field in ['objects','memory']:
            xx={o['track']:o for o in x['observation'][field]};yy={o['track']:o for o in y['observation'][field]}
            result['track_set_equal'] &= set(xx)==set(yy)
            for key in set(xx)&set(yy):
                result['public_position_m']=max(result['public_position_m'],float(np.max(np.abs(np.array(xx[key]['position'])-yy[key]['position']))))
                result['public_speed_mps']=max(result['public_speed_mps'],float(np.max(np.abs(np.array(xx[key]['velocity'])-yy[key]['velocity']))))
    result['matched']=len(a)==len(b) and result['position_m']<=.005 and result['speed_mps']<=.005 and result['controls']<=1e-6 and result['track_set_equal'] and result['query_equal']
    return result

def histories():
    m=json.loads((ROOT/'configs/mission13/frozen_manifest.json').read_text());results=[];missing=[]
    for l in m['lineages']:
        if len(l['worlds'])!=3:continue
        for d in m['references']:
            tags=[w['id']+'_'+d['id'] for w in l['worlds']]
            if not all((BASE/'runs'/resolve_run(t)/'outcome.json').exists() for t in tags):missing.extend(tags);continue
            aa=prefix(tags[0])
            for tag in tags[1:]:
                bb=prefix(tag);r=compare(aa,bb);r.update(lineage=l['id'],family=d['family'],reference=tags[0],comparison=tag)
                # Decision histories, before any world branch or own response,
                # are also reported separately from the entire four-second prefix.
                q=next((x['policy_state']['query'] for x in aa if x['policy_state']['query'] is not None),4.)
                n=sum(x['pre_time_s']<=q+1e-8 for x in aa);r['through_query']=compare(aa[:n],bb[:n]);results.append(r)
        print('HISTORY',l['id'],flush=True)
    write(BASE/'common_history_audit.json',dict(comparisons=results,missing=missing,matched=sum(r['matched'] for r in results),query_matched=sum(r['through_query']['matched'] for r in results),expected=384,scope='All six fixed reference controllers, all 32 three-world lineages. Exact control tolerance 1e-6; physical and public history tolerance 5 mm / 5 mm/s. Post-query floating-point divergence is reported, not silently treated as identical histories.'))

def numerical():
    jobs=json.loads((ROOT/'configs/mission13/confirmations.json').read_text());rows=[];missing=[]
    for j in jobs:
        if j.get('kind')!='numerical_confirmation':continue
        tag=j['tag'];nominal=tag.replace('_fine_reference_','_reference_')
        paths=[BASE/'runs'/resolve_run(t)/'outcome.json' for t in [nominal,tag]]
        if not all(p.exists() for p in paths):missing.append(tag);continue
        a,b=[json.loads(p.read_text()) for p in paths]
        rows.append(dict(nominal=nominal,fine=tag,nominal_status=a['status'],fine_status=b['status'],same_status=a['status']==b['status'],margin_delta={k:b['margins'][k]-v for k,v in a['margins'].items()},nominal_margins=a['margins'],fine_margins=b['margins']))
    write(BASE/'numerical_confirmation_audit.json',dict(pairs=rows,missing=missing,agreement=sum(r['same_status'] for r in rows),scope='Runtime-specific classifications retained. Disagreement prevents an unqualified time-step-independent support claim; no original outcome is overwritten.'))

if __name__=='__main__':
    import sys
    if '--numeric' in sys.argv:numerical()
    else:histories();numerical()
