"""Verify near-equivalent histories, including rounding-boundary candidates.

Uses source-group representatives of each fine fingerprint, exact mask checks,
physical tolerances and optimal actor-track assignment. Never reads outcomes.
Schema columns absent throughout a prefix are ignored, as in a union-mask loader.
"""
import collections
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .common import BULK, DATA, REPORT, dump, sha
from .grouping import Components
from .observations import SequenceStore


# Numerical near-duplicate tolerances, not claims of scientific equivalence or
# eligibility for merging reference worlds. Never tuned using target labels.
TOL={'time_s':1e-4,'ego':np.array([.001,.001,.001,1e-4,.001]),
     'actor':np.array([.001,.001,.001,.001,1e-4,.001,.001]),
     'action':1e-5,'controller':1e-4,'policy_native':1e-4,'age_s':1e-4}


def present_policy(h):
    return {name:i for i,name in enumerate(h.policy_observation_names)
            if h.policy_observations_valid[:,i].any()}


def scaled_max(a,b,tolerance,angle_column=None):
    if not a.size:return 0.
    delta=np.asarray(a,dtype=np.float64)-b
    if angle_column is not None:
        v=delta[...,angle_column]
        delta[...,angle_column]=np.arctan2(np.sin(v),np.cos(v))
    return float(np.max(np.abs(delta)/tolerance))


def near_distance(a,b):
    """Maximum normalized difference; infinity for incompatible masks/schemas."""
    if len(a.ego)!=len(b.ego):return float('inf')
    pairs=[('relative_time_s',TOL['time_s']),('ego',TOL['ego']),
           ('applied_past',TOL['action']),('controller',TOL['controller']),
           ('controller_age_s',TOL['age_s'])]
    mask_names=['applied_past_valid','controller_valid','controller_age_valid']
    if any(not np.array_equal(getattr(a,k),getattr(b,k)) for k in mask_names):return float('inf')
    d=max(scaled_max(getattr(a,k),getattr(b,k),tol,3 if k=='ego' else None) for k,tol in pairs)
    if d>1:return d
    pa,pb=present_policy(a),present_policy(b)
    if set(pa)!=set(pb):return float('inf')
    for name in pa:
        ia,ib=pa[name],pb[name]
        if not np.array_equal(a.policy_observations_valid[:,ia],b.policy_observations_valid[:,ib]):
            return float('inf')
        d=max(d,scaled_max(a.policy_observations[:,ia],b.policy_observations[:,ib],TOL['policy_native']))
        if d>1:return d
    n=a.actors.shape[1]
    if b.actors.shape[1]!=n:return float('inf')
    cost=np.full((n,n),1e12)
    for i in range(n):
        for j in range(n):
            if any(not np.array_equal(getattr(a,k)[:,i],getattr(b,k)[:,j])
                   for k in ['actor_visible','actor_new','actor_seen']):continue
            cost[i,j]=max(scaled_max(a.actors[:,i],b.actors[:,j],TOL['actor'],4),
                          scaled_max(a.actor_age_s[:,i],b.actor_age_s[:,j],TOL['age_s']))
    # Feasibility of a perfect matching at tolerance 1; minimizing raw distance
    # sum would not necessarily minimize the largest paired track distance.
    row,col=linear_sum_assignment((cost>1).astype(float))
    if (cost[row,col]>1).any():return float('inf')
    return max(d,float(cost[row,col].max()))


def main():
    root=BULK/'group_audit_v1'
    fs=json.loads((root/'fingerprints.json').read_text())
    groups=json.loads((root/'components_full_fine.json').read_text())
    graph=Components([n for g in groups for n in g])
    for g in groups:
        for n in g[1:]:graph.join(g[0],n)
    store=SequenceStore(); representative={}
    # Keep a representative per group, not just per hash: new cross-schema links
    # must propagate to every provenance component sharing that representation.
    for f in fs:representative.setdefault((f['hashes']['full:fine'],graph.find(f['source_group'])),f)
    buckets=collections.defaultdict(list)
    for f in representative.values():
        h=store.history(f['run_id'])
        key=(len(h.ego),tuple(sorted(present_policy(h))))
        buckets[key].append((f,h))
    edges=[];tested=0;candidate_count=0
    for number,entries in enumerate(buckets.values()):
        if len(entries)<2:continue
        # Endpoint ego differences are necessary (not sufficient). cKDTree is an
        # exhaustive L-infinity radius search, avoiding rounded-bin boundary loss.
        # Omit the periodic yaw coordinate from candidate pruning.
        points=np.stack([(h.ego[-1]/TOL['ego'])[[0,1,2,4]] for f,h in entries])
        pairs=sorted(cKDTree(points).query_pairs(1.000001,p=np.inf))
        candidate_count+=len(pairs)
        for i,j in pairs:
            fa,a=entries[i];fb,b=entries[j]
            if graph.find(fa['source_group'])==graph.find(fb['source_group']):continue
            tested+=1;distance=near_distance(a,b)
            if distance<=1:
                edges.append({'a':fa['source_group'],'b':fb['source_group'],
                              'run_a':fa['run_id'],'run_b':fb['run_id'],
                              'max_normalized_difference':distance})
                graph.join(fa['source_group'],fb['source_group'])
        if number%20==0:print(json.dumps({'buckets':number+1,'tested':tested,'joins':len(edges)}),flush=True)
    out=BULK/'group_near_v1';out.mkdir(parents=True,exist_ok=True)
    dump(out/'verified_edges.json',edges);dump(out/'components.json',graph.groups())
    report={'status':'FULL_INITIAL_HISTORY_NEAR_AUDIT_COMPLETE','representatives':len(representative),
            'candidate_pairs':candidate_count,'verified_cross_component_pairs':tested,
            'new_component_joins':len(edges),'components':len(graph.groups()),
            'largest_component':max(map(len,graph.groups())),
            'tolerances':{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in TOL.items()},
            'scope':'Full decision histories. This is split isolation, not a licence to merge target worlds.',
            'limitations':['Fine-fingerprint deduplication uses 1e-6 rounding; boundary representatives are numerical approximations.',
                           'Short contexts and shifted windows still require their own isolation audit.'],
            'training_release':False,'labels_read':False,
            'code_sha256':sha(Path(__file__)),
            'observation_code_sha256':sha(Path(__file__).with_name('observations.py')),
            'outputs':{p.name:sha(p) for p in out.glob('*.json')}}
    dump(REPORT/'NEAR_GROUP_AUDIT.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
