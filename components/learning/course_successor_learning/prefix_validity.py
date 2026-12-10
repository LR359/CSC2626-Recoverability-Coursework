"""Audit the actual 50 Hz intervals used by the 10 Hz prefix dynamics targets.

Physical validity and already-violated complete-plan safety are separate. A late
episode failure does not invalidate a prefix that ends before that failure.
Native-road first-failure times conservatively invalidate all subsequent history.
"""
import argparse
import gzip
import math
from pathlib import Path
import numpy as np
from shapely.geometry import MultiPoint
from research_selection.engine.geometry import Route, supported_margin
from motorway_recovery_search.envelope import margins
from .common import ROOT, read, write, sha


def interval_mask(indices, invalid_ticks):
    """An invalid tick contaminates subsequent recurrent history, including input."""
    first = min(invalid_ticks, default=10**20)
    return [float(right <= first) for left, right in zip(indices, indices[1:])]


def inspect_anchor(path):
    reference = read(path/'reference.json'); initial = read(path/'initial.json')
    route = Route(read(ROOT/'configs/mission13/route.json')['points']); road = route.corridor(10.5)
    first_native = reference['native_road']['first_failure_time_by_actor']
    contacts = reference['source_evaluator']['contacts']
    ego_contacts = reference['source_evaluator']['ego_contacts']
    contact_frames = {c['frame'] for c in contacts}; ego_frames = {c['frame'] for c in ego_contacts}
    invalid = {}; safety = {}; previous = initial['actors']; times = []
    previous_frame = initial['frame']
    with gzip.open(path/'trace.jsonl.gz', 'rt') as handle:
        for i, line in enumerate(handle):
            r = __import__('json').loads(line); t = r['post_time_s']; times.append(r['pre_time_s'])
            bad = []; violations = []
            if not (r['post_frame'] == r['pre_frame']+1 and r['pre_frame'] == previous_frame
                    and abs(r['pre_time_s']-i*.02)<1e-6 and abs(t-(i+1)*.02)<1e-6
                    and abs(r['actual_timestamp_s']-r['origin_timestamp_s']-t)<1e-4):
                bad.append('CLOCK')
            for name, actor in r['actors'].items():
                values = actor['road_acceleration'][:2]+actor['fd_road_acceleration'][:2]
                if not all(math.isfinite(v) for v in values):
                    bad.append('NONFINITE:'+name)
                elif min(margins(*values[:2]).values()) < 0 or min(margins(*values[2:]).values()) < 0:
                    bad.append('ENVELOPE:'+name)
                    if name == 'ego': violations.append('ENVELOPE')
                if name in first_native and t >= first_native[name]-1e-9:
                    bad.append('NATIVE_ROAD:'+name)
                    if name == 'ego': violations.append('NATIVE_ROAD')
                if actor['s_m'] > route.length-5:
                    bad.append('ROUTE_END:'+name)
            if r['post_frame'] in contact_frames: bad.append('CONTACT')
            if r['post_frame'] in ego_frames: violations.append('EGO_CONTACT')
            ego = r['actors']['ego']; swept = MultiPoint(previous['ego']['body']+ego['body']).convex_hull
            if supported_margin(list(swept.exterior.coords)[:-1], road) < .05:
                violations.append('ROAD_RESERVE')
            if abs(ego['sideslip_rad']) > .2: violations.append('STABILITY')
            for name, actor in r['actors'].items():
                if name != 'ego' and swept.distance(MultiPoint(previous[name]['body']+actor['body']).convex_hull) < .3:
                    violations.append('CLEARANCE:'+name)
            if bad: invalid[i] = bad
            if violations: safety[i] = violations
            previous = r['actors']; previous_frame = r['post_frame']
    return dict(invalid=invalid, safety=safety, times=times,
                trace_sha256=sha(path/'trace.jsonl.gz'), reference_sha256=sha(path/'reference.json'))


def audit(base, splits):
    cache = {}; result = {}
    for split in splits:
        metadata = read(base/(split+'_data.json')); arrays = np.load(base/(split+'_data.npz'), allow_pickle=False)
        profiles = []; affected = 0; transitions = 0
        for p in metadata['profiles']:
            if p['anchor'] not in cache:
                cache[p['anchor']] = inspect_anchor(base/'runs'/p['anchor'])
            evidence = cache[p['anchor']]
            indices = [round(float(t)/.02) for t in arrays[p['id']+'_time']]
            assert all(abs(evidence['times'][i]-float(t)) < 1e-6 for i,t in zip(indices,arrays[p['id']+'_time']))
            mask = interval_mask(indices, evidence['invalid'])
            old = arrays[p['id']+'_valid'].tolist()
            unsafe = [i for i,(a,b) in enumerate(zip(old,mask)) if a and not b]
            affected += len(unsafe); transitions += len(mask)
            before = {str(i):v for i,v in evidence['invalid'].items() if i < indices[-1]}
            prefix_safety = {str(i):v for i,v in evidence['safety'].items() if i < indices[-1]}
            profiles.append(dict(id=p['id'], anchor=p['anchor'], horizon_s=p['horizon_s'],
                end_time_s=indices[-1]*.02, transitions=len(mask), retained_invalid_transitions=unsafe,
                interval_validity_mask=mask, invalid_prefix_ticks=before,
                prefix_safety_violations=prefix_safety, prefix_valid=not prefix_safety,
                later_physical_invalid_ticks=sum(i>=indices[-1] for i in evidence['invalid']),
                trace_sha256=evidence['trace_sha256'], reference_sha256=evidence['reference_sha256']))
        result[split] = dict(profiles=profiles, profiles_count=len(profiles), transitions=transitions,
            retained_invalid_transitions=affected, prefix_valid_profiles=sum(p['prefix_valid'] for p in profiles),
            data_sha256=sha(base/(split+'_data.json')), arrays_sha256=sha(base/(split+'_data.npz')))
    return dict(splits=result, pass_=all(v['retained_invalid_transitions']==0 for v in result.values()),
        unique_anchors=len(cache), scope='Every recorded 20ms tick contributing to each stored prefix view, including pre-cue history. After first invalid physics/road/clock/contact tick, later recurrent history is conservatively invalid.',
        prefix_safety='Full-plan clearance, road reserve, envelope, sideslip and contact violations before the successor. Terminal constraints apply at the original episode end and are not reinterpreted as prefix constraints.',
        evidence='Native-road first failure comes from the recorded full-resolution native-map audit; no late episode violation is assigned to an earlier prefix.',
        source_sha256=sha(__file__))


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=ROOT/'reports/course_successor_stage2_v1')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--splits',nargs='+',default=['train','validation'])
    args=p.parse_args();assert not args.output.exists();result=audit(args.base,args.splits);write(args.output,result)
    print({s:{k:v for k,v in r.items() if k!='profiles'} for s,r in result['splits'].items()},flush=True)


if __name__=='__main__':main()
