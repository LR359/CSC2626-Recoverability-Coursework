"""Full-trace timing audit, distinguishing pre-impact failures from impact extrema."""
import math
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from .common import *
from .audit import load
from course_pedestrian.prepare import support_contact

def envelope(e):
    ax,ay=e['road_acceleration'][:2]
    return min(ax+9.81,4.905-ax,9.81-abs(ay),9.81-math.hypot(ax,ay))

def one(job):
    path=BASE/'B04/runs'/job['tag'];rows=load(path);result=read(path/'result.json');q=read(path/'qualification.json')
    contacts=[c for c in result['contacts'] if not support_contact(c)]
    ego=[c for c in contacts if c['role']=='ego' or c['other_id']==result['actor_ids']['ego']]
    first=min([c['frame'] for c in ego],default=None);origin=rows[0]['pre_frame']
    before=[];after=[];failures=[];projected=0;first_measured_pulse=None;first_pulse_request=None
    for r in rows:
        e=r['actors']['ego'];v=envelope(e)
        (before if first is None or r['pre_frame']<first else after).append(v)
        if v<0:failures.append(dict(time_s=r['time_s'],frame=r['pre_frame'],margin_mps2=v,
            ax=e['road_acceleration'][0],ay=e['road_acceleration'][1],speed=e['speed_mps']))
        projected+=bool(r['commands']['ego']['request'].get('projection',False))
        if r['public_policy']['pulse_active'] and first_pulse_request is None:first_pulse_request=r['time_s']
        if first_pulse_request is not None and r['time_s']<q['query_s'] and e['road_acceleration'][0]<-.5 and first_measured_pulse is None:first_measured_pulse=r['time_s']
    final=envelope(read(path/'terminal_state.json')['ego'])
    if final<0:failures.append(dict(time_s=28.,frame=rows[-1]['post_frame'],margin_mps2=final))
    pre_fail=any(f['frame']<first for f in failures) if first is not None else bool(failures)
    return dict(tag=job['tag'],group=job['group'],split=job['split'],status=q['status'],qualified=q['construction_valid'],
        first_ego_contact_time_s=None if first is None else (first-origin)*.02,
        first_envelope_failure=failures[0] if failures else None,
        ego_envelope_failure_before_first_ego_contact=pre_fail,
        envelope_failure_only_at_or_after_ego_contact=bool(failures) and not pre_fail and first is not None,
        minimum_envelope_before_ego_contact=min(before,default=None),minimum_envelope_at_or_after_ego_contact=min(after,default=None),
        post_final_envelope=final,envelope_failed_samples=len(failures),projected_control_samples=projected,
        first_pulse_request_s=first_pulse_request,first_measured_pulse_deceleration_s=first_measured_pulse,
        projection_fraction=projected/len(rows),scored_ticks=len(rows),trace_sha256=sha(path/'trace.jsonl.gz'))

def main():
    with ProcessPoolExecutor(max_workers=4) as pool:rows=list(pool.map(one,read(CONFIG/'study_v1.json')['jobs']))
    summary={}
    for split in ['train','validation','confirmation']:
        rr=[r for r in rows if r['split']==split]
        summary[split]=dict(assigned=len(rr),qualified=sum(r['qualified'] for r in rr),
            ego_contact_executions=sum(r['first_ego_contact_time_s'] is not None for r in rr),
            envelope_failures=sum(r['first_envelope_failure'] is not None for r in rr),
            pre_contact_or_no_contact_envelope_failures=sum(r['ego_envelope_failure_before_first_ego_contact'] for r in rr),
            envelope_failures_only_at_or_after_contact=sum(r['envelope_failure_only_at_or_after_ego_contact'] for r in rr),
            projected_control_samples=sum(r['projected_control_samples'] for r in rr),scored_ticks=sum(r['scored_ticks'] for r in rr))
    all_refs=read(BASE/'development_data.json')['references']+read(BASE/'confirmation_data.json')['references']
    write(BASE/'COMPONENT_TIMING.json',dict(summary=summary,records=rows,
        scalar_clipping=dict(below_minus_one=sum(r['raw_margin']<-1 for r in all_refs),above_one=sum(r['raw_margin']>1 for r in all_refs),
            qualified_below_minus_one=sum(r['construction_valid'] and r['raw_margin']<-1 for r in all_refs)),
        scope='Pre-tick measured acceleration is compared with the first ego-contact physics frame. At/after-impact extrema cannot establish the cause of a crash. Full-trajectory refutation and construction masks remain unchanged. Projection describes requested controls, not a guarantee of physical-envelope compliance.'))
    print('Component timing audit complete',summary,flush=True)

if __name__=='__main__':main()
