"""Permitted continuation decision ticks derived from public execution metadata.

No future observation, latent prediction or reference label enters this clock.
This uses the existing motorway authority rule; pedestrian retains its separately
registered query-relative observation rule. It is not a recovery certificate.
"""
import math
from course_post_action.runtime import DecisionClock


def decision_schedule(capsule, observation_s):
    if observation_s not in (.4,.8):raise ValueError('Only registered observation intervals supported')
    family=capsule['family'];q=float(capsule['query_s']);dt=float(capsule['controller_constants']['dt'])
    end=float(capsule['public_task']['horizon_end_s'])
    if family not in ('motorway','pedestrian'):raise ValueError('Unqualified implementation')
    if not all(math.isfinite(v) for v in [q,dt,end]) or q<0 or dt!=.02 or end<=q:
        raise ValueError('Invalid native clock metadata')
    clock=None;delay=None
    if family=='motorway':
        delay=float(capsule['public_task']['command_delay_s'])
        if not math.isfinite(delay) or delay<0:raise ValueError('Invalid command delay')
        clock=DecisionClock('post_action',delay,observation_s);clock.begin(q)
    for i in range(int((end-q)/dt)+1):
        t=q+i*dt
        ready=clock.ready(t) if clock else t-q>=observation_s-1.e-8
        if ready:
            if i==0 or t>=end-1.e-8:raise ValueError('No remaining continuation interval')
            return dict(family=family,initial_query_s=q,observation_s=float(observation_s),
                command_delay_s=delay,first_application_s=None if clock is None else clock.first_application,
                successor_s=t,prefix_steps=i,native_dt=dt,
                decision_cadence_s=.1 if clock else .02,
                rule='post_action_native_authority' if clock else 'pedestrian_query_relative_observation')
        if clock:clock.application_tick(t)
    raise ValueError('No eligible continuation before horizon')


def validate_endpoint(schedule,path):
    complete=path['status']=='COMPLETE_GENERATED_BELIEF_PATH' and path['valid_steps']==schedule['prefix_steps']
    if path['requested_steps']!=schedule['prefix_steps']:raise ValueError('Arbitrary rollout horizon is not a decision schedule')
    if complete:
        records=path['records']
        if len(records)!=schedule['prefix_steps'] or abs(records[0]['time_s']-schedule['initial_query_s'])>1.e-9 or abs(records[-1]['next_time_s']-schedule['successor_s'])>1.e-9:
            raise ValueError('Readout does not end at continuation authority')
    return dict(schedule,complete_generated_prefix=complete,eligible_for_timed_readout=complete,physical_recovery_claim=False)
