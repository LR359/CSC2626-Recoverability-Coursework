"""Transparent state-based reconstruction controller, not production AES/AEB.

Visibility is horizontal angular coverage by the cut-out vehicle. It is an
auditable occlusion proxy, not a substitute for image perception.
"""
import math
from .run import clip, lateral

def gap(ego, other):
    return other['s_m'] - ego['s_m'] - 4.8

def visible_fraction(ego, lead, slow):
    origin = (ego['position'][0] + 1.35*math.cos(ego['yaw_rad']),
              ego['position'][1] + 1.35*math.sin(ego['yaw_rad']))
    def interval(a):
        angles = [math.atan2(y-origin[1], x-origin[0])-ego['yaw_rad'] for x,y in a['body']]
        angles = [math.atan2(math.sin(x), math.cos(x)) for x in angles]
        return min(angles), max(angles)
    if not ego['s_m'] < lead['s_m'] < slow['s_m']:
        return 1.
    a,b = interval(slow); c,d = interval(lead)
    return clip(1.-max(0., min(b,d)-max(a,c))/max(1e-6,b-a), 0., 1.)

class Recovery:
    def __init__(self, spec, variant):
        self.cfg=spec['recovery'];self.variant=variant;self.aes=None;self.aeb=None;self.events=[]
    def step(self, t, states):
        e=states['ego'];s=states['revealed_slow_sedan'];r=states['right_lead_suv'];lead=states['cutout_lead']
        vis=visible_fraction(e,lead,s);sg=gap(e,s);rg=gap(e,r)
        sc=e['speed_mps']-s['speed_mps'];rc=e['speed_mps']-r['speed_mps']
        sttc=sg/max(.01,sc);rttc=rg/max(.01,rc)
        if self.aes is None and vis>=self.cfg['reveal_fraction'] and 0<sttc<self.cfg['aes_ttc_s']:
            self.aes=t;self.events.append(dict(event='AES_trigger',time_s=t,slow_gap_m=sg,slow_ttc_s=sttc,visible_fraction=vis))
        target_d=0.;override=None
        if self.aes is not None and self.variant!='brake_only':
            delay=.6 if self.variant=='late_right' else 0.
            target_d=lateral(dict(lane_change=dict(start_s=self.aes+delay,duration_s=self.cfg['aes_duration_s'],offset_m=3.5)),t+.35)
        # Counter-steer as lateral velocity settles, avoiding right-edge overshoot.
        if target_d>3.4 and e['d_m']>self.cfg.get('countersteer_start_d_m',0.):
            h=e['road_heading_rad']
            lateral_v=-e['velocity'][0]*math.sin(h)+e['velocity'][1]*math.cos(h)
            target_d-=clip(self.cfg.get('countersteer_gain_s',.18)*lateral_v,0.,self.cfg.get('countersteer_max_m',.35))
        if (self.aes is not None and self.aeb is None and e['d_m']>=self.cfg['aeb_min_d_m']
                and rc>0 and 0<rttc<self.cfg['aeb_ttc_s'] and self.variant!='no_secondary_aeb'):
            self.aeb=t;self.events.append(dict(event='secondary_AEB_trigger',time_s=t,right_gap_m=rg,right_ttc_s=rttc,right_speed_kmh=r['speed_mps']*3.6,ego_d_m=e['d_m']))
        # Mild first-stage slowing, then the right-vehicle state determines braking.
        vref=max(99.,112.-max(0.,t-1.3)*7.)/3.6;aref=-7./3.6 if 1.3<t<3.16 else 0.
        phase='Approach / lead occludes slow sedan'
        if self.aes is not None:phase='AES right / revealed slow sedan'
        if self.aeb is not None:
            phase='Secondary AEB / braking right SUV'
            desired_gap=self.cfg.get('follow_standstill_gap_m',5.)+self.cfg.get('follow_headway_s',.25)*e['speed_mps']
            vref=max(0.,r['speed_mps']+clip(.7*(rg-desired_gap),-8.,8.));aref=0.
            if rc>.5:
                decel=max(0.,(e['speed_mps']**2-r['speed_mps']**2)/(2*max(1.,rg-self.cfg['aeb_gap_buffer_m'])))
                override=clip(decel/11.,.25,1.)
            elif t>self.aeb+.6:phase='Follow right SUV after AEB'
        if self.variant=='brake_only' and self.aes is not None:override=1.
        return target_d,vref,aref,override,dict(phase=phase,slow_visible_fraction=vis,slow_gap_m=sg,slow_ttc_s=sttc,right_gap_m=rg,right_ttc_s=rttc,aes_time_s=self.aes,aeb_time_s=self.aeb)
