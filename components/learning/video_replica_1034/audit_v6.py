"""Verify the requested causal sequence from executed state/control evidence."""
import json, gzip, math, hashlib
from pathlib import Path
from .runtime import BASE, ROOT, write

def read_run(tag):
    p=BASE/'runs'/tag
    return (json.loads((p/'request.json').read_text()),
            json.loads((p/'result.json').read_text()),
            [json.loads(x) for x in gzip.open(str(p/'trace.jsonl.gz'),'rt')],
            json.loads((p/'events.json').read_text()))

def audit(tag, ablation=None):
    req,res,rows,events=read_run(tag)
    checks={}
    spec=req['spec'];actor_names=set(rows[0]['actors'])
    checks['eleven_other_vehicles_present_every_frame']=len(actor_names)==12 and all(set(r['actors'])==actor_names for r in rows)
    left=[a['role'] for a in spec['actors'] if a['d_m']==-3.5]
    checks['five_initial_left_lane_vehicles']=len(left)==5 and all(abs(rows[0]['actors'][n]['d_m']+3.5)<.25 for n in left)
    checks['slow_sedan_exists_before_reveal']=all('revealed_slow_sedan' in r['actors'] for r in rows)
    checks['slow_sedan_initially_occluded_by_lead']=max(r['decision']['slow_visible_fraction'] for r in rows if r['time_s']<1.)<.1
    checks['slow_sedan_revealed_after_cutout']=any(r['time_s']<2.5 and r['decision']['slow_visible_fraction']>.95 for r in rows)
    lead=[r['actors']['cutout_lead'] for r in rows]
    checks['lead_moves_from_center_to_left']=abs(lead[0]['d_m'])<.1 and min(x['d_m'] for x in lead)<-3.3
    hard=[r for r in rows if .8<r['time_s']<2.5 and r['control']['cutout_lead']['brake']>.25]
    checks['lead_brakes_hard_during_cutout']=bool(hard) and max(r['actors']['cutout_lead']['speed_mps'] for r in rows[:60])-min(r['actors']['cutout_lead']['speed_mps'] for r in rows[:130])>9.
    aes=next((x for x in events if x['event']=='AES_trigger'),None)
    aeb=next((x for x in events if x['event']=='secondary_AEB_trigger'),None)
    checks['AES_trigger_after_reveal']=aes is not None and aes['visible_fraction']>=spec['recovery']['reveal_fraction']
    checks['distinct_secondary_AEB_after_AES']=aes is not None and aeb is not None and aeb['time_s']-aes['time_s']>.5 and aeb['ego_d_m']>2.2
    if aeb:
        r=min(rows,key=lambda x:abs(x['time_s']-aeb['time_s']));e=r['actors']['ego'];a=r['actors']['right_lead_suv']
        h=a['yaw_rad'];acc=a['acceleration'][0]*math.cos(h)+a['acceleration'][1]*math.sin(h)
        checks['right_SUV_is_slower_and_braking_at_AEB']=a['speed_mps']<e['speed_mps'] and acc<-1. and r['control']['right_lead_suv']['brake']>.04
        checks['ego_actually_brakes_after_AEB']=max(x['control']['ego']['brake'] for x in rows if aeb['time_s']<=x['time_s']<=aeb['time_s']+.5)>.5
    checks['no_participant_contact']=not res['all_contacts']
    checks['ego_body_stays_on_three_lane_road']=res['min_body_road_reserve_m']>0
    checks['ego_settles_in_right_lane']=abs(res['final_ego_d_m']-3.5)<.1
    checks['world_cleaned']=not json.loads((BASE/'runs'/tag/'cleanup.json').read_text())['remaining_actor_ids']
    checks['501_consecutive_physics_frames']=len(rows)==501 and all(b['frame']==a['frame']+1 for a,b in zip(rows,rows[1:]))
    cameras=json.loads((BASE/'runs'/tag/'camera_frames.json').read_text())
    checks['two_cameras_same_251_scheduled_frames']=len(cameras)==2 and cameras['dashcam']==cameras['overhead'] and cameras['dashcam']==[dict(time_s=r['time_s'],frame=r['frame']) for r in rows[::2]]
    for name in ['run.py','recovery.py','runtime.py']:
        rel='video_replica_1034/'+name
        checks['executed_'+name+'_unchanged']=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==req['code_sha256'][rel]
    negative=None
    if ablation:
        ar,az,at,ae=read_run(ablation)
        ids=at[0]['actors']['right_lead_suv']['id']
        collisions=[c for c in az['ego_contacts'] if c['other_id']==ids]
        checks['ablation_same_traffic_config']=ar['spec']==spec
        checks['ablation_no_secondary_AEB']=not any(e['event']=='secondary_AEB_trigger' for e in ae)
        checks['ablation_hits_right_SUV']=bool(collisions)
        checks['ablation_same_primary_AES_time']=next(e['time_s'] for e in ae if e['event']=='AES_trigger')==aes['time_s']
        negative=dict(tag=ablation,ego_contact_notifications=len(az['ego_contacts']),right_SUV_contact_notifications=len(collisions),first_right_SUV_contact_s=(min(c['frame'] for c in collisions)-at[0]['frame'])*spec['dt_s'] if collisions else None)
    # Stronger evidence required after the user's visual-fidelity corrections.
    def max_decel(series):
        return max((series[i]['speed_mps']-series[i+20]['speed_mps'])/.4 for i in range(len(series)-20))
    right_decel=max_decel([r['actors']['right_lead_suv'] for r in rows])
    old_rows=read_run('v2_visual01')[2]
    old_decel=max_decel([r['actors']['right_lead_suv'] for r in old_rows])
    slowing={n:dict(speed_drop_kmh=(rows[0]['actors'][n]['speed_mps']-min(r['actors'][n]['speed_mps'] for r in rows if r['time_s']<5.5))*3.6,max_brake=max(r['control'][n]['brake'] for r in rows if 0.5<r['time_s']<5)) for n in left}
    checks['all_five_left_vehicles_slow_and_brake']=all(x['speed_drop_kmh']>20 and x['max_brake']>.08 for x in slowing.values())
    checks['distinct_MPV_and_nearby_white_SUV']=next(a['blueprint'] for a in spec['actors'] if a['role']=='cutout_lead')=='vehicle.bmw.grandtourer' and next(a['blueprint'] for a in spec['actors'] if a['role']=='left_mid_suv')=='vehicle.nissan.patrol_2021'
    checks['right_SUV_brakes_harder_than_v2']=right_decel>6 and right_decel>1.3*old_decel
    checks['right_SUV_gap_substantially_closer_than_v2']=2<res['min_clearance_m']['right_lead_suv']<6
    vm=json.loads((BASE/'runs'/tag/'visual_metrics.json').read_text())
    critical=[x for x in vm['samples'] if 4<=x['source_time_s']<=6]
    checks['post_AES_right_SUV_width_matches_25_percent_plus_4px_annotation_uncertainty']=all(.75*x['source_width_px']-4<x['carla_width_px']<1.25*x['source_width_px']+4 for x in critical)
    from .visual_metrics import project
    cams=json.loads((BASE/'runs'/tag/'camera_geometry.json').read_text())['dashcam'];c=min(cams,key=lambda x:abs(x['time_s']-4.5));frame=next(r for r in rows if r['frame']==c['frame'])
    boxes={n:[v*(1280/c['width'] if i%2==0 else 720/c['height']) for i,v in enumerate(project(frame['actors'][n],c))] for n in ['left_mid_suv','cutout_lead']}
    checks['both_near_left_SUV_and_cutout_MPV_visible_after_AES']=all(b and b[2]>0 and b[0]<1280 and b[3]>0 and b[1]<720 and b[2]-b[0]>35 for b in boxes.values()) and boxes['left_mid_suv'][2]<boxes['cutout_lead'][0]
    def sustained_onset(rs):
        return next(rs[i]['time_s'] for i in range(len(rs)-10) if rs[i]['time_s']>.3 and all(x['control']['right_lead_suv']['brake']>.04 for x in rs[i:i+10]))
    onset=sustained_onset(rows);prior_onset=sustained_onset(read_run('v3_final')[2])
    checks['right_SUV_sustained_brake_earlier_than_v3']=onset<=prior_onset-.18
    checks['braking_begins_by_0_8_seconds']=onset<=.8
    v4rows=read_run('v4_sustained_4k')[2]
    v4decel=max_decel([r['actors']['right_lead_suv'] for r in v4rows])
    checks['SUV_deceleration_sharper_than_v4']=right_decel>=1.1*v4decel
    at=lambda ts,t:min(ts,key=lambda r:abs(r['time_s']-t))
    separation=lambda r:r['actors']['right_lead_suv']['s_m']-r['actors']['revealed_slow_sedan']['s_m']
    level=separation(at(rows,3.5));oldlevel=separation(at(v4rows,3.5))
    # The corrected sharper manoeuvre completes earlier. Compare relative staging
    # at the same lane-transfer phase, while retaining fixed-time numbers below.
    transfer75=next(r for r in rows if r['actors']['ego']['d_m']>=.75*3.5)
    transfer50=next(r for r in rows if r['actors']['ego']['d_m']>=.5*3.5)
    checks['hazards_abreast_at_75_percent_lane_transfer']=abs(separation(transfer75))<=2.
    checks['SUV_behind_slow_sedan_at_mid_transfer']=-10<separation(transfer50)<0
    movement=next(r['time_s'] for r in rows if r['actors']['ego']['d_m']>.1)
    checks['SUV_braking_precedes_lane_movement_by_at_least_one_second']=movement-onset>=1.
    hard=next(r['time_s'] for r in rows if r['time_s']>.3 and r['control']['right_lead_suv']['brake']>.7)
    checks['hard_braking_begins_by_1_2_seconds']=hard<=1.2
    oldleft=v4rows[0]['actors']['left_mid_suv']['s_m']-v4rows[0]['actors']['ego']['s_m']
    newleft=rows[0]['actors']['left_mid_suv']['s_m']-rows[0]['actors']['ego']['s_m']
    checks['white_left_SUV_nine_metres_closer']=8.8<oldleft-newleft<9.2
    er=at(rows,aes['time_s']);left_near=er['actors']['left_blocking_suv']['s_m']-er['actors']['ego']['s_m']
    checks['separate_near_left_SUV_is_alongside_at_AES']=abs(left_near)<3.
    checks['ego_speed_RMSE_under_6_kmh']=res['speed_rmse_kmh']<6.
    release=next(r['time_s'] for r in rows if r['time_s']>onset+.2 and r['control']['right_lead_suv']['brake']<=.04)
    checks['right_SUV_sustains_braking_through_source_critical_interval']=all(r['control']['right_lead_suv']['brake']>.04 for r in rows if onset<=r['time_s']<=4.6)
    state_at=lambda t:min(rows,key=lambda r:abs(r['time_s']-t))['actors']['right_lead_suv']['speed_mps']
    checks['sustained_braking_has_real_speed_loss']=state_at(3.4)-state_at(4.6)>3.
    checks['right_SUV_release_near_source_observed_interval']=4.6<=release<=4.9
    checks['native_4K_dashcam']=all(x['width']==3840 and x['height']==2160 for x in cams)
    oc=json.loads((BASE/'runs'/tag/'camera_geometry.json').read_text())['overhead']
    checks['native_1440p_overhead']=all(x['width']==2560 and x['height']==1440 for x in oc)
    extra=dict(hard_brake_start_s=hard,left_white_SUV_initial_center_offset_m=newleft,v4_left_white_SUV_initial_center_offset_m=oldleft,near_left_SUV_offset_at_AES_m=left_near,SUV_minus_sedan_s_at_3_5_m=level,v4_SUV_minus_sedan_s_at_3_5_m=oldlevel,ego_lane_movement_s=movement,v4_right_SUV_peak_0_4s_deceleration_mps2=v4decel,brake_release_s=release,brake_onset_s=onset,v3_brake_onset_s=prior_onset,source_lamp_transition_interval_s=[53/30,54/30],left_traffic_slowing=slowing,right_SUV_peak_0_4s_deceleration_mps2=right_decel,v2_right_SUV_peak_0_4s_deceleration_mps2=old_decel,visual_width_samples=vm['samples'],key_actor_boxes_at_4_5s=boxes)
    v5req,v5res,v5rows,v5events=read_run('v5_corrected_4k')
    def motion(rs,ev):
        cross=lambda d:next(r['time_s'] for r in rs if r['actors']['ego']['d_m']>=d)
        def lateral_accel(r):
            e=r['actors']['ego'];h=e['road_heading_rad']
            return abs(-e['acceleration'][0]*math.sin(h)+e['acceleration'][1]*math.cos(h))
        ae=next(e for e in ev if e['event']=='AES_trigger')
        return dict(slow_speed_at_3_5_kmh=at(rs,3.5)['actors']['revealed_slow_sedan']['speed_mps']*3.6,
                    slow_ttc_at_AES_s=ae['slow_ttc_s'],slow_ttc_at_2_5_s=at(rs,2.5)['decision']['slow_ttc_s'],
                    transfer_10_90_s=cross(3.15)-cross(.35),peak_lateral_accel_mps2=max(lateral_accel(r) for r in rs if r['time_s']<4.),
                    peak_abs_steer=max(abs(r['control']['ego']['steer']) for r in rs),
                    ego_passes_middle_center_s=next(r['time_s'] for r in rs if r['actors']['ego']['s_m']>=r['actors']['revealed_slow_sedan']['s_m']))
    newmotion=motion(rows,events);oldmotion=motion(v5rows,v5events)
    checks['middle_car_actually_25_kmh_through_critical_pass']=all(24<r['actors']['revealed_slow_sedan']['speed_mps']*3.6<27 for r in rows if 3<=r['time_s']<=4.5)
    checks['middle_car_not_moved_farther_away']=next(a for a in spec['actors'] if a['role']=='revealed_slow_sedan')['s_offset_m']==next(a for a in v5req['spec']['actors'] if a['role']=='revealed_slow_sedan')['s_offset_m']
    checks['available_TTC_at_reveal_shorter_than_v5']=newmotion['slow_ttc_at_AES_s']<.95*oldmotion['slow_ttc_at_AES_s']
    checks['closing_TTC_at_2_5_shorter_than_v5']=newmotion['slow_ttc_at_2_5_s']<.85*oldmotion['slow_ttc_at_2_5_s']
    checks['ego_passes_middle_by_4_5_seconds']=3.8<newmotion['ego_passes_middle_center_s']<=4.5
    checks['physical_lane_transfer_at_least_15_percent_faster']=newmotion['transfer_10_90_s']<.85*oldmotion['transfer_10_90_s']
    checks['physical_lateral_acceleration_at_least_25_percent_sharper']=newmotion['peak_lateral_accel_mps2']>1.25*oldmotion['peak_lateral_accel_mps2']
    checks['road_edge_body_reserve_above_0_3m']=res['min_body_road_reserve_m']>.3
    # Preserve all non-middle actor definitions, including early right-SUV braking
    # and the confirmed closer left-lane white SUV.
    checks['other_traffic_config_preserved']=all(a==next(b for b in v5req['spec']['actors'] if b['role']==a['role']) for a in spec['actors'] if a['role']!='revealed_slow_sedan')
    extra.update(v6_motion=newmotion,v5_motion=oldmotion,transfer75_time_s=transfer75['time_s'],SUV_minus_sedan_at_transfer75_m=separation(transfer75),
                 criterion_revision='Fixed 3.0/3.5-second abreast gates replaced with 50%/75% lane-transfer phase gates because sharper AES completes earlier. Fixed-time 3.5-second separation still reported; do not claim frame-perfect matching.')
    output=dict(selected_run=tag,passed=all(checks.values()),checks=checks,events=events,fidelity=extra,ablation=negative,metrics={k:res[k] for k in ['speed_rmse_kmh','min_clearance_m','min_body_road_reserve_m','final_ego_d_m']},visibility_scope='Horizontal silhouette overlap from CARLA actor states; rendered footage must also be inspected. AEB starts after AES onset, while the lane change finishes, as in the requested two-stage event.')
    write(BASE/'V6_VALIDATION.json',output)
    print(json.dumps(output,indent=2))
    assert output['passed'], 'Failed checks: '+str([k for k,v in checks.items() if not v])
    return output
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--ablation');a=p.parse_args();audit(a.tag,a.ablation)
