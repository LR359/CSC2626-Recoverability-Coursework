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
    checks['ten_other_vehicles_present_every_frame']=len(actor_names)==11 and all(set(r['actors'])==actor_names for r in rows)
    left=[a['role'] for a in spec['actors'] if a['d_m']==-3.5]
    checks['four_initial_left_lane_vehicles']=len(left)==4 and all(abs(rows[0]['actors'][n]['d_m']+3.5)<.25 for n in left)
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
    output=dict(selected_run=tag,passed=all(checks.values()),checks=checks,events=events,ablation=negative,metrics={k:res[k] for k in ['speed_rmse_kmh','min_clearance_m','min_body_road_reserve_m','final_ego_d_m']},visibility_scope='Horizontal silhouette overlap from CARLA actor states; rendered footage must also be inspected. AEB starts after AES onset, while the lane change finishes, as in the requested two-stage event.')
    write(BASE/'V2_VALIDATION.json',output)
    print(json.dumps(output,indent=2))
    assert output['passed'], 'Failed checks: '+str([k for k,v in checks.items() if not v])
    return output
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--ablation');a=p.parse_args();audit(a.tag,a.ablation)
