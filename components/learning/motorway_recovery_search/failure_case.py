"""Small, trace-derived case record; impact acceleration is not pre-impact motion."""
import json,math
from .common import BASE,open_trace,write

def run():
    records=[]
    for tag in ['m13_test_031_w1_live_P_seed2_h1','media_learned_left_failure']:
        path=BASE/'runs'/tag;outcome=json.loads((path/'outcome.json').read_text())
        contact=min(outcome['ego_contacts'],key=lambda c:c['frame'])
        previous=None;impact=None
        for line in open_trace(path/'trace.jsonl.gz'):
            row=json.loads(line)
            if row['post_frame']>=contact['frame']:impact=row;break
            previous=row
        assert previous and impact
        other=(contact['role'] if contact['role']!='ego' else next(role for role,state in previous['actors'].items() if state['id']==contact['other_id']))
        fields=['position','velocity','acceleration','road_acceleration','speed_mps','sideslip_rad']
        states={role:{k:previous['actors'][role][k] for k in fields} for role in ['ego',other]}
        relative=[states['ego']['velocity'][i]-states[other]['velocity'][i] for i in range(3)]
        records.append(dict(run=tag,status=outcome['status'],failures=outcome['failures'],first_contact_time_s=impact['post_time_s'],previous_sample_time_s=previous['post_time_s'],other_role=other,first_contact=contact,preimpact_states=states,relative_velocity_world_mps=relative,relative_speed_mps=math.sqrt(sum(v*v for v in relative)),margins=outcome['margins'],scope='Original fresh-live execution' if tag.startswith('m13_') else 'Independent camera replay of the recorded controller; not a recording of the original live execution'))
    write(BASE/'learned_failure_case.json',dict(records=records,interpretation='Observed left-SUV collision. Raw impact acceleration contributes to the failed envelope; no injury risk or optimized mitigation claim.'))
    print('FAILURE_CASE',[(r['run'],r['first_contact_time_s'],r['relative_speed_mps']) for r in records],flush=True)

if __name__=='__main__':run()
