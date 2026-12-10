"""Scene-mechanism checks, independent of ego maneuver success."""
LEFT=['left_blocking_suv','left_mid_suv','left_queue_sedan','left_far_hatchback','left_distant_van']
def checks(rows,initial,query=None,delay=.2):
 names=set(initial['actors']);expected=set(LEFT+['ego','cutout_lead','revealed_slow_sedan','right_lead_suv','right_rear_sedan','center_distant_sedan','right_distant_sedan'])
 if names!=expected:return dict(all_actors=False)
 def near(t):return min(rows,key=lambda r:abs(r['post_time_s']-t))['actors']
 early=near(.5);late=near(5.);leadleft=min(r['actors']['cutout_lead']['d_m'] for r in rows if r['post_time_s']<3.)
 result=dict(all_actors=True,slow_sedan_present_from_origin='revealed_slow_sedan' in initial['actors'],lead_intrudes_left=leadleft< -2.2,
  right_suv_brakes=early['right_lead_suv']['speed_mps']-late['right_lead_suv']['speed_mps']>3.,
  left_stream_slows=all(early[n]['speed_mps']-late[n]['speed_mps']>2. for n in LEFT),
  initial_near_right_retained=abs(initial['actors']['right_rear_sedan']['d_m']-3.5)<.25,
  all_actors_persist=all(set(r['actors'])==expected for r in rows),clock_aligned=all(r['post_frame']==r['pre_frame']+1 and abs(r['actual_timestamp_s']-r['origin_timestamp_s']-r['post_time_s'])<1e-5 for r in rows))
 if query is not None:
  held=[r for r in rows if query-1e-8<=r['pre_time_s']<query+delay-1e-8]
  cmds=[r['applied']['ego'] for r in held];result['held_actual_query_command']=all(c==cmds[0] for c in cmds) if cmds else True
 return result
