"""Post-freeze provenance audit: retain overlap rather than replace a test group."""
from .common import *

def onset(path):
 initial=read(path/'initial.json');job=read(path/'job.json')['job'];phase=job['traffic_parameters']['right_brake_phase_s'];slow=next(a['s_offset_m'] for a in job['spec']['actors'] if a['role']=='revealed_slow_sedan');threshold=initial['actors']['ego']['s_m']+slow+120+phase*100/3.6
 rows=trace(path);t=next(r['post_time_s'] for r in rows if r['actors']['revealed_slow_sedan']['s_m']>=threshold)
 return dict(tag=path.name,speed_kmh=job['ego_speed_kmh'],nominal_phase_s=phase,effective_onset_s=t,trace_sha256=sha(path/'trace.jsonl.gz'))

def main():
 comparisons=[]
 for corridor in ['occupied','intermediate','open']:
  old=onset(ROOT/('reports/course_selector/runs/s00_'+corridor+'_library_B'));new=onset(BASE/('runs/tf00_'+corridor+'_cue_B'))
  comparisons.append(dict(old=old,new=new,same_speed_and_onset=old['speed_kmh']==new['speed_kmh'] and old['effective_onset_s']==new['effective_onset_s']))
 write(BASE/'HISTORICAL_OVERLAP.json',dict(comparisons=comparisons,scope='tf00 is nominally a new parameter pair but its .005s phase difference can quantize to the historical selector s00 onset. It is held out from the frozen world-model training, but not a wholly new effective scene. No assigned outcome replaced. Primary four-group analysis retained, with explicitly post-freeze three-group sensitivity excluding tf00. The other three speeds are absent from the original model and selector group grids.'))
 print('Overlap audit complete')
if __name__=='__main__':main()
