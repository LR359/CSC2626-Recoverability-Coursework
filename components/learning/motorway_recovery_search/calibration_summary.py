import json,gzip,sys,math
from pathlib import Path
import numpy as np
from .common import open_trace,BASE,write

def summarize(tag):
 p=BASE/'runs'/tag;r=[json.loads(x) for x in open_trace(str(p/'trace.jsonl.gz'),'rt')];v=np.array([x['actors']['ego']['road_acceleration'][:2] for x in r]);fd=np.array([x['actors']['ego']['fd_road_acceleration'][:2] for x in r]);ss=[x for x in r if x['post_time_s']>2.]
 out=dict(tag=tag,ax_min=v[:,0].min().item(),ax_max=v[:,0].max().item(),ay_abs_max=np.abs(v[:,1]).max().item(),combined_max=np.linalg.norm(v,axis=1).max().item(),fd_max=np.linalg.norm(fd,axis=1).max().item(),fd_discrepancy_max=np.abs(fd-v).max().item(),steady_ax_mean=float(np.mean([x['actors']['ego']['road_acceleration'][0] for x in ss])),steady_ay_mean=float(np.mean([x['actors']['ego']['road_acceleration'][1] for x in ss])),pedals=[dict(t=x['post_time_s'],cmd=x['applied']['ego'],a=x['actors']['ego']['road_acceleration'][:2],speed=x['actors']['ego']['speed_mps']) for x in r[::25]],contacts=json.loads((p/'contacts.json').read_text()))
 write(p/'calibration_summary.json',out);print(json.dumps(out,indent=2));return out
if __name__=='__main__':
 for tag in sys.argv[1:]:summarize(tag)
