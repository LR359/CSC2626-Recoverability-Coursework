"""Revision 5: relative staging, early braking and left escape-lane occupancy."""
import json,gzip,subprocess,hashlib
from pathlib import Path
from .runtime import BASE,ROOT,write
from .present_v4 import encode,run

def read_run(tag):
 p=BASE/'runs'/tag
 return [json.loads(x) for x in gzip.open(p/'trace.jsonl.gz','rt')]
def frame(src,t,dst):run(['ffmpeg','-v','error','-y','-ss',str(t),'-i',str(src),'-frames:v','1',str(dst)])
def main():
 a=json.loads((BASE/'V5_VALIDATION.json').read_text());assert a['passed'];tag=a['selected_run'];raw=BASE/'runs'/tag;out=BASE/'v5';out.mkdir(exist_ok=True);rows=read_run(tag);old=read_run('v4_sustained_4k');f=a['fidelity'];m=a['metrics'];spec=json.loads((raw/'request.json').read_text())['spec']
 graph="[0:v]fps=25,scale=1280:720,drawbox=x=0:y=0:w=iw:h=48:color=black:t=fill,drawtext=text='ORIGINAL DASHCAM':fontcolor=white:fontsize=30:x=20:y=8[s];[1:v]scale=1280:720,drawbox=x=0:y=0:w=iw:h=48:color=black:t=fill,drawtext=text='CARLA v5 - earlier braking and aligned hazards':fontcolor=white:fontsize=28:x=20:y=8[c];[s][c]hstack[v]"
 encode([spec['source_video'],raw/'dashcam.mp4'],graph,out/'source_vs_carla.mp4',True,['-t','7.5'])
 encode([raw/'dashcam.mp4'],"scale=1920:1080,drawbox=x=0:y=0:w=iw:h=60:color=black:t=fill,drawtext=text='CARLA v5 - 4K master preview':fontcolor=white:fontsize=34:x=20:y=10",out/'preview_1080p.mp4')
 encode([raw/'dashcam.mp4'],"trim=end=6,setpts=2*(PTS-STARTPTS),scale=1920:1080,fps=25,drawtext=text='HALF SPEED':fontcolor=yellow:fontsize=34:x=20:y=20",out/'slow_replay.mp4')
 for t in [.4,1.48,2.48,3.48,4.48]:frame(raw/'dashcam.mp4',t,out/('4k_frame_%.2f.jpg'%t))
 frame(raw/'overhead.mp4',1.68,out/'overhead_at_AES.jpg')
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,axs=plt.subplots(3,1,figsize=(12,11),sharex=True)
 for rs,label,col in [(old,'v4','#959da6'),(rows,'v5','#007f9e')]:
  ts=[r['time_s'] for r in rs]
  axs[0].plot(ts,[r['actors']['right_lead_suv']['speed_mps']*3.6 for r in rs],color=col,label=label+' right SUV')
  axs[1].plot(ts,[r['actors']['right_lead_suv']['s_m']-r['actors']['revealed_slow_sedan']['s_m'] for r in rs],color=col,label=label+' SUV minus slow sedan')
  axs[2].plot(ts,[r['actors']['left_mid_suv']['s_m']-r['actors']['ego']['s_m'] for r in rs],color=col,label=label+' white left SUV ahead of ego')
 axs[1].axhline(0,color='black',ls='--',label='Abreast (fitted qualitative source constraint)');axs[1].plot([3.5],[f['SUV_minus_sedan_s_at_3_5_m']],'o',color='#d15f00')
 for ax,lab in zip(axs,['Actual speed (km/h)','Longitudinal separation (m)','Center separation (m)']):
  ax.set_ylabel(lab);ax.grid(alpha=.2);ax.legend(fontsize=9)
  for e in a['events']:ax.axvline(e['time_s'],color='black',ls=':',alpha=.35)
 axs[-1].set(xlabel='Simulation time (s)',xlim=(0,6));fig.suptitle('Executed motion: earlier SUV braking, abreast hazards, closer left traffic');fig.tight_layout();fig.savefig(out/'relative_staging.png',dpi=150);plt.close(fig)
 # Three actual images at the source's lane-transfer phase, identically scaled.
 from PIL import Image,ImageDraw,ImageFont
 panel=Image.new('RGB',(1280,3*760),'#13232d');draw=ImageDraw.Draw(panel);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',27)
 samples=[(BASE/'reference_v3/source_3.5.png','SOURCE 3.50 s - compare both hazards'),(BASE/'reference_v5/v4_3_48.png','PREVIOUS v4 3.48 s - SUV too far ahead of slow sedan'),(out/'4k_frame_3.48.jpg','REVISED v5 3.48 s - hazards roughly abreast')]
 for i,(p,label) in enumerate(samples):
  panel.paste(Image.open(p).convert('RGB').resize((1280,720)),(0,i*760+40));draw.text((15,i*760+7),label,font=font,fill='white')
 from .visual_metrics import project
 small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19)
 for i,tid in enumerate([None,'v4_sustained_4k',tag]):
  if tid is None:boxes={'slow':[430,495,534,583],'SUV':[602,480,724,604]}
  else:
   cam=min(json.loads((BASE/'runs'/tid/'camera_geometry.json').read_text())['dashcam'],key=lambda x:abs(x['time_s']-3.5));rr=min(read_run(tid),key=lambda r:abs(r['time_s']-cam['time_s']));boxes={label:[v*(1280/cam['width'] if j%2==0 else 720/cam['height']) for j,v in enumerate(project(rr['actors'][role],cam))] for label,role in [('slow','revealed_slow_sedan'),('SUV','right_lead_suv')]}
  for label,box in boxes.items():
   x,y,x2,y2=box;yy=i*760+40;color='#ffcf66' if label=='SUV' else '#60f5d0';draw.rectangle((x,y+yy,x2,y2+yy),outline=color,width=3);draw.text((x,y+yy-25),label,font=small,fill=color,stroke_width=2,stroke_fill='#13232d')
 panel.save(out/'source_v4_v5_transfer.jpg',quality=94)
 # Initial left-lane placement is shown at identical time, before the cut-out.
 frame(BASE/'runs/v4_sustained_4k/dashcam.mp4',.4,out/'v4_before_cutout.jpg')
 before=Image.new('RGB',(2560,760),'#13232d');draw=ImageDraw.Draw(before)
 for i,(p,label) in enumerate([(out/'v4_before_cutout.jpg','v4 - white left SUV starts 44 m ahead'),(out/'4k_frame_0.40.jpg','v5 - white left SUV starts 35 m ahead')]):
  before.paste(Image.open(p).convert('RGB').resize((1280,720)),(1280*i,40));draw.text((1280*i+15,7),label,font=font,fill='white')
 for i,tid in enumerate(['v4_sustained_4k',tag]):
  cam=min(json.loads((BASE/'runs'/tid/'camera_geometry.json').read_text())['dashcam'],key=lambda x:abs(x['time_s']-.4));rr=min(read_run(tid),key=lambda r:abs(r['time_s']-cam['time_s']));box=[v*(1280/cam['width'] if j%2==0 else 720/cam['height']) for j,v in enumerate(project(rr['actors']['left_mid_suv'],cam))];x,y,x2,y2=box;draw.rectangle((x+i*1280,y+40,x2+i*1280,y2+40),outline='#60f5d0',width=4);draw.text((x+i*1280-80,y+10),'White left SUV',font=small,fill='#60f5d0',stroke_width=2,stroke_fill='#13232d')
 before.save(out/'closer_left_SUV.jpg',quality=94)
 report=f'''# CARLA reconstruction — revision 5

This revision addresses the relative vehicle staging that the previous brake-lamp timing checks missed. The user also confirmed that the white SUV to bring closer is the one already in the left lane behind the cut-out lead.

## Requested corrections and actual measurements

| Quantity | Revision 4 | Revision 5 |
|---|---:|---:|
| Sustained right-SUV braking begins | 1.52 s | {f['brake_onset_s']:.2f} s |
| Strong brake command (>0.7) begins | 1.52 s | {f['hard_brake_start_s']:.2f} s |
| Peak right-SUV deceleration, 0.4 s average | {f['v4_right_SUV_peak_0_4s_deceleration_mps2']:.2f} m/s² | {f['right_SUV_peak_0_4s_deceleration_mps2']:.2f} m/s² |
| SUV minus slow-sedan longitudinal position at 3.5 s | {f['v4_SUV_minus_sedan_s_at_3_5_m']:.2f} m | {f['SUV_minus_sedan_s_at_3_5_m']:.2f} m |
| White left-SUV initial center distance ahead of ego | {f['v4_left_white_SUV_initial_center_offset_m']:.2f} m | {f['left_white_SUV_initial_center_offset_m']:.2f} m |

The right SUV brakes continuously until {f['brake_release_s']:.2f} s. Its first braking precedes visible simulated lane movement (ego lateral offset >0.1 m) by {f['ego_lane_movement_s']-f['brake_onset_s']:.2f} s. At 3.5 s the two hazards are within {abs(f['SUV_minus_sedan_s_at_3_5_m']):.2f} m longitudinally. This is an executed simulator measurement, not a metric range recovered from the source video.

The source at 3.0–3.5 s shows the right SUV and slow sedan roughly abreast as the ego transfers right. Revision 4 instead had the ego passing the slow sedan while the SUV was already about six metres farther ahead. `v5/source_v4_v5_transfer.jpg` puts the original and both rendered versions side by side in time. A single monocular video does not establish exact world distances or deceleration; the earlier, stronger profile is fitted to this relative staging and the user's correction. The previous observation of a visible source brake-lamp transition around 1.8 s is retained in `reference_v4/`; it is not treated as an exact estimate of physical deceleration onset.

## Implementation

- Right-SUV initial offset is {next(x['s_offset_m'] for x in spec['actors'] if x['role']=='right_lead_suv'):.1f} m. Its speed reference begins reducing at 0.70 s and enters its steep reduction at 1.10 s. CARLA's actual controls and dynamics produce the measured values above; no recorded motion uses teleportation and no brake-torque or tyre-grip changes were made.
- The slow sedan remains slow-moving, but its terminal reference changes from 25 to 38.5 km/h. The previous trajectory made the ego pass it too soon. Fitting only the SUV while leaving this error in place did not reproduce the requested relationship.
- The identified white left SUV starts 9 m closer, at 35 rather than 44 m ahead. Its later slowing is recalibrated so this closer start does not make it fall unrealistically behind the cut-out group. It still brakes and slows. A separate near-left SUV remains alongside the ego at AES onset (center offset {f['near_left_SUV_offset_at_AES_m']:.2f} m); all five initial left-lane actors remain present and slow.
- The stronger second hazard required the illustrative AEB lateral gate to move from 2.8 to 2.2 m. AES still begins first, at {a['events'][0]['time_s']:.2f} s; AEB begins at {a['events'][1]['time_s']:.2f} s during the lane transfer. This is a state-based reconstruction controller, not a learned choice between left/right manoeuvres. Left-lane occupancy demonstrates a constrained opening, not proof that every left response would fail.

## Validation and media

All **{len(a['checks'])} checks pass** in `{tag}`. No vehicle contact notifications. Minimum ego/right-SUV clearance {m['min_clearance_m']['right_lead_suv']:.2f} m, slow-sedan clearance {m['min_clearance_m']['revealed_slow_sedan']:.2f} m, and road-edge body reserve {m['min_body_road_reserve_m']:.2f} m. Ego speed RMSE against source HUD samples is {m['speed_rmse_kmh']:.2f} km/h: the stronger reconstruction requires earlier braking, so the ego speed trace is still approximate.

The matched no-secondary-AEB diagnostic first contacts the SUV at {a['ablation']['first_right_SUV_contact_s']:.2f} s. This only tests the reconstructed scenario. The audit adds explicit relative-position, earlier hard-braking and closer-left-SUV checks; passing the older checks alone was insufficient.

Native **3840×2160 dashcam** and **2560×1440 overhead**, 25 fps, Epic quality, RTX 5090. Each camera contains 251 synchronized frames; 501 physical state/control samples are retained. The full masters are under `runs/{tag}/`. `v5/source_vs_carla.mp4` compares the first 7.5 seconds; `v5/slow_replay.mp4` shows the first 6 seconds at half speed. All delivered videos are fully decoded and hashed in `v5/VIDEO_VALIDATION.json`.

All previous delivered ZIPs and captures remain untouched. Revision 4 code/config/report are snapshotted in `superseded_v4/`. Scenery, vehicle assets and camera calibration remain approximate. This is not a Mission 1–12 benchmark result or a general safety claim.

## Replay

```sh
.venv-m07/bin/python -m video_replica_1034.launch --capture --tag my_v5_replay
.venv-m07/bin/python -m video_replica_1034.visual_metrics my_v5_replay
.venv-m07/bin/python -m video_replica_1034.audit_v5 my_v5_replay --ablation my_v5_no_aeb
```

Use unique tags. Create the matched diagnostic with the same configuration and `--variant no_secondary_aeb`. The launcher manages only the dedicated port-28100 CARLA instance and the installed Python 3.7 simulator runtime.
'''
 (BASE/'RECONSTRUCTION_REPORT.md').write_text(report)
 html='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CARLA v5 — aligned hazards and closer left SUV</title><style>body{max-width:1400px;margin:auto;padding:28px;background:#12212b;color:#edf3f7;font:18px system-ui}video,img{width:100%}section{margin:32px 0}a{color:#80d4ff}p{line-height:1.6}</style><h1>Earlier braking. Abreast hazards. Closer left-lane SUV.</h1>'''
 html+=f'<p>Right-SUV braking {f["brake_onset_s"]:.2f}–{f["brake_release_s"]:.2f} s; hard braking from {f["hard_brake_start_s"]:.2f} s. Hazards within {abs(f["SUV_minus_sedan_s_at_3_5_m"]):.2f} m longitudinally at 3.5 s. The white left SUV starts 9 m closer.</p>'
 for src,title in [('v5/source_vs_carla.mp4','Original versus revision 5'),(f'runs/{tag}/dashcam.mp4','Native 4K dashcam'),(f'runs/{tag}/overhead.mp4','Native 1440p overhead'),('v5/slow_replay.mp4','Half-speed replay')]:html+=f'<section><h2>{title}</h2><video controls preload="metadata" src="{src}"></video><a href="{src}">Download</a></section>'
 for src,title in [('source_v4_v5_transfer.jpg','Compare the two hazards at lane transfer'),('closer_left_SUV.jpg','White left SUV before cut-out'),('relative_staging.png','Executed relative motion')]:html+=f'<section><h2>{title}</h2><img src="v5/{src}"></section>'
 html+='<p><a href="RECONSTRUCTION_REPORT.md">Measurements and remaining differences</a> · <a href="V5_VALIDATION.json">Validation</a></p>';(BASE/'index.html').write_text(html)
 checks={}
 for p in list(out.glob('*.mp4'))+[raw/'dashcam.mp4',raw/'overhead.mp4']:
  meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,width,height,nb_frames,duration,r_frame_rate','-of','json',str(p)]))['streams'][0];run(['ffmpeg','-v','error','-xerror','-i',str(p),'-f','null','-']);checks[str(p.relative_to(BASE))]=dict(meta,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),full_decode_passed=True)
 for view,w,h in [('dashcam',3840,2160),('overhead',2560,1440)]:
  c=checks[f'runs/{tag}/{view}.mp4'];assert (c['width'],c['height'],int(c['nb_frames']))==(w,h,251)
 write(out/'VIDEO_VALIDATION.json',checks);print('V5_PRESENTATION_READY',flush=True)
if __name__=='__main__':main()
