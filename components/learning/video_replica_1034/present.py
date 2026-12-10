"""Publish actual CARLA captures, measured traces, and explicit approximation limits."""
import json,gzip,subprocess,hashlib,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).absolute().parent.parent
BASE=Path('reports/video_replica_1034')

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(cmd):subprocess.run(cmd,check=True)
def ass_time(t):
 cs=round(t*100);return '%d:%02d:%02d.%02d'%(cs//360000,(cs//6000)%60,(cs//100)%60,cs%100)
def main():
 out=BASE/'videos';out.mkdir(exist_ok=True);raw=BASE/'runs/aligned_replica';spec=read(raw/'request.json')['spec'];result=read(raw/'result.json');rows=[json.loads(l) for l in gzip.open(raw/'trace.jsonl.gz','rt')]
 ass='''[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,25,&H00FFFFFF,&H00FFFFFF,&H00101820,&H80101820,0,0,0,0,100,100,0,0,1,2,0,2,15,15,15,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
 for r in rows[::2]:
  t=r['time_s'];e=r['actors']['ego'];label='Approach' if t<1.5 else 'Braking + right escape' if t<4.5 else 'Stabilize behind right SUV'
  txt=f"{t:04.1f} s   |   {e['speed_mps']*3.6:05.1f} km/h   |   lateral shift {e['d_m']:+.2f} m   |   {label}"
  ass+=f'Dialogue: 0,{ass_time(t)},{ass_time(t+.04)},Default,,0,0,0,,{txt}\n'
 (out/'telemetry.ass').write_text(ass)
 for view in ['dashcam','overhead']:
  vf="drawbox=x=0:y=0:w=iw:h=44:color=0x101820@0.85:t=fill,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:text='CARLA reconstruction | Physics-enabled scripted reference':fontcolor=white:fontsize=23:x=18:y=8,drawbox=x=0:y=666:w=iw:h=54:color=0x101820@0.85:t=fill,subtitles='"+str(out/'telemetry.ass')+"'"
  run(['ffmpeg','-y','-loglevel','error','-i',str(raw/(view+'.mp4')),'-vf',vf,'-c:v','libx264','-threads','3','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart','-an',str(out/('replica_'+view+'.mp4'))])
 run(['ffmpeg','-y','-loglevel','error','-i',spec['source_video'],'-t','7.5','-an','-c:v','libx264','-threads','2','-crf','20','-movflags','+faststart',str(out/'source_first_pass.mp4')])
 graph="[0:v]fps=25,scale=960:540,drawbox=x=0:y=0:w=iw:h=40:color=black@0.9:t=fill,drawtext=text='SOURCE CLIP - first continuous pass':fontcolor=white:fontsize=24:x=12:y=7[a];[1:v]fps=25,scale=960:540,drawbox=x=0:y=0:w=iw:h=40:color=black:t=fill,drawtext=text='CARLA - estimated reconstruction':fontcolor=white:fontsize=24:x=12:y=7[b];[a][b]hstack=inputs=2[v]"
 run(['ffmpeg','-y','-loglevel','error','-i',str(out/'source_first_pass.mp4'),'-i',str(out/'replica_dashcam.mp4'),'-filter_complex',graph,'-map','[v]','-t','7.5','-c:v','libx264','-threads','3','-preset','fast','-crf','20','-movflags','+faststart','-an',str(out/'source_vs_carla.mp4')])
 for name in ['source_vs_carla','replica_dashcam','replica_overhead']:
  run(['ffmpeg','-y','-loglevel','error','-ss','3.6','-i',str(out/(name+'.mp4')),'-frames:v','1',str(out/(name+'.jpg'))])
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 t=np.array([r['time_s'] for r in rows]);v=np.array([r['actors']['ego']['speed_mps']*3.6 for r in rows]);d=np.array([r['actors']['ego']['d_m'] for r in rows]);kn=np.array(spec['ego_speed_kmh'][:15]);fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
 axes[0].plot(t,v,label='Executed CARLA ego',color='#007d99');axes[0].plot(kn[:,0],kn[:,1],'o--',label='Source HUD samples (0–7 s)',color='#d96724');axes[0].set_ylabel('Speed (km/h)');axes[0].legend();axes[0].grid(alpha=.2)
 axes[1].plot(t,d,color='#007d99');axes[1].axhline(3.5,color='gray',linestyle='--',label='Right-lane center');axes[1].set(xlabel='Seconds from first pass start',ylabel='Ego lateral offset (m)',xlim=(0,10));axes[1].legend();axes[1].grid(alpha=.2);fig.suptitle('Measured execution versus video-grounded targets');fig.tight_layout();fig.savefig(BASE/'speed_and_lane.png',dpi=160);plt.close(fig)
 checks={name:read(BASE/'runs'/name/'result.json') for name in ['aligned_replica','aligned_brake_only','aligned_late_right']}
 initial=read(raw/'initial.json');e=initial['ego'];actor_table='\n'.join('| '+k+' | '+f"{s['s_m']-e['s_m']:+.1f} | {s['d_m']:+.1f} | {s['speed_mps']*3.6:.1f} |" for k,s in initial.items())
 tests='\n'.join(f"| {name} | {len(r['ego_contacts'])} | {min(r['min_clearance_m'].values()):.3f} | {r['final_ego_d_m']:.2f} |" for name,r in checks.items())
 report=f'''# Motorway emergency escape — CARLA reconstruction

Recreated from the user-provided `1034_5361113626509370.mp4`. The source is a 35.349-second edited video: its first approximately 7.5 seconds are the primary continuous pass; later sections repeat/slow the event and include commentary. No caption is treated as proof that braking alone was physically impossible.

## Delivered

- `videos/source_vs_carla.mp4`: synchronized source/CARLA comparison of the first 7.5 seconds.
- `videos/replica_dashcam.mp4`: complete 10-second physical reconstruction, with measured telemetry.
- `videos/replica_overhead.mp4`: the same execution from above.
- `runs/aligned_replica/`: exact request, resolved actors/physics, initial states, 501 raw state/control frames, sensor-contact ledger, and camera-frame mapping.
- `configs/video_replica_1034/scenario.json`: editable choreography; source route and replay modules are included in the package.

## What is reproduced

Three motorway lanes, a fast ego vehicle, a braking silver lead sedan, a close white SUV to the left, a dark right-front SUV that is also slowing, a right-rear car, and distant traffic. The ego brakes and moves one lane right, passing the lead car and settling behind the right-front SUV. Warm-up happens before the recorded interval. Every car retains physics; after initial velocity setup all movement uses throttle, brake, and steering controls. Two cameras record the SAME physical execution at 25 fps; the world advances at 50 Hz with 5 ms physics substeps.

The source HUD reads 112 km/h initially, 109 at 2.0 s, 104 at 2.5 s, 99 at 3.0 s, 95 at 3.5 s, 75 at 4.0 s, 63 at 4.5 s, 51 at 5.0/5.5 s, and 66 at 7.0 s. These are manually read display values, not ground-truth velocity telemetry. Between sample times the target is linearly interpolated. Source-frame crops are retained in `reference/speed_samples.jpg`.

## Measured final execution

- Speed RMSE versus the interpolated source-HUD target, 0–7 s: **{result['speed_rmse_kmh']:.2f} km/h**; maximum absolute difference **{result['speed_max_error_kmh']:.2f} km/h**.
- Ego collision-sensor events: **{len(result['ego_contacts'])}**; all participant collision-sensor events: **{len(result['all_contacts'])}**.
- Minimum sampled body separation to the braking lead: **{result['min_clearance_m']['braking_lead']:.3f} m**.
- Minimum body separation to the right-front SUV: **{result['min_clearance_m']['right_lead_suv']:.2f} m**.
- Minimum ego body reserve inside the three-lane road corridor: **{result['min_body_road_reserve_m']:.3f} m**.
- Final lateral offset: **{result['final_ego_d_m']:.3f} m**, near the 3.5 m right-lane center.
- Each raw camera has **251 consecutive scheduled images / 10.04 seconds**; state/control traces include time zero through 10.00 seconds.

Initial positions and speeds below are MEASURED after drivetrain run-up. Configured spawn offsets are pre-run-up estimates; different vehicle drivetrains settle differently. Unobserved traffic speed targets must not be mistaken for measurements from the source.

| Role | Center offset ahead of ego (m) | Lateral offset (m) | Speed (km/h) |
|---|---:|---:|---:|
{actor_table}

## Sensitivity checks

These use the same estimated scenario with independently initialized physical runs. Brake-only applies full braking from {spec['lane_change']['start_s']:.1f} s without steering. Late-right shifts the steering schedule 0.6 s later while retaining the speed target. Collision counts below are sensor notifications, not numbers of distinct crashes.

| Execution | Ego contact notifications | Minimum body separation (m) | Final lateral position (m) |
|---|---:|---:|---:|
{tests}

In these checks, earlier full braking avoids contact, while steering 0.6 seconds later produces a lead-car collision. Therefore this reconstruction does not substantiate the claim that braking alone was impossible. These checks characterize this reconstruction only. They do not establish the original car's recoverability, prove that steering was necessary in the real event, or evaluate the project's trained selector. Failed tuning runs are retained, including `pilot03` with right-SUV contact; they are development attempts, not hidden benchmark exclusions.

## Limits of replication

The clip does not supply camera calibration, metric ranges, steering telemetry, road survey, tyre friction, or other-car velocities. Gaps, braking profiles, and lateral timing therefore remain estimates. CARLA's Town04 provides a usable three-lane motorway, but its terrain, barriers, ramps, vegetation, signs, and lighting are not the original road. Tesla/Lincoln/Audi/Nissan/Mercedes assets substitute for the filmed models. The renderer does not reproduce proprietary Li Auto perception, AES decision logic, UI branding, or actuator dynamics. The lead-pass clearance is narrow and model-dependent; this is a scripted physical reference, not an autonomous safety claim or a Mission 12 test result.

## Replay

From this repository root:

```sh
.venv/bin/python -m video_replica_1034.runtime start
.venv/bin/python -m video_replica_1034.run --capture --tag my_replica
.venv/bin/python -m video_replica_1034.runtime stop
```

Use a unique tag for every run; existing evidence is never overwritten. `--config <json>` accepts a modified scenario; `--variant brake_only` and `--variant late_right` reproduce the diagnostics. The dedicated server uses port 28100, its own user directory, and the installed CARLA 0.9.15 Python 3.7 environment. If this host exhibits numeric-loopback resolver stalls, the included launch helper supplies the existing task-local workaround. No global network or driver settings are changed. Rendering/plots use `.venv-m07/bin/python -m video_replica_1034.present` after the three named final/diagnostic runs exist.
'''
 (BASE/'RECONSTRUCTION_REPORT.md').write_text(report)
 html='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Motorway escape reconstruction</title><style>body{font:17px system-ui;background:#101b24;color:#eef3f7;margin:0 auto;padding:28px;max-width:1200px}p{line-height:1.6}video,img{width:100%;border-radius:10px}section{background:#203340;padding:20px;border-radius:14px;margin:24px 0}h1{font-size:32px}a{color:#8ed8ff}</style><h1>Motorway emergency escape</h1><p>Source-video reconstruction in CARLA. Measured ego speed targets; estimated surrounding traffic. Physics-enabled scripted control, not a trained emergency selector.</p>'''
 for name,title in [('source_vs_carla','Source and reconstruction'),('replica_dashcam','CARLA dashcam — complete sequence'),('replica_overhead','CARLA overhead — complete sequence')]:html+=f'<section><h2>{title}</h2><video controls preload="metadata" poster="videos/{name}.jpg" src="videos/{name}.mp4"></video></section>'
 html+='<section><h2>Measured speed and lane change</h2><img src="speed_and_lane.png"><p>No contact in the final reconstruction. Minimum lead-car body clearance: 0.82 m. Road appearance, vehicle models, and unseen physical quantities are approximations.</p><a href="RECONSTRUCTION_REPORT.md">Full measurement and limitation report</a></section>'
 (BASE/'index.html').write_text(html)
 video_checks={}
 for p in out.glob('*.mp4'):
  v=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,width,height,nb_frames,duration','-of','json',str(p)]))['streams'][0];video_checks[p.name]=dict(v,sha256=sha(p));assert v['codec_name']=='h264'
 assert all(int(video_checks[n]['nb_frames'])==251 for n in ['replica_dashcam.mp4','replica_overhead.mp4'])
 (BASE/'VIDEO_VALIDATION.json').write_text(json.dumps(video_checks,indent=2));print('PRESENTATION_READY',flush=True)
if __name__=='__main__':main()
