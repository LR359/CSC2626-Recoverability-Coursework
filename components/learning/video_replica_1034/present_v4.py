"""Native-resolution masters and source-aligned preview for revision 4."""
import json,gzip,subprocess,hashlib
from pathlib import Path
from .runtime import BASE,ROOT,write

def run(args): subprocess.run(args,check=True)
def encode(inputs,filters,dest,complex=False,extra=None):
    args=['ffmpeg','-y','-v','error']
    for src in inputs:args+=['-i',str(src)]
    args+=['-filter_complex' if complex else '-vf',filters]
    if complex:args+=['-map','[v]']
    args+=(extra or [])+['-an','-c:v','libx264','-threads','4','-preset','fast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
    run(args)
def main():
    a=json.loads((BASE/'V4_VALIDATION.json').read_text());assert a['passed'];tag=a['selected_run'];raw=BASE/'runs'/tag;out=BASE/'v4';out.mkdir(exist_ok=True)
    rows=[json.loads(x) for x in gzip.open(raw/'trace.jsonl.gz','rt')];old=[json.loads(x) for x in gzip.open(BASE/'runs/v3_final/trace.jsonl.gz','rt')];spec=json.loads((raw/'request.json').read_text())['spec'];f=a['fidelity']
    # Master files remain at native camera resolution and are linked directly, not upscaled.
    graph="[0:v]fps=25,scale=1280:720,drawbox=x=0:y=0:w=iw:h=48:color=black:t=fill,drawtext=text='ORIGINAL DASHCAM - source time':fontcolor=white:fontsize=30:x=20:y=8[s];[1:v]scale=1280:720,drawbox=x=0:y=0:w=iw:h=48:color=black:t=fill,drawtext=text='CARLA v4 - 4K master reduced for comparison':fontcolor=white:fontsize=28:x=20:y=8[c];[s][c]hstack[v]"
    encode([spec['source_video'],raw/'dashcam.mp4'],graph,out/'source_vs_carla.mp4',True,['-t','7.5'])
    encode([raw/'dashcam.mp4'],"scale=1920:1080,drawbox=x=0:y=0:w=iw:h=60:color=black:t=fill,drawtext=text='CARLA v4 - earlier SUV braking - preview from native 4K':fontcolor=white:fontsize=34:x=20:y=10",out/'preview_1080p.mp4')
    encode([raw/'dashcam.mp4'],"trim=end=6,setpts=2*(PTS-STARTPTS),scale=1920:1080,fps=25,drawtext=text='HALF SPEED':fontcolor=yellow:fontsize=34:x=20:y=20",out/'slow_replay.mp4')
    for t in [1.48,1.8,2.4,3.48,4.48]:
        run(['ffmpeg','-v','error','-y','-ss',str(t),'-i',str(raw/'dashcam.mp4'),'-frames:v','1',str(out/('4k_frame_%.2f.jpg'%t))])
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axs=plt.subplots(3,1,figsize=(12,10),sharex=True)
    for rs,label,color in [(old,'v3','#8f9aa5'),(rows,'v4','#007eaf')]:
        ts=[r['time_s'] for r in rs]
        axs[0].plot(ts,[r['actors']['right_lead_suv']['speed_mps']*3.6 for r in rs],label=label+' right SUV',color=color)
        axs[1].plot(ts,[r['control']['right_lead_suv']['brake'] for r in rs],label=label+' applied brake',color=color)
    axs[1].axvspan(1.8,4.8,color='#dc7960',alpha=.12,label='Source lamp visibly on')
    ts=[r['time_s'] for r in rows]
    axs[0].plot(ts,[r['actors']['ego']['speed_mps']*3.6 for r in rows],label='v4 ego',color='#d88400')
    for n in ['ego','cutout_lead','left_mid_suv']:
        axs[2].plot(ts,[r['actors'][n]['d_m'] for r in rows],label=n)
    for ax,label in zip(axs,['Actual speed (km/h)','Applied brake (0–1)','Lateral position (m)']):
        ax.axvspan(53/30,54/30,color='red',alpha=.3,label='Source brake-lamp transition')
        for ev in a['events']:ax.axvline(ev['time_s'],ls='--',color='#555',alpha=.5)
        ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(fontsize=8)
    axs[-1].set(xlabel='Time from start of source / simulation (s)',xlim=(0,7.5));fig.suptitle('Earlier physical braking; source lamp timing is visual evidence, not acceleration telemetry');fig.tight_layout();fig.savefig(out/'braking_evidence.png',dpi=150);plt.close(fig)
    onset=f['brake_onset_s'];prior=f['v3_brake_onset_s'];m=a['metrics'];ev=a['events']
    report=f'''# CARLA reconstruction — revision 4

The right SUV now starts sustained braking at **{onset:.2f} s**, compared with **{prior:.2f} s** in revision 3. This advances the actual brake control and physical slowing by {prior-onset:.2f} seconds, and maintains braking until **{f['brake_release_s']:.2f} s** (revision 3 released at 3.60 s). The recording is native **3840×2160**, with a **2560×1440** overhead camera, both 25 fps. The prior recordings were 1280×720.

## What the source actually shows

Exact early source frames were reviewed in `reference_v4/`. The high central brake light is dark on exact frame 53 (1.7667 s) and visibly lit on frame 54 (1.8000 s). Thus the observable lamp transition is approximately **1.8 s**; the clip does not provide the SUV's measured acceleration or pedal onset. Revision 3's sustained commanded braking was already close to that timestamp, so it would be incorrect to claim the source proves braking began much earlier in absolute time. The revision deliberately leads the observable lamp onset by roughly 0.28 seconds to make the slowing develop earlier in the reconstructed encounter. Vehicle lamp geometry and apparent range also affect how early the braking looks.

`reference_v4/onset_detail.jpg` preserves the source/v3 close-ups. Timestamp seeking rounded one frame forward, so `reference_v4/exact_frames_51_to_54.png` verifies the transition using exact decoded frame indices 51–54. The right SUV's speed profile changes from a 102 km/h hold ending at 1.70 s to one ending at 1.50 s, followed by 58 km/h at 3.40 s and 44 km/h at 4.70 s. This keeps actual braking active through the critical encounter, rather than releasing at 3.60 s as revision 3 did. The source lamp remains lit at 4.60 s and is off at 4.80 s; see `reference_v4/source_brake_release_4_to_5.png`. The selected simulation releases at {f['brake_release_s']:.2f} s. The right SUV initial center offset is fitted to {next(x['s_offset_m'] for x in spec['actors'] if x['role']=='right_lead_suv'):.1f} m (previously 31.8 m); all other traffic profiles and recovery thresholds are retained. The speed controller briefly coasted at profile transitions, so the fitted SUV control includes a minimum 8% physical brake command from 1.50 through 4.76 s. This affects vehicle dynamics, with resulting speeds and clearances rechecked; it is not a lamp-only animation or measured pedal pressure from the source. Brake lights follow the actual applied brake command.

## Graphics and capture

Epic was already selected in the server command line; this is not a low-to-Epic preset upgrade. The improvement is native camera resolution (nine times the dashcam pixel count), lower compression (x264 CRF 16 versus 20), enabled postprocessing, exposure compensation -1 EV, and disabled motion blur for clearer vehicles and lamps. After three weather previews, cloudiness changes from 60 to 30, fog density from 3 to 12, and fog distance from 0.75 to 20 m to replace the dark sky with a hazy daylight appearance; the sun remains at 45 degrees. Camera blueprint and spawned sensor attributes are recorded in `runs/{tag}/render_settings.json`. The GPU is an NVIDIA RTX 5090. The 4K file is the original sensor capture, not an upscale. Review it directly; the comparison and preview are intentionally smaller derivatives.

## Executed checks

- Twelve physical vehicles remain present, including five braking left-lane actors and a separate white MPV that brakes/cuts left to reveal the slow sedan.
- AES begins at {ev[0]['time_s']:.2f} s; secondary AEB begins at {ev[1]['time_s']:.2f} s.
- No contact notifications for any participant in the selected run.
- Minimum ego/right-SUV body clearance: {m['min_clearance_m']['right_lead_suv']:.2f} m; slow-sedan clearance: {m['min_clearance_m']['revealed_slow_sedan']:.2f} m.
- Minimum ego-body road reserve: {m['min_body_road_reserve_m']:.2f} m.
- Right SUV peak 0.4-second mean deceleration: {f['right_SUV_peak_0_4s_deceleration_mps2']:.2f} m/s².
- 501 consecutive physics frames; 251 synchronized frames per camera. Source image-width comparisons normalize the 4K coordinates to 1280×720.
- Matched no-secondary-AEB diagnostic: first right-SUV contact at {a['ablation']['first_right_SUV_contact_s']:.2f} s. This is a reconstructed-scene diagnostic, not proof about the original vehicle's controller.

All checks and measured values are in `V4_VALIDATION.json`. Video dimensions, frame counts, decoding and hashes are in `v4/VIDEO_VALIDATION.json`. Prior files and ZIPs are retained; the revision 3 source/configuration/report snapshot is in `superseded_v3/`.

## Replay

```sh
.venv-m07/bin/python -m video_replica_1034.launch --capture --tag my_v4_replay
.venv-m07/bin/python -m video_replica_1034.visual_metrics my_v4_replay
```

The project launcher uses the installed CARLA 0.9.15 and Python 3.7 runtime. It manages only its dedicated port-28100 server. The scenario remains an estimated physical reconstruction: vehicle assets, scenery, camera calibration, distances and trajectories differ from the original. The controller reads simulator state and is not the project's learned recoverability selector. Neither higher resolution nor these checks establishes exact reproduction or a general safety result.
'''
    (BASE/'RECONSTRUCTION_REPORT.md').write_text(report)
    html=f'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CARLA v4 — earlier braking, native 4K</title><style>body{{max-width:1400px;margin:auto;padding:30px;background:#12212b;color:#eaf0f4;font:18px system-ui}}video,img{{width:100%}}section{{margin:32px 0}}a{{color:#7dd3fc}}p{{line-height:1.6}}</style><h1>Earlier SUV braking · native 4K CARLA</h1><p>Sustained braking: {onset:.2f} s (previously {prior:.2f} s). Source brake-lamp transition: about 1.8 s. Epic rendering, reduced exposure, native 3840×2160 camera.</p>'''
    for src,title in [('v4/source_vs_carla.mp4','Original versus reconstruction'),(f'runs/{tag}/dashcam.mp4','Native 4K dashcam master'),(f'runs/{tag}/overhead.mp4','Native 1440p overhead'),('v4/slow_replay.mp4','Half-speed preview')]:html+=f'<section><h2>{title}</h2><video controls preload="metadata" src="{src}"></video><a href="{src}">Download video</a></section>'
    html+='<section><h2>Brake lamp close-up</h2><img src="v4/brake_lamp_comparison.jpg"></section><section><h2>Recorded braking evidence</h2><img src="v4/braking_evidence.png"><p><a href="RECONSTRUCTION_REPORT.md">Detailed report and limits</a> · <a href="V4_VALIDATION.json">Scenario validation</a></p></section>'
    (BASE/'index.html').write_text(html)
    checks={}
    for p in list(out.glob('*.mp4'))+[raw/'dashcam.mp4',raw/'overhead.mp4']:
        meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,width,height,nb_frames,duration,r_frame_rate','-of','json',str(p)]))['streams'][0]
        run(['ffmpeg','-v','error','-xerror','-i',str(p),'-f','null','-'])
        checks[str(p.relative_to(BASE))]=dict(meta,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),full_decode_passed=True)
    for view,w,h in [('dashcam',3840,2160),('overhead',2560,1440)]:
        c=checks[f'runs/{tag}/{view}.mp4'];assert (c['width'],c['height'],int(c['nb_frames']))==(w,h,251)
    write(out/'VIDEO_VALIDATION.json',checks);print('V4_PRESENTATION_READY',flush=True)
if __name__=='__main__':main()
