"""Publish executed slower-middle-car / sharper-AES evidence and native masters."""
import json,gzip,subprocess,hashlib,math
from pathlib import Path
from .runtime import BASE,ROOT,write
from .present_v4 import encode,run

def read_run(tag):
    return [json.loads(x) for x in gzip.open(BASE/'runs'/tag/'trace.jsonl.gz','rt')]
def frame(src,n,dst):
    run(['ffmpeg','-v','error','-y','-i',str(src),'-vf',r'select=eq(n\,%d)'%n,'-frames:v','1',str(dst)])
def main():
    a=json.loads((BASE/'V6_VALIDATION.json').read_text());assert a['passed']
    tag=a['selected_run'];raw=BASE/'runs'/tag;out=BASE/'v6';out.mkdir(exist_ok=True)
    rows=read_run(tag);old=read_run('v5_corrected_4k');f=a['fidelity'];m=a['metrics'];new=f['v6_motion'];prior=f['v5_motion'];spec=json.loads((raw/'request.json').read_text())['spec']
    graph="[0:v]fps=25,scale=1280:720,drawbox=x=0:y=0:w=iw:h=48:color=black:t=fill,drawtext=text='ORIGINAL DASHCAM':fontcolor=white:fontsize=30:x=20:y=8[s];[1:v]scale=1280:720,drawbox=x=0:y=0:w=iw:h=48:color=black:t=fill,drawtext=text='CARLA v6 - slower middle car and sharper AES':fontcolor=white:fontsize=27:x=20:y=8[c];[s][c]hstack[v]"
    encode([spec['source_video'],raw/'dashcam.mp4'],graph,out/'source_vs_carla.mp4',True,['-t','7.5'])
    encode([raw/'dashcam.mp4'],"scale=1920:1080,drawbox=x=0:y=0:w=iw:h=60:color=black:t=fill,drawtext=text='CARLA v6 - slower hazard and sharper escape':fontcolor=white:fontsize=34:x=20:y=10",out/'preview_1080p.mp4')
    encode([raw/'dashcam.mp4'],"trim=start=1:end=5.5,setpts=2*(PTS-STARTPTS),scale=1920:1080,fps=25,drawtext=text='HALF SPEED - original interval 1.0 to 5.5 s':fontcolor=yellow:fontsize=30:x=20:y=20",out/'slow_replay.mp4')
    # Exact native frame indices: no ambiguous fractional seek rounding.
    from PIL import Image,ImageDraw,ImageFont
    panel=Image.new('RGB',(1920,1170),'#14232c');d=ImageDraw.Draw(panel);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
    for i,(tid,label) in enumerate([(None,'SOURCE'),('v5_corrected_4k','PREVIOUS v5'),(tag,'REVISED v6')]):
        for j,t in enumerate([3.5,4.,4.5]):
            if tid:
                n=round(t*25);p=out/('%s_%s.jpg'%(tid,n));frame(BASE/'runs'/tid/'dashcam.mp4',n,p)
            else:p=BASE/'reference_v3'/('source_%.1f.png'%t)
            panel.paste(Image.open(p).convert('RGB').resize((640,360)),(j*640,i*390+30));d.text((j*640+10,i*390+4),'%s  %.2f s'%(label,t if not tid else n/25),font=font,fill='white')
    panel.save(out/'source_v5_v6_passage.jpg',quality=94)
    for t in [.4,1.68,2.48,2.88]:frame(raw/'dashcam.mp4',round(t*25),out/('4k_frame_%.2f.jpg'%t))
    frame(raw/'overhead.mp4',72,out/'overhead_at_transfer.jpg')
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axs=plt.subplots(4,1,figsize=(12,12),sharex=True)
    for rs,label,color in [(old,'Previous v5','#85939d'),(rows,'Revised v6','#007d98')]:
        ts=[r['time_s'] for r in rs]
        axs[0].plot(ts,[r['actors']['revealed_slow_sedan']['speed_mps']*3.6 for r in rs],label=label,color=color)
        axs[1].plot(ts,[r['actors']['revealed_slow_sedan']['s_m']-r['actors']['ego']['s_m'] for r in rs],label=label,color=color)
        axs[2].plot(ts,[r['actors']['ego']['d_m'] for r in rs],label=label,color=color)
        axs[3].plot(ts,[-r['actors']['ego']['acceleration'][0]*math.sin(r['actors']['ego']['road_heading_rad'])+r['actors']['ego']['acceleration'][1]*math.cos(r['actors']['ego']['road_heading_rad']) for r in rs],label=label,color=color)
    axs[1].axhline(0,color='black',ls='--',lw=1);axs[2].axhline(3.5,color='black',ls='--',lw=1)
    for ax,ylabel in zip(axs,['Middle-car speed (km/h)','Middle minus ego center (m)','Ego lateral position (m)','Ego lateral acceleration (m/s²)']):
        ax.set_ylabel(ylabel);ax.grid(alpha=.2);ax.legend(fontsize=9)
        for e in a['events']:ax.axvline(e['time_s'],color='black',ls=':',alpha=.35)
    axs[-1].set(xlabel='Simulation time (s)',xlim=(0,8));fig.suptitle('Actual CARLA dynamics: slower middle car, faster closure and sharper evasive steering');fig.tight_layout();fig.savefig(out/'motion_evidence.png',dpi=150);plt.close(fig)
    report=f'''# CARLA reconstruction — revision 6

The user identified that the middle vehicle was too fast, lengthening the available reaction window and softening the escape. Revision 5 had raised its terminal speed reference from 25 to 38.5 km/h to fit a single relative-position frame. That was the wrong tradeoff: its actual speed stayed near 39 km/h and the ego did not pass its center until 7.96 s.

## Executed correction

The middle vehicle now slows from 55 to 25 km/h over 0.8–2.6 s and holds 25 through 5 s. Its initial offset remains **76 m**. No other traffic actor's configuration changed: the early, sharply braking right SUV, the closer white left SUV, the hard-braking cut-out MPV and all five slowing left-lane vehicles are retained.

| Measured quantity | Previous v5 | Revised v6 |
|---|---:|---:|
| Middle vehicle speed at 3.5 s | {prior['slow_speed_at_3_5_kmh']:.2f} km/h | {new['slow_speed_at_3_5_kmh']:.2f} km/h |
| Constant-speed TTC at AES reveal trigger | {prior['slow_ttc_at_AES_s']:.2f} s | {new['slow_ttc_at_AES_s']:.2f} s |
| Constant-speed TTC at 2.5 s | {prior['slow_ttc_at_2_5_s']:.2f} s | {new['slow_ttc_at_2_5_s']:.2f} s |
| Actual lane transfer, 10% to 90% of lane width | {prior['transfer_10_90_s']:.2f} s | {new['transfer_10_90_s']:.2f} s |
| Peak road-relative lateral acceleration | {prior['peak_lateral_accel_mps2']:.2f} m/s² | {new['peak_lateral_accel_mps2']:.2f} m/s² |
| Ego passes middle vehicle center | {prior['ego_passes_middle_center_s']:.2f} s | {new['ego_passes_middle_center_s']:.2f} s |

The available collision window is shorter; this is not a measured human reaction time. The controller triggers AES at {a['events'][0]['time_s']:.2f} s, the same onset as v5. The requested lane-change reference duration changes from 1.9 to 1.0 s. Actual physical transfer is {100*(1-new['transfer_10_90_s']/prior['transfer_10_90_s']):.1f}% faster and peak lateral acceleration {100*(new['peak_lateral_accel_mps2']/prior['peak_lateral_accel_mps2']-1):.1f}% higher. Applied steering, physical acceleration and all trajectories are in the trace; recorded movement is not teleported.

Counter-steering starts after 1.5 m lateral displacement, using 0.45 s lateral-velocity feedback capped at 1.2 m target correction. This catches the sharper motion before outward overshoot. AEB's TTC gate changes from 1.50 to 1.35 s because the sharper AES crosses its lateral gate earlier; this preserves a separate close-range right-SUV braking event. Actual secondary AEB begins at {a['events'][1]['time_s']:.2f} s. Brake torque, tyre friction and other vehicle physics are unchanged.

## Verification and remaining visual differences

All **{len(a['checks'])} checks pass**. No participant contacts. Minimum body clearance to the middle vehicle is {m['min_clearance_m']['revealed_slow_sedan']:.2f} m and to the right SUV {m['min_clearance_m']['right_lead_suv']:.2f} m. Minimum road-edge body reserve is {m['min_body_road_reserve_m']:.2f} m. Ego HUD speed RMSE is {m['speed_rmse_kmh']:.2f} km/h.

The unchanged right SUV begins sustained braking at {f['brake_onset_s']:.2f} s and hard braking at {f['hard_brake_start_s']:.2f} s. It brakes through {f['brake_release_s']:.2f} s. The matched diagnostic with secondary AEB disabled first contacts it at {a['ablation']['first_right_SUV_contact_s']:.2f} s. Repeated collision callbacks are not separate crashes.

The source middle car rapidly enlarges between 3.5 and 4.0 s, and is passing out of the left edge at 4.5 s. The new reconstruction removes v5's prolonged lingering in front, but its middle car reaches the left image edge somewhat earlier than the source. See `v6/source_v5_v6_passage.jpg` and the synchronized comparison video. The sharper CARLA transfer also completes earlier: the hazards are within {abs(f['SUV_minus_sedan_at_transfer75_m']):.2f} m longitudinally at 75% lane transfer ({f['transfer75_time_s']:.2f} s), while their separation at fixed 3.5 s is now {f['SUV_minus_sedan_s_at_3_5_m']:.2f} m. Accordingly the two old fixed-time abreast checks have been replaced with explicit 50%/75% transfer-phase checks; all fixed-time measurements remain disclosed. Do not interpret 54 passing checks as frame-perfect reconstruction.

These are simulator measurements, not estimates of the original middle car's true km/h or lateral acceleration. Vehicle assets, camera geometry, scenery and detailed timing remain approximate. This transparent state-based controller reconstructs the requested sequence; it is not a learned manoeuvre selector or a general recoverability proof. Missions 1–12 are unchanged.

## Media and reproducibility

Native **3840×2160 dashcam** and **2560×1440 overhead**, 25 fps, Epic quality. Both contain 251 matching camera frames with 501 consecutive physics samples. No video speed change is used in the main comparison or native masters; the separate replay is explicitly half speed.

- `v6/source_vs_carla.mp4`: source and corrected CARLA, first 7.5 s.
- `runs/{tag}/dashcam.mp4`: native 4K master.
- `runs/{tag}/overhead.mp4`: native 1440p overhead master.
- `v6/slow_replay.mp4`: half-speed interval 1–5.5 s.
- `v6/motion_evidence.png`: old/new executed speed, separation, steering trajectory and lateral acceleration.
- `V6_VALIDATION.json`: checks, metrics and matched negative control.
- `v6/VIDEO_VALIDATION.json`: full video decoding and SHA-256 hashes.

Revision 5 code/config/report are preserved in `superseded_v5/`; previous videos and ZIPs remain intact. Rejected tuning runs are retained with their failure evidence, including the small road-edge overshoot in pilot 03.

```sh
.venv-m07/bin/python -m video_replica_1034.launch --capture --tag my_v6_replay
.venv-m07/bin/python -m video_replica_1034.launch --tag my_v6_no_aeb --variant no_secondary_aeb
.venv-m07/bin/python -m video_replica_1034.visual_metrics my_v6_replay
.venv-m07/bin/python -m video_replica_1034.audit_v6 my_v6_replay --ablation my_v6_no_aeb
```

Use unique run tags. The launcher owns only the dedicated port-28100 CARLA instance.
'''
    (BASE/'RECONSTRUCTION_REPORT.md').write_text(report)
    html='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CARLA revision 6</title><style>body{max-width:1400px;margin:auto;padding:28px;background:#12212b;color:#edf3f7;font:18px system-ui}video,img{width:100%}section{margin:32px 0}a{color:#80d4ff}p{line-height:1.6}</style><h1>Slower middle car. Shorter collision window. Sharper escape.</h1>'''
    html+=f'<p>Actual middle-car speed {new["slow_speed_at_3_5_kmh"]:.1f} km/h, down from {prior["slow_speed_at_3_5_kmh"]:.1f}. Physical lane transfer {new["transfer_10_90_s"]:.2f} s, down from {prior["transfer_10_90_s"]:.2f}. No participant contacts. Timing and appearance remain approximate; compare the critical passage below.</p>'
    for src,title in [('v6/source_vs_carla.mp4','Original versus corrected reconstruction'),(f'runs/{tag}/dashcam.mp4','Native 4K dashcam'),(f'runs/{tag}/overhead.mp4','Native 1440p overhead'),('v6/slow_replay.mp4','Half-speed replay')]:html+=f'<section><h2>{title}</h2><video controls preload="metadata" src="{src}"></video><a href="{src}">Download</a></section>'
    for src,title in [('source_v5_v6_passage.jpg','Inspect the middle-car passage across three times'),('motion_evidence.png','Executed old/new physical motion')]:html+=f'<section><h2>{title}</h2><img src="v6/{src}"></section>'
    html+='<p><a href="RECONSTRUCTION_REPORT.md">Measurements and remaining differences</a> · <a href="V6_VALIDATION.json">Validation</a></p>';(BASE/'index.html').write_text(html)
    write(BASE/'SELECTED_RUN.json',dict(run=tag,validation='V6_VALIDATION.json',diagnostics=[a['ablation']['tag']],reason='User-corrected slower middle vehicle and sharper physical AES, retaining earlier traffic corrections.'))
    checks={}
    for p in list(out.glob('*.mp4'))+[raw/'dashcam.mp4',raw/'overhead.mp4']:
        meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,width,height,nb_frames,duration,r_frame_rate','-of','json',str(p)]))['streams'][0]
        run(['ffmpeg','-v','error','-xerror','-i',str(p),'-f','null','-']);checks[str(p.relative_to(BASE))]=dict(meta,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),full_decode_passed=True)
    for view,w,h in [('dashcam',3840,2160),('overhead',2560,1440)]:
        c=checks[f'runs/{tag}/{view}.mp4'];assert (c['width'],c['height'],int(c['nb_frames']))==(w,h,251)
    write(out/'VIDEO_VALIDATION.json',checks);print('V6_PRESENTATION_READY',flush=True)
if __name__=='__main__':main()
