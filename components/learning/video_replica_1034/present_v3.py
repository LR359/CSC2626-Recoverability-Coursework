"""Revision 2 gallery and genuine CARLA videos, retaining revision 1 evidence."""
import json, gzip, subprocess, hashlib
from pathlib import Path
from .present import ass_time
ROOT=Path(__file__).absolute().parent.parent
BASE=ROOT/'reports/video_replica_1034'

def read(p):return json.loads(Path(p).read_text())
def run(args):subprocess.run(args,check=True)
def encode(src,dst,vf):
    run(['ffmpeg','-y','-loglevel','error','-i',str(src),'-vf',vf,'-an','-c:v','libx264','-threads','3','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)])
def main():
    audit=read(BASE/'V3_VALIDATION.json');assert audit['passed']
    tag=audit['selected_run'];raw=BASE/'runs'/tag;rows=[json.loads(l) for l in gzip.open(raw/'trace.jsonl.gz','rt')]
    spec=read(raw/'request.json')['spec'];result=read(raw/'result.json')
    out=BASE/'v3';out.mkdir(exist_ok=True)
    ass='''[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,24,&H00FFFFFF,&H00FFFFFF,&H00101820,&H80101820,0,0,0,0,100,100,0,0,1,2,0,2,12,12,16,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
    for r in rows[::2]:
        t=r['time_s'];e=r['actors']['ego'];phase=r['decision']['phase']
        if .9<t<audit['events'][0]['time_s']:phase='Lead hard-brakes + cuts left / slow sedan revealed'
        txt=f"{t:04.1f} s | {e['speed_mps']*3.6:05.1f} km/h | {phase}"
        ass+=f'Dialogue: 0,{ass_time(t)},{ass_time(t+.04)},Default,,0,0,0,,{txt}\n'
    (out/'telemetry.ass').write_text(ass)
    # Relative filter path avoids quoting the repository's spaces in libavfilter.
    sub='reports/video_replica_1034/v3/telemetry.ass'
    vf="drawbox=x=0:y=0:w=iw:h=42:color=0x101820@0.9:t=fill,drawtext=text='REVISED CARLA | lead cut-out > reveal > AES > secondary AEB':fontcolor=white:fontsize=24:x=16:y=8,drawbox=x=0:y=665:w=iw:h=55:color=0x101820@0.9:t=fill,subtitles='"+sub+"'"
    for view in ['dashcam','overhead']:encode(raw/(view+'.mp4'),out/('corrected_'+view+'.mp4'),vf)
    graph="[0:v]fps=25,scale=960:540,drawbox=x=0:y=0:w=iw:h=38:color=black:t=fill,drawtext=text='ORIGINAL DASHCAM':fontcolor=white:fontsize=23:x=15:y=6[a];[1:v]fps=25,scale=960:540,drawbox=x=0:y=0:w=iw:h=38:color=black:t=fill,drawtext=text='REVISED CARLA - estimated physical reconstruction':fontcolor=white:fontsize=23:x=15:y=6[b];[a][b]hstack[v]"
    run(['ffmpeg','-y','-loglevel','error','-i',spec['source_video'],'-i',str(out/'corrected_dashcam.mp4'),'-filter_complex',graph,'-map','[v]','-t','7.5','-an','-c:v','libx264','-threads','3','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'source_vs_corrected.mp4')])
    encode(out/'corrected_dashcam.mp4',out/'slow_replay.mp4',"trim=start=0:end=6,setpts=2*(PTS-STARTPTS),fps=25,drawtext=text='HALF SPEED - first 6 simulation seconds':fontcolor=yellow:fontsize=23:x=16:y=55")
    ab=BASE/'runs'/audit['ablation']['tag']/'dashcam.mp4'
    if ab.exists():
        graph="[0:v]trim=end=6,setpts=PTS-STARTPTS,scale=960:540,drawbox=x=0:y=0:w=iw:h=38:color=black:t=fill,drawtext=text='AES + SECONDARY AEB - no contact':fontcolor=white:fontsize=23:x=15:y=6[a];[1:v]trim=end=6,setpts=PTS-STARTPTS,scale=960:540,drawbox=x=0:y=0:w=iw:h=38:color=black:t=fill,drawtext=text='AES ONLY - right SUV contact near 4.5 s':fontcolor=white:fontsize=23:x=15:y=6[b];[a][b]hstack[v]"
        run(['ffmpeg','-y','-loglevel','error','-i',str(raw/'dashcam.mp4'),'-i',str(ab),'-filter_complex',graph,'-map','[v]','-an','-c:v','libx264','-threads','3','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'why_second_aeb_matters.mp4')])
    for name in ['source_vs_corrected','corrected_dashcam','corrected_overhead','slow_replay','why_second_aeb_matters']:
        if (out/(name+'.mp4')).exists():run(['ffmpeg','-y','-loglevel','error','-ss','3.5','-i',str(out/(name+'.mp4')),'-frames:v','1',str(out/(name+'.jpg'))])
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,axs=plt.subplots(4,1,figsize=(11,11),sharex=True)
    ts=[r['time_s'] for r in rows]
    for name,c in [('ego','#007d99'),('cutout_lead','#b76d00'),('revealed_slow_sedan','#ad2956'),('right_lead_suv','#475bb3')]:
        axs[0].plot(ts,[r['actors'][name]['speed_mps']*3.6 for r in rows],label=name,color=c)
        if name!='right_lead_suv':axs[1].plot(ts,[r['actors'][name]['d_m'] for r in rows],label=name,color=c)
    samples=spec['ego_speed_kmh'][:15];axs[0].plot([x[0] for x in samples],[x[1] for x in samples],'k.',label='Source ego HUD')
    axs[2].plot(ts,[r['decision']['slow_visible_fraction'] for r in rows],label='Visible horizontal fraction of slow sedan')
    for name,c in [('ego','#007d99'),('cutout_lead','#b76d00'),('right_lead_suv','#475bb3')]:axs[3].plot(ts,[r['control'][name]['brake'] for r in rows],label=name,color=c)
    for ax,label in zip(axs,['Speed (km/h)','Lateral position (m)','Occlusion proxy','Applied brake [0,1]']):
        ax.set_ylabel(label);ax.grid(alpha=.2);ax.legend(loc='best',fontsize=8)
        for event in audit['events']:ax.axvline(event['time_s'],color='gray',ls='--',alpha=.6)
    axs[-1].set(xlabel='Simulation seconds',xlim=(0,10));fig.suptitle('Measured cut-out / reveal / AES / close right-SUV AEB');fig.tight_layout();fig.savefig(out/'sequence_evidence.png',dpi=150);plt.close(fig)
    initial=read(raw/'initial.json');e=initial['ego'];table='\n'.join(f"| {n} | {a['s_m']-e['s_m']:.1f} | {a['d_m']:.2f} | {a['speed_mps']*3.6:.1f} |" for n,a in initial.items())
    fidelity=audit['fidelity']
    pixel_table='\n'.join(f"| {x['source_time_s']:.1f} | {x['source_width_px']} | {x['carla_width_px']:.1f} | {(x['width_ratio']-1)*100:+.1f}% |" for x in fidelity['visual_width_samples'])
    left_table='\n'.join(f"| {n} | {x['speed_drop_kmh']:.1f} | {x['max_brake']:.2f} |" for n,x in fidelity['left_traffic_slowing'].items())
    report=f'''# Source-checked reconstruction — revision 3

This revision supersedes both earlier reconstructions. Revision 2's traffic count and no-contact checks did not establish visual fidelity: the nearby left SUV was poorly represented, several left vehicles held constant speeds, and the right SUV remained too far ahead and braked too gently.

## Corrections grounded in the source frames

- **Distinct white vehicles:** the close left SUV, the further white SUV already in the left lane, and the white MPV making the cut-out are separate actors. The latter uses CARLA's BMW Grand Tourer substitute. The further white SUV uses a white Nissan Patrol. The annotated 4.5-second source/CARLA stills identify them separately.
- **Five initial left-lane actors**, rather than four, plus the MPV that cuts toward the left. All five initial left vehicles brake and lose more than 20 km/h during the first 5.5 seconds. Their actual speed drops are tabulated below.
- **Much closer, harder-braking right SUV:** its minimum ego-body clearance is **{result['min_clearance_m']['right_lead_suv']:.2f} m**, versus **8.63 m** in revision 2. Its maximum 0.4-second mean deceleration is **{fidelity['right_SUV_peak_0_4s_deceleration_mps2']:.2f} m/s²**, versus **{fidelity['v2_right_SUV_peak_0_4s_deceleration_mps2']:.2f} m/s²** previously. Brake lights follow actual brake commands.
- The MPV's hard brake/cut-out exposes the slow sedan. The ego's state-triggered AES begins at **{audit['events'][0]['time_s']:.2f} s**; separate AEB behind the braking right SUV begins at **{audit['events'][1]['time_s']:.2f} s**. These events are logged, not inferred from captions.

The original is reviewed at exact timestamps from its first continuous pass. Full-resolution source frames are retained in `reference_v3/`. On the 2.5-second frame, the already-left white SUV is approximately x=419–497, the cut-out MPV x=499–539, the slow sedan x=557–603, and the right SUV x=651–732. These identities are tracked into the 4.5-second frame; the MPV must not be collapsed into the already-left SUV. Distant actor identities, makes and precise lane positions are uncertain and use placeholders.

## Visual size comparison, beyond a no-contact test

The table compares manual source right-SUV body-box widths at 1280×720 with the executed CARLA 3D body projected through the actual camera transform. The source annotations have approximately ±4 px uncertainty. Some source lower edges meet the HUD, so height is not used. Width is an image-matching proxy, not a claim of calibrated metric range.

| Time (s) | Source width (px) | CARLA width (px) | Difference |
|---|---:|---:|---:|
{pixel_table}

The 4.0–6.0-second widths are checked against a declared 25% tolerance plus 4 px annotation uncertainty. The approach frame still differs more, and the vehicle silhouette, road grade and scenery remain approximate. Passing this check is not a claim of an exact visual duplicate.

## Left traffic actually slows

Speed drop is the measured initial speed minus the minimum speed through 5.5 seconds. Brake is the maximum actual command during 0.5–5 seconds, excluding initialization.

| Left actor | Measured speed drop (km/h) | Maximum brake [0,1] |
|---|---:|---:|
{left_table}

## Recorded physics and diagnostic

Selected run: `{tag}`. Twelve physical vehicles: ego plus eleven other actors. There are **no recorded collision-sensor notifications for any participant**. Minimum clearance to the slow sedan is **{result['min_clearance_m']['revealed_slow_sedan']:.2f} m**; minimum ego-body road-edge reserve is **{result['min_body_road_reserve_m']:.2f} m**. Ego speed RMSE against interpolated source HUD samples is **{result['speed_rmse_kmh']:.2f} km/h**.

The two camera streams contain 251 synchronized frames each at 25 fps, with 501 state/control samples at 50 Hz. Camera transforms and all vehicle 3D body vertices are retained so the image projections are reproducible. Before recording, drivetrain warm-up is followed by road-height-correct pose/velocity initialization; no recorded motion uses teleportation. Measured initial states are below. The initialization contact ledger is saved separately.

The matched `{audit['ablation']['tag']}` diagnostic disables only the second AEB. It contacts the right SUV at **{audit['ablation']['first_right_SUV_contact_s']:.2f} s**. Sensor notifications during a continuing contact are not distinct crashes. This demonstrates the second hazard in the reconstructed scene; it does not prove the original event required this particular response.

| Actor | Initial center offset ahead (m) | Lateral offset (m) | Initial speed (km/h) |
|---|---:|---:|---:|
{table}

## Files and replay

`index.html` contains the source comparison, full dashcam, half-speed replay, overhead view, matched AEB diagnostic, and annotated source/CARLA actor inventory. `V3_VALIDATION.json` contains all acceptance measurements. `runs/{tag}` contains raw captures, controls, events, exact configuration and code hashes. Failed tuning attempts are retained separately and are not reported as successful executions. Prior ZIPs are unchanged.

```sh
.venv-m07/bin/python -m video_replica_1034.launch --capture --tag my_v3_replay
.venv-m07/bin/python -m video_replica_1034.launch --capture --variant no_secondary_aeb --tag my_v3_no_aeb
.venv-m07/bin/python -m video_replica_1034.visual_metrics my_v3_replay
.venv-m07/bin/python -m video_replica_1034.audit_v3 my_v3_replay --ablation my_v3_no_aeb
.venv-m07/bin/python -m video_replica_1034.present_v3
```

The installed CARLA 0.9.15 runtime and Python 3.7 `.venv` execute the scene; `.venv-m07` supplies plotting/presentation dependencies. The launcher manages only the dedicated port-28100 instance and restores an empty world before stopping it. Use unique tags.

## Scope

This remains an estimated traffic reconstruction. The single video does not supply metric ranges, true velocities of other vehicles, camera calibration, tyre properties or proprietary perception/control software. The controller uses CARLA actor states and a horizontal occlusion proxy. The MPV's partial lateral return and camera offset are fitted approximations, not measured steering telemetry. This is not an execution of the project's trained recoverability selector, a universal safety guarantee, or a Mission 1–12 benchmark result.
'''
    (BASE/'RECONSTRUCTION_REPORT.md').write_text(report)
    # Actual frame plus SVG inventory annotations; annotations do not alter the video.
    run(['ffmpeg','-y','-loglevel','error','-ss','4.48','-i',str(raw/'dashcam.mp4'),'-frames:v','1',str(out/'carla_4_5.jpg')])
    def marked(src,boxes):
        svg='<svg viewBox="0 0 1280 720" style="position:absolute;inset:0;width:100%;height:100%">'
        for label,box,color in boxes:
            x,y,x2,y2=box
            svg+=f'<rect x="{x}" y="{y}" width="{x2-x}" height="{y2-y}" fill="none" stroke="{color}" stroke-width="3"/><text x="{x}" y="{y-9}" fill="{color}" stroke="#101820" paint-order="stroke" stroke-width="4" font-size="22" font-weight="bold">{label}</text>'
        return f'<div style="position:relative"><img src="{src}">{svg}</svg></div>'
    html='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Source-checked CARLA reconstruction v3</title><style>body{font:17px system-ui;background:#101b24;color:#eef3f7;margin:0 auto;padding:28px;max-width:1280px}p{line-height:1.6}video,img{width:100%;border-radius:10px}section{background:#203340;padding:20px;border-radius:14px;margin:24px 0}h1{font-size:32px}a{color:#8ed8ff}</style><h1>Distinct left SUV + cut-out MPV. Braking left traffic. Close right-SUV AEB.</h1><p>Revision 3 corrects the missing nearby left vehicle and the overly open, gently slowing right lane. All five initial left-lane actors now brake and slow. Review the original and CARLA footage directly; the scenery and vehicle assets remain approximate.</p>'''
    for name,title in [('source_vs_corrected','Original versus revised CARLA'),('slow_replay','Half-speed replay'),('corrected_overhead','Overhead traffic interaction'),('corrected_dashcam','Complete dashcam'),('why_second_aeb_matters','Matched diagnostic: second AEB enabled / disabled')]:
        if (out/(name+'.mp4')).exists():html+=f'<section><h2>{title}</h2><video controls preload="metadata" poster="v3/{name}.jpg" src="v3/{name}.mp4"></video></section>'
    html+='<section><h2>Actor identity check at 4.5 seconds</h2><p><a href="v3/actor_identity_comparison.png">Download annotated comparison image</a></p><p>These are separate vehicles: A = already-left white SUV; B = cut-out MPV. The right SUV is the second braking hazard.</p><h3>Original source</h3>'
    html+=marked('reference_v3/source_4.5.png',[('A: LEFT SUV',[150,463,350,566],'#65f5d1'),('B: CUT-OUT MPV',[432,475,509,539],'#ffe069')])
    boxes=fidelity['key_actor_boxes_at_4_5s'];html+='<h3>Executed CARLA</h3>'+marked('v3/carla_4_5.jpg',[('A: LEFT SUV',boxes['left_mid_suv'],'#65f5d1'),('B: CUT-OUT MPV',boxes['cutout_lead'],'#ffe069')])+'</section>'
    html+='<section><h2>Measured sequence</h2><img src="v3/sequence_evidence.png"><p><a href="RECONSTRUCTION_REPORT.md">Measurements and remaining differences</a> · <a href="V3_VALIDATION.json">Machine-readable checks</a></p></section>'
    (BASE/'index.html').write_text(html)
    checks={}
    for p in out.glob('*.mp4'):
        meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,width,height,nb_frames,duration','-of','json',str(p)]))['streams'][0]
        assert meta['codec_name']=='h264';checks[p.name]=dict(meta,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    assert all(int(checks[n]['nb_frames'])==251 for n in ['corrected_dashcam.mp4','corrected_overhead.mp4'])
    (out/'VIDEO_VALIDATION.json').write_text(json.dumps(checks,indent=2));print('V3_PRESENTATION_READY')
if __name__=='__main__':main()
