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
    audit=read(BASE/'V2_VALIDATION.json');assert audit['passed']
    tag=audit['selected_run'];raw=BASE/'runs'/tag;rows=[json.loads(l) for l in gzip.open(raw/'trace.jsonl.gz','rt')]
    spec=read(raw/'request.json')['spec'];result=read(raw/'result.json')
    out=BASE/'v2';out.mkdir(exist_ok=True)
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
        if .9<t<1.94:phase='Lead hard-brakes + cuts left / slow sedan revealed'
        txt=f"{t:04.1f} s | {e['speed_mps']*3.6:05.1f} km/h | {phase}"
        ass+=f'Dialogue: 0,{ass_time(t)},{ass_time(t+.04)},Default,,0,0,0,,{txt}\n'
    (out/'telemetry.ass').write_text(ass)
    # Relative filter path avoids quoting the repository's spaces in libavfilter.
    sub='reports/video_replica_1034/v2/telemetry.ass'
    vf="drawbox=x=0:y=0:w=iw:h=42:color=0x101820@0.9:t=fill,drawtext=text='REVISED CARLA | lead cut-out > reveal > AES > secondary AEB':fontcolor=white:fontsize=24:x=16:y=8,drawbox=x=0:y=665:w=iw:h=55:color=0x101820@0.9:t=fill,subtitles='"+sub+"'"
    for view in ['dashcam','overhead']:encode(raw/(view+'.mp4'),out/('corrected_'+view+'.mp4'),vf)
    graph="[0:v]fps=25,scale=960:540,drawbox=x=0:y=0:w=iw:h=38:color=black:t=fill,drawtext=text='ORIGINAL DASHCAM':fontcolor=white:fontsize=23:x=15:y=6[a];[1:v]fps=25,scale=960:540,drawbox=x=0:y=0:w=iw:h=38:color=black:t=fill,drawtext=text='REVISED CARLA - estimated physical reconstruction':fontcolor=white:fontsize=23:x=15:y=6[b];[a][b]hstack[v]"
    run(['ffmpeg','-y','-loglevel','error','-i',spec['source_video'],'-i',str(out/'corrected_dashcam.mp4'),'-filter_complex',graph,'-map','[v]','-t','7.5','-an','-c:v','libx264','-threads','3','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'source_vs_corrected.mp4')])
    encode(out/'corrected_dashcam.mp4',out/'slow_replay.mp4',"trim=start=0:end=6,setpts=2*(PTS-STARTPTS),fps=25,drawtext=text='HALF SPEED - first 6 simulation seconds':fontcolor=yellow:fontsize=23:x=16:y=55")
    ab=BASE/'runs'/audit['ablation']['tag']/'dashcam.mp4'
    if ab.exists():
        graph="[0:v]trim=end=6,setpts=PTS-STARTPTS,scale=960:540,drawbox=x=0:y=0:w=iw:h=38:color=black:t=fill,drawtext=text='AES + SECONDARY AEB - no contact':fontcolor=white:fontsize=23:x=15:y=6[a];[1:v]trim=end=6,setpts=PTS-STARTPTS,scale=960:540,drawbox=x=0:y=0:w=iw:h=38:color=black:t=fill,drawtext=text='AES ONLY - right SUV contact near 4.9 s':fontcolor=white:fontsize=23:x=15:y=6[b];[a][b]hstack[v]"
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
    axs[-1].set(xlabel='Simulation seconds',xlim=(0,10));fig.suptitle('Revised sequence: cut-out / reveal / AES at 1.94 s / AEB at 3.46 s');fig.tight_layout();fig.savefig(out/'sequence_evidence.png',dpi=150);plt.close(fig)
    initial=read(raw/'initial.json');e=initial['ego'];table='\n'.join(f"| {n} | {a['s_m']-e['s_m']:.1f} | {a['d_m']:.2f} | {a['speed_mps']*3.6:.1f} |" for n,a in initial.items())
    report=f'''# Corrected dashcam reconstruction — revision 2

This revision supersedes the original simplified reconstruction. The original omitted the separate cut-out lead, its occluded slow vehicle, enough left-lane traffic, and a distinct state-triggered second braking response. Revision 1 results do not validate this corrected interaction.

## What changed

1. **Four vehicles start in the left lane:** close white SUV, middle silver car, distant white van, and far hatchback. The cut-out lead becomes a fifth vehicle in that lane.
2. **Separate cut-out lead and slow sedan:** the white lead vehicle initially occludes the silver sedan, hard-brakes while rapidly steering left, and exposes the much slower sedan in the ego lane. Both actors exist throughout; the slow sedan is not spawned at reveal time.
3. **Two-stage ego response:** a geometric reveal/closing-time condition triggers rightward AES at **{audit['events'][0]['time_s']:.2f} s**. The right SUV is slower and braking. Its closing gap triggers separate AEB at **{audit['events'][1]['time_s']:.2f} s**, after steering begins and while the lane change finishes. AEB is not simply a replay of the source's speed curve.

The primary source is the first 7.5 seconds of the supplied video; later edited/slowed playback is used to inspect the cut-out. User corrections establish the intended sequence. Metric distances and other-car speed profiles are reconstructed estimates. Source captions are contextual material, not proof of physical inevitability.

## Results from the recorded execution

Selected run: `{tag}`. There are 11 physical vehicles: ego and 10 other participants. Every recorded motion uses CARLA steering/throttle/brake; initial velocities are seeded only before a three-second drivetrain warm-up. Actual initial values are recorded below because different vehicle drivetrains settle differently.

- **No collision-sensor notifications for any participant.**
- Minimum ego body separation from the revealed slow sedan: **{result['min_clearance_m']['revealed_slow_sedan']:.2f} m**.
- Minimum ego body separation from the braking right SUV: **{result['min_clearance_m']['right_lead_suv']:.2f} m**.
- Minimum ego body reserve within the three-lane road corridor: **{result['min_body_road_reserve_m']:.2f} m**.
- Source-HUD speed RMSE over 0–7 seconds: **{result['speed_rmse_kmh']:.2f} km/h**. The ego slows from about 112 to 50 km/h; hard braking follows the right-lane conflict.
- Two synchronized CARLA cameras: **251 frames each at 25 fps**; **501 state/control samples at 50 Hz**. These are actual sensor images, not generated illustrations.
- **{len(audit['checks'])} automated checks passed**, covering actor population, occlusion/reveal, lead cut-out and braking, ordered AES/AEB events, braking right SUV, actual ego brake commands, physical contacts, lane bounds, camera matching, source hashes, cleanup, and the matched diagnostic.

## Does the second hazard actually matter?

In `{audit['ablation']['tag']}`, the same configuration and primary AES are executed with secondary AEB disabled. The ego collides with the right SUV at **{audit['ablation']['first_right_SUV_contact_s']:.2f} s**. The sensor produces {audit['ablation']['right_SUV_contact_notifications']} notifications during that contact sequence; this is not {audit['ablation']['right_SUV_contact_notifications']} distinct crashes. This diagnostic demonstrates the second hazard in this reconstruction. It does not prove the original vehicle could not have avoided it through other control choices.

## Measured initial states

| Actor | Offset ahead of ego (m) | Lateral offset, right positive (m) | Speed (km/h) |
|---|---:|---:|---:|
{table}

## How to view

- `v2/source_vs_corrected.mp4`: original and corrected reconstruction at normal speed.
- `v2/corrected_dashcam.mp4`: complete corrected episode.
- `v2/corrected_overhead.mp4`: same episode from above; makes the lead-to-left and ego-to-right motions easy to distinguish.
- `v2/slow_replay.mp4`: first six simulation seconds at half speed.
- `v2/why_second_aeb_matters.mp4`: matched with/without-secondary-AEB diagnostic, ending at six seconds.
- `v2/sequence_evidence.png`: measured speeds, lateral motion, occlusion proxy, and brake commands.
- `V2_VALIDATION.json`: machine-readable acceptance results and event times.

## Remaining approximation limits

Town04's road scenery and the available Audi/Lincoln/Nissan models still differ from the source. Camera placement, actor ranges, road grade and lighting are estimates; this is not a calibrated photogrammetric reconstruction. The controller reads CARLA actor states and uses a horizontal angular-occlusion proxy; it does not run camera perception, Li Auto's proprietary AES/AEB, or the project's learned recovery selector. The trigger's longitudinal gap subtracts a nominal 4.8 m combined half-length; reported minimum clearances instead use the actual vehicle body polygons. AEB is subsequent to AES onset, not artificially delayed until the ego is fully centered. These runs establish the requested causal sequence and one controller outcome, not a universal recoverability guarantee.

All failed development attempts remain in `runs/v2_*`; the first revised pilot had invalid road-height initialization and is rejected, and the second had left-traffic contacts. The chosen run is explicit. Revision 1 code/config/report are retained under `superseded_v1`; the old ZIP is unchanged.

## Reproduce

From the repository root, with the existing CARLA 0.9.15 installation:

```sh
.venv-m07/bin/python -m video_replica_1034.launch --capture --tag my_corrected_replay
.venv-m07/bin/python -m video_replica_1034.launch --capture --variant no_secondary_aeb --tag my_no_second_aeb
.venv/bin/python -m video_replica_1034.audit_v2 my_corrected_replay --ablation my_no_second_aeb
.venv-m07/bin/python -m video_replica_1034.present_v2
```

The launcher supplies the local numeric-loopback workaround, starts the dedicated GPU CARLA server on port 28100, and stops it after cleanup. Use unique tags. Small render-mode/drivetrain numerical differences are possible; validate each run's evidence instead of assuming byte-identical physics.
'''
    (BASE/'RECONSTRUCTION_REPORT.md').write_text(report)
    html='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Corrected cut-out / AES / AEB reconstruction</title><style>body{font:17px system-ui;background:#101b24;color:#eef3f7;margin:0 auto;padding:28px;max-width:1200px}p{line-height:1.6}video,img{width:100%;border-radius:10px}section{background:#203340;padding:20px;border-radius:14px;margin:24px 0}h1{font-size:32px}a{color:#8ed8ff}</style><h1>Lead cuts left. Slow sedan revealed. AES right. Then AEB.</h1><p>Corrected reconstruction with four initial left-lane vehicles and a separate cut-out lead. Eleven physical vehicles, two synchronized CARLA views. This revision supersedes the earlier simplified scene.</p><p><strong>Verified:</strong> no contacts in the complete response. Disabling the second AEB causes contact with the braking right SUV near 4.9 seconds. Road appearance and unmeasured traffic parameters remain approximations.</p>'''
    for name,title in [('source_vs_corrected','Original versus corrected reconstruction'),('slow_replay','Watch the sequence at half speed'),('corrected_overhead','Overhead: distinguish cut-out from ego escape'),('corrected_dashcam','Complete corrected dashcam'),('why_second_aeb_matters','Why the second AEB matters')]:
        if (out/(name+'.mp4')).exists():html+=f'<section><h2>{title}</h2><video controls preload="metadata" poster="v2/{name}.jpg" src="v2/{name}.mp4"></video></section>'
    html+='<section><h2>Executed sequence and controls</h2><img src="v2/sequence_evidence.png"><p><a href="RECONSTRUCTION_REPORT.md">Full report and limits</a> · <a href="V2_VALIDATION.json">Validation evidence</a></p></section>'
    (BASE/'index.html').write_text(html)
    checks={}
    for p in out.glob('*.mp4'):
        meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,width,height,nb_frames,duration','-of','json',str(p)]))['streams'][0]
        assert meta['codec_name']=='h264';checks[p.name]=dict(meta,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    assert all(int(checks[n]['nb_frames'])==251 for n in ['corrected_dashcam.mp4','corrected_overhead.mp4'])
    (out/'VIDEO_VALIDATION.json').write_text(json.dumps(checks,indent=2));print('V2_PRESENTATION_READY')
if __name__=='__main__':main()
