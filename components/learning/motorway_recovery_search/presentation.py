"""Evidence-linked native-video HUDs, synchronized gallery and research figures."""
import json,math,subprocess,html,shutil
from pathlib import Path
import numpy as np
from .common import ROOT,BASE,G,write,open_trace
def media_jobs():
 jobs=json.loads((ROOT/'configs/mission13/media_jobs.json').read_text());extra=ROOT/'configs/mission13/gallery_replay_jobs.json'
 return jobs+(json.loads(extra.read_text()) if extra.exists() else [])
def rows(tag):return [json.loads(l) for l in open_trace(BASE/'runs'/tag/'trace.jsonl.gz')]
def ass_time(t):
 cs=round(t*100);return '%d:%02d:%02d.%02d'%(cs//360000,(cs//6000)%60,(cs//100)%60,cs%100)
def hud(tag):
 from shapely.geometry import Polygon
 p=BASE/'runs'/tag;r=rows(tag);lookup={x['post_frame']:x for x in r};frames=json.loads((p/'camera_frames.json').read_text());outcome=json.loads((p/'outcome.json').read_text());title=tag.replace('media_','').replace('_',' ')
 header='''[Script Info]
ScriptType: v4.00+
PlayResX: 2560
PlayResY: 1440
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,37,&H00FFFFFF,&H000000FF,&H60000000,&H90000000,0,0,0,0,100,100,0,0,3,10,0,7,28,28,28,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
 lines=[]
 for i,im in enumerate(frames['dashcam']):
  row=lookup[im['frame']];e=row['actors']['ego'];ax,ay=e['road_acceleration'][:2];cmd=row['applied']['ego'];request=row['control_info']['ego'].get('request',{});ego=Polygon(e['body']);gaps={n:ego.distance(Polygon(row['actors'][n]['body'])) for n in ['revealed_slow_sedan','right_lead_suv']};t=im['time_s'];text=(f'E13 | {title} | episode result: {outcome["status"]}'+r'\N'+f't={t:05.2f}s   {e["speed_mps"]*3.6:05.1f} km/h   ax={ax/G:+.3f}g   ay={ay/G:+.3f}g   combined={math.hypot(ax,ay)/G:.3f}g'+r'\N'+f'body clearance: centre {gaps["revealed_slow_sedan"]:.2f}m | right SUV {gaps["right_lead_suv"]:.2f}m'+r'\N'+f'request ax={request.get("ax",0.):+.2f}m/s² | applied throttle={cmd["throttle"]:.2f} brake={cmd["brake"]:.2f} steer={cmd["steer"]:+.3f} | {request.get("phase","held entry command")}')
  lines.append('Dialogue: 0,%s,%s,Default,,0,0,0,,%s'%(ass_time(i/25.),ass_time((i+1)/25.),text))
 (p/'hud.ass').write_text(header+'\n'.join(lines)+'\n')
 for view in ['dashcam','overhead']:
  dest=p/(view+'_hud.mp4')
  if not dest.exists():subprocess.run(['ffmpeg','-y','-loglevel','error','-i',view+'.mp4','-vf','subtitles=hud.ass','-c:v','libx264','-threads','3','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',dest.name],cwd=str(p),check=True)
 write(p/'media_validation.json',dict(cameras=list(frames),frames={k:len(v) for k,v in frames.items()},exact_physics_frame_match=True,duration_s=len(frames['dashcam'])/25.,state_source='actual post-tick raw road-plane measurement; no smoothing or synthesized motion',outcome=outcome['status']))
 print('HUD',tag,flush=True)

def figures():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 p=BASE/'figures';p.mkdir(exist_ok=True);tags=['world_q10_1','search_pilot14_01','search_pilot14_03','search_pilot14_02'];labels=['Strongest braking','Optimized follow','Optimized brake then right','Contact-free cap refutation'];fig,axes=plt.subplots(1,4,figsize=(15,3.8),constrained_layout=True)
 theta=np.linspace(np.arccos(.5),2*np.pi-np.arccos(.5),400);bx=np.r_[np.cos(theta),.5];by=np.r_[np.sin(theta),np.sin(theta[0])]
 for ax,tag,label in zip(axes,tags,labels):
  data=rows(tag);xy=np.array([r['actors']['ego']['road_acceleration'][:2] for r in data])/G;bad=(xy[:,0]<-1)|(xy[:,0]>.5)|(abs(xy[:,1])>1)|(np.linalg.norm(xy,axis=1)>1)
  ax.fill(bx,by,color='#e7f1e9');ax.plot(bx,by,color='#377343',lw=1);ax.scatter(xy[~bad,0],xy[~bad,1],s=3,c=np.arange(len(xy))[~bad],cmap='viridis',alpha=.65);ax.scatter(xy[bad,0],xy[bad,1],s=12,c='#c93636',zorder=4);ax.set_title(label+'\n%d raw cap exceedances'%bad.sum(),fontsize=10);ax.set(xlabel='Longitudinal acceleration / g',ylabel='Lateral acceleration / g',xlim=(-1.2,.65),ylim=(-1.1,1.1));ax.set_aspect('equal');ax.grid(alpha=.2)
 fig.suptitle('Actual road-plane motion — requests are not acceptance evidence',fontsize=14);fig.savefig(p/'measured_envelope.png',dpi=200);fig.savefig(p/'measured_envelope.pdf');plt.close(fig)
 fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
 for tag,label in zip(tags[:3],labels[:3]):
  data=rows(tag);t=[r['post_time_s'] for r in data];axes[0].plot(t,[r['actors']['ego']['speed_mps']*3.6 for r in data],label=label);axes[1].plot(t,[r['actors']['ego']['d_m'] for r in data]);axes[2].plot(t,[math.hypot(*r['actors']['ego']['road_acceleration'][:2])/G for r in data])
 axes[0].set_ylabel('Speed (km/h)');axes[0].legend();axes[1].set_ylabel('Lateral position (m)');axes[2].set(ylabel='Combined acceleration / g',xlabel='Absolute episode time (s)');axes[2].axhline(1,c='red',ls='--')
 for ax in axes:ax.grid(alpha=.2)
 fig.savefig(p/'distinct_verified_behaviors.png',dpi=180);fig.savefig(p/'distinct_verified_behaviors.pdf');plt.close(fig)

def gallery():
 p=BASE/'gallery';p.mkdir(exist_ok=True);cards=[];runs=[]
 source=ROOT/'reports/video_replica_1034/v6/preview_1080p.mp4';cards.append(('Original v6 reference — 10 s; outside new envelope',str(Path('../../video_replica_1034/v6/preview_1080p.mp4')),'SOURCE RECONSTRUCTION'))
 for job in media_jobs():
  tag=job['tag'];rp=BASE/'runs'/tag
  if not (rp/'dashcam_hud.mp4').exists():continue
  o=json.loads((rp/'outcome.json').read_text());title=tag.replace('media_','').replace('_',' ')
  if job.get('source_live_run'):title+=' · independent replay of recorded proposal'
  cards.append((title,'../runs/'+tag+'/dashcam_hud.mp4',o['status']));runs.append(tag)
 cards_html=''
 for title,url,status in cards:
  selector=(' <label>View <select><option value="'+html.escape(url)+'">Dashcam</option><option value="'+html.escape(url.replace('dashcam_hud','overhead_hud'))+'">Overhead</option></select></label>') if 'dashcam_hud' in url else ''
  cards_html+='<article><h2>'+html.escape(title)+'</h2><span>'+html.escape(status)+'</span>'+selector+'<video controls muted preload="metadata" src="'+html.escape(url)+'"></video></article>'
 page='''<!doctype html><html><meta charset="utf-8"><title>Mission 13 — Measured recovery</title><style>body{margin:0;background:#10191f;color:#eaf1f4;font:16px system-ui}header,main{max-width:1500px;margin:auto;padding:24px}h1{font-size:32px;margin:0 0 8px}p{max-width:1000px;line-height:1.55;color:#b9cbd5}button,input{font:inherit;margin:6px;padding:8px}section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}article{background:#1c2b34;padding:14px;border-radius:12px}h2{font-size:18px}span{font-size:12px;color:#9dcbb9}video{width:100%;margin-top:12px}img{max-width:100%;background:white}a{color:#92c9ef}@media(max-width:900px){section{grid-template-columns:1fr}}</style><header><h1>Mission 13 · Measured recovery</h1><p>Original reconstruction and separately versioned E13 research executions. E13 checks the complete 20-second episode, including the final three-second continuation. Raw measured acceleration determines the label. A contact-free video can still be a refutation.</p><p><a href="../source/original_dashcam.mp4">Open the supplied real dashcam video</a> — separate source footage, not synchronized to E13 or used as telemetry.</p><button id="play">Play together</button><button id="pause">Pause</button><label>Episode time <input id="seek" type="range" min="0" max="20" step="0.02" value="0"><output id="time">0.00 s</output></label><p>The source reference ends at 10 seconds and stays paused thereafter. Its old timing/HUD convention differs by one physics sample. E13 cameras have exact recorded frame correspondence; their first image is the 0.02-second post-tick sample.</p></header><main><section>'''+cards_html+'''</section><h2>Measured envelope and distinct supported behaviors</h2><img src="../figures/measured_envelope.png"><img src="../figures/distinct_verified_behaviors.png"><h2>History and teacher qualification</h2><img src="../figures/history_qualification.png"><h2>Numerical qualification</h2><img src="../figures/numerical_sensitivity.png"><p><a href="../RESEARCH_DECISION.md">Research decision</a> · <a href="../SEARCH_RESULTS.md">Search results</a> · <a href="../LEARNED_PROPOSAL_RESULTS.md">Learned proposal results</a> · <a href="../all_runs.csv">All run outcomes</a></p></main><script>const videos=[...document.querySelectorAll('video')],seek=document.querySelector('#seek'),out=document.querySelector('#time');let playing=false,t=0,last=0;function update(){out.value=t.toFixed(2)+' s';seek.value=t;videos.forEach((v,i)=>{let target=Math.max(0,t-(i===0?0:.02));if(Number.isFinite(v.duration)){target=Math.min(target,v.duration);if(Math.abs(v.currentTime-target)>.09)v.currentTime=target;if(playing&&target<v.duration-.02)v.play().catch(()=>{});else v.pause();}})}document.querySelectorAll('article select').forEach(s=>s.onchange=()=>{const v=s.closest('article').querySelector('video');v.src=s.value;v.onloadedmetadata=update;v.load()});document.querySelector('#play').onclick=()=>{playing=true;last=performance.now();update()};document.querySelector('#pause').onclick=()=>{playing=false;update()};seek.oninput=()=>{t=+seek.value;update()};function tick(now){if(playing){t=Math.min(20,t+(now-last)/1000);if(t===20)playing=false;update()}last=now;requestAnimationFrame(tick)}requestAnimationFrame(tick);</script></html>'''
 if (BASE/'figures/matched_comparison.png').exists():page=page.replace('</main>','<h2>Completed held-out comparison</h2><img src="../figures/matched_comparison.png"><img src="../figures/cost_and_attribution.png"></main>')
 (p/'index.html').write_text(page);write(p/'manifest.json',dict(original_source=str(source.relative_to(ROOT)),e13_runs=runs,alignment='Absolute episode clock; E13 first displayed frame .02 s; original source stops after 10 s',not_synthetic=True));print('GALLERY',p,flush=True)
if __name__=='__main__':
 import sys
 if len(sys.argv)>1 and sys.argv[1]=='--figures':figures()
 else:
  for j in media_jobs():
   if (BASE/'runs'/j['tag']/'camera_frames.json').exists():hud(j['tag'])
  figures();gallery()
