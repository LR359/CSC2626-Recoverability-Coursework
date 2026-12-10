"""Scored CARLA gallery for every semantic variant, with permitted-observation panels."""
import json,copy,subprocess,html
from pathlib import Path
from .common import BASE,read,write
TITLES={
 'SF01_A':'Passing an obstruction with oncoming traffic','SF01_B':'Waiting for a passing opportunity','SF01_C':'Choosing when to pass','SF01_D':'Aborting or completing a pass','SF01_E':'A threat in the return lane',
 'SF02_A':'An ordinary lane-ending merge','SF02_B':'Slowing to merge behind traffic','SF02_C':'A closing gap and an abort option','SF02_D':'Commitment near the lane end','SF02_E':'Uncertainty about another driver yielding',
 'SF03_A':'A visible vehicle at a crossing','SF03_B':'A potential hazard hidden by a van','SF03_C':'Creeping forward to improve visibility','SF03_D':'Delayed observations and commands','SF03_E':'Remembering a vehicle after it disappears',
 'SF04_A':'A junction with a clear exit','SF04_B':'A clear first gap and a blocked exit','SF04_C':'Waiting for the downstream queue to clear','SF04_D':'A second conflict after junction entry','SF04_E':'Protected waiting at a blocked junction'}
POLICY_NAMES=['Protected wait','Proceed through the complete maneuver','Wait, then proceed','Observe before committing','Abort if the observed guard requires it','Creep to the observation line']
def plan():
 from .dataset import load_items
 m=read(BASE/'acquisition_manifest.json');items={x['id']:x for x in load_items(('TEST',))};parents={p['id']:p for p in m['parents']};clips=[]
 for family in ['SF01','SF02','SF03','SF04']:
  for variant in 'ABCDE':
   pid=next(pid for pid in m['live'] if parents[pid]['family']==family and parents[pid]['variant']==variant);x=items[pid];bad=[i for i,s in enumerate(x['statuses']) if s=='REFUTED'];good=[i for i,s in enumerate(x['statuses']) if s=='SUPPORTED']
   if variant in 'BDE' and bad:pi=max(bad,key=lambda i:x['progress'][i]);purpose='Measured counterexample'
   elif good:pi=max(good,key=lambda i:x['progress'][i]);purpose='Supported progress witness'
   else:pi=0;purpose='Unresolved or empty-library example'
   clips.append(dict(id=family+'_'+variant,parent=parents[pid],policy=int(pi),purpose=purpose))
  pid=next(pid for pid in m['live'] if parents[pid]['family']==family);clips.append(dict(id=family+'_protected_wait',parent=parents[pid],policy=0,purpose='Protected-wait control; progress shown separately'))
  live=read(BASE/'live_plan.json');pid=next(pid for pid in live['event_parents'] if parents[pid]['family']==family);spec=next(s for s in live['systems'] if s['name']=='student_REFERENCE_seed0');clips.append(dict(id=family+'_event_student',parent=parents[pid],policy=0,system=spec,purpose='Reference student making repeated observation-triggered decisions'))
 write(BASE/'gallery_plan.json',dict(clips=clips,selection='One preselected test parent for each variant; alternate supported-progress and valid counterexamples using frozen independent evidence, plus four wait controls. These are audit recordings, not a random performance sample.'))
def capture(worker,family):
 from .runner import run
 from .evidence_v2 import rescore
 from .audit import compare_initial
 from .evidence import aggregate
 sites={s['id']:s for s in read(BASE/'site_candidates.json')};out=BASE/'gallery';out.mkdir(exist_ok=True)
 for clip in read(BASE/'gallery_plan.json')['clips']:
  p=clip['parent']
  if p['family']!=family:continue
  path=out/(clip['id']+'.json');g=read(path) if path.exists() else dict(clip=clip,records=[],complete=False)
  if g['complete']:continue
  for world in p['worlds']:
   if any(r['world']==world for r in g['records']):continue
   if 'system' in clip:
    from .live import run_system
    r=run_system(clip['system'],p,sites[p['site_id']],world,worker,event=True,capture=True)
   else:
    from .isolated_live import execute
    r=execute(dict(_execution_mode='reference',parent=p,site=sites[p['site_id']],policy_index=clip['policy'],world_mode=world,worker=worker,capture=True,kind='live_and_latency'))
   write(Path(r['run'])/'evidence_v2.json',r);g['records'].append(r);write(path,g)
  g['initial_audit']=compare_initial([r['run'] for r in g['records']]);g['robust_status']=aggregate(p['worlds'],g['records']) if g['initial_audit']['match'] else 'UNRESOLVED';g['complete']=True;write(path,g);print('RECORDED',clip['id'],len(g['records']),flush=True)
def build():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 import numpy as np
 from matplotlib.patches import Polygon as Patch
 from .audit import rows
 from .geometry import Route
 out=BASE/'gallery';cards=[]
 for clip in read(BASE/'gallery_plan.json')['clips']:
  g=read(out/(clip['id']+'.json'));parts=[]
  for r in g['records']:
   run=Path(r['run']);tr=list(rows(run));p=read(run/'request.json')['definition']['public'];first=r['first_violation'];event_time=min(first.values()) if first else r['events'].get('first_conflict_cleared',10);event_time=max(0,min(p['horizon_s']-1,event_time));index=min(range(len(tr)),key=lambda i:abs(tr[i]['time_s']-event_time));t=tr[index];thumb=out/(r['attempt']+'_camera.jpg');subprocess.run(['ffmpeg','-loglevel','error','-y','-ss',str(event_time+2),'-i',str(run/'carla_rgb.mp4'),'-frames:v','1',str(thumb)],check=True)
   fig,axes=plt.subplots(1,3,figsize=(15,4.6));ax=axes[0]
   for key,width in [('ego_route',p['road_width']),('cross_route',p['other_width'])]:
    road=Route(p[key]).corridor(width);x,y=road.exterior.xy;ax.fill(x,y,color='#dfe5e9')
   ax.plot([z['ego']['position'][0] for z in tr],[z['ego']['position'][1] for z in tr],color='#007d8c',label='Executed ego path')
   decisions=read(run/'decisions.json');byframe={z['frame']:z for z in tr}
   for number,decision in enumerate(decisions):
    z=byframe[decision['frame']];ax.scatter(*z['ego']['position'][:2],color='#7b3d98',s=18,label='Decision point' if number==0 else None);ax.annotate(str(number),z['ego']['position'][:2],fontsize=8)
   for a in t['actors']+t['static']:ax.add_patch(Patch(a['body'],facecolor='#d46a43',alpha=.65))
   ax.add_patch(Patch(t['ego']['body'],facecolor='#007d8c'));ax.set_aspect('equal');ax.set_title('Measured road and physical trajectory');ax.legend(fontsize=8)
   packet=next((z['observation'] for z in tr if z['frame']==t['delivered_capture_frame']),t['observation']);ax=axes[1];origin=packet['ego']['position'];ax.scatter(0,0,color='#007d8c',s=70,label='Measured ego')
   for a in packet['objects']:ax.scatter(a['position'][0]-origin[0],a['position'][1]-origin[1],color='#d46a43',s=40)
   ax.set_aspect('equal');ax.set_xlabel('Relative x (m)');ax.set_ylabel('Relative y (m)');ax.set_title('Delivered objects only | capture %.2f s'%packet['elapsed']);ax.grid(alpha=.25)
   ax=axes[2];scored=[z for z in tr if z['evidence']]
   for key,scale in [('clearance',.3),('road',.5),('operating',8.),('authority',15.)]:ax.plot([z['time_s'] for z in scored],[max(-3,min(3,z['evidence']['margins'][key]/scale)) for z in scored],label=key)
   ax.axhline(0,color='black',lw=.8);ax.axvspan(p['horizon_s']-4,p['horizon_s'],color='#007d8c',alpha=.12,label='Required final continuation');ax.set_xlabel('Time after query (s)');ax.set_ylabel('Normalized margin (display clipped)');ax.legend(fontsize=7);ax.set_title(r['status']+' | '+', '.join(r['terminal_modes'] or ['no final terminal']))
   for decision in decisions:ax.axvline((decision['frame']-40)*.05,color='#7b3d98',alpha=.35,lw=.7)
   fig.suptitle(clip['id']+' / '+r['world']+' / '+r['attempt']);fig.tight_layout();fig.savefig(out/(r['attempt']+'_audit.png'),dpi=140);plt.close(fig)
   timeline='; '.join('%d: %.2f s — %s → %s'%(n,(d['frame']-40)*.05,d['event'].replace('_',' '),POLICY_NAMES[d['choice']]) for n,d in enumerate(decisions)) or 'One complete controller selected at the starting query.'
   explanation={'SUPPORTED':'Passed the full recorded safety and final-continuation checks.','REFUTED':'A recorded constraint or final-continuation failure.','UNRESOLVED':'The evidence does not establish a pass or a valid refutation.'}[r['status']]
   parts.append('<div class="world"><h3>'+html.escape(r['world'])+' — '+r['status']+'</h3><p>'+explanation+'</p><video controls preload="none" poster="'+thumb.name+'" src="../runs/'+r['attempt']+'/carla_rgb.mp4"></video><p><a download href="../runs/'+r['attempt']+'/carla_rgb.mp4">Download this CARLA video</a> · <a href="../runs/'+r['attempt']+'/evidence_v2.json">Measurement record</a></p><p><a href="'+r['attempt']+'_audit.png" target="_blank">Open measurements at full size</a></p><a href="'+r['attempt']+'_audit.png" target="_blank"><img loading="lazy" src="'+r['attempt']+'_audit.png" alt="Measured topology, permitted objects and full-trajectory margins"></a><p><strong>Decisions:</strong> '+html.escape(timeline)+'</p><p>Fresh scored recording '+r['attempt']+'. Final net advance '+str(round(r['progress_m'],1))+' m. Final terminal: '+html.escape(', '.join(r['terminal_modes']) or 'not attained')+'.</p></div>')
  controller='Learned reference student — repeated decisions' if 'system' in clip else POLICY_NAMES[clip['policy']];title=TITLES.get(clip['id'],'Repeated student decisions' if 'system' in clip else 'Protected-wait control')
  cards.append('<section id="'+clip['id']+'"><h2>'+html.escape(title)+'</h2><p>'+clip['id']+' · '+html.escape(clip['purpose'])+'</p><p>'+html.escape(controller)+' · across the checked traffic behaviors: <strong>'+g['robust_status']+'</strong> · '+html.escape(clip['parent']['site_id'])+'</p>'+''.join(parts)+'</section>')
 page='''<!doctype html><html><head><meta charset="utf-8"><title>Mission 06 — CARLA recovery gallery</title><style>body{font:16px system-ui;background:#f4f6f7;color:#182c35;margin:0}header,main{max-width:1200px;margin:auto;padding:28px}header{background:#123e49;color:white;max-width:none}header>div{max-width:1200px;margin:auto}section{background:white;border-radius:12px;margin:28px 0;padding:24px;box-shadow:0 2px 10px #0001}video{width:100%;max-width:960px;background:#111}img{width:100%;height:auto}h2{color:#006b79}.world{border-top:1px solid #ddd;padding-top:12px;margin-top:20px}nav a{color:white;display:inline-block;margin:6px 14px 6px 0}p{line-height:1.6}</style></head><body><header><div><h1>Mission 06: traffic recovery in CARLA</h1><p>All 20 semantic variants, with successful maneuvers, counterexamples and protected-wait controls. These selected recordings illustrate the evidence; performance estimates are in the research report.</p><p>The camera is an audit view. Policies receive structured, geometry-based observations, shown separately. Support applies only to the configured policy, finite compatible worlds and checked horizon.</p><nav>'''+''.join('<a href="#'+c['id']+'">'+c['id']+'</a>' for c in read(BASE/'gallery_plan.json')['clips'])+'''</nav></div></header><main>'''+''.join(cards)+'''</main></body></html>'''
 (out/'index.html').write_text(page);write(out/'manifest.json',dict(cards=len(cards),world_recordings=sum(len(read(out/(c['id']+'.json'))['records']) for c in read(BASE/'gallery_plan.json')['clips']),video_kind='Fresh scored CARLA recordings; raw frames aligned to evaluator frames; no AI-generated scenes.'))
if __name__=='__main__':
 import sys
 if sys.argv[1]=='plan':plan()
 elif sys.argv[1]=='capture':capture(int(sys.argv[2]),sys.argv[3])
 else:build()
