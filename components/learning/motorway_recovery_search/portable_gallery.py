"""Build a self-contained, file://-compatible team presentation. No server needed."""
import hashlib, html, json, os, re, shutil, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'reports/mission13'
OUT = ROOT / 'artifacts/mission13/team_presentation'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def inline(s):
    s = html.escape(s)
    s = re.sub(r'`([^`]+)`', r'<code>\1</code>', s)
    return re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', s)

def markdown(text):
    """Small local renderer for the reports' headings, tables, lists and prose."""
    result = []; paragraph = []; table = []; listing = []; code = None
    def flush():
        if paragraph: result.append('<p>' + inline(' '.join(paragraph)) + '</p>'); paragraph.clear()
        if table:
            rows = [r for r in table if not re.fullmatch(r'[\s|:\-]+', r)]
            result.append('<div class="table"><table>')
            for i, row in enumerate(rows):
                cell = 'th' if i == 0 else 'td'
                result.append('<tr>' + ''.join('<'+cell+'>'+inline(v.strip())+'</'+cell+'>' for v in row.strip('|').split('|')) + '</tr>')
            result.append('</table></div>'); table.clear()
        if listing: result.append('<ul>'+''.join('<li>'+inline(v)+'</li>' for v in listing)+'</ul>'); listing.clear()
    for line in text.splitlines():
        if line.startswith('```'):
            if code is None: flush(); code = []
            else: result.append('<pre>'+html.escape('\n'.join(code))+'</pre>'); code = None
        elif code is not None: code.append(line)
        elif not line.strip(): flush()
        elif line.startswith('#'):
            flush(); n = min(6, len(line)-len(line.lstrip('#'))); result.append('<h%d>%s</h%d>' % (n, inline(line[n:].strip()), n))
        elif line.startswith('|'):
            if paragraph or listing: flush()
            table.append(line)
        elif line.startswith('- '):
            if paragraph or table: flush()
            listing.append(line[2:])
        else:
            if table or listing: flush()
            paragraph.append(line)
    flush(); return '\n'.join(result)

STYLE = '''
:root{color-scheme:dark;--bg:#10191f;--card:#1a2933;--muted:#b7c8d3;--line:#344a58;--accent:#89d4bf}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#edf3f6;font:16px/1.6 system-ui,-apple-system,Segoe UI,sans-serif}
main,header,nav{max-width:1440px;margin:auto;padding:24px}header{padding-top:48px}h1{font-size:clamp(30px,4vw,52px);line-height:1.1;letter-spacing:-.03em;margin:12px 0 20px}h2{line-height:1.25}h3{margin-bottom:8px}
p{max-width:1050px}a{color:#9bd8ed}nav{display:flex;gap:22px;flex-wrap:wrap;border-block:1px solid var(--line);padding-block:14px}section{margin-bottom:48px}.eyebrow{color:var(--accent);font-weight:700;letter-spacing:.14em;text-transform:uppercase;font-size:12px}.muted,small{color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.stat,.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px}.stat b{display:block;font-size:28px;color:var(--accent)}
video{display:block;width:100%;background:#080c10;border-radius:8px;margin:14px 0}label{display:block;font-size:14px;color:var(--muted);margin:8px 0}select,button,input{font:inherit}select,button{background:#253d4b;color:white;border:1px solid #547182;border-radius:6px;padding:9px;max-width:100%}select{width:100%}button{cursor:pointer}button:hover{background:#345366}button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid var(--accent)}
.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;background:var(--card);padding:16px;border-radius:10px;margin:18px 0}.controls input{min-width:180px;flex:1}.badge{display:inline-block;padding:3px 9px;font-weight:700;font-size:12px;border-radius:5px;background:#345a4d}.badge.bad{background:#6d3839}.badge.source{background:#465568}.evidence{font-size:14px;color:var(--muted);min-height:90px}.charts img{width:100%;background:white;border-radius:8px;margin-top:12px}.reports{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}.reports a{display:block;padding:14px;background:var(--card);border:1px solid var(--line);border-radius:8px;text-decoration:none}.table{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid var(--line);padding:8px;text-align:left}code{overflow-wrap:anywhere;color:#b8e5db}pre{white-space:pre-wrap;background:var(--card);padding:16px}details{background:var(--card);padding:16px;border-radius:10px}summary{cursor:pointer;font-weight:700}.notice{border-left:3px solid #d9b56a;padding-left:16px}footer{color:var(--muted);border-top:1px solid var(--line);padding:22px 0} @media(max-width:850px){.grid,.reports{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}header,main,nav{padding-inline:16px}}
'''

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    def copy(source, relative):
        dest = OUT / relative; dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            if digest(dest) == digest(source): return
            dest.unlink()
        # Hard links avoid duplicating the native recordings locally. The ZIP
        # below embeds their actual bytes, so it has no external dependencies.
        try: os.link(str(source.resolve()), str(dest))
        except OSError: shutil.copy2(str(source), str(dest))
    titles = {
        'media_anchor_B': ('Strongest braking', 'Supported protected braking response in the E13 anchor.'),
        'media_filtered_V6': ('Filtered legacy response', 'Applying the shared filter to the legacy response still fails the complete E13 contract.'),
        'media_search_follow': ('Adaptive following', 'Supported following response selected by the exposed-anchor search.'),
        'media_search_staged_right': ('Brake, then evade right', 'Supported staged brake/right response, including the secondary continuation.'),
        'media_search_cap_failure': ('Contact-free envelope failure', 'No ego contact, but measured acceleration exceeds the cap. This is a failed recovery.'),
        'media_learned_left_failure': ('Learned left-evasion failure', 'Independent camera replay of a recorded learned proposal. Both the original live run and this replay collide with the left SUV; this is not footage of the original live execution.')}
    jobs = json.loads((ROOT/'configs/mission13/media_jobs.json').read_text()) + json.loads((ROOT/'configs/mission13/gallery_replay_jobs.json').read_text())
    runs = []
    for job in jobs:
        tag = job['tag']; outcome = json.loads((BASE/'runs'/tag/'outcome.json').read_text()); title, note = titles[tag]
        paths = {}
        for view in ['dashcam', 'overhead']:
            relative = 'media/'+tag+'_'+view+'.mp4'; copy(BASE/'runs'/tag/(view+'_hud.mp4'), relative); paths[view] = relative
        copy(BASE/'runs'/tag/'outcome.json', 'evidence/'+tag+'.json')
        runs.append(dict(id=tag,title=title,note=note,status=outcome['status'],views=paths,offset=.02,duration=20,margins=outcome['margins'],evidence='evidence/'+tag+'.json'))
    copy(ROOT/'reports/video_replica_1034/v6/preview_1080p.mp4','media/v6_reference.mp4')
    copy(BASE/'source/original_dashcam.mp4','media/original_dashcam.mp4')
    runs.append(dict(id='v6_reference',title='Preserved v6 reconstruction',status='SOURCE REFERENCE',note='Preserved ten-second reconstruction; outside the new envelope. It is separate from both the real dashcam footage and the E13 experiment.',views={'dashcam':'media/v6_reference.mp4'},offset=0,duration=10,margins=None,evidence=None))
    report_names = ['RESEARCH_DECISION','SOURCE_AND_CONTRACT_AUDIT','PHYSICS_QUALIFICATION','SCENARIO_AND_OBSERVATION_CONTRACT','SEARCH_RESULTS','LEARNED_PROPOSAL_RESULTS','ACCEPTANCE_MATRIX']
    report_links = []
    for name in report_names:
        source = BASE/(name+'.md'); title = source.read_text().splitlines()[0].lstrip('# ')
        body = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(title)+'</title><style>'+STYLE+'</style></head><body><main><a href="../index.html">← Back to presentation</a>'+markdown(source.read_text())+'<footer>Technical evidence filenames in the text refer to the full research release. This presentation includes the six displayed run outcomes and the all-run outcome table.</footer></main></body></html>'
        (OUT/'reports').mkdir(exist_ok=True); (OUT/'reports'/(name+'.html')).write_text(body)
        report_links.append('<a href="reports/'+name+'.html">'+html.escape(title.replace('Mission 13 — ',''))+' →</a>')
    copy(BASE/'all_runs.csv','evidence/all_runs.csv')
    copy(ROOT/'artifacts/mission13/final_release_verification.json','evidence/research_release_verification.json')
    for p in (BASE/'figures').glob('*.png'): copy(p,'figures/'+p.name)
    charts = [('measured_envelope','Measured acceleration envelope'),('distinct_verified_behaviors','Distinct supported responses'),('matched_comparison','Held-out comparison'),('cost_and_attribution','Search cost and executed-controller attribution'),('history_qualification','History qualification'),('numerical_sensitivity','Numerical sensitivity')]
    panels = ''.join('<article class="card" id="panel'+str(i)+'"><label>Scenario<select class="scenario" aria-label="Scenario '+str(i+1)+'"></select></label><label>Camera<select class="camera" aria-label="Camera '+str(i+1)+'"><option value="dashcam">Dashcam</option><option value="overhead">Overhead</option></select></label><span class="badge"></span><video controls playsinline muted preload="metadata" aria-label="Scenario video '+str(i+1)+'"></video><div class="evidence"></div><a class="raw">Recorded outcome JSON</a></article>' for i in range(2))
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mission 13 · Recovery under a measured envelope</title><style>STYLE</style></head><body>
<header><div class="eyebrow">Recoverability research · Mission 13</div><h1>Recovery under a<br>measured vehicle envelope</h1><p>Complete CARLA responses to the motorway cut-out scenario: braking, evasive action, secondary hazards, and the final continuation. This portable presentation includes the native videos and executed findings.</p><p class="muted">Offline edition · Open this file after extracting the entire ZIP. No internet, installation, or server is needed.</p><div class="stats"><div class="stat"><b>4,422</b>Physical attempts</div><div class="stat"><b>128</b>Base lineages</div><div class="stat"><b>192</b>Required worlds</div><div class="stat"><b>12</b>Native CARLA views</div></div></header>
<nav><a href="#findings">Findings</a><a href="#compare">Compare videos</a><a href="#charts">Evidence charts</a><a href="#reports">Reports</a><a href="#source">Real dashcam</a></nav><main>
<section id="findings"><h2>What the study established</h2><div class="grid"><article class="card"><h3>The E13 anchor is recoverable</h3><p>Strongest braking, adaptive following, and a staged brake/right response each have complete checked witnesses under the declared measured envelope. All three anchor behaviors also passed independent 10 ms checks.</p></article><article class="card"><h3>No demonstrated warm-start advantage</h3><p>Ordinary search and learned warm-start search both achieved <strong>31.25%</strong> history-qualified offline support. The paired 95% interval spans −11.46 to +12.50 percentage points.</p></article></div><p>The learned proposal executed before the deadline in all 144 fresh world runs: <strong>143 passed the raw execution checks and one collided</strong>. Both search arms fell back to strongest braking in all 144 fresh runs per arm; those passes belong to the fallback system.</p><p class="notice">Scope matters: history matching withholds many otherwise physical passes. Only 57 of 72 broader fine-step confirmations retain their original classification. These are finite simulator results, not certification of the real dashcam event or general road safety. The acceptance matrix records 45 passed checks and seven explicit limitations.</p></section>
<section id="compare"><h2>Compare complete responses</h2><p>Choose two runs and switch between dashcam and overhead. The shared clock aligns episode time, not the onset of different maneuvers. E13 runs last 20 seconds; the preserved v6 reference ends at 10 seconds.</p><div class="controls"><button id="play">Play together</button><button id="pause">Pause</button><button id="restart">Restart</button><label for="seek">Episode time</label><input id="seek" type="range" min="0" max="20" step="0.02" value="0"><output id="clock" for="seek">0.00 s</output></div><p id="playback-status" role="status" class="muted">Two views play at once to keep laptop playback manageable. Each video also has native controls and fullscreen.</p><div class="grid">PANELS</div><p class="muted">The HUD reports the outcome of the complete episode; it is not an online prediction. E13's first camera sample is at 0.02 s. Original v6 uses its earlier timing convention. The learned-failure video is explicitly a separate replay.</p></section>
<section id="charts" class="charts"><h2>Measured evidence</h2>CHARTS</section>
<section id="reports"><h2>Read the results</h2><div class="reports">REPORTS<a href="evidence/all_runs.csv" download>All recorded run outcomes · CSV ↓</a></div><p class="muted">These HTML reports are included in full. The small JSON evidence files cover the displayed runs. The separate research analysis core contains code and selected full traces; this presentation ZIP focuses on offline viewing.</p></section>
<section id="source"><h2>The supplied real dashcam video</h2><p>Original source footage, separate from the CARLA reconstruction. It is not synchronized to the comparison clock and is not source-vehicle telemetry.</p><details><summary>Show original footage</summary><video controls playsinline preload="none" src="media/original_dashcam.mp4" aria-label="Original real dashcam footage"></video></details></section>
<footer>Mission 13 · Portable team presentation. All media files are included locally. See README.txt for opening instructions and MANIFEST.json for file checksums.</footer></main>
<script>
const runs=RUNS;
const panels=[...document.querySelectorAll('#compare article')],seek=document.querySelector('#seek'),clock=document.querySelector('#clock'),status=document.querySelector('#playback-status');
let time=0,playing=false,last=performance.now();
const states=panels.map((panel,i)=>{const state={panel,scenario:panel.querySelector('.scenario'),camera:panel.querySelector('.camera'),video:panel.querySelector('video'),run:runs[i===0?0:3]};runs.forEach(r=>state.scenario.add(new Option(r.title,r.id)));state.scenario.value=state.run.id;return state});
function align(force=false){seek.value=time;clock.value=time.toFixed(2)+' s';for(const s of states){const v=s.video;if(!Number.isFinite(v.duration))continue;const target=Math.min(v.duration,Math.max(0,time-s.run.offset));if(!v.seeking&&(force||Math.abs(v.currentTime-target)>.20))v.currentTime=target;if(playing&&target<v.duration-.03){if(v.paused)v.play().catch(()=>{status.textContent='Playback was blocked. Use the video play controls or press Play together again.'})}else v.pause()}}
function select(s){s.run=runs.find(r=>r.id===s.scenario.value);const camera=s.run.views[s.camera.value]?s.camera.value:'dashcam';s.camera.value=camera;s.camera.querySelector('option[value="overhead"]').disabled=!s.run.views.overhead;s.video.src=s.run.views[camera];s.video.load();const badge=s.panel.querySelector('.badge');badge.textContent=s.run.status;badge.className='badge '+(s.run.status==='REFUTED'?'bad':s.run.status==='SUPPORTED'?'':'source');let detail=s.run.note;if(s.run.margins){const m=s.run.margins;detail+=' Minimum margins: envelope '+m.envelope.toFixed(3)+' m/s²; body reserve '+m.clearance.toFixed(3)+' m; road reserve '+m.road.toFixed(3)+' m.'}s.panel.querySelector('.evidence').textContent=detail;const raw=s.panel.querySelector('.raw');raw.hidden=!s.run.evidence;if(s.run.evidence)raw.href=s.run.evidence}
for(const s of states){s.scenario.onchange=()=>select(s);s.camera.onchange=()=>select(s);s.video.onloadedmetadata=()=>align(true);s.video.onerror=()=>{status.textContent='A video could not load. Extract the entire ZIP first, then open index.html in Chrome or Edge. Keep the media folder beside it.'};select(s)}
document.querySelector('#play').onclick=()=>{if(time>=20)time=0;playing=true;last=performance.now();status.textContent='Playing both views on the shared episode clock.';align(true)};
document.querySelector('#pause').onclick=()=>{playing=false;align();status.textContent='Paused.'};document.querySelector('#restart').onclick=()=>{playing=false;time=0;align(true);status.textContent='Reset to episode start.'};seek.oninput=()=>{time=Number(seek.value);align(true)};
function tick(now){if(playing){time=Math.min(20,time+(now-last)/1000);if(time>=20){playing=false;status.textContent='Complete 20-second episode finished.'}align()}last=now;requestAnimationFrame(tick)}requestAnimationFrame(tick);
</script></body></html>'''
    page = page.replace('STYLE',STYLE).replace('PANELS',panels).replace('CHARTS',''.join('<details open><summary>'+label+'</summary><img loading="lazy" src="figures/'+name+'.png" alt="'+label+'"></details>' for name,label in charts)).replace('REPORTS',''.join(report_links)).replace('RUNS',json.dumps(runs).replace('<','\\u003c'))
    (OUT/'index.html').write_text(page)
    (OUT/'README.txt').write_text('MISSION 13 — OFFLINE TEAM PRESENTATION\n\n1. Download the ZIP.\n2. Extract ALL its contents (Windows: Extract All; macOS: double-click the ZIP).\n3. Open index.html in the extracted folder with Chrome, Edge, Firefox, or Safari.\n4. Use Compare videos to select runs, switch camera views, and play them together.\n\nDo not open the HTML while it is still inside the ZIP. Keep index.html and its media, figures, reports, and evidence folders together. No Python, CARLA, internet, or local web server is required. If playback is slow, pause the shared player and use one video at a time. The source dashcam plays independently.\n\nThe package includes 12 E13 native camera views, the preserved v6 preview, the real dashcam clip, charts, seven HTML reports, selected outcome JSON files, and the all-run CSV. It does not contain the complete raw-trace research archive.\n')
    manifest = {str(p.relative_to(OUT)):dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='MANIFEST.json'}
    (OUT/'MANIFEST.json').write_text(json.dumps(dict(format='mission13.offline-presentation.v1',entrypoint='index.html',requires_server=False,requires_internet=False,files=manifest),indent=2)+'\n')
    dest=ROOT/'artifacts/mission13/mission13_team_presentation.zip'
    with zipfile.ZipFile(dest,'w',allowZip64=True) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():z.write(p,str(p.relative_to(OUT)),compress_type=zipfile.ZIP_STORED if p.suffix=='.mp4' else zipfile.ZIP_DEFLATED)
    print(json.dumps(dict(zip=str(dest),bytes=dest.stat().st_size,sha256=digest(dest),files=len(manifest)+1,entrypoint=str(OUT/'index.html')),indent=2))

if __name__=='__main__':main()
