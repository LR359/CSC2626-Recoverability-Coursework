"""Portable evidence and demonstrations, each independently verified under 512 MB."""
import ast,hashlib,html,json,shutil,subprocess,tempfile,zipfile
from pathlib import Path
from .common import ROOT,BASE,CONFIG,read,write,sha,immutable

def figure(result):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    cfg=read(CONFIG);arms=cfg['learning']['arms'];means=[]
    for arm in arms:
        values=[result['prediction']['%s_seed%d'%(arm,z)]['confirmation']['post_action']['group_macro_mae'] for z in cfg['learning']['seeds']]
        means.append(float(np.mean(values)) if all(x is not None for x in values) else float('nan'))
    fig,axes=plt.subplots(2,2,figsize=(16,11),layout='constrained')
    labels=['Direct','CV / clock','Causal equal-label','Full profile','No terminal target']
    axes[0,0].barh(labels,means,color=['#64748b','#94a3b8','#2563eb','#0d9488','#d97706'])
    axes[0,0].invert_yaxis();axes[0,0].set_xlabel('Margin MAE (lower is better)');axes[0,0].set_title('Original-cue forecasts at post-action states\nMean over three seeds')
    comparisons=list(result['paired_post_action_mae'].items())
    for i,(_,r) in enumerate(comparisons):
        if r['mean'] is not None:
            lo,hi=r['interval'];axes[0,1].plot([lo,hi],[i,i],color='#2563eb',linewidth=3);axes[0,1].plot(r['mean'],i,'o',color='#0f172a')
    axes[0,1].set_yticks(range(4),['Causal − direct','Causal − CV','Full − equal-label','No terminal − equal-label'])
    axes[0,1].invert_yaxis();axes[0,1].axvline(0,color='#64748b',linestyle='--');axes[0,1].set_xlabel('Paired MAE difference; negative favors first model');axes[0,1].set_title('95% grouped bootstrap intervals\nSix base groups; siblings and seeds clustered')
    summary=result['physical']['summary'];names=list(summary);pretty=[n.replace('_',' ') for n in names]
    vals=[100*summary[n]['supported']/summary[n]['assigned'] for n in names]
    axes[1,0].barh(pretty,vals,color='#2563eb');axes[1,0].invert_yaxis();axes[1,0].set_xlim(0,112)
    for i,n in enumerate(names):axes[1,0].text(vals[i]+1,i,'%d/%d'%(summary[n]['supported'],summary[n]['assigned']),va='center',fontsize=9)
    axes[1,0].set_xlabel('Qualified supported physical executions (%)');axes[1,0].set_title('Actual continuation policies: support and coverage')
    progresses=[summary[n]['supported_progress_mean_m'] if summary[n]['supported_progress_mean_m'] is not None else np.nan for n in names]
    axes[1,1].barh(pretty,progresses,color='#0d9488');axes[1,1].invert_yaxis();axes[1,1].set_xlabel('Mean progress among supported executions (m)');axes[1,1].set_title('Progress must be read with support counts at left')
    fig.suptitle('Mission 17 — recovery after an applied action',fontsize=18)
    fig.savefig(BASE/'SUMMARY.png',dpi=160);fig.savefig(BASE/'SUMMARY.svg');plt.close(fig)
    profiles=read(BASE/'confirmation_data.json')['profiles'];paired={}
    for p in profiles:paired.setdefault((p['context'],p['plan_index']),{})[p['condition']]=p
    keys=sorted(paired);matrices=[[],[],[]];rowlabels=[]
    for context,pi in keys:
        ends=paired[(context,pi)];rowlabels.append(context.replace('m17_','')+' / p'+str(pi))
        for col,condition in enumerate(['early','post_action']):
            p=ends[condition];matrices[col].append([0 if not m else (2 if y>=0 else 1) for m,y in zip(p['mask'],p['targets'])])
        p=ends['post_action'];pred=read(BASE/'prospective'/p['id']/'cue_predictions.json')['models']['equal_label_causal_seed17']['margin']
        matrices[2].append([2 if v>=0 else 1 for v in pred])
    fig,axs=plt.subplots(1,3,figsize=(13,14),layout='constrained',sharey=True)
    for i,ax in enumerate(axs):
        ax.imshow(matrices[i],aspect='auto',vmin=0,vmax=2,cmap=ListedColormap(['#94a3b8','#e76f51','#2a9d8f']))
        ax.set_xticks(range(6),cfg['actions'],rotation=55,ha='right');ax.set_yticks(range(len(keys)),rowlabels,fontsize=8)
        ax.set_title(['Earlier reference','Post-action reference','Original-cue forecast\nEqual-label, fixed seed 17'][i]);ax.set_xticks(np.arange(-.5,6,1),minor=True);ax.set_yticks(np.arange(-.5,len(keys),1),minor=True);ax.grid(which='minor',color='white',linewidth=.4);ax.tick_params(which='minor',length=0)
    fig.suptitle('Confirmation recovery profiles: green supported / orange refuted / gray unresolved\nAll 36 paired states; predicted sign is not physical verification',fontsize=14)
    fig.savefig(BASE/'SUPPORT_PROFILES.png',dpi=160);fig.savefig(BASE/'SUPPORT_PROFILES.svg');plt.close(fig)


def verify_zip(path):
    with tempfile.TemporaryDirectory(prefix='m17-package-') as tmp:
        target=Path(tmp)
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
            z.extractall(target)
        manifest=read(target/'MANIFEST.json')
        for name,digest in manifest.items():assert sha(target/name)==digest,name
        assert path.stat().st_size<512_000_000
        if (target/'verify.py').exists():subprocess.run(['python3',str(target/'verify.py')],cwd=target,check=True)
    return dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path),files=len(manifest),clean_extraction=True)

def zip_folder(folder,path):
    files=[p for p in folder.rglob('*') if p.is_file() and p.name!='MANIFEST.json']
    write(folder/'MANIFEST.json',{str(p.relative_to(folder)):sha(p) for p in sorted(files)})
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file():z.write(p,str(p.relative_to(folder)))
    return verify_zip(path)

def main():
    result=read(BASE/'RESULTS.json');assert result['complete'] and result['scored_assignments']==1944
    media=read(BASE/'DEMO_VERIFICATION.json');assert media['complete']
    figure(result);output=BASE/'delivery';output.mkdir(exist_ok=True)
    review=output/'llm_review';demo=output/'portable_demo';assert not review.exists() and not demo.exists();review.mkdir();demo.mkdir()
    reports=[p for p in BASE.iterdir() if p.is_file() and p.suffix in ['.json','.jsonl','.md','.png','.svg','.npz']]
    for p in reports:
        if p.name in ['RELEASE.json']:continue
        dest=review/'reports'/p.name;dest.parent.mkdir(exist_ok=True);shutil.copy2(p,dest)
    for directory in ['models','students','prospective','diagnostics']:
        for p in (BASE/directory).rglob('*'):
            if not p.is_file() or p.suffix not in ['.json','.npz','.pt']:continue
            # Include original-cue inputs for independent causal forecast replay.
            # Later student histories already have compact arrays; avoid duplicate raw suffix-prefix inputs.
            if p.name=='decision_input.json':continue
            dest=review/'reports'/p.relative_to(BASE);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    sources=read(BASE/'REGISTRATION.json')['physical_sources'];sources.update(read(BASE/'LEARNING_FREEZE.json')['sources'])
    for p in (ROOT/'tests').glob('test_course_post_action*.py'):sources[str(p.relative_to(ROOT))]=sha(p)
    # Follow local absolute-import dependencies so the extracted source is not
    # missing helper packages merely because they were indirectly imported.
    examined=set();pending=[n for n in sources if n.endswith('.py')]
    while pending:
        name=pending.pop()
        if name in examined:continue
        examined.add(name)
        for node in ast.walk(ast.parse((ROOT/name).read_text())):
            imports=[a.name for a in node.names] if isinstance(node,ast.Import) else ([node.module] if isinstance(node,ast.ImportFrom) and node.level==0 and node.module else [])
            for module in imports:
                local=ROOT/module.split('.')[0]
                if local.is_dir():
                    for dep in local.rglob('*.py'):
                        key=str(dep.relative_to(ROOT))
                        if key not in sources:sources[key]=sha(dep);pending.append(key)
    for folder in list((ROOT/'configs').glob('course*'))+[ROOT/'configs/mission13']:
        for dep in folder.rglob('*.json'):sources[str(dep.relative_to(ROOT))]=sha(dep)
    for name in sources:
        p=ROOT/name;dest=review/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    dest=review/'source'/CONFIG.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(CONFIG,dest)
    shutil.copytree(ROOT/'research/specifications/17_post_action_learning',review/'mission')
    for j in read(BASE/'JOBS.json')+read(BASE/'STUDENTS_JOBS.json'):
        path=BASE/'runs'/j['tag'];dest=review/'references'/j['tag'];dest.mkdir(parents=True)
        for name in ['reference.json','provenance.json','events.json','execution.json','job.json']:
            shutil.copy2(path/name,dest/name)
    (review/'README.md').write_text('# Mission 17 LLM review package\n\nStart with reports/FINDINGS.md and reports/RESULTS.json. The mission and review response explain the registered question.\n\nAll 1,944 scored executions, 15 predictor fits and 12 student fits are included as compact evidence. Full raw trajectories, simulator installations and trusted local controller pickle caches are excluded; their hashes and replay receipts are retained. Original-cue JSON inputs, compact history arrays, weights and local source dependencies are included for independent prediction inspection. The separate portable demo contains six predetermined illustrations.\n\nCheck causal prediction timing, independent-group uncertainty, fixed shortlist competitiveness, false admissions, missed options, raw versus checked drives, teacher checks and terminal-ablation label changes. No stochastic architecture or broad safety guarantee is claimed.\n\nRun python3 verify.py to verify archive integrity and assignment coverage without additional dependencies.\n')
    (review/'verify.py').write_text('''import hashlib,json,pathlib
root=pathlib.Path(__file__).resolve().parent
for name,digest in json.loads((root/'MANIFEST.json').read_text()).items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
r=json.loads((root/'reports/RESULTS.json').read_text())
assert r['complete'] and r['scored_assignments']==1944
assert len(list((root/'references').glob('*/reference.json')))==1944
print('Verified package integrity and all 1,944 scored references')
''')
    cases=[]
    for receipt in media['receipts']:
        folder=BASE/'runs'/receipt['tag'];key=receipt['tag'][5:];out=demo/'videos'/key;out.mkdir(parents=True)
        for view in ['dashcam','overhead','conflict']:shutil.copy2(folder/(view+'.mp4'),out/(view+'.mp4'))
        reference=read(folder/'reference.json');cases.append(dict(key=key,label=key.replace('_',' '),status=reference['status'],contact=reference['ego_contact'],progress_m=reference['progress_m'],repeat_pass=receipt['repeat_pass']))
    shutil.copy2(BASE/'SUMMARY.png',demo/'SUMMARY.png');shutil.copy2(BASE/'SUPPORT_PROFILES.png',demo/'SUPPORT_PROFILES.png');shutil.copy2(BASE/'FINDINGS.md',demo/'FINDINGS.md');shutil.copy2(BASE/'INTERPRETATION.md',demo/'INTERPRETATION.md');write(demo/'results.json',result)
    embedded=json.dumps(cases).replace('</','<\\/')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mission 17 — Recoverability</title>
<style>body{font:17px system-ui;background:#0f172a;color:#e2e8f0;margin:0}main{max-width:1150px;margin:auto;padding:28px}h1{font-size:32px}p{line-height:1.6}.card{background:#1e293b;border-radius:14px;padding:20px;margin:20px 0}select{font:inherit;max-width:100%;padding:10px;margin:6px 0}video,img{width:100%;border-radius:10px}small{color:#cbd5e1}.flow{display:flex;gap:12px;flex-wrap:wrap}.flow span{padding:12px;background:#334155;border-radius:8px}a{color:#93c5fd}</style>
<main><h1>Recovery after an applied action</h1><p>Can predicting the consequences of an initial response help preserve useful recovery options and choose a supported continuation?</p>
<div class="flow"><span>Original observations</span><span>Forecast recovery options</span><span>Check three choices</span><span>Teach a continuation policy</span><span>Execute and evaluate</span></div>
<div class="card"><strong>Completed experiment</strong><p>1,944 scored CARLA executions · 15 predictor fits · 12 student fits · 6 independent confirmation groups.</p><p>Forecasts start at the original cue. Students receive later observations. Checked policies use three simulation checks. Six predetermined demonstration reruns below are separate illustrations.</p><img src="SUMMARY.png" alt="Prediction error and physical support summary"></div>
<div class="card"><label for="case">Scenario and policy</label><br><select id="case"></select><br><label for="view">Camera</label><br><select id="view"><option>dashcam</option><option>overhead</option><option>conflict</option></select><p id="status"></p><video id="video" controls preload="metadata"></video><small>Native CARLA Epic, 1920 × 1080, complete 28-second runs. Failures are retained. The repeat-verification result is shown for each clip.</small></div>
<div class="card"><strong>Interpretation</strong><p>Compare support, contacts and progress together. These results concern one motorway family, two prescribed initial responses and six possible continuations. They do not establish a general safety guarantee or a stochastic belief model.</p><p><a href="SUPPORT_PROFILES.png">All paired support profiles</a> · <a href="FINDINGS.md">Detailed findings</a> · <a href="results.json">Numerical results</a></p></div></main>
<script>const cases=CASES;const choice=document.getElementById('case'),view=document.getElementById('view'),video=document.getElementById('video');cases.forEach((c,i)=>{const o=document.createElement('option');o.value=i;o.textContent=c.label;choice.append(o)});function update(){const c=cases[+choice.value];video.src='videos/'+c.key+'/'+view.value+'.mp4';document.getElementById('status').textContent=c.status+' | contact: '+c.contact+' | progress: '+c.progress_m.toFixed(1)+' m | trajectory repeat verified: '+c.repeat_pass}choice.onchange=update;view.onchange=update;update();</script></html>'''
    summary=read(BASE/'DEMO_SUMMARY.json')
    narrative='<div class="card"><h2>'+html.escape(summary['headline'])+'</h2>'+''.join('<p>'+html.escape(p)+'</p>' for p in summary['paragraphs'])+'<a href="INTERPRETATION.md">Full interpretation</a></div>'
    page=page.replace('<div class="card"><label for="case">',narrative+'<div class="card"><label for="case">')
    (demo/'index.html').write_text(page.replace('CASES',embedded))
    (demo/'README.txt').write_text('Extract the entire ZIP, then open index.html in Safari, Chrome or Firefox. No server or internet connection is needed. Keep the videos folder beside index.html.\n')
    review_receipt=zip_folder(review,BASE/'mission17_llm_review.zip');demo_receipt=zip_folder(demo,BASE/'mission17_portable_demo.zip')
    immutable(BASE/'RELEASE.json',dict(review=review_receipt,demo=demo_receipt,complete=True,scored=1944,illustrations=6))
    print('PACKAGES VERIFIED',review_receipt,demo_receipt,flush=True)
if __name__=='__main__':main()
