"""Portable review evidence with a verified per-file manifest; no raw simulation."""
import ast
import datetime
import hashlib
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path
from .common import ROOT,BASE,read,write,sha


def main():
    assert read(BASE/'RESULTS.json')['complete']
    assert read(BASE/'INTERFACE_VERIFICATION.json')['pass_']
    reg=read(BASE/'REGISTRATION.json');paths={ROOT/p for p in reg['sources']}
    paths.update((ROOT/'course_post_action').glob('*.py'))
    # Resolve project imports recursively, without pulling environments/binaries.
    names=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    candidates=[ROOT/n for n in names if n.endswith('.py') and (ROOT/n).is_file()]
    changed=True
    while changed:
        imports=set()
        for p in paths:
            if p.suffix!='.py':continue
            for n in ast.walk(ast.parse(p.read_text())):
                if isinstance(n,ast.Import):imports.update(a.name.split('.')[0] for a in n.names)
                elif isinstance(n,ast.ImportFrom) and n.level==0 and n.module:imports.add(n.module.split('.')[0])
        extra={p for p in candidates if p.relative_to(ROOT).parts[0].replace('.py','') in imports}
        changed=bool(extra-paths);paths.update(extra)
    paths.update(BASE.glob('*.json'));paths.update(BASE.glob('*.md'));paths.update(BASE.glob('*.npz'));paths.update(BASE.glob('*.svg'))
    for p in ['REVIEW_PACKAGE.json','RELEASE.json','PACKAGE_VERIFICATION.json']:paths.discard(BASE/p)
    paths.add(ROOT/'configs/course_post_action/pilot_v1.json');paths.update((ROOT/'course_post_action').glob('*.md'))
    paths.add(ROOT/'tests/test_course_post_action.py')
    for n in ['COURSEWORK_STATUS.md','COURSEWORK_COMPLETION_PLAN.md','COURSEWORK_PROPOSAL_AUDIT.md']:paths.add(ROOT/'docs'/n)
    items={str(p.relative_to(ROOT)):p for p in paths}
    for j in read(BASE/'JOBS.json'):
        for filename in ['job.json','reference.json','provenance.json','events.json']:
            items['reports/course_post_action_v1/compact_runs/'+j['tag']+'/'+filename]=BASE/'runs'/j['tag']/filename
    manifest=dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        files={n:sha(p) for n,p in sorted(items.items())})
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    dest=BASE/('coursework_post_action_review_'+stamp+'.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('START_HERE.md','# Post-action recovery timing pilot\n\nRead reports/course_post_action_v1/FINDINGS.md and INTERPRETATION.md, then RESULTS.json and SUMMARY_FIGURE.svg.\n\nThis package contains the frozen protocol, source, all 96 compact physical references and receipts, public-history arrays, CUDA interface checks and coursework status. It contains no fitted new model, videos, raw simulator traces, controller pickle, environments or credentials. Raw hashes bind the SSD archive.\n\nFrom this extracted root, run `python -m course_post_action.offline_check` using standard Python only. This verifies compact evidence arithmetic and source identities. Full physical replay additionally requires CARLA and the external raw traces. The engineering interface used a randomly initialized model; it is not a learned improvement result.\n')
        z.writestr('PACKAGE_MANIFEST.json',json.dumps(manifest,indent=2))
        for name,p in sorted(items.items()):z.write(p,name)
    assert dest.stat().st_size<512_000_000
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for n,h in manifest['files'].items():assert hashlib.sha256(z.read(n)).hexdigest()==h,n
        with tempfile.TemporaryDirectory(prefix='post_action_review_') as temp:
            z.extractall(temp)
            output=subprocess.check_output([str(ROOT/'.venv-m07/bin/python'),'-m','course_post_action.offline_check'],cwd=temp,text=True)
            receipt=json.loads(output);assert receipt['pass_']
    write(BASE/'PACKAGE_VERIFICATION.json',dict(clean_extraction_pass=True,offline_result=receipt,files_verified=len(items),package_sha256=sha(dest)))
    write(BASE/'REVIEW_PACKAGE.json',dict(path=str(dest),bytes=dest.stat().st_size,sha256=sha(dest),members=len(items)+2))
    print(dest,dest.stat().st_size,flush=True)

if __name__=='__main__':main()
