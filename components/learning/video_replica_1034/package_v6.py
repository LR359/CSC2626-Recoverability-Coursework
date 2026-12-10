"""Package the corrected scenario and its audit trail without changing previous ZIPs."""
import json, hashlib, zipfile
from pathlib import Path
from .runtime import ROOT, BASE, write

def main():
    validation=json.loads((BASE/'V6_VALIDATION.json').read_text());assert validation['passed']
    tag=validation['selected_run'];request=json.loads((BASE/'runs'/tag/'request.json').read_text())
    assert request['spec']==json.loads((ROOT/'configs/video_replica_1034/scenario.json').read_text())
    for name in ['run.py','recovery.py','runtime.py']:
        rel='video_replica_1034/'+name
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==request['code_sha256'][rel]
    files=list((ROOT/'video_replica_1034').glob('*.py'))+list((ROOT/'video_replica_1034').glob('*.c'))+[ROOT/'video_replica_1034/README.md']
    files+=list((ROOT/'configs/video_replica_1034').glob('*.json'))
    files += [ROOT/'research_selection/__init__.py',ROOT/'research_selection/engine/__init__.py',ROOT/'research_selection/engine/geometry.py']
    files += [BASE/'index.html',BASE/'RECONSTRUCTION_REPORT.md',BASE/'V6_VALIDATION.json',BASE/'runtime/stopped.json']
    files += list((BASE/'v6').glob('*'))+list((BASE/'reference').glob('*.jpg'))
    files += [BASE/'videos/source_first_pass.mp4']
    for p in (BASE/'runs').glob('v6_*'):
        files += [f for f in p.iterdir() if f.is_file() and f.suffix!='.mp4']
    for name in [tag,validation['ablation']['tag']]:files += list((BASE/'runs'/name).glob('*.mp4'))
    files += list((BASE/'superseded_v5').rglob('*'))
    files += list((BASE/'reference_v3').glob('*.png'))
    # Preserve the fixed v2 comparator used by the deceleration audit.
    files += [BASE/'runs/v2_visual01'/n for n in ['request.json','result.json','trace.jsonl.gz','events.json']]
    files += list((BASE/'reference_v4').glob('*'))
    files += [BASE/'runs/v3_final'/n for n in ['request.json','result.json','trace.jsonl.gz','events.json']]
    files += list((BASE/'reference_v5').glob('*'))
    files += [BASE/'runs/v4_sustained_4k'/n for n in ['request.json','result.json','trace.jsonl.gz','events.json']]
    files += [BASE/'runs/v5_corrected_4k'/n for n in ['request.json','result.json','trace.jsonl.gz','events.json','camera_geometry.json','dashcam.mp4']]
    files += list((BASE/'reference_v6').glob('*'))
    files += [BASE/'SELECTED_RUN.json']
    assert json.loads((BASE/'v6/VIDEO_VALIDATION.json').read_text())
    for video,info in json.loads((BASE/'v6/VIDEO_VALIDATION.json').read_text()).items():
        assert info['full_decode_passed'] and hashlib.sha256((BASE/video).read_bytes()).hexdigest()==info['sha256']
    files=sorted(set(p for p in files if p.is_file()))
    manifest={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
    out=ROOT/'artifacts/video_replica_1034/carla_motorway_escape_replica_v6.zip';out.parent.mkdir(parents=True,exist_ok=True)
    assert not out.exists(), 'Preserve previous deliveries; choose a new version'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,str(p.relative_to(ROOT)))
        z.writestr('FILE_HASHES.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        for name,m in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==m['sha256']
    assert out.stat().st_size<512*1024*1024
    status=dict(path=str(out),bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest(),files=len(files)+1,all_member_hashes_verified=True,scenario_checks_passed=True,selected_run=tag)
    write(out.parent/'verification_v6.json',status);print(json.dumps(status,indent=2))
if __name__=='__main__':main()
